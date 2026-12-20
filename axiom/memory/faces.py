"""Permutation memories for a partially observed four-input courier.

All arrays crossing a step are explicit little-endian identifiers. Shared
tables contain no history and can be generated from the sensor geometry.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from axiom.connectome import wiring

K = 24
EPS = 1e-12
BYTES = {"mode": 1, "confidence": 1, "byte": 1, "graph": 2, "set": 3}
POWERS = 1 << np.arange(K, dtype="u4")
EDGE = (1 << wiring.EDGES).sum(1).astype("<u2")
for _v in (POWERS, EDGE):
    _v.flags.writeable = False


def supports(edges):
    g = np.asarray(edges, dtype="<u2").reshape(-1, 1)
    return np.sum(((g & EDGE) == EDGE)*POWERS, axis=1, dtype="u4")


def union(masks):
    m = np.asarray(masks, dtype="u4").reshape(-1, 1)
    return np.bitwise_or.reduce(((m & POWERS) != 0)*EDGE, axis=1)


def designs():
    """Permutation masks. Every returned set must equal its matching closure."""
    p = wiring.PERMUTATIONS
    result = set(POWERS.tolist())
    for i, j in combinations(range(K), 2):
        if np.count_nonzero(p[i] != p[j]) in (2, 3):
            result.add((1 << i) | (1 << j))

    def include(where):
        result.add(int(POWERS[where].sum()))

    for other in range(1, 4):
        for a, b in combinations(range(4), 2):
            include(((p[:, 0] == a) & (p[:, other] == b)) | ((p[:, 0] == b) & (p[:, other] == a)))
    for i in range(4):
        for j in range(4):
            include(p[:, i] == j)
        for a, b in combinations(range(4), 2):
            include((p[:, i] == a) | (p[:, i] == b))
    result.add(wiring.FULL)
    return result


@dataclass(frozen=True)
class Family:
    masks: np.ndarray
    weights: np.ndarray
    inverse: np.ndarray
    by_value: np.ndarray
    ordered: np.ndarray

    def locate(self, support):
        j = np.minimum(np.searchsorted(self.by_value, support), len(self.by_value)-1)
        return np.where(self.by_value[j] == support, self.ordered[j], -1)

    def exhaustive(self, p):
        """A matrix of columns u_S, with squared-norm penalties 1/|S|."""
        # Bound temporary memory even in diagnostic full-family searches.
        choices = []
        for start in range(0, len(p), 64):
            values = 2*(p[start:start+64] @ self.weights)-self.inverse
            choices.append(np.argmax(values >= values.max(1, keepdims=True)-EPS, axis=1))
        return np.concatenate(choices)

    @property
    def nbytes(self):
        return sum(x.nbytes for x in vars(self).values())


@lru_cache(maxsize=2)
def family(kind):
    if kind == "byte":
        codes = designs()
    elif kind == "graph":
        codes = set(supports(np.arange(65536, dtype="<u2")).tolist())-{0}
    else:
        raise ValueError("unknown face family")
    masks = np.array(sorted(codes, key=lambda x: (x.bit_count(), x)), dtype="u4")
    if len(masks) != (251 if kind == "byte" else 7443) or not np.array_equal(supports(union(masks)), masks):
        raise ArithmeticError("matching closure failed")
    allowed = (POWERS[:, None] & masks) != 0
    inv = 1./allowed.sum(0)
    order = masks.argsort().astype("i4")
    bank = Family(masks, allowed*inv, inv, masks[order], order)
    for value in vars(bank).values():
        value.flags.writeable = False
    return bank


def unrestricted(p):
    """Closest uniform support, preferring the smallest size in a numerical tie."""
    order = np.argsort(-p, axis=1, kind="stable")
    top = np.take_along_axis(p, order, axis=1)
    gains = (2*top.cumsum(1)-1)/np.arange(1, K+1)
    size = np.argmax(gains >= gains.max(1, keepdims=True)-EPS, axis=1)+1
    return ((np.arange(K) < size[:, None])*POWERS[order]).sum(1, dtype="u4")


def _validate(values, distributions=False):
    a = np.asarray(values, dtype="f8")
    if (a.ndim != 2 or a.shape[1] != K or not 1 <= len(a) <= 2048 or not np.isfinite(a).all()
            or (a < 0).any() or a.max() > 1+EPS or (a.sum(1) <= 0).any()
            or (distributions and np.max(abs(a.sum(1)-1)) > EPS)):
        raise ValueError("expected rows of 24 finite probabilities")
    return a


def encode(values, method):
    p = _validate(values, True)
    searched = np.zeros(len(p), dtype=bool)
    if method == "mode":
        return p.argmax(1).astype("u1")[:, None], searched
    if method == "confidence":
        # Projection onto the line segment from uniform to a point mass.
        level = np.clip(np.ceil(10*(K*p.max(1)-1)/(K-1)-.5-EPS), 0, 10).astype(int)
        return np.where(level, K*(level-1)+p.argmax(1)+1, 0).astype("u1")[:, None], searched
    masks = unrestricted(p)
    if method == "set":
        return (masks[:, None] >> np.array([0, 8, 16], dtype="u4")).astype("u1"), searched
    bank = family(method)
    chosen = bank.locate(masks)
    searched = chosen < 0
    if searched.any():
        chosen[searched] = bank.exhaustive(p[searched])
    if method == "byte":
        return chosen.astype("u1")[:, None], searched
    graphs = union(bank.masks[chosen])
    return np.column_stack((graphs & 255, graphs >> 8)).astype("u1"), searched


def decode(codes, method):
    raw = np.asarray(codes)
    if (raw.dtype != np.uint8 or raw.ndim != 2 or not 1 <= len(raw) <= 2048
            or raw.shape[1] != BYTES.get(method)):
        raise ValueError("invalid permutation state")
    index = raw[:, 0].astype("i4")
    if method in ("mode", "confidence"):
        if index.max() > (23 if method == "mode" else 240):
            raise ValueError("reserved point identifier")
        if method == "mode":
            return (index[:, None] == np.arange(K)).astype("f8")
        # Code zero, the only representation of uniform, has zero confidence.
        level = ((index-1)//K+1)[:, None]/10.
        top = ((index-1) % K)[:, None] == np.arange(K)
        return (1-level)/K+level*top
    if method == "byte":
        if index.max() >= 251:
            raise ValueError("reserved one-byte identifier")
        masks = family(method).masks[index]
    elif method == "graph":
        graph = index+256*raw[:, 1].astype("i4")
        masks = supports(graph)
        if not masks.all() or not np.array_equal(graph, union(masks)):
            raise ValueError("empty or noncanonical matching graph")
    else:
        masks = raw.astype("u4") @ np.array([1, 256, 65536], dtype="u4")
        if not masks.all():
            raise ValueError("empty set code")
    active = (masks[:, None] & POWERS) != 0
    return active/active.sum(1, keepdims=True)


def stream(evidence, method, hazard=.08, initial=None):
    """Batched streams. Shape [sequence, time, permutation]."""
    values = np.asarray(evidence, dtype="f8")
    if (values.ndim != 3 or values.shape[2] != K or not 1 <= len(values) <= 2048
            or not 1 <= values.shape[1] <= 512 or method not in BYTES
            or not 0 < hazard <= 1 or not np.isfinite(values).all() or values.min() <= 0
            or values.max() > 1+EPS):
        raise ValueError("invalid evidence stream")
    n, length = values.shape[:2]
    if initial is not None and np.shape(initial) != (n, BYTES[method]):
        raise ValueError("wrong number of starting states")
    prior = np.empty_like(values)
    states = np.empty((n, length, BYTES[method]), dtype="u1")
    searched = np.empty((n, length), dtype=bool)
    for t in range(length):
        before = initial if t == 0 else states[:, t-1]
        prior[:, t] = 1/K if before is None else (1-hazard)*decode(before, method)+hazard/K
        p = prior[:, t]*values[:, t]
        states[:, t], searched[:, t] = encode(p/p.sum(1, keepdims=True), method)
    return prior, states, searched
