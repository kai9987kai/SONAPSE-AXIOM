"""Exact MAP sets for a uniformly resetting permutation with hard edge evidence.

Each byte of the fast implementation holds two ordered edge strengths. The
alternative enumerative state code minimises per-stream bits at the expense of
a shared catalogue. No fitted parameters. See research/WIRING_THEOREM.md.
"""
from functools import lru_cache
from itertools import combinations, permutations, product
from bisect import bisect_right

import numpy as np


ORDER = tuple(permutations(range(4)))
PERMUTATIONS = np.asarray(ORDER, dtype=np.intp)
EDGES = 4*np.arange(4)+PERMUTATIONS
WORDS = np.array(list(product(range(4), repeat=4)), dtype=np.intp)
FULL = (1 << len(ORDER))-1
ZERO = bytes(8)
for _table in (EDGES, PERMUTATIONS, WORDS):
    _table.flags.writeable = False


def _allowed(edges):
    grid = np.asarray(edges)
    if grid.shape != (4, 4) or grid.dtype != np.bool_:
        raise ValueError("expected a four-by-four edge compatibility matrix")
    if not grid.ravel()[EDGES].all(1).any():
        raise ValueError("inconsistent observation has no perfect matching")
    return grid


def observation(speech, visual):
    """Four camera labels. Two speech labels observed and two marked -1."""
    a, b = np.asarray(speech), np.asarray(visual)
    if (a.shape != (4,) or b.shape != (4,) or not np.issubdtype(a.dtype, np.integer)
            or not np.issubdtype(b.dtype, np.integer) or np.min(a) < -1 or np.max(a) > 3
            or np.sum(a == -1) != 2 or b.min() < 0 or b.max() > 3):
        raise ValueError("expected two missing speech labels and four visual labels")
    return _allowed((a[:, None] == -1) | (a[:, None] == b))


def mask(edges):
    ok = _allowed(edges).ravel()[EDGES].all(1)
    return sum(1 << i for i in np.flatnonzero(ok).tolist())


def strengths(state):
    """Unpack a canonical ordinal state."""
    if type(state) is not bytes or len(state) != 8:
        raise ValueError("invalid eight-byte wiring state")
    x = np.frombuffer(state, dtype="u1")
    d = np.column_stack((x & 15, x >> 4)).reshape(4, 4)
    if not np.array_equal(np.unique(d), np.arange(int(d.max())+1)):
        raise ValueError("ordinal strengths contain a gap")
    return d


def step(state, edges):
    """Reinforce surviving edges by rank and tie the rest at the lowest rank."""
    updated = np.where(_allowed(edges), strengths(state)+1, 0)
    ranks = np.unique(updated, return_inverse=True)[1].ravel().astype("u1")
    return (ranks[::2] | (ranks[1::2] << 4)).tobytes()


def ranking(state):
    """Nested upper sets, most probable assignments first and all assignments last."""
    r = strengths(state).ravel()[EDGES].min(1)
    return tuple(sum(1 << j for j in np.flatnonzero(r >= value).tolist())
                 for value in np.unique(r)[::-1])


def map_set(state):
    return ranking(state)[0]


@lru_cache(maxsize=1)
def alphabet():
    """Generate distinct nonempty observational events in the 24-state space."""
    events = set()
    for i, j in combinations(range(4), 2):
        for colors in product(range(4), repeat=4):
            buckets = [0]*16
            for k, p in enumerate(ORDER):
                buckets[4*colors[p[i]]+colors[p[j]]] |= 1 << k
            events.update(buckets)
    return tuple(sorted(events-{0}))


@lru_cache(maxsize=1)
def catalogue():
    """Acyclic intersection graph. Offsets are local to each parent node."""
    nodes = {}

    def visit(parent):
        if parent not in nodes:
            children = sorted({z for a in alphabet() if (z := parent & a) and z != parent})
            offsets, size = [], 1
            for child in children:
                offsets.append(size)
                size += visit(child)
            nodes[parent] = (size, tuple(children), tuple(offsets))
        return nodes[parent][0]

    visit(FULL)
    from types import MappingProxyType
    return MappingProxyType(nodes)


def encode(chain):
    """Assign one contiguous interval per child. Identifier 0 is the empty history."""
    if not isinstance(chain, tuple) or not chain or chain[-1] != FULL:
        raise ValueError("invalid upper sets")
    out, parent = 0, FULL
    for part in reversed(chain[:-1]):
        _, children, start = catalogue()[parent]
        if type(part) is not int or part not in children:
            raise ValueError("event path is not reachable")
        out += start[children.index(part)]
        parent = part
    return out.to_bytes(3, "little")


def decode(code):
    if type(code) is not bytes or len(code) != 3:
        raise ValueError("expected a three-byte ordinal code")
    i = int.from_bytes(code, "little")
    nodes = catalogue()
    if i >= nodes[FULL][0]:
        raise ValueError("reserved ordinal code")
    chain = [FULL]
    while i:
        _, children, starts = nodes[chain[-1]]
        j = bisect_right(starts, i)-1
        i -= starts[j]
        chain.append(children[j])
    return tuple(reversed(chain))


def update(code, event):
    """Exact transition on observable sets under the two-erasure alphabet."""
    if type(event) is not int or event not in alphabet():
        raise ValueError("unregistered event")
    result = []
    for level in decode(code):
        z = event & level
        if z and (not result or result[-1] != z):
            result.append(z)
    if result[-1] != FULL:
        result.append(FULL)
    return encode(tuple(result))
