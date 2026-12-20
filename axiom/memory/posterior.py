"""Three-byte causal state for 24 assignments. No fitted dictionary."""
from bisect import bisect_right
from math import comb
from itertools import accumulate

import numpy as np

K = 24
DENOMINATORS = tuple(range(1, 9))
SIZES = (9, 10, 12, 18, 19, 20, 21, 22, 23, 24)
BLOCKS = DENOMINATORS+SIZES
LENGTHS = tuple(comb(23+d, d) for d in DENOMINATORS)+tuple(comb(24, k) for k in SIZES)
OFFSET = (0, *accumulate(LENGTHS))
LIMIT = OFFSET[-1]
MODES = ("uniform_set", "eighths", "lattice", "union")
TOLERANCE = 1e-12


def rank(indices):
    return sum(comb(x, j+1) for j, x in enumerate(indices))


def unrank(r, size, bound):
    """Invert the colexicographic rank without constructing the codebook."""
    if not 0 <= r < comb(bound, size):
        raise ValueError("invalid subset rank")
    out = [0]*size
    for j in range(size, 0, -1):
        while comb(bound-1, j) > r:
            bound -= 1
        bound -= 1
        out[j-1] = bound
        r -= comb(bound, j)
    return out


def _encode(mode, block, labels):
    if mode == "uniform_set":
        return sum(1 << i for i in labels).to_bytes(3, "little")
    ordered = sorted(labels)
    values = [x+i for i, x in enumerate(ordered)] if block < 8 else ordered
    return (OFFSET[block]+rank(values)).to_bytes(3, "little")


def info(code, mode="union"):
    if type(code) is not bytes or len(code) != 3 or mode not in MODES:
        raise ValueError("expected registered three-byte posterior")
    raw = int.from_bytes(code, "little")
    if mode == "uniform_set":
        if not raw:
            raise ValueError("empty assignment mask")
        return "subset", [i for i in range(K) if raw & (1 << i)]
    block = bisect_right(OFFSET, raw)-1
    if (raw >= LIMIT or (mode == "lattice" and block >= 8)
            or (mode == "eighths" and block != 7)):
        raise ValueError("unsupported posterior identifier")
    n = BLOCKS[block]
    subset = block >= 8
    values = unrank(raw-OFFSET[block], n, K if subset else K+n-1)
    if subset:
        return "subset", values
    return "counts", [x-i for i, x in enumerate(values)]


def decode(code, mode="union"):
    _, labels = info(code, mode)
    return np.bincount(labels, minlength=K)/len(labels)


def _nearest(p, mode):
    # Keep the common sum(p**2) out of all scores. Python sort is stable.
    best, labels, block = 2., [], -1
    lattice_loss = 2.
    if mode != "uniform_set":
        for d in ((8,) if mode == "eighths" else DENOMINATORS):
            scaled = [v*d for v in p]
            counts = [int(x) for x in scaled]
            delta = d-sum(counts)
            if delta:
                winners = sorted(range(K), key=lambda i: counts[i]-scaled[i])[:delta]
                for i in winners:
                    counts[i] += 1
            active = [(i, c) for i, c in enumerate(counts) if c]
            value = sum(c*(c-2*scaled[i]) for i, c in active)/(d*d)
            if value < best-TOLERANCE:
                labels = [i for i, c in active for _ in range(c)]
                best, block = value, d-1
        lattice_loss = best
    if mode in ("uniform_set", "union"):
        order = sorted(range(K), key=p.__getitem__, reverse=True)
        total = 0.
        for k, i in enumerate(order, 1):
            total += p[i]
            if mode != "uniform_set" and k not in SIZES:
                continue
            value = (1-2*total)/k
            if value < best-TOLERANCE:
                labels = order[:k]
                best, block = value, -1 if mode == "uniform_set" else 8+SIZES.index(k)
    code = _encode(mode, block, labels)
    return code, best, lattice_loss


def encode(probabilities, mode="union"):
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.shape != (K,) or mode not in MODES or (p < 0).any()
            or not np.isfinite(p).all() or abs(p.sum()-1.) > 1e-12):
        raise ValueError("invalid categorical state")
    return _nearest(p.tolist(), mode)[0]


def stream(likelihood, mode="union", hazard=.08, initial=None):
    """Return predictive priors and actual encoded states, with resume support."""
    values = np.asarray(likelihood, dtype=np.float64)
    if (values.ndim != 2 or values.shape[1] != K or not 1 <= len(values) <= 512
            or not 0 < hazard <= 1 or mode not in MODES
            or not np.isfinite(values).all() or (values <= 0).any() or values.max() > 1.0000001):
        raise ValueError("invalid filter inputs")
    n = len(values)
    priors = np.empty_like(values)
    packed = np.empty((n, 3), dtype="u1")
    diagnostics = np.empty((n, 2))
    state = initial
    for t, evidence in enumerate(values):
        prior = np.full(K, 1/K) if state is None else (1-hazard)*decode(state, mode)+hazard/K
        priors[t] = prior
        post = prior*evidence
        post /= post.sum()
        state, loss, lattice = _nearest(post.tolist(), mode)
        packed[t] = np.frombuffer(state, dtype="u1")
        squared = float(post @ post)
        diagnostics[t] = max(0., squared+loss), (lattice-loss if mode == "union" else 0.)
    return priors, packed, diagnostics
