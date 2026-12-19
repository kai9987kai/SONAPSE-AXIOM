"""Width-independent queries for recovering a four-symbol arithmetic assignment.

The three chosen tests never use a value above 15, even at intermediate steps.
Any wider accumulator has exactly the same behaviour on this menu.
"""
from itertools import combinations, product
from functools import lru_cache

import numpy as np
from axiom.compiler import SYMBOLS, reference
from axiom.router.mapping import MAPS, pair_mass

CHOICES = ((2, 6, 7), (5, 6, 4), (3, 10, 2))
# A probe forces one triple from this list of program indices to share a reply.
COLLISIONS = tuple(product((2, 3), (6, 7), (11, 14)))
REALIZED = (2, 3, 1)


def optimum(h, width=4):
    """Exact numerator and denominator for the ideal fixed-width calibration task."""
    if type(h) is not int or not 0 <= h <= 4096 or type(width) is not int or width < 3:
        raise ValueError("expected 0..4096 queries and width >= 3")
    failures = (23, 248, 1268)[h] if h < 3 else 78 * 4**h + 48*h - 100
    if width == 3 and h:
        failures += 24
    denominator = 24 * 16**h
    return denominator-failures, denominator


@lru_cache(maxsize=1)
def tables():
    responses = np.array([[reference((i, j), q, 4) for i in SYMBOLS for j in SYMBOLS]
                          for q in CHOICES], dtype=np.uint8)
    responses.flags.writeable = False
    return responses


def choose(survivors, pair):
    """Exact count and ambiguity policy for known identities. Ties use menu order."""
    ids = tuple(survivors)
    if (not 1 <= len(ids) <= 24 or len(set(ids)) != len(ids)
            or any(type(k) is not int or not 0 <= k < 24 for k in ids)
            or len(pair) != 2 or any(type(k) is not int or not 0 <= k < 4 for k in pair)):
        raise ValueError("invalid survivor set or pair")
    a, b = pair
    op = [int(4 * MAPS[k, a] + MAPS[k, b]) for k in ids]
    common = [(i, j, int((MAPS[ids[i]] == MAPS[ids[j]]).sum())**2)
              for i, j in combinations(range(len(ids)), 2)]

    def score(q):
        y = tables()[q, op]
        return len(set(y)), -sum(cost for i, j, cost in common if y[i] == y[j])

    return max(range(len(CHOICES)), key=score)


def information_choice(pair, weights):
    """Empirical extension to uncertain digits. No all-horizon optimality claim here."""
    mass = pair_mass(pair)
    w = np.asarray(weights, dtype=np.float64)
    if (w.shape != (len(mass), 24) or not np.isfinite(w).all() or np.any(w < 0)
            or not np.allclose(w.sum(1), 1, atol=1e-8, rtol=0)):
        raise ValueError("invalid mapping posterior")
    likelihood = mass @ np.eye(16)[tables()].transpose(0, 2, 1).reshape(48, 16).T
    mean = (w[:, :, None] * likelihood).sum(axis=1)
    info = (w[:, :, None] * likelihood * np.log2(np.maximum(likelihood, 1e-300))).sum(axis=1)
    info -= mean * np.log2(np.maximum(mean, 1e-300))
    return info.reshape(len(w), 3, 16).sum(axis=2).round(12).argmax(axis=1)


def update(prior, pair, choices, replies, error_rate=0.0):
    """Update a shared episode posterior from the four-bit calibration channel."""
    from axiom.router.mapping import MappingMemory
    w = prior.weights
    q, y = np.asarray(choices), np.asarray(replies)
    if (q.shape != (len(w),) or y.shape != q.shape or not np.issubdtype(q.dtype, np.integer)
            or not np.issubdtype(y.dtype, np.integer) or np.any(q < 0) or np.any(q >= 3)
            or np.any(y < 0) or np.any(y >= 16) or not 0 <= error_rate <= 1):
        raise ValueError("invalid four-bit feedback")
    mass = pair_mass(pair)
    if len(mass) != len(w):
        raise ValueError("inconsistent episode count")
    likelihood = (mass * (tables()[q] == y[:, None])[:, None]).sum(axis=2).clip(0, 1)
    post = w * ((1-error_rate)*likelihood + (error_rate/15)*(1-likelihood))
    total = post.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("impossible feedback")
    return MappingMemory(len(w), post / total)
