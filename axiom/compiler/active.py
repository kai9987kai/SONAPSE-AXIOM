"""Four three-bit calibration probes, with a tie break based on remaining ambiguity.

The perfect-recognition guarantee belongs to the finite enumerator in auditing.active.
There is no optimality guarantee for the two extensions to uncertain perceptions.
"""
from functools import lru_cache
import numpy as np
from axiom.compiler import SYMBOLS, reference
from axiom.router.mapping import MAPS, pair_mass

# Lexicographic table addresses 442, 147, 225 and 242. The order resolves exact ties.
PROBES = ((6, 7, 2), (2, 2, 3), (3, 4, 1), (3, 6, 2))
IDS = np.array([64*a + 8*b + c for a, b, c in PROBES])
IDS.flags.writeable = False


@lru_cache(maxsize=1)
def menu():
    table = np.array([[reference((a, b), operand) for a in SYMBOLS for b in SYMBOLS]
                      for operand in PROBES], dtype=np.uint8)
    table.flags.writeable = False
    return table


def rank(world_ids, pair, *, lookahead=True):
    """Maximise distinct terminal replies, then minimise confusable future pairs."""
    ids = np.asarray(world_ids)
    d = np.asarray(pair)
    if (ids.ndim != 1 or not len(ids) or len(ids) > 24 or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0) or np.any(ids >= 24) or len(set(ids)) != len(ids)
            or d.shape != (2,) or not np.issubdtype(d.dtype, np.integer) or np.any(d < 0) or np.any(d > 3)):
        raise ValueError("invalid surviving worlds or digit pair")
    worlds = MAPS[ids]
    y = menu()[:, 4*worlds[:, d[0]] + worlds[:, d[1]]]
    occupied = [len(set(row)) for row in y]
    risk = np.zeros(len(PROBES), dtype=np.int64)
    if lookahead:
        i, j = np.triu_indices(len(ids), k=1)
        common = (worlds[i] == worlds[j]).sum(1)
        risk = (y[:, i] == y[:, j]) @ (common**2)
    return max(range(len(PROBES)), key=lambda q: (occupied[q], -int(risk[q])))


def select_small(pair, weights, *, policy="information"):
    """Batched four-probe selection without building the 512-query catalogue.

    With exact glyphs and uniform surviving worlds, 'count' implements rank().
    With noisy glyphs it uses the most likely pair and retains worlds with
    probability at least half the largest posterior weight.
    """
    mass = pair_mass(pair)
    w = np.asarray(weights, dtype=float)
    if (w.shape != (len(mass), 24) or not np.isfinite(w).all() or np.any(w < 0)
            or not np.allclose(w.sum(1), 1, atol=1e-8, rtol=0)):
        raise ValueError("invalid mapping prior")
    if policy == "information":
        cell = np.eye(8)[menu()].transpose(0, 2, 1).reshape(32, 16)
        likelihood = mass @ cell.T
        mean = (likelihood * w[:, :, None]).sum(1)
        info = (w[:, :, None] * likelihood * np.log2(np.maximum(likelihood, 1e-300))).sum(1)
        info -= mean * np.log2(np.maximum(mean, 1e-300))
        return IDS[info.reshape(-1, 4, 8).sum(2).round(12).argmax(axis=1)]
    if policy != "count":
        raise ValueError("unknown compact policy")
    pairs = np.asarray(pair).argmax(axis=2)
    live = w >= 0.5 * w.max(axis=1, keepdims=True)
    ops = 4*MAPS[:, pairs[:, 0]].T + MAPS[:, pairs[:, 1]].T
    y = menu()[:, ops].transpose(1, 0, 2)
    groups = ((y[..., None] == np.arange(8)) & live[:, None, :, None]).any(axis=2).sum(axis=2)
    i, j = np.triu_indices(24, k=1)
    same = (MAPS[i] == MAPS[j]).sum(axis=1)
    ambiguous = (y[:, :, i] == y[:, :, j]) & (live[:, i] & live[:, j])[:, None, :]
    cost = ambiguous @ (same**2)
    # 276 pairs of distinct permutations can each agree on at most two digits.
    return IDS[(groups * (276*4 + 1) - cost).argmax(axis=1)]
