"""Exact integer enumeration for the uniform one-answer relabelling problem."""
from itertools import permutations, product
import hashlib
import numpy as np
from axiom.compiler import SYMBOLS, reference
from axiom.compiler.probes import catalogue
from axiom.router.mapping import MappingMemory


def mapping_certificate():
    # Evaluate with the ordinary interpreter, without any learned probabilities.
    x = list(product(range(8), repeat=3))
    table = np.array([[reference(ops, triple) for ops in product(SYMBOLS, repeat=2)] for triple in x])
    worlds = np.array(list(permutations(range(4))))
    pairs = np.array(list(product(range(4), repeat=2)))
    scores = np.zeros((16, 512), dtype=np.int64)
    for i, (a, b) in enumerate(pairs):
        answers = table[:, 4*worlds[:, a] + worlds[:, b]]
        for digit in range(4):
            # For each possible reply count the best next-symbol prediction under 24 worlds.
            bucket = 4*answers + worlds[:, digit]
            histogram = np.bincount((bucket + 32*np.arange(512)[:, None]).ravel(),
                                    minlength=512*32).reshape(512, 8, 4)
            scores[i] += histogram.max(axis=2).sum(axis=1)
    q = catalogue().index((3, 4, 1))
    denom = len(worlds)*4
    best = scores.max(axis=1)
    adaptive = MappingMemory(16).scores(np.eye(4)[pairs], "future")
    if not np.allclose(adaptive*denom, scores, atol=1e-10, rtol=0):
        raise ValueError("analytic and integer utility disagree")
    optimal = np.flatnonzero((scores == best[:, None]).all(axis=0))
    if q not in optimal:
        raise ValueError("candidate probe fails universal optimality")
    return {"domain": "uniform independent known digits, uniform unknown permutation, "
                      "one noiseless answer, expected accuracy on one fresh uniform known digit",
            "first_pairs": 16, "mappings": 24, "probe_choices": 512, "future_digits": 4,
            "cases": int(scores.size*denom), "baseline": 1/4, "uniform_random": float(scores.mean()/denom),
            "score_table_sha256": hashlib.sha256(scores.astype("<i4").tobytes()).hexdigest(),
            "best_correct_out_of_96": best.tolist(),
            "optimal_for_each_first_pair": [list(x[i]) for i in optimal],
            "best_fixed": float(scores.sum(axis=0).max()/(16*denom)),
            "best_pair_aware": float(best.sum()/(16*denom)), "float_matches_integer": True}
