from itertools import combinations
from fractions import Fraction

import numpy as np

from experiments.evidence import read
from experiments.observation_checks import packet_checks, soft_checks, determinant, recover, SIGN
from experiments.observability import CONFIG, interventions


def test_exact_counterexample():
    record = packet_checks()
    assert record["packets"] == 24576 and record["possible"] == 9528 and record["rank"] == 23
    assert Fraction(record["parity_accuracy"])-Fraction(record["blind_accuracy"]) == Fraction(3, 64)
    tree = record["tree"]
    for t in range(-1, 2):
        prior = [1+t*s for s in SIGN]
        assert recover(tree, [prior[i]+prior[j] for i, j in tree]) == [1]*24


def test_integer_jacobian():
    proof = soft_checks(read(CONFIG))
    assert determinant([[0, 2], [3, 4]]) == -6
    assert determinant([[2, 1], [4, 2]]) == 0
    assert proof["simplex_ranks"] == [6, 12, 18, 23]
    assert int(proof["signed_minor"]) != 0
    p = proof["predictive_integer_weights"]
    assert p[0] == p[1] and min(p) > 0


def test_every_identifier_every_mask():
    labels = np.eye(4, dtype=int)*508+1
    states = list(range(251))
    for pair in combinations(range(4), 2):
        b = np.repeat(labels[None], 251, axis=0)
        a = b.copy()
        a[:, pair] = 1
        result = interventions(a, b, states, True)
        # 508 I + 11^T has eigenvalue 512 in the constant direction.
        assert int(result["determinant"][0]) == 512*508**3
        assert result["negative"][-1] != result["positive"][-1]
        b[:, 0] = b[:, 1]
        same = interventions(a, b, states, True)
        assert (same["determinant"] == 0).all()
        assert (same["negative"] == same["positive"]).all()
