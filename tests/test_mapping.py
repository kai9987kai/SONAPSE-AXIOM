from itertools import product
import numpy as np
import pytest
from axiom.auditing.mapping import mapping_certificate
from axiom.compiler import SYMBOLS, reference
from axiom.compiler.probes import catalogue
from axiom.router.mapping import MAPS, MappingMemory
from experiments.remap import conditional_answers, episodes
from experiments.evidence import read
from axiom.runtime import ROOT


def test_uniform_one_query_certificate():
    report = mapping_certificate()
    assert report["cases"] == 786432
    assert report["best_fixed"] == report["best_pair_aware"] == 39/64
    assert len(report["optimal_for_each_first_pair"]) == 6
    assert [3, 4, 1] in report["optimal_for_each_first_pair"]


def test_bayesian_update_matches_direct_enumeration():
    rng = np.random.default_rng(301)
    digits = rng.dirichlet(np.ones(4), size=(1, 2))
    prior = rng.dirichlet(np.ones(24), size=1)
    bank = MappingMemory(1, prior)
    index = catalogue().index((3, 4, 1))
    # Independently sum observation likelihood for each world and all digit pairs.
    joint = np.zeros((24, 8))
    for k, mapping in enumerate(MAPS):
        for a, b in product(range(4), repeat=2):
            y = reference((SYMBOLS[mapping[a]], SYMBOLS[mapping[b]]), (3, 4, 1))
            joint[k, y] += prior[0, k]*digits[0, 0, a]*digits[0, 1, b]
    info = sum(joint[i, y]*np.log2(joint[i, y]/(prior[0, i]*joint[:, y].sum()))
               for i, y in zip(*np.nonzero(joint)))
    assert bank.scores(digits, "information")[0, index] == pytest.approx(info)
    util = sum(max(sum(joint[MAPS[:, d] == a, y]) for a in range(4))
               for y, d in product(range(8), range(4))) / 4
    assert bank.scores(digits, "future")[0, index] == pytest.approx(util)
    likelihood = bank.observe(digits, [index], [1])
    assert likelihood.item() == pytest.approx(joint[:, 1].sum())
    assert np.allclose(bank.weights[0], joint[:, 1]/joint[:, 1].sum())
    assert np.allclose(bank.marginal_map().sum(axis=1), 1)
    restored = MappingMemory(1, bank.weights)
    assert np.array_equal(bank.weights, restored.weights)


def test_conditional_execution_and_data_boundaries():
    dist = np.eye(4)[np.array([[[0, 2, 0, 3]]])]
    x = np.array([[[3, 5, 6, 1, 7]]])
    outputs = conditional_answers(dist, x)
    for k, mapping in enumerate(MAPS):
        symbols = tuple(SYMBOLS[mapping[i]] for i in (0, 2, 0, 3))
        assert outputs[0, 0, k, reference(symbols, x[0, 0])] == 1
    data = episodes(read(ROOT / "configs/remap.json"))
    assert not np.intersect1d(data[1], data[2]).size
    assert np.array_equal(np.bincount(data[5]), np.full(24, 4))


def test_bad_evidence_cannot_mutate_memory():
    bank = MappingMemory()
    pair = np.eye(4)[[[0, 1]]]
    previous = bank.weights
    for index, answer in ((0, 7), (-1, 2), (512, 0), (0, 8)):
        with pytest.raises(ValueError):
            bank.observe(pair, [index], [answer])
    bank.weights[:] = 0
    assert np.array_equal(bank.weights, previous)
    with pytest.raises(ValueError):
        bank.scores(pair, "oracle")
