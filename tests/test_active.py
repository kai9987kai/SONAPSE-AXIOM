import numpy as np
import pytest
from axiom.auditing.active import nonnegative
from axiom.compiler.active import menu, rank, select_small, IDS
from axiom.compiler.probes import catalogue
from axiom.router.mapping import MappingMemory


def test_four_tables_agree_with_compiler():
    assert np.array_equal(menu(), catalogue().answers[IDS])
    assert rank(range(24), (0, 1)) == 0
    assert len(set(menu()[rank(range(24), (0, 0)), [0, 5, 10, 15]])) == 4


def test_compact_batched_policies():
    rng = np.random.default_rng(1009)
    p = rng.dirichlet(np.ones(4), size=(72, 2))
    weights = rng.dirichlet(np.ones(24), size=72)
    scores = MappingMemory(72, weights).scores(p, "information")
    expected = IDS[scores[:, IDS].round(12).argmax(axis=1)]
    assert np.array_equal(select_small(p, weights), expected)
    expected = [IDS[rank(np.flatnonzero(w >= 0.5*w.max()), pair.argmax(1))] for w, pair in zip(weights, p)]
    assert np.array_equal(select_small(p, weights, policy="count"), expected)
    with pytest.raises(ValueError):
        rank([0, 0], (0, 2))


def test_nonnegativity_including_long_transients():
    assert nonnegative(2, -7, 4)
    assert not nonnegative(1, -7, 2)
    assert not nonnegative(-1, 100, 100000)
    assert nonnegative(0, 0, 0)
    assert not nonnegative(0, -1, 100000)
    for a in range(5):
        for b in range(-30, 5):
            for c in range(-5, 15):
                assert nonnegative(a, b, c) == all(a*4**k+b*k+c >= 0 for k in range(17))


def test_online_and_batch_updates_match():
    from axiom.router.calibration import next_probe, learn, predict
    from experiments.remap import conditional_answers
    rng = np.random.default_rng(839)
    n = 16
    pair = rng.dirichlet(np.ones(4), size=(n, 2))
    initial = MappingMemory(n)
    operands = next_probe(initial, pair)
    ids = np.array([catalogue().index(x) for x in operands])
    y = catalogue().answers[ids, rng.integers(16, size=n)]
    posterior = learn(initial, pair, operands, y)
    noisy = learn(initial, pair, operands, y, 0.1)
    assert not np.allclose(noisy.weights, posterior.weights)
    initial.observe(pair, ids, y)
    assert np.allclose(initial.weights, posterior.weights)
    test = rng.dirichlet(np.ones(4), size=(n, 4))
    values = rng.integers(8, size=(n, 5))
    full = conditional_answers(test[:, None], values[:, None])[:, 0]
    assert np.allclose(predict(posterior, test, values), (full * initial.weights[:, :, None]).sum(1))


def test_uninformative_feedback_and_impossible_answer():
    from axiom.router.calibration import response_update
    initial = MappingMemory()
    pair = np.full((1, 2, 4), 0.25)
    response = np.zeros((1, 16), dtype=int)
    for y, noise in ((0, 0), (2, 0.1)):
        assert np.allclose(initial.weights, response_update(initial, pair, response, [y], noise).weights)
    with pytest.raises(ValueError):
        response_update(initial, pair, response, [2], 0)
    skipped = response_update(initial, pair, response, [2], 0, skip_impossible=True)
    assert np.allclose(initial.weights, skipped.weights)
