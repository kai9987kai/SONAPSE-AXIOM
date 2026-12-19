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
