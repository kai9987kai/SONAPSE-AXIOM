import numpy as np
import pytest

from axiom.router.acquisition import (acquire, compile_scores, optimal, hindsight, certify,
                                       POLICIES, GUARD, contract)
from axiom.router.alignment import combine, answers
from experiments.binding import world_table
from experiments.acquisition import check_reads
from scripts.check_acquisition import check


def test_direct_integer_orbit_scores_and_minimum_tree():
    assert check()["answer_entries"] == 12288


def test_no_unobserved_image_reads_and_all_routes():
    rng = np.random.default_rng(678)
    samples = 72
    a = rng.dirichlet([.04]*4, size=(samples,4))*.99+.0025
    b = rng.dirichlet([.1]*4, size=(samples,4))
    t = world_table(rng.integers(8, size=(samples,9)), [0,1,2,3]*2)
    t[0] = 2
    t[1] = np.arange(256) % 2
    a[1], b[1] = .25, .25
    scores = compile_scores(a, t)
    tree = optimal(scores, controls=True)
    assert np.all(tree.expected <= np.minimum(tree.fixed, tree.information)+1e-11)
    assert tree.expected[0] == 0 and tree.next_slot[0] == -1
    actual = answers(combine(a, .99*b+.0025)[0]["mixture"], t)
    lower = hindsight(scores, b)
    for policy in POLICIES:
        log = [[] for _ in range(samples)]

        def read(indices, j):
            assert 0 not in indices
            for k in indices:
                assert j not in log[k]
                log[k].append(j)
            return b[indices, j]

        out = acquire(a, t, read, policy)
        assert np.array_equal(out.actions, actual.argmax(1))
        audited = check_reads(scores, a, b, t, actual.argmax(1), lower, policy)
        assert np.array_equal(audited.route, out.route)
        assert np.all(out.reads >= lower)
        assert out.fallback[1] and out.reads[1] == 4
        assert out.reads[0] == 0
        for i in range(samples):
            assert log[i] == out.route[i, :out.reads[i]].tolist()
            state = scores[i:i+1]
            rest = list(range(4))
            for j in log[i]:
                assert certify(state)[1][0] <= GUARD
                state = contract(state, rest.index(j), b[i:i+1,j])
                rest.remove(j)
            if rest:
                assert (state.argmax(-1) == out.actions[i]).all()
                assert certify(state)[1][0] > GUARD
    with pytest.raises(ValueError):
        acquire(a, t, read, "guess")
    with pytest.raises(ValueError):
        acquire(a, t, lambda ids, j: np.ones((len(ids), 4)))
    with pytest.raises(ValueError):
        compile_scores(a, t+8)
