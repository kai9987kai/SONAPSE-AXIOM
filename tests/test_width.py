import numpy as np
import pytest
from axiom.compiler import reference, SYMBOLS
from axiom.compiler.width import optimum, tables, CHOICES, information_choice, update
from axiom.router.mapping import MappingMemory, MAPS
from axiom.router.questions import ask, belief, FULL, PROFILES


def test_precision_gain_and_exact_policy():
    assert optimum(0) == (1, 24)
    for h in (1, 2, 3, 4, 8, 24, 100):
        assert optimum(h, 4)[0]-optimum(h, 3)[0] == 24
        assert optimum(h, 4) == optimum(h, 4096)
    for i, rule in enumerate(MAPS):
        for profile in PROFILES:
            mask = FULL
            for j, pair in enumerate([(0, 1), (3, 0), (2, 2), (1, 1), (3, 3)]):
                q = ask(mask, *pair, profile)
                if profile == "one_extra" and j:
                    assert q.width == 3
                ops = tuple(SYMBOLS[rule[x]] for x in pair)
                mask = q.accept(reference(ops, q.operands, q.width))
                assert mask & (1 << i)
            assert mask == 1 << i
            assert np.array_equal(belief(mask).argmax(axis=1), rule)


def test_uncertain_wide_updates_match_direct_formula():
    gen = np.random.default_rng(19)
    evidence = gen.dirichlet(np.ones(4), (3,2))
    bank = MappingMemory(3)
    q = information_choice(evidence, bank.weights)
    y = np.array([tables()[x, 2] for x in q])
    result = update(bank, evidence, q, y)
    for i in range(3):
        weights = []
        for mapping in MAPS:
            weights.append(sum(evidence[i,0,a]*evidence[i,1,b] for a in range(4) for b in range(4)
                               if reference((SYMBOLS[mapping[a]], SYMBOLS[mapping[b]]), CHOICES[q[i]], 4) == y[i]))
        np.testing.assert_allclose(result.weights[i], weights / np.sum(weights))
    with pytest.raises(ValueError):
        update(bank, evidence, [1, 0, 4], y)
    with pytest.raises(ValueError):
        ask(FULL, 0, 0).accept(16)
    with pytest.raises(ValueError):
        ask(0, 0, 1)


def test_mixed_strategy_reduces_to_ideal_controller():
    from axiom.router.precision import plan, observe
    from experiments.bit_budget import answer
    rng = np.random.default_rng(943)
    for profile in PROFILES:
        masks, bank = [FULL]*24, MappingMemory(24)
        for j in range(8):
            seen = rng.integers(4, size=(24, 2))
            p = np.eye(4)[seen]
            action = plan(bank, p, j, profile)
            target = answer(MAPS[np.arange(24)[:, None], seen], action)
            bank = observe(bank, p, action, target)
            for i, pair in enumerate(seen.tolist()):
                q = ask(masks[i], *pair, profile)
                assert q.operands == tuple(action.operands[i]) and q.width == action.width[i]
                masks[i] = q.accept(int(target[i]))
                assert masks[i] == sum(1 << int(k) for k in np.flatnonzero(bank.weights[i]))
        action.operands[0, 0] += 1
        with pytest.raises(ValueError):
            observe(bank, p, action, target)
