"""Finite, path and counterfactual checks for the optional courier motion monitor."""
from itertools import product
import shutil

import numpy as np
import pytest

from axiom.compiler import bits_of, from_bits
from axiom.compiler.loop import compile_loop, EMPTY, LATCH, STATES, transition
from axiom.loop_lab import query, replay
from environments.courier import Courier
from environments.loop import run
from experiments.loop import evaluate
from experiments.loop_checks import audit, transition_table
from experiments.loop_native import run_native


def test_monitor_domain_minimum_and_dense_modes():
    facts = audit()
    assert facts["encoding_cases"] == 512 and facts["valid_cases"] == 16*len(STATES)
    assert facts["partition_sizes"] == [2, 6, 10, 14, 18, 22]
    assert facts["clock"]["instances"] == 91200
    assert not any(facts["mismatches"].values())
    for mode in ("boolean", "int8", "threshold", "soft"):
        result = compile_loop()(bits_of(np.arange(512), 9), mode=mode)
        assert np.array_equal(from_bits(result >= .5), transition_table())


def test_only_six_uninterrupted_moves():
    for path in product(range(4), repeat=6):
        q = EMPTY
        for d in path:
            q = transition(q, d)
        assert (q == LATCH) == all(a == b ^ 2 for a, b in zip(path, path[1:]))
    last = EMPTY
    for step in (0, 2, 0, 2, 0):
        last = transition(last, step)
    assert transition(last, 2) == LATCH
    assert transition(last, None) == EMPTY
    assert transition(last, 2, True) == 6
    assert transition(LATCH, 1, True) == transition(LATCH, None) == LATCH


def test_reserved_states_and_inputs():
    for q in [q for q in range(32) if q not in STATES] + [True, -1, 99, 4.0]:
        with pytest.raises(ValueError):
            transition(q, 0)
    for args in [(0, True), (0, -1), (0, 4), (0, 2, 1), (0, 1.0)]:
        with pytest.raises(ValueError):
            transition(*args)
    for span in [True, 0, 3, 5, 7]:
        with pytest.raises(ValueError):
            transition(0, 1, span=span)


def test_recurrence_without_global_map():
    env = Courier(376821624, 5)
    task = [0, 3, 3, 3]
    local, _, first = run(env, task, "local")
    outcome, at, changed = run(env, task)
    assert local == env.run(task) and local[:2] == (0, 60)
    assert outcome[:2] == (1, 30) and at == 17
    assert changed[:at] == first[:at] and changed[at] == 4
    assert first[at-6:at] == bytes([2, 0]*3)
    # The original keeps oscillating even if given hundreds more ticks.
    assert not Courier(376821624, 5, 50).run(task)[0]


def test_archived_and_custom_parity():
    row = query("source=fresh&number=14")
    assert row["matched_saved_routes"] and row["number"] == 14
    custom = query("source=custom&side=5&seed=376821624&word=0333")
    assert not custom["matched_saved_routes"] and custom["target"] is None
    assert custom["arms"] == row["arms"]
    assert all(len(r["activations"]) == 50 for r in row["arms"]["six"]["history"])
    assert replay("fresh", 1)["arms"]["local"]["returned"]


def test_shorter_horizon_counterexamples():
    for number, factor, name in [(13605, 4, "four"), (5280, 6, "four"), (1, 4, "wait"), (37, 6, "wait")]:
        row = replay("fresh", number)
        budget = row["board"]["side"]*factor
        old = row["arms"]["local"]
        assert old["returned"] and old["ticks"] <= budget
        assert not row["arms"][name]["returned"] or row["arms"][name]["ticks"] > budget
        assert row["arms"]["six"]["trigger"] == 0
        assert row["arms"]["six"]["ticks"] == old["ticks"]


def test_malformed_queries():
    for text in ["source=1234", "number=0", "number=1&number=2", "source=0123&number=20481",
                 "number=32769", "source=custom&seed=-2", "source=custom&word=1234", "source=custom&side=21",
                 "source=0123&schedule=no", "side=6", "source=custom&seed=4294967296", "broken"]:
        with pytest.raises(ValueError):
            query(text)


def fixtures():
    return np.array([[0, 5+k, 1835+k, k%4, 2, 2, 1] for k in range(16)], dtype="<u4")


def test_legacy_grid_agreement():
    rows = evaluate(fixtures(), None)
    assert rows["metrics"].shape == (16, 4, 7)
    assert np.all(rows["metrics"][:, 0, 6] == 0)
    assert np.all(rows["metrics"][:, 0, 0] <= rows["metrics"][:, 1, 0])


def native_test_worker(lib):
    audit(lib)
    evaluate(fixtures(), lib)


@pytest.mark.skipif(not shutil.which("gcc"), reason="optional C99 compiler")
def test_independent_queue_planner():
    run_native(native_test_worker, timeout=90)
