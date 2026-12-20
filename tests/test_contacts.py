"""Bounded encoding, trajectories, late interventions and the live evidence API."""
from collections import Counter
import random
import shutil

import pytest

from axiom import contact_lab
from axiom.memory.contacts import Contacts, MODES, token
from environments.contact import ARMS, run
from environments.courier import Courier
from experiments.contact import check_layout
from experiments.contact_native import native


def test_packed_bank_full_board_and_persistent_latch():
    for symbol in range(60):
        m = Contacts("bank", 20)
        for j in [*range(60), *reversed(range(60))]:
            assert not m.observe(j)
        assert m.snapshot() == bytes([242])*12
        m = Contacts("bank", 20, m.snapshot())
        assert m.observe(symbol) and m.snapshot() == b"\xff"+bytes(11)
        assert m.observe(None, reset=True) and m.observe(0)
        assert Contacts("bank", 20, m.snapshot()).active


def test_mismatch_and_wall_discovery():
    for mode in MODES:
        m = Contacts(mode, 5)
        for j in (1, 1, 1, 1):
            assert not m.observe(j, reset=True)
        assert not m.observe() and not m.observe(1)
        assert not m.observe(2)
        assert m.observe(1) == (mode in ("first", "bank"))
        if mode == "hybrid":
            assert m.snapshot() == bytes([34])
            for _ in range(26):
                assert not m.observe(1)
            assert m.observe(1)


def test_integer_domains_and_reserved_snapshots():
    assert token(20, 19, 1) == 59
    for args in [(4, 0, 0), (True, 0, 0), (6, 6, 0), (5, 0, 2), (5, -1, 0), (20, 1, True)]:
        with pytest.raises(ValueError):
            token(*args)
    for args in [("no", 5), ("first", 4), ("first", 21), ("first", 5, b"\x1f"),
                 ("count", 5, b""), ("hybrid", 5, b"\x1f"), ("hybrid", 20, b"\xf1"),
                 ("bank", 5, b"\xff\x00\x01"), ("bank", 5, b"\x00\xf3\x00"),
                 ("bank", 6, bytes([0, 0, 0, 27])), ("first", 5, bytearray(1))]:
        with pytest.raises(ValueError):
            Contacts(*args)
    m = Contacts("count", 5)
    for j in [False, -1, 15, 1.0]:
        with pytest.raises(ValueError):
            m.observe(j)
    with pytest.raises(ValueError):
        m.observe(1, reset=1)
    assert m.snapshot() == b"\x00"


def test_independent_stream_reference_and_restoration():
    rng = random.Random(4567)
    for n in range(5, 21):
        for mode in MODES:
            for _ in range(4):
                m = Contacts(mode, n)
                log, active = [], False
                for _ in range(8*n+10):
                    reset = rng.random() < 0.009
                    event = rng.randrange(n*3) if rng.random() > 0.08 else None
                    if reset:
                        log.clear()
                    if event is not None:
                        log.append(event)
                    active |= bool(log) and {
                        "first": log.count(log[0]) >= 3,
                        "streak": log[-3:] == [log[-1]]*3,
                        "count": len(log) >= 6*n+1,
                        "hybrid": len(log) >= 6*n+1 or log[:3] == [log[0]]*3,
                        "bank": max(Counter(log).values()) >= 3,
                    }[mode]
                    m = Contacts(mode, n, m.snapshot())
                    assert m.observe(event, reset=reset) == active


def test_report_primary_failure_and_secondary_cost():
    result = contact_lab.summary()
    assert not result["primary_passed"] and result["n"] == 32768
    data = result["deadlines"]["12"]
    assert data["first"]["gains_vs_six"] == 96 and data["first"]["losses_vs_six"] == 88
    assert data["wait"]["losses"] == 1 and data["bank"]["losses"] == 0
    assert data["bank"]["additional_searches"] == 21609
    assert data["bank"]["successes"] < data["wait"]["successes"]
    assert data["first"]["vs_six"]["ci95"][0] < 0


def test_observation_and_hidden_phase_witnesses():
    item = contact_lab.query("number=320")
    arms = item["arms"]
    assert list(arms) == list(ARMS)
    assert item["phase"] == 3 and item["period"] == 4
    assert not arms["six"]["returned"] and arms["first"]["ticks"] == 50
    assert arms["first"]["witness"]["ticks"] == [25,29,33]
    assert arms["first"]["trigger"] == 33
    assert arms["first"]["history"][32]["action"] == 4
    assert arms["first"]["history"][32]["outgoing"] == "ff"
    assert all(len(x["activations"]) == 50 for x in arms["six"]["history"])
    for k in ("streak","count","hybrid"):
        assert not arms[k]["witness"] and not arms[k]["returned"]
    count = contact_lab.replay(6485)["arms"]["count"]
    assert count["witness"]["ticks"][-1] < count["trigger"] == 91


def test_failures_and_success_preservation():
    arms = contact_lab.replay(18)["arms"]
    assert arms["six"]["returned"] and not arms["first"]["returned"]
    assert arms["bank"]["witness"]["phases"] == [1, 3, 1]
    assert arms["bank"]["witness"]["repeat"] == [17,21]
    old = contact_lab.replay(9044)["arms"]
    assert not old["wait"]["returned"]
    for k in MODES:
        assert old[k]["returned"] and not old[k]["trigger"]
        assert [s["action"] for s in old[k]["history"]] == [s["action"] for s in old["local"]["history"]]
    assert not contact_lab.replay(14447)["arms"]["bank"]["returned"]
    assert contact_lab.replay(32768)["arms"]["bank"]["bytes"] == 12


def test_input_and_integrity_failures(monkeypatch, tmp_path):
    for s in ["", "number=0", "number=32769", "number=3&number=2", "number=-1", "x=2",
              "number=3&side=9", "number=0.1", "number=true", "number=1\n"]:
        with pytest.raises(ValueError):
            contact_lab.query(s)
    with pytest.raises(ValueError):
        contact_lab.replay(True)
    with pytest.raises(ArithmeticError):
        contact_lab.witness([], 1, 0, 4)
    bad = tmp_path/"receipt.json"
    bad.write_bytes(contact_lab.SUMMARY.read_bytes()+b" ")
    monkeypatch.setattr(contact_lab, "SUMMARY", bad)
    with pytest.raises(ValueError, match="unexpected bytes"):
        contact_lab.summary()
    with pytest.raises(ValueError, match="unexpected bytes"):
        contact_lab.replay(1)


def test_snapshot_independence_and_trace():
    env = Courier(9513, 7)
    for arm in ARMS:
        assert run(env, [1,2,2,0], arm) == run(env, [1,2,2,0], arm, trace=True)[:2]
    for order in ([0], [1,0,1,4], [-1,2,3,0]):
        with pytest.raises(ValueError):
            run(env, order, "first")


def worker(host):
    for n in range(5, 21):
        env = Courier(3289+n, n)
        env.track = env.track[1:]+env.track[:1]
        check_layout(env, (1,1,2,3), host)
        for arm in MODES:
            m = Contacts(arm, n)
            for j in range(6*n+1):
                incoming = m.snapshot()
                m.observe(j % (3*n))
                assert host.update_bytes(arm,n,incoming,j % (3*n),False) == m.snapshot()


@pytest.mark.skipif(not shutil.which("gcc"), reason="optional C99 compiler")
def test_native_contact_replay():
    native(worker, timeout=90)
