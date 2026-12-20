from fractions import Fraction

import numpy as np
import pytest

from axiom.quantisation import fixed
from axiom.router import ranked
from axiom.router import exchange as ex
from axiom.runtime import ROOT
from experiments.exg_bounds import switch_bound
from experiments.learn_exchange import score_bank, select


def test_fixed_gate_and_one_byte_resume():
    rng = np.random.default_rng(20348)
    values = rng.integers(1, 10, (251, 6, 12)).repeat(2, axis=-1)
    initial = np.arange(251, dtype="u1")
    fixed_run, ranks = ranked.stream(ranked.FIXED, values, initial)
    assert np.array_equal(fixed_run, ex.stream(values, initial)[0])
    assert not np.any(ranks % 2)
    for key in (bytes.fromhex("23232323"), bytes.fromhex("15353535")):
        whole = ranked.stream(key, values, initial)[0]
        assert np.array_equal(ex.SUPPORT[whole], ex.SUPPORT[fixed_run])
        assert np.array_equal(whole[:, 3:], ranked.stream(key, values[:, 3:], whole[:, 2])[0])
    with pytest.raises(ValueError):
        ranked.tokens(np.array([[0]], dtype="u1"), np.array([[3]], dtype="u1"), [1])


def test_probability_certificate():
    assert ranked.exposure(ranked.FIXED) == Fraction(1, 256)
    assert switch_bound(ranked.FIXED, 5) == ["1", "1/4", "1/16", "1/64", "1/256", "1/256"]
    # The allowance is per decision from reset. Starting from level 4 can violate it.
    with pytest.raises(ValueError):
        ranked.parameters(bytes.fromhex("16161616"))
    hold = bytes.fromhex("15151515")
    assert ranked.exposure(hold) == Fraction(1, 8**4)
    assert switch_bound(hold, 1)[-1] == "5/12"
    assert ranked.exposure(bytes.fromhex("69696969")) > ranked.LIMIT
    assert len(set(ranked.programs())) == 18201


def test_label_search_timing_and_ties():
    rng = np.random.default_rng(6712)
    events = rng.integers(0, 13, (5, 64), dtype="u1")
    delta = rng.integers(-1, 2, (5, 64), dtype="i1")
    events[:, :5] = 1
    test = [bytes.fromhex(x) for x in ("13131313", "33333333", "39393939", "69696969")]
    tables = np.array([ranked.table(p) for p in test])
    scores, visits = score_bank(tables, events, delta)
    for i, key in enumerate(test):
        total = count = 0
        for row, y in zip(events, delta):
            level = 0
            for x, diff in zip(row, y):
                if level == 4:
                    total += int(diff)
                    count += 1
                up, hold = ranked.parameters(key)
                if not x or x > hold[level]:
                    level = 0
                elif x <= up[level]:
                    level += 1
        assert scores[i] == total and visits[i] == count
    info, _, _ = select(test, tables, dict(strict=events, free=events, truth=events, events=events))
    assert info["index"] == 0 and info["ties"] == 4


def test_asset_conformance_and_validation(tmp_path):
    def model(k):
        return (ROOT/"exports"/("AXIOM-FACES-"+k)/"model.axf").read_bytes()
    axf = model("0123")
    raw = ranked.bind(ranked.FIXED, axf)
    assert len(axf)+len(raw) == 4996
    with pytest.raises(ValueError):
        ranked.decode(raw, model("6789"))
    for i in range(20):
        with pytest.raises(ValueError):
            ranked.decode(raw[:i]+bytes([raw[i] ^ 1])+raw[i+1:], axf)
    risk = ranked.bind(bytes.fromhex("69696969"), axf)
    with pytest.raises(ValueError):
        ranked.decode(risk, axf)
    assert ranked.decode(risk, axf, require_bound=False).program == risk[4:8]
    (tmp_path/"model.axf").write_bytes(axf)
    (tmp_path/"rank.exg").write_bytes(raw)
    assert ranked.inspect(tmp_path)["bound"] == "1/256"
    decoder = ranked.load(tmp_path)
    previous = ex.decode(axf)
    rng = np.random.default_rng(33)
    for m, state in zip([3, 5, 6, 9, 10, 12], [0, 154, 155, 227, 240, 250]):
        packet = m, rng.normal(size=(2, 104)), rng.integers(0, 17, size=(4, 64)), state
        baseline = previous.predict(*packet)
        trial = decoder.predict(*packet)
        for field in ("word", "exception", "state", "rank", "streak", "frame", "strict", "free"):
            assert baseline[field] == trial[field]
    (tmp_path/"extra").write_bytes(b"")
    with pytest.raises(ValueError):
        ranked.inspect(tmp_path)
    with pytest.raises(ValueError):
        ranked.unpack(raw, fixed.SIZE*b"0")
