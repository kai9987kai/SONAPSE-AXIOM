import json

import numpy as np
import pytest

from axiom import courier_ui as ui


@pytest.mark.parametrize("source,case", [("initial", 4), ("followup", 512), ("crossed", 5120)])
def test_trip_reference(source, case):
    result = ui.trial({"corpus": source, "case": case, "schedule": "independent", "method": "confidence"})
    json.dumps(result, allow_nan=False)
    for row in result["methods"].values():
        if row["archive_word"] is not None:
            assert row["archive_word"] == row["word"]
    assert len(result["history"]) == result["methods"]["confidence"]["ticks"]
    assert result["sensors"]["frames"] == (case-1) % 128+1
    if source == "crossed":
        assert result["decision"]["state_hex"] == "1b"
        assert result["crossed"]["bayes"]["streams"]["n"] == 40


def test_intervention_changes_decision_without_rewriting_memory():
    original = ui.trial({})
    j = int(np.argmax(original["decision"]["matrix"][0]))
    blocked = ui.trial({"block": j})
    assert blocked["decision"]["fallback"]
    assert blocked["decision"]["matrix"][0][j] == 0
    assert original["sensors"] == blocked["sensors"]
    assert original["methods"]["ordinal"]["success"] and not original["methods"]["frame"]["success"]
    blank = ui.trial({"reset": True, "map": "forget"})
    assert blank["sensors"]["frames"] == 1
    assert blank["sensors"]["prior_code"] == "000000"
    assert ui.trial({})["history"] == original["history"]


@pytest.mark.parametrize("cfg", [{"reset": 1}, {"case": 0}, {"case": True}, {"case": 513}, {"case": 5121,
    "corpus": "crossed"}, {"block": 16}, {"method": "secret"}, {"alphabet": "../"}, {"unknown": 1},
    {"map": "all"}, {"corpus": "crossed", "schedule": "fixed"}])
def test_invalid_inputs(cfg):
    with pytest.raises(ValueError):
        ui.trial(cfg)


@pytest.mark.parametrize("alphabet,schedule,case", [
    ("0123", "drift", 25), ("0123", "independent", 5120), ("6789", "drift", 3), ("6789", "independent", 55)])
def test_exact_trace(alphabet, schedule, case):
    cfg = {"method": "fixed", "corpus": "crossed", "alphabet": alphabet, "case": case, "schedule": schedule}
    trial = ui.trial(cfg)
    result = trial["integer"]
    assert result["word"] == trial["methods"]["fixed"]["archive_word"]
    assert result["after"] == int(trial["decision"]["state_hex"], 16)
    assert result["strict"] == (int(result["candidate_mass"]) > int(result["upper"]))
    assert isinstance(result["upper"], str) and int(result["rival_mass"]) <= int(result["upper"])
    if case == 25:
        assert result["strict"] and not trial["methods"]["fixed"]["correct"]
    if case == 5120:
        assert not result["strict"] and result["candidate_mass"] == result["rival_mass"]
    blocked = ui.trial({**cfg, "block": 5})
    assert blocked["integer"]["after"] == result["after"]
    assert blocked["decision"]["matrix"][1][1] == 0
    assert ui.trial({**cfg, "reset": True})["integer"]["before"] == 250
