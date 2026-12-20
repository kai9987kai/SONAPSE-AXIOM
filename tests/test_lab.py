import io
import json
import zipfile
import numpy as np
import pytest
from axiom import lab
from axiom.server import models, records


def test_model_contract_and_original_workbench():
    assert "exports/AXIOM-NANO" in models()
    assert "exports/AXIOM-GLYPH" not in models()
    assert {"pilot", "full"} <= records().keys()
    assert "transfer-v1a" not in records()
    with zipfile.ZipFile(io.BytesIO(lab.package())) as z:
        assert set(z.namelist()) == {"README.md", "glyph.axg", "contract.json", "manifest.json"}
        for name in z.namelist():
            assert z.read(name) == (lab.FOLDER / name).read_bytes()
    assert lab.evidence()["primary"]["losses"] == 13


def test_answer_before_feedback_is_unobservable():
    for policy in lab.POLICIES:
        options = {"policy": policy, "count": 2, "episode": 7}
        first = lab.trial(options)
        again = lab.trial({**options, "reveal": True})
        assert sorted(again["rule"]) == [0, 1, 2, 3]
        again["rule"] = None
        assert first == again
        assert "answer" not in first["events"][-1]
        assert first["events"][-1].items() <= lab.trial({**options, "count": 3})["events"][2].items()
        assert all(np.isclose(sum(e["predicted_answers"]), 1) for e in first["events"])
        assert np.isclose(sum(first["distribution"]), 1)
        assert np.allclose(np.sum(first["matrix"], axis=0), 1)
        assert first["asset_bytes"] == 1852
        json.dumps(first, allow_nan=False)


def test_intervention_and_uninformative_custom_input():
    cfg = {"policy": "manual", "count": 8, "custom": [[0, 0, 0]]*8}
    truth = lab.trial(cfg)
    corrupt = lab.trial({**cfg, "corrupt": True})
    assert all(e["expected_gain_bits"] < 1e-10 for e in truth["events"])
    assert corrupt["events"][0]["answer"] == 1
    assert np.allclose(corrupt["distribution"], 1/24)
    assert np.allclose(truth["distribution"], 1/24)
    assert lab.classify({"image": truth["pair"][0]["pixels"]})["digit"] == truth["pair"][0]["digit"]


def test_bad_lab_requests():
    for row in ({"episode": True}, {"count": 9}, {"episode": -1}, {"custom": [[0, 1, 2]] * 300},
                {"policy": "unknown"}, {"reveal": 1}, {"custom": [[0, 1, 9]] * 8}):
        with pytest.raises(ValueError):
            lab.trial(row)
    for image in ([], None, [0.0]*64, [True]*64, [17]*64):
        with pytest.raises(ValueError):
            lab.classify({"image": image})


def test_bit_budget_controls():
    for policy in lab.PRECISION:
        for corrupt in (True, False):
            row = lab.trial({"policy": policy, "corrupt": corrupt, "count": 8})
            widths = [q["width"] for q in row["events"]]
            assert sum(widths) == row["reply_bits"] and row["control_bits"] == 24
            if policy in ("wide", "gain_wide"):
                assert widths == [4]*8
            else:
                assert sum(widths) <= 25
                assert all(w == 3 or i == int(policy == "second") for i, w in enumerate(widths))
            for q in row["events"]:
                assert len(q["predicted_answers"]) == 1 << q["width"]
                assert q["answer"] < 1 << q["width"]
