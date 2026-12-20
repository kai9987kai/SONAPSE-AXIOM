import itertools
import json
import numpy as np
import pytest

from axiom.compiler.replies import decode, encode
from axiom.router.certified import TOTAL
from axiom.studio import KEYS, REGIMES, METHODS, evidence, infer_prefix, lesson, sensor
from datasets.utterances import oracle


def test_live_matches_archive_and_keeps_speech_fixed():
    for key in KEYS:
        cfg = {"case": 3, "alphabet": key}
        first = sensor(cfg)
        for name in REGIMES:
            row = sensor({**cfg, "regime": name})
            assert row["frozen_replay"] and row["truth"] == first["truth"]
            assert row["voice"] == first["voice"]
            assert np.isclose(sum(row["regimes"]), 1)
            for proof in row["certificates"]:
                assert proof["verified"]
                assert sum(map(int, proof["lower_integers"])) + int(proof["residual_integer"]) == TOTAL
            assert row["trace"][-1] == row["predictions"]["mixture"]["scores"]
            json.dumps(row, allow_nan=False)
        for method in METHODS:
            row = sensor({**cfg, "order": [3, 1, 0, 2], "method": method})
            assert not row["frozen_replay"] and row["voice"] == first["voice"]
            assert row["visual_ids"] == [first["visual_ids"][i] for i in row["order"]]
            assert row["predictions"]["oracle"] == first["predictions"]["oracle"]
            assert row["trace"][-1] == row["predictions"][method]["scores"]
    data = evidence()
    assert data["cases"] == 2048
    for group in data["rows"].values():
        assert group["average"]["delta"]["voice"]["ci95"][0] > 0
        assert group["unrelated"]["delta"]["voice"]["ci95"][1] < 0


def test_prefix_only_labels_and_heldout_fit():
    for width in (2, 3, 4):
        for labels in itertools.product(range(4), repeat=4):
            _, ref = encode(4, width, oracle(labels))
            for step in range(len(ref.lengths)+1):
                domains, log = infer_prefix(4, width, ref.transcript.questions[:step])
                assert all(k in domain for k, domain in zip(labels, domains))
                assert len(log) == step and log == sorted(log)
            assert domains == [[v] for v in labels]
        row = lesson({"width": width, "alphabet": "6789"})
        assert row["coded_bits"] == 32 and row["known"] == 16
        assert decode(bytes.fromhex(row["packet"])).transcript.labels == tuple(t[0] for t in row["domains"])
        before = lesson({"width": width, "alphabet": "6789", "step": 1})
        assert before["packet"] is None and before["questions"] == row["questions"][:1]
        if before["known"] == 0:
            assert before["scores"]["adaptive"] is None
        else:
            assert before["scores"]["adaptive"]["support"] == before["known"]
        assert before["scores"]["single"]["n"] == 2936
        assert before["scores"]["bits"]["support"] == width//2
    assert all(v is None for v in lesson({"step": 0})["scores"].values())


def test_studio_limits():
    for cfg in ({"method": "custom"}, {"regime": None}, {"order": [True, 0, 2, 3]}, {"case": 2048},
                {"alphabet": []}, {"order": [2]*4}, {"case": False}, {"find": "fake"}):
        with pytest.raises(ValueError):
            sensor(cfg)
    for cfg in ({"n": 49}, {"n": -1}, {"width": 16}, {"seed": True}, {"step": 99}, {"alphabet": "1234"}):
        with pytest.raises(ValueError):
            lesson(cfg)
