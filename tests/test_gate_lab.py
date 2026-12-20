"""Live EXG1 regression checks with and without archived outcomes."""
from hashlib import sha256
import io
import json
import sys

import numpy as np
import pytest

from axiom import gate
from axiom.quantisation import fixed
from axiom.router import exchange as ex, ranked


def test_six_live_decisions_use_observations_only():
    rng = np.random.default_rng(381)
    n = 16
    masks = np.resize([3, 5, 6, 9, 10, 12], n)
    missing = (masks[:, None] & (1 << np.arange(4))) == 0
    voice = rng.normal(size=(n*2, 104)).astype("f4")
    images = rng.integers(0, 17, size=(n, 4, 64))
    for key in ("0123", "6789"):
        decoder = ranked.load(gate.folder(key))
        words, c, *_ = gate.live(decoder.model.model, decoder.program, voice, images, missing)
        assert set(words) == set(gate.POLICIES)
        state = level = ex.RESET
        original = fixed.RESET
        for i, mask in enumerate(masks):
            packet = (int(mask), voice[2*i:2*i+2], images[i])
            row = decoder.predict(*packet, state)
            reference = decoder.model.predict(*packet, level)
            face = decoder.model.model.predict(*packet, original)
            assert state == c["incoming"][i] and ex.RUN[level] == c["fixedLevel"][i]
            state, level, original = row["state"], reference["state"], face["state"]
            assert (state, level, original) == (c["post"][i], c["fixed"][i], c["original"][i])
            assert {k: int(v[i]) for k, v in words.items()} == {
                "frame": row["frame"], "constrained": row["word"], "rank": reference["word"],
                "strict155": row["strict"], "free155": row["free"], "axf": face["word"]}


def test_exported_trace_can_resume_without_a_world(monkeypatch, capsys):
    for key, schedule, stream in [("0123", "drift", 1), ("6789", "independent", 160)]:
        replay = gate.trial(key, schedule, stream)
        assert json.loads(json.dumps(replay, allow_nan=False)) == replay
        assert len(replay["rows"]) == 128 and replay["traceVerified"]
        assert replay["history"]["count"] == 409600
        row = replay["rows"][15]
        line, b = row["input"], row["byte"]
        fields = line.split()
        digest = (np.asarray(fields[1:209], dtype="<f4").tobytes()
                  + bytes(map(int, fields[209:])) + bytes(row["mask"]))
        assert sha256(digest).hexdigest() == row["packet_sha256"]
        assert int(fields[0]) == sum(1 << i for i, m in enumerate(row["mask"]) if not m)
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(line.encode("ascii"))))
        gate.predict(gate.folder(key), b["incoming"])
        assert list(map(int, capsys.readouterr().out.split())) == [
            row["orders"]["constrained"], b["post"], row["orders"]["frame"], b["alternate"],
            row["orders"]["strict155"], b["level"], b["rank"], int(b["level"] == 4)]


def test_invalid_queries_and_records(monkeypatch):
    for key, mode, stream in [("../", "drift", 1), ("0123", "unknown", 1), ("6789", "drift", 161),
                              ("0123", "drift", 0), ("0123", "drift", True)]:
        with pytest.raises(ValueError):
            gate.trial(key, mode, stream)
    for line in [b"x", b"3 nan "+b"0 "*463, b"3 32.0000001 "+b"0 "*463, b"3 "+b"0 "*463+b"17",
                 b"3 0_1 "+b"0 "*463, b"3 "+b"0 "*464+b" "*33000]:
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(line)))
        with pytest.raises(ValueError):
            gate.predict(gate.folder("0123"), ex.RESET)
