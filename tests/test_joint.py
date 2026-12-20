"""Portable joint sensor model, speech-only guard and conditional CLI."""
from hashlib import sha256
import shutil
import subprocess

import numpy as np
import pytest

from axiom.quantisation import glyph, joint
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS, pair
from axiom.studio import model_asset, sensor
from experiments.joint_native import build


@pytest.mark.parametrize("key", KEYS)
def test_contract_integrity_and_compactness(key, tmp_path):
    raw = model_asset(key)
    assert len(raw) == 4992 < 5000
    voice, visual = pair(key)
    assert joint.sections(raw) == (voice, visual)
    assert joint.encode(voice, visual) == raw
    for bits, size in ((2, 4176), (4, 4448), (8, 4992)):
        small = glyph.encode(glyph.decode(visual), bits)
        data = joint.encode(voice, small)
        assert len(data) == size and joint.sections(data) == (voice, small)
        (tmp_path/"model.axj").write_bytes(data)
        audit = joint.inspect(tmp_path)
        assert audit["asset_bytes"] == sum(audit["cost"].values()) == size
        assert audit["precision"] == [8, bits] and audit["digits"] == list(map(int, key))
        assert audit["sha256"] == sha256(data).hexdigest()
    (tmp_path/"surprise").write_text("unused", encoding="ascii")
    with pytest.raises(ValueError):
        joint.inspect(tmp_path)
    for pos in range(48):
        body = bytearray(raw[:-32])
        body[pos] ^= 1
        with pytest.raises(ValueError):
            joint.decode(bytes(body)+sha256(body).digest())
    for corrupt in (raw+b"\x00", raw[:-1], raw[:-1]+bytes([raw[-1]^1]), b"AXJ1", bytearray(raw)):
        with pytest.raises(ValueError):
            joint.decode(corrupt)
    for bad in ("", "../", "6789/..", 123, None):
        with pytest.raises(ValueError):
            model_asset(bad)


def test_callback_boundary_and_matched_live_results():
    model = joint.decode(model_asset("0123"))
    for index in (3, 2, 5):
        case = sensor({"case": index, "regime": "permutation"})
        reads = []

        def pixels():
            assert index != 3, "optical input should remain unread"
            reads.append(True)
            return case["blocks"]

        result = model.predict(case["operands"], case["speech_features"], pixels)
        assert result["images"] == len(reads)*4 == (0 if index == 3 else 4)
        target = case["predictions"]["mixture"]["answer"]
        assert result["answer"] == target
        plans = case["acquisition"]["plans"]
        assert all(r["answer"] == target and len(r["requests"]) == len(set(r["requests"]))
                   for r in plans.values())
        assert plans["optimal_discrete"]["requests"] == ([0, 2] if index == 2 else [])
        assert plans["five"]["requests"] == ([] if index == 3 else [0, 1, 2, 3])
    for x in ([4]*8, [8]*9, [0.]*9, [-1]*9):
        with pytest.raises(ValueError):
            model.predict(x, case["speech_features"], pixels)
    for v in (np.zeros((4, 104)), np.eye(3), np.full((4, 4), np.nan), np.eye(4)*.999):
        with pytest.raises(ValueError):
            joint.speech_bound(v)


def test_native_conditional_input(tmp_path):
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("C compiler unavailable")
    exe = tmp_path/"joint.exe"
    build(cc, exe)
    model = ROOT/"exports/AXIOM-SENSORS-0123/model.axj"
    fixtures = [sensor({"case": i, "regime": "permutation"}) for i in (3, 2)]
    lines = []
    for row in fixtures:
        lines.append(" ".join(map(str, [*row["operands"], *np.ravel(row["speech_features"])])))
    pixels = " ".join(map(str, np.ravel(fixtures[1]["blocks"])))
    result = subprocess.run([exe, model], input="\n".join([*lines, pixels, ""]), text=True,
                            capture_output=True, check=True, timeout=10).stdout.splitlines()
    assert len(result) == 3 and result[1] == "? 4"
    for row, response, path in zip(fixtures, result[::2], ("1", "0"), strict=True):
        tag, value, route, margin = response.split()
        assert (tag, int(value), route) == ("=", row["predictions"]["mixture"]["answer"], path)
        assert (float(margin) > joint.GUARD) == (path == "1")
    assert subprocess.run([exe, model], input=lines[1]+"\n", text=True, capture_output=True,
                          timeout=10).returncode != 0
