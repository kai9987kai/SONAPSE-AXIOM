from pathlib import Path
import shutil
import os

import numpy as np
import pytest

from axiom.runtime.sensors import pair, inspect
from axiom.quantisation import speech, glyph
from axiom.router.alignment import combine, answers
from datasets.handwriting import population
from datasets.utterances import corpus
from experiments.binding import world_table
from experiments.sensors_native import build, malformed, paths, packet, cli, ORBIT, TOLERANCE


def test_sensor_contracts(tmp_path):
    for key in ("0123", "6789"):
        a, b = pair(key)
        assert speech.decode(a).first == int(key[0])
        assert glyph.decode(b).parameters == 1108
        assert inspect(paths(key)[1].parent)["asset_bytes"] == (1852 if key == "0123" else 1848)
    source = paths("6789")[1].parent
    target = tmp_path/"alternate"
    shutil.copytree(source, target)
    p = target/"contract.json"
    p.write_bytes(p.read_bytes().replace(b"6,7,8,9", b"0,1,2,3"))
    with pytest.raises(ValueError):
        inspect(target)
    with pytest.raises(ValueError):
        pair("../")
    shutil.copytree(paths("0123")[0].parent, tmp_path/"AXIOM-VOICE-6789")
    shutil.copytree(source, tmp_path/"AXIOM-GLYPH-6789")
    with pytest.raises(ValueError):
        pair("6789", tmp_path)


def test_native_sensors(tmp_path):
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("C compiler unavailable")
    exe = tmp_path/("sensors.exe" if os.name == "nt" else "sensors")
    build(cc, exe)
    assert malformed(exe) >= 30
    for key in ("0123", "6789"):
        with np.load(Path(ORBIT)/(key+".npz"), allow_pickle=False) as f:
            cases = {k:f[k][:7] for k in ("voice_ids", "permutation", "x")}
        a, b = pair(key)
        p = speech.decode(a).probabilities(corpus(int(key[0]), False)[0])[cases["voice_ids"]]
        q = glyph.decode(b).probabilities(population(list(map(int, key)), train=False)[0])[cases["permutation"]]
        d, regimes = combine(.99*p+.0025, .99*q+.0025)
        for layout in ([0,1,2,3]*2, [0,2,2,2,0,3,3,1]):
            expected = answers(d["mixture"], world_table(cases["x"], layout))
            data = packet(key, cases, layout, "permutation")
            out = np.fromstring(cli(exe, ["orbit", *paths(key)], data), sep=" ").reshape(-1, 13)
            assert np.array_equal(out[:,0], expected.argmax(1))
            assert np.allclose(out[:,1:5], regimes, atol=TOLERANCE, rtol=0)
            assert np.allclose(out[:,5:], expected, atol=TOLERANCE, rtol=0)
