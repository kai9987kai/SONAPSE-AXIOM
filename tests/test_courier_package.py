from hashlib import sha256
import numpy as np
import pytest

from axiom.quantisation import courier
from axiom.runtime import ROOT
from axiom.runtime.sensors import pair, KEYS
from datasets.utterances import corpus
from datasets.handwriting import population
from axiom.connectome.wiring import PERMUTATIONS


@pytest.mark.parametrize("key", KEYS)
def test_courier_round_trip(key):
    folder = ROOT/"exports"/("AXIOM-COURIER-"+key)
    voice, visual = pair(key)
    raw = courier.encode(voice, visual)
    assert raw == (folder/"model.axw").read_bytes()
    assert courier.sections(raw) == (voice, visual)
    report = courier.inspect(folder)
    assert sum(report["cost"].values()) == len(raw) == 4976
    assert report["digits"] == list(map(int, key))
    model = courier.decode(raw)
    audio = corpus(int(key[0]), False)[0]
    images = population(list(map(int, key)), train=False)[0]
    with np.load(ROOT/"reports/courier-v1"/(key+".npz"), allow_pickle=False) as f:
        data = dict(f)
    schedule = 1
    code = bytes(3)
    for t in range(32):
        available = ~data["missing"][t]
        speech = audio[data["voice_ids"][t, available]]
        columns = np.argsort(PERMUTATIONS[data["links"][schedule, t]])
        camera = images[data["visual_ids"][t, columns]]
        revealed = int(available @ (1 << np.arange(4)))
        y = model.predict(revealed, speech, camera, code)
        assert y["word"] == data["words"][0, schedule, 8, t]
        assert y["best"] == data["masks"][0, schedule, t, 2]
        assert y["event"] == data["masks"][0, schedule, t, 0]
        assert y["code"] == data["codes"][0, schedule, t].tobytes()
        code = y["code"]
        if t == 15:
            model = courier.decode(raw)


def test_courier_validation(tmp_path):
    raw = courier.encode(*pair("0123"))
    for k in range(courier.HEADER.size):
        body = raw[:k]+bytes([raw[k]^1])+raw[k+1:-32]
        with pytest.raises(ValueError):
            courier.decode(body+sha256(body).digest())
    for bad in (raw[:-1], raw+b"0", raw[:42], raw[:-1]+bytes([raw[-1]^1])):
        with pytest.raises(ValueError):
            courier.decode(bad)
    (tmp_path/"model.axw").write_bytes(raw)
    (tmp_path/"sidecar").touch()
    with pytest.raises(ValueError):
        courier.inspect(tmp_path)
    model = courier.decode(raw)
    x = np.zeros((2, 104))
    y = np.zeros((4, 64), dtype=int)
    for mask, a, b, s in [(7, x, y, bytes(3)), (3, x, y, bytes(2)), (6, x, y, (899375).to_bytes(3, "little")),
                          (9, x+33, y, bytes(3)), (10, x, y+17, bytes(3)), (12, x[:1], y, bytes(3)),
                          (5, x, y[1:], bytes(3)), (3, x+np.nan, y, bytes(3))]:
        with pytest.raises(ValueError):
            model.predict(mask, a, b, s)
