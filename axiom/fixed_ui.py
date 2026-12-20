"""Live AXF1 comparison. Enumerate all competitors for independent inspection."""
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import fixed
from axiom.runtime import ROOT
from axiom.runtime.sensors import pair, KEYS

TRACES = ROOT/"reports/fixed-faces-v1"


@lru_cache(maxsize=1)
def _report():
    report = json.loads((TRACES/"receipt.json").read_bytes())
    if (report["config"]["protocol"] != "axiom-fixed-faces-v1"
            or report["study_sha256"] != hash_file(ROOT/"reports/faces-v1a/receipt.json")
            or report["schedule"] != ["drift", "independent"]):
        raise ValueError("unknown integer mission study")
    return report


def model_asset(key):
    if key not in KEYS:
        raise ValueError("unknown AXF1 alphabet")
    path = ROOT/"exports"/("AXIOM-FACES-"+key)
    observed = fixed.inspect(path)
    raw = (path/"model.axf").read_bytes()
    if (observed != _report()["groups"][key]["deployment"] or sha256(raw).hexdigest() != observed["sha256"]
            or fixed.sections(raw) != pair(key)):
        raise ValueError("unrecognised AXF1 asset")
    return raw


@lru_cache(maxsize=2)
def _saved(key):
    path = TRACES/(key+".npz")
    if hash_file(path) != _report()["groups"][key]["archive_sha256"]:
        raise ValueError("unexpected AXF1 decisions")
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k][0] for k in f.files}


def recorded(key, name, case, proof, reset, block, moved):
    j = _report()["schedule"].index(name)
    saved = {k: int(x[j, case]) for k, x in _saved(key).items()}
    if not reset:
        if saved["state"] != proof["after"]:
            raise ValueError("incorrect AXF1 state")
        if block == -1:
            for key2 in ("word", "strict", "candidate", "candidate_mass", "upper"):
                if saved[key2] != int(proof[key2]):
                    raise ValueError("different AXF1 "+key2)
            if moved is not None and saved["moved"] != int(moved):
                raise ValueError("different AXF1 movement")
    return saved["word"], _report()["groups"][key]["schedules"][name]["models"]


def predict(raw, voice, images, missing, block):
    model = fixed.decode(raw)
    a = np.ones((len(missing), 4, 4), dtype="i8")
    a[~missing] = fixed.classify(model.speech_model, voice)
    b = fixed.classify(model.visual_model, images.reshape(-1, 64)).reshape(-1, 4, 4).astype("i8")
    states = fixed.memory(fixed.likelihood(a, b)[None])[0]
    before = int(states[-2]) if len(states) > 1 else fixed.RESET
    after = int(states[-1])
    w = fixed.PREDICT[before].copy()
    if block != -1:
        w[fixed.PERMS[:, block//4] == block % 4] = 0
    # Replay the bound directly by summing the largest alternative in
    # each row of this complete list of 24 x 256 exact scores.
    left = a[-1, np.arange(4), fixed.WORDS].prod(-1)
    right = b[-1, np.arange(4), fixed.WORDS].prod(-1)
    components = w[:, None]*right[fixed.INDEX]*left
    x = int(components.argmax() % 256)
    scores = components.sum(0)
    winner = int(scores.argmax())
    components[:, x] = 0
    upper = int(components.max(1).sum())
    strict = bool(scores[x] > upper)
    rival = int(np.argmax(np.where(np.arange(256) == x, -1, scores)))
    if scores[rival] > upper or (strict and x != winner):
        raise ValueError("invalid competitor bound")
    if block == -1:
        mask = int((~missing[-1]) @ (1 << np.arange(4)))
        single = model.predict(mask, voice[-2:], images[-1], before)
        if ((winner, after, strict, x, int(scores[x]), upper) !=
                tuple(single[k] for k in ("word", "state", "strict", "candidate", "candidate_mass", "upper"))):
            raise ValueError("AXF1 standalone decoder disagrees")
    weights = w/w.sum()
    matrix = (weights[:, None, None]*(fixed.PERMS[:, :, None] == np.arange(4))).sum(0)
    decision = {"word": winner, "stations": fixed.WORDS[winner].tolist(), "mass": float(scores[winner]/scores.sum()),
                "matrix": matrix.tolist(), "support": int((w > 0).sum()), "fallback": False, "weights": weights.tolist()}
    # JavaScript numbers cannot represent some 63-bit magnitudes. Keep decimal strings.
    proof = {"before": before, "after": after, "word": winner, "strict": strict, "candidate": x,
             "candidate_mass": str(scores[x]), "upper": str(upper), "rival": rival,
             "rival_mass": str(scores[rival]), "voice_counts": a[-1].tolist(),
             "camera_counts": b[-1].tolist(), "sha256": sha256(raw).hexdigest(),
             "wire_count": int(fixed.K[after, 0]), "active": np.flatnonzero(fixed.ACTIVE[after]).tolist(),
             "orders": {name: fixed.WORDS[i].tolist() for name, i in
                        (("candidate", x), ("rival", rival), ("selected", winner))}}
    return decision, proof
