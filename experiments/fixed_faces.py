"""A complete integer scoring reference against frozen float projection and delivery traces."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.connectome.courier import PERMS
from axiom.quantisation import fixed, joint
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from datasets.handwriting import population
from datasets.utterances import corpus
from experiments.binding import CONFIG as BINDING, SPEECH, inputs, save
from experiments.evidence import read, write, stats, space, provenance
from experiments.faces import crossed, parts
from experiments.joint import packages
from experiments.sensors_native import checked
from experiments.ties import movement, FACES, SOURCES as BASE

CONFIG = ROOT/"configs/fixed_faces.json"
SOURCES = [*BASE, "research/FIXED_FACES_PROTOCOL.md", "configs/fixed_faces.json",
           "experiments/fixed_faces.py", "axiom/quantisation/fixed.py",
           "axiom/quantisation/courier.py", "axiom/quantisation/speech.py",
           "axiom/quantisation/glyph.py", "datasets/handwriting.py", "datasets/utterances.py"]
REFERENCE = ("byte", "confidence", "bayes", "frame")


def streams(key, base):
    first = int(key[0])
    _, _, meta = inputs(read(BINDING), first)
    info = base["groups"][key]
    if meta != info["population"]:
        raise ValueError("frozen population differs")
    data = checked(FACES/(key+".npz"), info["archive_sha256"])
    raw = corpus(first, False)[0], population(list(map(int, key)), train=False)[0]
    return meta, data, raw


def binary(key, info):
    pkg = packages(key, info["seed"], read(BINDING)["optical"], read(SPEECH/"receipt.json")["config"])[0]
    voice, visual = joint.sections(pkg)
    if sha256(voice).hexdigest() != info["voice"] or sha256(visual).hexdigest() != info["visual"]:
        raise ValueError("unexpected sensor weights")
    return fixed.encode(voice, visual)


def camera_ids(data, j):
    order = np.argsort(PERMS[data["links"][j]], axis=1)
    return np.take_along_axis(data["visual_ids"], order, axis=1)


def distributions(model, raw, data):
    speech = fixed.classify(model.speech_model, raw[0])
    camera = fixed.classify(model.visual_model, raw[1])
    a = np.ones((len(data["truth"]), 4, 4), dtype="<u2")
    active = ~data["missing"]
    a[active] = speech[data["voice_ids"][active]]
    return a, camera


def evaluate(a, b, length):
    evidence = fixed.likelihood(a, b).reshape(-1, length, 24)
    states = fixed.memory(evidence)
    half = length//2
    if not np.array_equal(states[:, half:], fixed.memory(evidence[:, half:], states[:, half-1])):
        raise ArithmeticError("one-byte restart failed")
    before = np.full_like(states, fixed.RESET)
    before[:, 1:] = states[:, :-1]
    rows = [fixed.decide(a[s], b[s], before.ravel()[s]) for s in parts(len(a))]
    return {"state": states.ravel(), **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]}}


def summary(base, data, trace):
    cfg = base["config"]
    rows = {}
    for j, name in enumerate(cfg["schedule"]):
        def cell(values):
            return values.reshape(len(values), cfg["streams"], cfg["length"]).mean(-1)

        exact = trace["word"][:, j] == data["truth"]
        success = exact & trace["moved"][:, j].astype(bool)
        strict = trace["strict"][:, j]
        changed = trace["state"][:, j] != data["byte"][:, j, :, 0]
        lag = data["lag"][base["link_order"].index(name)]
        comparisons = {}
        for method in REFERENCE:
            index = base["methods"].index(method)
            previous = data["words"][:, j, index]
            other = (previous == data["truth"]) & (data["nav"][:, j, index, :, 0] != 0)
            comparisons[method] = {**crossed(cell(success), cell(other)), "previous": float(other.mean()),
                "changed_order": int((trace["word"][:, j] != previous).sum()),
                "gained": int((success & ~other).sum()), "lost": int((other & ~success).sum())}
        rows[name] = {"cases": int(success.size), "successes": int(success.sum()),
            "models": stats(success.mean(1)), "streams": stats(cell(success).mean(0)),
            "individual": cell(success).tolist(), "order_accuracy": float(exact.mean()),
            "after_change": float(success[:, lag == 0].mean()) if (lag == 0).any() else None,
            "by_side": {str(s): float(success[:, data["side"] == s].mean()) for s in cfg["sizes"]},
            "codes_used": int(len(np.unique(trace["state"][:, j]))), "states_changed": int(changed.sum()),
            "strict": int(strict.sum()), "strict_fraction": float(strict.mean()),
            "strict_models": stats(strict.mean(1)),
            "strict_disagreement": int((strict & (trace["word"][:, j] != trace["candidate"][:, j])).sum()),
            "proposal_disagreement": int((trace["word"][:, j] != trace["candidate"][:, j]).sum()),
            "deployment": {"delivered": int(success[0].sum()), "total": int(success.shape[1]),
                           "strict": int(strict[0].sum())}, "comparisons": comparisons}
    return rows


def run(output, check=False):
    start = perf_counter()
    cfg = read(CONFIG)
    base = read(FACES/"receipt.json")
    if (cfg != {"protocol": "axiom-fixed-faces-v1", "scale": fixed.D, "exponent_bits": 30, "squares": 16,
                "gap_limit": 32, "hazard": [2, 25], "initial": fixed.RESET, "precision": 8,
                "deployment_seed": 211, "maximum_loss": .005, "timing_repeats": 9}
            or base["config"]["schedule"] != ["drift", "independent"] or base["config"]["length"] != 128
            or base["steps"] != 5120 or base["config"]["hazard"] != .08):
        raise ValueError("wrong study settings")
    if not check:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    record = {"config": cfg, "groups": {}, "study_sha256": hash_file(FACES/"receipt.json"),
              "bytes_per_stream": 1, "states": len(fixed.MASKS),
              "masks_sha256": sha256(fixed.MASKS.tobytes()).hexdigest(),
              "resumed_per_schedule_per_alphabet": base["config"]["streams"]*20,
              "schedule": base["config"]["schedule"]}
    for key in KEYS:
        meta, data, raw = streams(key, base)
        groups, models = [], []
        if meta["seeds"][0] != cfg["deployment_seed"] or len(meta["seeds"]) != 20:
            raise ValueError("wrong seed bank")
        for i, info in enumerate(meta["models"]):
            block = binary(key, info)
            models.append({**info, "sha256": sha256(block).hexdigest()})
            if not i:
                root = ROOT/"exports"
                deployed = (fixed.inspect(root/("AXIOM-FACES-"+key)) if check else fixed.export(key, root))
                if deployed["sha256"] != models[0]["sha256"]:
                    raise ValueError("deployed model differs")
            a, camera = distributions(fixed.decode(block), raw, data)
            groups.append([evaluate(a, camera[camera_ids(data, base["link_order"].index(name))],
                                    base["config"]["length"]) for name in record["schedule"]])
            print(key, info["seed"], "scored", flush=True)
        result = {k: np.array([[r[k] for r in group] for group in groups]) for k in groups[0][0]}
        result["moved"], extra = movement(base["config"], data, result["word"])
        scores = summary(base, data, result)
        gate = bool(scores["drift"]["comparisons"]["byte"]["working_ci95"][0] > -cfg["maximum_loss"])
        record["groups"][key] = {"schedules": scores, "models": models, "extra_paths": extra,
            "drift_preserved": gate, "deployment": deployed,
            "archive_sha256": save(output/(key+".npz"), result, check)}
        print(key, "preservation", gate, "drift", scores["drift"]["models"], flush=True)
    record["joint_preservation"] = all(v["drift_preserved"] for v in record["groups"].values())
    if check:
        if read(output/"receipt.json") != record:
            raise ArithmeticError("fixed controller evidence differs")
    else:
        write(output/"receipt.json", record)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
