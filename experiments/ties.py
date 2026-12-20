"""Post-hoc test of assignment symmetry, state updates and subsequent deliveries."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.connectome.courier import prepare, readout, numerical, WORDS, PERMS
from axiom.connectome.wiring import EDGES
from axiom.memory import faces
from axiom.quantisation import joint
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from datasets.handwriting import population
from datasets.utterances import corpus
from experiments.binding import CONFIG as BINDING, SPEECH, inputs, save
from experiments.courier import board, observed
from experiments.evidence import read, write, space, provenance
from experiments.faces import crossed, parts, SOURCES as BASE
from experiments.joint import packages
from experiments.sensors_native import checked

FACES = ROOT/"reports/faces-v1a"
METHODS = (*faces.BYTES, "bayes")
RUNS = ("pool", "single", "pool_fixed", "single_fixed")
PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3))
SOURCES = [*BASE, "research/TIE_PROTOCOL.md", "reports/faces-v1a/receipt.json", "experiments/ties.py",
           "axiom/learning/glyph.py", "axiom/learning/speech.py", "axiom/quantisation/joint.py",
           "experiments/joint.py", "experiments/sensors_native.py"]


def likelihood(a, b, erased, cancel=False):
    """Under cancellation every observed factor stays unchanged. Scale is immaterial."""
    a, b, erased = np.asarray(a), np.asarray(b), np.asarray(erased)
    if (a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (4, 4) or erased.dtype != np.bool_
            or erased.shape != a.shape[:2] or not np.all(erased.sum(1) == 2)
            or not np.all(a[erased] == .25)):
        raise ValueError("expected exactly two uniform erasures per row")
    inner = a @ b.transpose(0, 2, 1)
    if cancel:
        inner[erased] = 1.
    return inner.reshape(len(a), 16)[:, EDGES].prod(2)


def swapped():
    indices = {tuple(p): j for j, p in enumerate(PERMS)}
    table = np.zeros((16, 24), dtype="i4")
    for i in range(4):
        for j in range(i+1, 4):
            order = np.arange(4)
            order[i], order[j] = j, i
            table[(1 << i)+(1 << j)] = [indices[tuple(p[order])] for p in PERMS]
    return table


SWAP = swapped()


def broken(values, erased):
    key = erased @ (1 << np.arange(4))
    other = np.take_along_axis(values, SWAP[key], axis=1)
    return (values != other).any(1)


def singles(case, sensors, raws, index):
    audio, images = raws
    erased = case["missing"]
    order = np.argsort(PERMS[case["links"][index]], axis=1)
    pixel_ids = np.take_along_axis(case["visual_ids"], order, axis=1)
    a = np.full((len(erased), 4, 4), .25)
    b = np.empty_like(a)
    for i, miss in enumerate(erased):
        x = audio[case["voice_ids"][i, ~miss]]
        a[i, ~miss] = .99*sensors.speech_model.probabilities(x)+.0025
        b[i] = .99*sensors.visual_model.probabilities(images[pixel_ids[i]])+.0025
    return a, b, erased


def trace(a, b, missing, n, cancel):
    values = likelihood(a, b, missing, cancel)
    mismatch = broken(values, missing)
    if cancel and mismatch.any():
        raise ArithmeticError("erasure symmetry not restored")
    result = {"broken": mismatch}
    priors = {}
    for m in faces.BYTES:
        prior, state, _ = faces.stream(values.reshape(-1, n, 24), m)
        result[m] = state.reshape(len(values), -1)
        priors[m] = prior.reshape(len(values), 24)
    priors["bayes"] = np.concatenate([numerical(values[s], n)[0] for s in parts(len(a))])
    y = np.empty((len(METHODS), len(a)), dtype="u1")
    for s in parts(len(a)):
        signals = prepare(a[s], b[s], missing[s])
        for j, method in enumerate(METHODS):
            y[j, s] = readout(signals, priors[method][s])
    return {**result, "words": y}


def experiment(cfg, data, key, scores, model, raws, seed_index, schedule):
    j = cfg["link_order"].index(schedule)
    k = cfg["config"]["schedule"].index(schedule)
    pool = observed(data, scores, j)
    short = singles(data, model, raws, j)
    runs = [trace(*x, cfg["config"]["length"], cancel)
            for cancel in (False, True) for x in (pool, short)]
    result = {name: np.stack([r[name] for r in runs]) for name in runs[0]}
    for index, method in enumerate(METHODS):
        archived = data["words"][seed_index, k, cfg["methods"].index(method)]
        if (not np.array_equal(archived, result["words"][0, index]) or
                (method in faces.BYTES and not np.array_equal(data[method][seed_index, k], result[method][0]))):
            raise ArithmeticError(f"{key} {method} baseline mismatch")
    result["max_delta"] = np.array([np.abs(x-y).max() for x, y in zip(pool[:2], short[:2])])
    result["top_changes"] = np.array([(x.argmax(2) != y.argmax(2)).sum() for x, y in zip(pool[:2], short[:2])])
    return result


def movement(cfg, data, predictions):
    steps = len(data["truth"])
    out = np.empty_like(predictions)
    extra = 0
    for t in range(steps):
        known = {}
        words, motion = data["words"][..., t], data["nav"][..., t, 0]
        for word, success in zip(words.ravel().tolist(), motion.ravel().tolist(), strict=True):
            if known.setdefault(word, success) != success:
                raise ArithmeticError("same task and itinerary gave different motion")
        distinct = set(predictions[..., t].ravel().tolist())
        if distinct-known.keys():
            world = board(data, t, cfg)
            for v in distinct-known.keys():
                known[v] = world.run(WORDS[v])[0]
                extra += 1
        lookup = np.zeros(256, dtype="u1")
        for v in distinct:
            lookup[v] = known[v]
        out[..., t] = lookup[predictions[..., t]]
    return out, extra


def summarize(cfg, data, runs):
    words = runs["words"]
    success = (words == data["truth"]) & runs["moved"].astype(bool)
    cells = success.reshape(*words.shape[:-1], cfg["streams"], cfg["length"]).mean(-1)
    rows = {}
    for j, name in enumerate(cfg["schedule"]):
        comparisons = {}
        for src, new in PAIRS:
            result = {}
            for k, m in enumerate(METHODS):
                a, b = success[:, j, src, k], success[:, j, new, k]
                delta = crossed(cells[:, j, new, k], cells[:, j, src, k])
                result[m] = {"states_changed": int((runs[m][:, j, src] != runs[m][:, j, new]).any(-1).sum())
                             if m in faces.BYTES else None,
                    "itineraries_changed": int((words[:, j, src, k] != words[:, j, new, k]).sum()),
                    "new_delivery": float(b.mean()), "old_delivery": float(a.mean()),
                    "wins": int((b & ~a).sum()), "losses": int((~b & a).sum()),
                    "mean": delta["mean"], "working_ci95": delta["working_ci95"]}
            comparisons[RUNS[src]+"_to_"+RUNS[new]] = result
        effects = {mode: crossed(cells[:, j, i, METHODS.index("byte")],
                                 cells[:, j, i, METHODS.index("confidence")]) for i, mode in enumerate(RUNS)}
        rows[name] = {"comparisons": comparisons, "byte_minus_confidence": effects,
                      "broken": dict(zip(RUNS, runs["broken"][:, j].sum((0, 2)).tolist())),
                      "frames": int(np.prod(success[:, j, 0, 0].shape)),
                      "max_sensor_change": runs["max_delta"][:, j].max(0).tolist(),
                      "top_changes": runs["top_changes"][:, j].sum(0).tolist()}
    return rows


def run(output, check=False):
    start = perf_counter()
    if not check:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    base = read(FACES/"receipt.json")
    cfg = base["config"]
    settings, scfg = read(BINDING), read(SPEECH/"receipt.json")["config"]
    record = {"protocol": "axiom-tie-audit-v1", "config": cfg, "groups": {}, "runs": list(RUNS),
              "sensor_order": ["speech", "camera"], "methods": list(METHODS)}
    for key in KEYS:
        first = int(key[0])
        _, bank, meta = inputs(settings, first)
        if meta != base["groups"][key]["population"]:
            raise ValueError("unrecognised sensors")
        frames = checked(FACES/(key+".npz"), base["groups"][key]["archive_sha256"])
        raw = corpus(first, False)[0], population(list(map(int, key)), train=False)[0]
        cases = []
        for i, sensor in enumerate(bank):
            info = meta["models"][i]
            binary = packages(key, info["seed"], settings["optical"], scfg)[0]
            a, b = joint.sections(binary)
            if sha256(a).hexdigest() != info["voice"] or sha256(b).hexdigest() != info["visual"]:
                raise ValueError("changed model")
            model = joint.decode(binary)
            cases.append([experiment(base, frames, key, sensor, model, raw, i, schedule)
                          for schedule in cfg["schedule"]])
            print(key, info["seed"], "compared", flush=True)
        result = {k: np.array([[r[k] for r in group] for group in cases]) for k in cases[0][0]}
        result["moved"], extra = movement(cfg, frames, result["words"])
        rows = summarize(cfg, frames, result)
        record["groups"][key] = {"schedules": rows, "extra_paths": extra, "models": meta["models"],
                                 "archive_sha256": save(output/(key+".npz"), result, check)}
        print(key, rows["drift"]["broken"], flush=True)
    if check:
        if read(output/"receipt.json") != record:
            raise ArithmeticError("sensitivity audit differs")
    else:
        write(output/"receipt.json", record)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
