"""Crossed evaluation of quantised permutation filters on fresh streams and larger boards."""
import argparse
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from axiom.runtime import ROOT
from axiom.memory import faces
from axiom.connectome.courier import prepare, recurrence, readout, numerical, WORDS, SHIFTS
from axiom.connectome.wiring import EDGES
from experiments.courier import board, fixture, observed, SCHEDULE, NAV
from experiments.binding import inputs, CONFIG as BINDING, save
from experiments.evidence import read, write, space, contrast, stats, provenance

CONFIG = ROOT/"configs/faces.json"
METHODS = ("frame", *faces.BYTES, "ordinal", "bayes", "known_task")
SOURCES = ["configs/faces.json", "research/FACES_PROTOCOL.md", "configs/binding.json",
           "experiments/faces.py", "axiom/memory/faces.py", "experiments/courier.py",
           "axiom/connectome/courier.py", "axiom/connectome/wiring.py", "axiom/router/alignment.py",
           "experiments/binding.py", "experiments/evidence.py", "environments/__init__.py",
           "environments/courier.py"]


def draw(cfg, labels, first):
    rows = []
    for k in range(cfg["streams"]):
        key = int(np.random.SeedSequence([cfg["seed"], first, k]).generate_state(1)[0])
        rows.append(fixture(dict(cfg, seed=key, cases=cfg["length"]), labels, first))
    return {k: np.concatenate([row[k] for row in rows], axis=1 if k in ("links", "lag") else 0)
            for k in rows[0]}


def parts(length, size=512):
    return (slice(j, min(length, j+size)) for j in range(0, length, size))


def one(data, scores, name, length, check_resume):
    a, b, erased = observed(data, scores, SCHEDULE.index(name))
    count = len(a)
    # Calculate likelihoods in one pass. Expand 256 itinerary weights only in small chunks.
    values = (a @ b.transpose(0, 2, 1)).reshape(count, 16)[:, EDGES].prod(2)
    evidence = values.reshape(-1, length, 24)
    streams = len(evidence)
    if length > 512 or 512 % length:
        raise ValueError("stream length must divide the working block")
    priors = {"frame": np.ones_like(values),
              "bayes": np.concatenate([numerical(values[s], length)[0] for s in parts(count)])}
    out = {"words": np.empty((len(METHODS), count), dtype="u1"),
           "fallbacks": np.empty((2, count), dtype=bool), "ordinal": np.empty((count, 3), dtype="u1")}
    for method in faces.BYTES:
        prior, states, fallback = faces.stream(evidence, method)
        out[method] = states.reshape(count, -1)
        priors[method] = prior.reshape(count, 24)
        if method in ("byte", "graph"):
            out["fallbacks"][int(method == "graph")] = fallback.ravel()
        if check_resume:
            half = length//2
            replay = faces.stream(evidence[:, half:], method, initial=states[:, half-1].copy())
            for original, result in zip((prior, states, fallback), replay, strict=True):
                if not np.array_equal(original[:, half:], result):
                    raise ArithmeticError("midstream restoration mismatch")
    for s in parts(count):
        signals = prepare(a[s], b[s], erased[s])
        if not np.array_equal(signals.likelihood, values[s]):
            raise ArithmeticError("inconsistent observation scores")
        masks, _, codes = recurrence(signals, length)
        out["ordinal"][s] = codes
        best = ((masks[:, 2, None] >> SHIFTS) & 1).astype("f8")
        for i, method in enumerate(METHODS[:-1]):
            out["words"][i, s] = readout(signals, best if method == "ordinal" else priors[method][s])
    # Only the last row is privileged. All other predictions are already made.
    out["words"][-1] = data["truth"]
    if streams*length != count:
        raise ArithmeticError("truncated sequence")
    return out


def navigation(cfg, data):
    words = data["words"]
    nav = np.empty((*words.shape, len(NAV)), dtype="<u2")
    unique = 0
    for j in range(words.shape[-1]):
        env = board(data, j, cfg)
        choices, indices = np.unique(words[..., j].ravel(), return_inverse=True)
        runs = np.array([env.run(WORDS[k]) for k in choices], dtype="<u2")
        nav[..., j, :] = runs[indices].reshape(*words.shape[:-1], len(NAV))
        unique += len(choices)
    return nav, unique


def crossed(x, y):
    """Training randomness and stream randomness are crossed, not nested."""
    model = contrast(x.mean(1), y.mean(1))
    stream = contrast(x.mean(0), y.mean(0))
    se = (model["sd"]**2/model["n"]+stream["sd"]**2/stream["n"])**.5
    mean = float((x-y).mean())
    return {"models": model, "streams": stream, "mean": mean, "working_se": se,
            "working_ci95": [mean-2.093024*se, mean+2.093024*se]}


def summarize(cfg, data):
    result = {}
    for schedule, name in enumerate(cfg["schedule"]):
        lag = data["lag"][SCHEDULE.index(name)]
        pred = data["words"][:, schedule]
        exact = pred == data["truth"]
        nav = data["nav"][:, schedule]
        delivered = (nav[..., 0] != 0) & exact
        cell = delivered.reshape(*pred.shape[:2], cfg["streams"], cfg["length"]).mean(3)
        rows = {}
        for i, method in enumerate(METHODS):
            complete = delivered[:, i]
            good = {k: {"different_order": int((pred[:, i] != pred[:, METHODS.index(k)]).sum()),
                        "lost": int((~complete & delivered[:, METHODS.index(k)]).sum()),
                        "gained": int((complete & ~delivered[:, METHODS.index(k)]).sum())}
                    for k in ("set", "bayes")}
            rows[method] = {"models": stats(cell[:, i].mean(1)), "streams": stats(cell[:, i].mean(0)),
                "individual": cell[:, i].tolist(), "itinerary": float(exact[:, i].mean()),
                "after_change": float(complete[:, lag == 0].mean()) if (lag == 0).any() else None,
                "by_side": {str(side): float(complete[:, data["side"] == side].mean()) for side in cfg["sizes"]},
                "comparison": good, "ticks": float(nav[:, i, :, 1].mean()),
                "moves": float(nav[:, i, :, 2].mean())}
        comparisons = {m+"_minus_"+k: crossed(cell[:, METHODS.index(m)], cell[:, j])
                       for m in ("byte", "graph", "set") for j, k in enumerate(METHODS) if m != k}
        result[name] = {"results": rows, "comparisons": comparisons, "changes": int((lag == 0).sum()),
                        "fallback_fraction": {key: float(data["fallbacks"][:, schedule, i].mean())
                                              for i, key in enumerate(("byte", "graph"))}}
    c = result["drift"]["comparisons"]
    gates = {k: c[k]["working_ci95"][0] > margin for k, margin in {
        "byte_minus_frame": cfg["minimum_gain"], "byte_minus_confidence": 0.,
        "byte_minus_bayes": -cfg["maximum_loss"], "graph_minus_bayes": -cfg["graph_margin"]}.items()}
    return {"schedules": result, "gates": gates}


def timing(cfg, data, scores):
    n = cfg["length"]
    signals = prepare(*(x[:n] for x in observed(data, scores, SCHEDULE.index("drift"))))
    methods = METHODS[:-1]
    times = {k: [] for k in methods}
    for step in range(cfg["timing_repeats"]):
        for i in (np.arange(len(methods))+step) % len(methods):
            name = methods[i]
            start = perf_counter_ns()
            if name in faces.BYTES:
                prior = faces.stream(signals.likelihood[None], name)[0][0]
            elif name == "ordinal":
                masks = recurrence(signals, n)[0]
                prior = ((masks[:, 2, None] >> SHIFTS) & 1).astype("f8")
            elif name == "bayes":
                prior = numerical(signals.likelihood, n)[0]
            else:
                prior = np.ones_like(signals.likelihood)
            y = readout(signals, prior)
            times[name].append((perf_counter_ns()-start)/n/1000)
            if not np.array_equal(y, data["words"][0, 0, i, :n]):
                raise ArithmeticError("inconsistent timing output")
    return {k: {"us": v, "median_us": float(np.median(v))} for k, v in times.items()}


def run(output, check=False):
    start = perf_counter()
    cfg, base = read(CONFIG), read(BINDING)
    if (cfg["hazard"] != .08 or cfg["smoothing"] != base["smoothing"]
            or cfg["schedule"] != ["drift", "independent"] or cfg["streams"] != 40 or cfg["length"] != 128):
        raise ValueError("unrecognised protocol")
    if not check:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
    record = {"config": cfg, "groups": {}, "methods": list(METHODS), "nav": list(NAV),
              "steps": cfg["streams"]*cfg["length"], "link_order": list(SCHEDULE),
              "persistent_bytes": {"frame": 0, **faces.BYTES, "ordinal": 3, "bayes": 192},
              "working_table_bytes": {k: faces.family(k).nbytes for k in ("byte", "graph")},
              "fallback_order": ["byte", "graph"], "resume_streams_per_method_per_group": 2*cfg["streams"]}
    times = {}
    for first in (0, 6):
        key = "".join(map(str, range(first, first+4)))
        labels, bank, meta = inputs(base, first)
        data = draw(cfg, labels, first)
        cases = []
        for i, scores in enumerate(bank):
            cases.append([one(data, scores, schedule, cfg["length"], i == 0) for schedule in cfg["schedule"]])
            print(key, meta["seeds"][i], "scored", flush=True)
        data.update({k: np.array([[r[k] for r in group] for group in cases]) for k in cases[0][0]})
        data["nav"], count = navigation(cfg, data)
        report = summarize(cfg, data)
        record["groups"][key] = {**report, "population": meta, "distinct_paths": count,
                                 "archive_sha256": save(output/(key+".npz"), data, check)}
        print(key, {k: round(v["models"]["mean"], 5) for k, v in
                    report["schedules"]["drift"]["results"].items()}, report["gates"], flush=True)
        if not check:
            times[key] = timing(cfg, data, bank[0])
    record["gates"] = {k: all(x["gates"][k] for x in record["groups"].values())
                       for k in record["groups"]["0123"]["gates"]}
    record["primary"] = all(v for k, v in record["gates"].items() if k.startswith("byte"))
    if check:
        if read(output/"receipt.json") != record:
            raise ArithmeticError("face study replay failed")
    else:
        write(output/"receipt.json", record)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-start,
            "timings": times, "boundary": "One drift stream, seed 211. Includes filter, state coding and "
            "word decision. Ordinal includes the eight-byte cross-check. No sensor inference, planning, "
            "shared table construction, disk reads or command-line transport in timings."})
    print(record["gates"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
