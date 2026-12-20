"""Read earlier sensor frames only if a subsequent causal decision requires them."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter, perf_counter_ns
import tracemalloc

import numpy as np

from axiom.runtime import ROOT
from axiom.quantisation import glyph
from axiom.router.alignment import combine
from axiom.router.deferred import (DeferredRouter, transition, dense, prepare, MODES, SHARE, GUARD,
                                   DEFAULT_RATES)
from axiom.router.switching import switch
from datasets.handwriting import population
from experiments.alignment import fixture
from experiments.binding import inputs, world_table, save, OPTICAL, CONFIG as BINDING
from experiments.glyph_native import archived_model
from experiments.evidence import read, write, stats, contrast, provenance, space
from scripts.check_deferred import check as witnesses

CONFIG = ROOT/"configs/deferred.json"
SOURCES = ["configs/deferred.json", "research/DEFERRED_PROTOCOL.md", "configs/binding.json",
           "axiom/router/deferred.py", "axiom/router/acquisition.py", "axiom/router/switching.py",
           "axiom/router/alignment.py", "axiom/learning/glyph.py", "axiom/quantisation/glyph.py",
           "experiments/binding.py", "experiments/alignment.py", "experiments/deferred.py",
           "experiments/evidence.py", "scripts/check_deferred.py"]
METHODS = ("adaptive", "fixed", "stateless", "voice", "paired", "privileged", *MODES, "discard_dense")
SCHEDULES = ("blocks", "independent", "alternating", "forced")


def schedules(cfg, first):
    rng = np.random.default_rng([cfg["seed"], first, 2])
    length = cfg["length"]
    out = np.empty((4, cfg["cases"]//length, length), dtype="u1")
    for i, name in enumerate(SCHEDULES):
        for seq, labels in enumerate(out[i]):
            labels[0] = rng.integers(4)
            for t in range(1, length):
                if name == "forced":
                    labels[t] = (int(labels[t-1])+rng.integers(1, 4)) % 4
                    continue
                blocks = name == "blocks" or (name == "alternating" and (seq+t//cfg["interval"]) % 2 == 0)
                labels[t] = (labels[t-1] if blocks and rng.random() >= cfg["block_reset"]
                             else rng.integers(4))
    return out.reshape(4, -1)


def observations(cases, links):
    fields = ("visual_ids", "rotation", "permutation", "unrelated")
    return np.stack([cases[k] for k in fields])[links, np.arange(len(links))]


def simulate(a, b, table, compiled, policy):
    n = len(a)
    router = DeferredRouter(n, policy)
    record = np.full((n, 4), -1, dtype="<i2")
    out = np.empty((n, 3), dtype="<u2")

    def read_slot(j, k):
        if not (0 <= j <= t and 0 <= k < 4 and record[j, k] == -1):
            raise ArithmeticError("out of order access")
        record[j, k] = t
        return b[j, k]

    for t in range(n):
        v = router._step(a[t], table[t], compiled[t], read_slot)
        if v.margin <= GUARD and not v.fallback:
            raise ArithmeticError("unsound stopping margin")
        out[t] = v.answer, t-v.earliest, v.fallback
    if not np.array_equal(record, router.read_at):
        raise ArithmeticError("undeclared read")
    return out, record


def no_revisit(a, b, seen, full_e, conditional):
    """Dense answer under the discard control's predictive prior, for every t."""
    partial = np.where(seen[:, :, None] < 0, .25, b)
    evidence = combine(a, .99*partial+.0025)[1]
    state = np.full(12, 1/12)
    actions = np.empty(len(a), dtype="u1")
    for t, emission in enumerate(evidence):
        p = state @ transition()
        weight = p.reshape(3, 4).sum(0)*full_e[t]
        actions[t] = (weight @ conditional[t]).argmax()
        state = p*np.tile(emission, 3)
        state /= state.sum()
    return actions


def episode(a, b, table, compiled, links):
    dist, likelihood, components = dense(a, b, table)
    ref = dist.argmax(1)
    fixed = switch(likelihood, rates=(.05,), share=0.).contexts
    n = len(a)
    predictions = [ref, (fixed[:, :, None]*components).sum(1).argmax(1),
                   (likelihood[:, :, None]*components).sum(1).argmax(1),
                   components[:, 3].argmax(1), components[:, 0].argmax(1),
                   components[np.arange(n), links].argmax(1)]
    seen, steps = [], []
    for mode in MODES:
        detail, record = simulate(a, b, table, compiled, mode)
        predictions.append(detail[:, 0])
        seen.append(record)
        steps.append(detail[:, 1:])
    predictions.append(no_revisit(a, b, seen[-1], likelihood, components))
    if not np.array_equal(predictions[-1], predictions[-2]):
        raise ArithmeticError("discard action differs under identical history")
    return {"actions": np.array(predictions, dtype="u1"), "read_at": np.stack(seen),
            "steps": np.array(steps, dtype="u1")}


def evaluate(cfg, cases, links, voice, optical, table):
    a = voice[cases["voice_ids"]]
    length = cfg["length"]
    images = [optical[observations(cases, link)] for link in links]
    parts = [[] for _ in SCHEDULES]
    for start in range(0, len(a), length):
        part = slice(start, start+length)
        compiled = prepare(a[part], table[part])
        for i, link in enumerate(links):
            parts[i].append(episode(a[part], images[i][part], table[part], compiled, link[part]))
    return {k: np.stack([np.concatenate([ep[k] for ep in seq], axis=1) for seq in parts])
            for k in parts[0][0]}


def measure(cfg, a, images, model, table, target):
    """Start with speech scores and maps. Evaluate live optical networks per request."""
    n = len(table)
    def run(mode):
        if mode == "adaptive":
            b = model.probabilities(images.reshape(-1, 64)).reshape(n, 4, 4)
            return dense(a, b, table)[0].argmax(1)
        router = DeferredRouter(n, mode)
        def callback(j, k):
            return model.probabilities(images[j, k:k+1])[0]
        return np.array([router.step(a[i], table[i], callback).answer for i in range(n)])

    keys = ("adaptive", *MODES)
    times = {k: [] for k in keys}
    result = {}
    for k in keys:
        tracemalloc.start()
        decisions = run(k)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        result[k] = {"peak_traced_bytes": peak}
        if not np.array_equal(decisions, target[METHODS.index(k)]):
            raise ArithmeticError("timed checkpoint mismatch")
    for rep in range(cfg["timing_repetitions"]):
        for idx in (np.arange(len(keys))+rep) % len(keys):
            k = keys[idx]
            start = perf_counter_ns()
            pred = run(k)
            times[k].append((perf_counter_ns()-start)/n/1000)
            if not np.array_equal(pred, target[METHODS.index(k)]):
                raise ArithmeticError("timed decision mismatch")
    for k in keys:
        result[k].update(samples_us=times[k], median_us=float(np.median(times[k])))
    return result


def summarize(cfg, arrays):
    length = cfg["length"]
    truth, links, actions = (arrays[k] for k in ("truth", "links", "actions"))
    now = np.arange(len(truth)) % length
    correct = actions == truth
    metrics = {}
    changes = (links != np.roll(links, 1, axis=1)) & (now[None] > 0)
    for idx, name in enumerate((*SCHEDULES, "average")):
        subset = slice(idx, idx+1) if name != "average" else slice(None)
        accuracy = correct[:, subset].mean((1, 3))
        after = (correct[:, subset]*changes[subset][None, :, None]).sum((1, 3))/changes[subset].sum()
        preds = actions[:, subset]
        comparison = {}
        for i, method in enumerate(METHODS):
            comparison[method] = {"accuracy": stats(accuracy[:, i]), "changed_regime": stats(after[:, i]),
                "individual": accuracy[:, i].tolist(), "individual_changed_regime": after[:, i].tolist(),
                "actions_differing": int((preds[:, :, i] != preds[:, :, 0]).sum()),
                "rescues": int(((preds[:, :, i] == truth) & (preds[:, :, 0] != truth)).sum()),
                "losses": int(((preds[:, :, i] != truth) & (preds[:, :, 0] == truth)).sum())}
        for i, mode in enumerate(MODES):
            when = arrays["read_at"][:, subset, i]
            lags = when-now[None, None, :, None]
            delayed = lags[lags > 0]
            detail = arrays["steps"][:, subset, i]
            read_fraction = (when >= 0).mean((1, 2, 3))
            comparison[mode].update(read_fraction=stats(read_fraction),
                individual_read_fraction=read_fraction.tolist(), total_slots=when.size,
                requested=int((when >= 0).sum()), deferred=len(delayed),
                maximum_delay=int(delayed.max(initial=0)),
                p95_positive_delay=int(np.quantile(delayed, .95, method="higher")) if len(delayed) else None,
                fallback=int(detail[..., 1].sum()), maximum_lookback=int(detail[..., 0].max()),
                mean_lookback=float(detail[..., 0].mean()))
            if ((when >= 0) & ((lags < 0) | (when >= length))).any():
                raise ArithmeticError("invalid read time")
        metrics[name] = {"summary": comparison, "changes": int(changes[subset].sum()),
            "adaptive_minus": {k: contrast(accuracy[:, 0], accuracy[:, i])
                               for i, k in enumerate(METHODS) if i},
            "after_change_minus_stateless": contrast(after[:, 0], after[:, 2])}
    overall = metrics["average"]["summary"]
    return {"schedules": metrics,
            "acquisition": (all(overall[k]["actions_differing"] == 0 for k in MODES[:2])
                and overall["deferred"]["read_fraction"]["ci95"][1] < cfg["max_read_fraction"]),
            "adaptation": (metrics["blocks"]["adaptive_minus"]["stateless"]["ci95"][0] > 0
                and metrics["independent"]["adaptive_minus"]["stateless"]["ci95"][0]
                > -cfg["independent_margin"])}


def run(output, check=False):
    cfg, base = read(CONFIG), read(BINDING)
    if (tuple(cfg["schedules"]) != SCHEDULES or tuple(cfg["rates"]) != DEFAULT_RATES
            or cfg["guard"] != GUARD or cfg["share"] != SHARE or cfg["cases"] != 4*cfg["length"]
            or not cfg["smoothing"] == base["smoothing"] == .01):
        raise ValueError("invalid protocol")
    if not check:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    report = {"config": cfg, "checks": witnesses(), "groups": {}, "methods": list(METHODS),
              "read_policies": list(MODES), "steps": ["earlier_frames_visited", "fallback"],
              "array_bytes": DeferredRouter(cfg["length"]).array_bytes,
              "image_bytes_uint8": cfg["length"]*4*64}
    timing = {}
    for first in (0, 6):
        alphabet = list(range(first, first+4))
        key = "".join(map(str, alphabet))
        labels, bank, meta = inputs(base, first)
        cases = fixture(cfg, labels, first)
        table = world_table(cases["x"], cfg["layout"])
        links = schedules(cfg, first)
        records = []
        for i, (voice, optical) in enumerate(bank):
            seed = meta["seeds"][i]
            raw = glyph.encode(archived_model(OPTICAL/f"seed-{seed}", {"alphabet": alphabet, **base["optical"]}))
            model = glyph.decode(raw)
            pixels = population(alphabet, train=False)[0]
            unsmoothed = model.probabilities(pixels)
            if (sha256(raw).hexdigest() != meta["models"][i]["visual"]
                    or not np.array_equal(.99*unsmoothed+.0025, optical)):
                raise ValueError("optical model mismatch")
            data = evaluate(cfg, cases, links, voice, unsmoothed, table)
            records.append(data)
            if not check and i == 0:
                n = cfg["length"]
                images = pixels[observations(cases, links[0])[:n]]
                timing[key] = measure(cfg, voice[cases["voice_ids"][:n]], images, model, table[:n],
                                      data["actions"][0, :, :n])
            print(key, seed, (data["read_at"][:, 0] >= 0).mean().round(5), flush=True)
        arrays = {**cases, "links": links, **{k: np.stack([row[k] for row in records]) for k in records[0]}}
        report["groups"][key] = {**summarize(cfg, arrays), "population": meta,
            "archive_sha256": save(output/(key+".npz"), arrays, check)}
    for name in ("acquisition", "adaptation"):
        report[name+"_gate"] = all(row[name] for row in report["groups"].values())
    if check:
        if read(output/"receipt.json") != report:
            raise ArithmeticError("deferred receipt mismatch")
    else:
        write(output/"receipt.json", report)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-start,
            "timing": timing, "boundary": "Seed 211, first blocks sequence, 256 frames. Prepared speech and "
            "program maps. Includes NumPy image prediction, batching all 1024 images for the dense "
            "reference and calling one row per request for the other modes. Traced peak excludes "
            "already resident inputs, libraries, interpreter, GPU and untraced native allocations."})
    print("acquisition", report["acquisition_gate"], "adaptation", report["adaptation_gate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
