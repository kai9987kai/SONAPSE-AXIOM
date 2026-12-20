"""How much courier performance can three bytes of soft memory preserve?"""
import argparse
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from axiom.connectome.courier import prepare, readout, HAZARD, numerical
from axiom.memory.posterior import MODES, SIZES, DENOMINATORS, LIMIT, OFFSET, stream
from axiom.runtime import ROOT
from experiments.binding import inputs, CONFIG as BINDING, save
from experiments.courier import (ORDER as ORIGINAL, SCHEDULE, fixture, observed, trial, navigation,
                                 NAV, SOURCES as BASE)
from experiments.evidence import read, write, space, contrast, provenance, stats

CONFIG = ROOT/"configs/posterior.json"
SOURCES = (*BASE, "configs/posterior.json", "axiom/memory/posterior.py", "experiments/posterior.py",
           "research/POSTERIOR_PROTOCOL.md")
METHODS = (*ORIGINAL[:-2], *MODES, *ORIGINAL[-2:])
UNION = METHODS.index("union")
BAYES = METHODS.index("bayes")


def filter_trace(likelihood, length, mode, *, checkpoint=False):
    if mode == "bayes":
        return numerical(likelihood, length)[0], None, None
    samples = []
    for start in range(0, len(likelihood), length):
        x = likelihood[start:start+length]
        row = stream(x, mode, HAZARD)
        if checkpoint:
            cut = len(x)//2
            resume = stream(x[cut:], mode, HAZARD, row[1][cut-1].tobytes())
            if any(not np.array_equal(before[cut:], after) for before, after in zip(row, resume, strict=True)):
                raise ArithmeticError("checkpoint replay changed outcome")
        samples.append(row)
    return [np.concatenate(v) for v in zip(*samples, strict=True)]


def run_one(cfg, cases, scores, checkpoint):
    length = cfg["length"]
    reference = trial(cases, scores, length)
    words, packed, costs = [], [], []
    for i in range(len(SCHEDULE)):
        data = prepare(*observed(cases, scores, i))
        results = [filter_trace(data.likelihood, length, name, checkpoint=checkpoint) for name in MODES]
        words.append([readout(data, row[0]) for row in results])
        packed.append([row[1] for row in results])
        costs.append([row[2] for row in results])
    ref = reference["words"]
    reference["words"] = np.concatenate((ref[:, :-2], np.array(words, dtype="u1"), ref[:, -2:]), axis=1)
    packed = np.asarray(packed, dtype="u1")
    # Save bounded-resolution squared losses as integers to avoid portable replay
    # being sensitive to the very last bits of BLAS summation.
    costs = np.rint(np.array(costs)*1e8).astype("<i4")
    if costs.min() < 0:
        raise ArithmeticError("invalid compression loss")
    return {**reference, "packed": packed, "costs": costs}


def summary(cfg, data):
    result = {}
    for j, name in enumerate(SCHEDULE):
        truth = data["truth"]
        nav = data["nav"][:, j]
        pred = data["words"][:, j]
        exact = pred == truth
        complete = exact & nav[:, :, :, 0].astype(bool)
        acc = complete.mean(2)
        changed = data["lag"][j] == 0
        methods = {}
        for i, method in enumerate(METHODS):
            changes = pred[:, i] != pred[:, BAYES]
            methods[method] = {"delivery": stats(acc[:, i]), "scores": acc[:, i].tolist(),
                "exact_order": stats(exact[:, i].mean(1)), "different_vs_bayes": int(changes.sum()),
                "after_switch": stats(complete[:, i, changed].mean(1)) if changed.any() else None,
                "better_than_bayes": int((complete[:, i] & ~complete[:, BAYES]).sum()),
                "worse_than_bayes": int((~complete[:, i] & complete[:, BAYES]).sum())}
            if method in MODES:
                losses = data["costs"][:, j, MODES.index(method), :, 0]
                methods[method]["local_squared"] = stats(losses.mean(1)/1e8)
        ids = data["packed"][:, j, -1].astype("u4") @ np.array([1, 256, 65536], dtype="u4")
        blocks = np.searchsorted(OFFSET, ids, side="right")-1
        result[name] = {"summary": methods, "count_changed": int(changed.sum()),
            "union_blocks": np.bincount(blocks.ravel(), minlength=len(OFFSET)-1).tolist(),
            "local_saving_at_union_inputs": stats(data["costs"][:, j, -1, :, 1].mean(1)/1e8),
            "union_minus": {m: contrast(acc[:, UNION], acc[:, k])
                            for k, m in enumerate(METHODS) if k != UNION}}
    main = result[cfg["primary"]]["union_minus"]
    return {"schedules": result, "margin": main["bayes"]["ci95"][0] > -cfg["maximum_loss"],
            "benefit": main["ordinal"]["ci95"][0] > 0}


def measure(cfg, cases, scores, targets):
    i = SCHEDULE.index(cfg["primary"])
    data = prepare(*observed(cases, scores, i))
    names = (*MODES, "bayes")
    times = {k: [] for k in names}
    for r in range(cfg["timing_repeats"]):
        for j in (np.arange(len(names))+r) % len(names):
            name = names[j]
            start = perf_counter_ns()
            prior = filter_trace(data.likelihood, cfg["length"], name)[0]
            choice = readout(data, prior)
            times[name].append((perf_counter_ns()-start)/len(choice)/1000)
            if not np.array_equal(choice, targets[i, METHODS.index(name)]):
                raise ArithmeticError("timed posterior mismatch")
    return {k: {"us": v, "median_us": float(np.median(v))} for k, v in times.items()}


def run(output, check=False):
    cfg, base = read(CONFIG), read(BINDING)
    if (cfg["hazard"] != HAZARD or list(SCHEDULE) != cfg["schedule"]
            or cfg["lattice"] != list(DENOMINATORS) or cfg["support"] != list(SIZES)
            or cfg["cases"] != 4*cfg["length"] or cfg["primary"] != "drift"):
        raise ValueError("unregistered profile")
    if not check:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
    started = perf_counter()
    record = {"config": cfg, "methods": list(METHODS), "nav": list(NAV),
              "policies": list(MODES), "union_identifier_count": LIMIT, "offsets": list(OFFSET),
              "costs": "1e-8 units. Squared Euclidean error and local improvement vs lattice at union input.",
              "state_bytes": {**{k: 3 for k in MODES}, "bayes": 192}, "groups": {}}
    timing = {}
    for first in (0, 6):
        key = "".join(map(str, range(first, first+4)))
        labels, bank, meta = inputs(base, first)
        cases = fixture(cfg, labels, first)
        trials = []
        for i, scores in enumerate(bank):
            trials.append(run_one(cfg, cases, scores, i == 0))
            print(key, meta["seeds"][i], "encoded", flush=True)
        arrays = {**cases, **{k: np.stack([t[k] for t in trials]) for k in trials[0]}}
        arrays["nav"], unique = navigation(cfg, arrays)
        if not check:
            timing[key] = measure(cfg, cases, bank[0], arrays["words"][0])
        report = summary(cfg, arrays)
        record["groups"][key] = {**report, "population": meta, "distinct_paths_simulated": unique,
                                 "archive_sha256": save(output/(key+".npz"), arrays, check)}
        print(key, {m: round(v["delivery"]["mean"], 4) for m, v in
                    report["schedules"]["drift"]["summary"].items()}, flush=True)
    for name in ("benefit", "margin"):
        record[name+"_gate"] = all(d[name] for d in record["groups"].values())
    if check:
        if read(output/"receipt.json") != record:
            raise ArithmeticError("three-byte replay changed results")
    else:
        write(output/"receipt.json", record)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-started,
            "timings": timing, "boundary": "Seed 211, 512 drift tasks. Includes actual packing, "
            "unpacking, update, metrics and word inference. Excludes perception, common table "
            "construction, file I/O, midpoint restart checks and navigation."})
    print("benefit", record["benefit_gate"], "margin", record["margin_gate"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
