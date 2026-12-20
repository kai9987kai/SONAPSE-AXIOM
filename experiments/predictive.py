"""Prospective downstream-utility comparison with fresh matched episode streams."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.agreement import compile_agreement, partitions
from axiom.compiler.probes import catalogue
from axiom.quantisation.glyph import decode, encode
from axiom.router.mapping import deployment_posterior, MappingMemory
from axiom.router.precision import observe, plan, Plan
from axiom.router.predictive import select, update
from axiom.runtime import ROOT
from datasets.handwriting import digest
from experiments.bit_budget import answer, CAMPAIGN
from experiments.evidence import read, write, space, contrast, stats, provenance
from experiments.glyph_native import archived_model
from experiments.remap import conditional_answers, episodes

CONFIG = ROOT / "configs/predictive.json"
FIELDS = ["accuracy", "brier", "mapping", "bits"]
COMPACT = ["one_extra", "three", "wide"]


def block(model, data, cfg):
    images, calibration, queries, values, random, context, oracle_ops, _, target, _ = data
    p = deployment_posterior(model.probabilities(images), cfg["uniform_mix"])
    by_rule = conditional_answers(p[queries], values)
    n = len(context)
    outputs, cost = {}, {}
    conditions = [(key+"-"+s, key, s) for key in cfg["objectives"] for s in cfg["schedules"]]
    conditions.extend((key, key, None) for key in COMPACT)
    # Counterbalance scheduling so no method always runs first.
    order = np.random.default_rng([cfg["seed"], 7]).permutation(len(conditions))
    for position in order:
        name, objective, schedule = conditions[position]
        memory, used = MappingMemory(n), np.zeros(n)
        records, times = [], []
        for step in (0, 1):
            observation = p[calibration[:, step]]
            t = perf_counter()
            if schedule:
                width = int(schedule[step])
                indices = select(memory, observation, width, objective, cfg["length"])
                action = Plan(np.full(n, width), catalogue(width).operands[indices], indices)
            else:
                action = plan(memory, observation, step, objective, random[:, step])
            choose_us = 1e6*(perf_counter()-t)/n
            y = answer(oracle_ops[:,step], action)
            t = perf_counter()
            if schedule:
                memory = update(memory, observation, width, indices, y)
            else:
                memory = observe(memory, observation, action, y)
            times.append([choose_us, 1e6*(perf_counter()-t)/n])
            records.append(np.column_stack((action.width, action.operands, y)))
            used += action.width
            # Everything below is scoring only. Never pass a target to the policy.
            distribution = (by_rule * memory.weights[:, None, :, None]).sum(axis=2)
            if not np.allclose(distribution.sum(axis=2), 1):
                raise ArithmeticError("lost answer probability")
            outputs[f"{name}-{step+1}"] = np.column_stack((
                (distribution.argmax(2) == target).mean(axis=1),
                np.square(distribution-np.eye(8)[target]).sum(2).mean(1),
                memory.weights.argmax(1) == context, used))
        outputs[f"trace-{name}"] = np.stack(records, axis=1).astype(np.uint8)
        cost[name] = times
    return outputs, cost


def summarize(rows, cfg):
    data = {k: np.array([b[k].mean(0) for b in rows]) for k in rows[0] if not k.startswith("trace-")}
    scores = {key: {m: stats(x) for m, x in zip(FIELDS, values.T)} for key, values in data.items()}
    paired = {name: {m: contrast(a,b) for m,a,b in zip(FIELDS, data["predictive-43-2"].T, x.T)}
              for name, x in data.items() if name.endswith("-2") and name != "predictive-43-2"}
    return {"scores": scores, "predictive_43_minus": paired,
            "primary": paired["information-43-2"]["brier"]["ci95"][1] < 0,
            "secondary": paired["predictive-44-2"]["accuracy"]["ci95"][0] > -cfg["noninferiority_margin"]}


def run(output, check=False):
    cfg = read(CONFIG)
    start = perf_counter()
    training = read(CAMPAIGN / "plan.json")["config"]
    source = read(CAMPAIGN / "receipt.json")
    if source["profile"] != "full" or training != read(ROOT / "configs/outcomes.json"):
        raise ValueError("full archive required")
    if not check:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    automaton = compile_agreement(cfg["length"])
    report = {"config": cfg, "protocol": cfg["protocol"], "columns": FIELDS, "groups": {},
              "trace_columns": ["width", "a", "b", "c", "reply"],
              "source_sha256": hash_file(CAMPAIGN/"receipt.json"),
              "relative_counts": automaton.counts.tolist(), "denominator": automaton.denominator,
              "designs": {}, "episodes": 0}
    for width in (3, 4):
        catalogue(width)
        design = partitions(width, True)
        report["designs"][str(width)] = {"representatives": design.words.tolist(), "cells": len(design.cells),
                                         "classes": design.distinct, "finer": design.dominated_by.tolist()}
    timing = {"setup_seconds": perf_counter()-start}
    for abc in training["alphabets"]:
        name = "".join(map(str, abc))
        logs, metadata, arrays = [], [], {}
        timing[name] = []
        for seed in training["seeds"]:
            folder = CAMPAIGN/f"seed-{seed}"
            if hash_file(folder/"runs.json") != source["files_sha256"][f"seed-{seed}/runs.json"]:
                raise ValueError("training record changed")
            raw = encode(archived_model(folder, {**training["export"], "alphabet": abc}), 8)
            settings = {**cfg, "seed": cfg["stream_offset"] + 10000*abc[0] + seed}
            data = episodes(settings, abc)
            outputs, times = block(decode(raw), data, settings)
            report["episodes"] += data[-1]["episodes"]
            logs.append(outputs)
            timing[name].append(times)
            metadata.append({**data[-1], "episode_seed": settings["seed"], "model_seed": seed,
                             "model_digest": digest(np.frombuffer(raw, "u1"))})
            arrays.update({f"{seed}-{k}": v for k, v in outputs.items()})
        archive = output / (name+".npz")
        if check:
            with np.load(archive, allow_pickle=False) as actual:
                if set(actual.files) != set(arrays) or any(not np.array_equal(actual[k], v) for k,v in arrays.items()):
                    raise ValueError("predictive episode mismatch")
        else:
            np.savez_compressed(archive, **arrays)
        result = summarize(logs, cfg)
        report["groups"][name] = {"blocks": metadata, "archive_sha256": hash_file(archive), **result}
        print(name, "Brier gate", result["primary"], "accuracy gate", result["secondary"],
              {key: round(value["accuracy"]["mean"],4) for key, value in result["scores"].items()
               if key.endswith("-2")}, flush=True)
    if check:
        if read(output / "receipt.json") != report:
            raise ValueError("predictive summary mismatch")
    else:
        write(output/"receipt.json", report, compact=True)
        write(output/"runtime.json", {"seconds": perf_counter()-start, "timings": timing,
              "units": "per seed and strategy, two steps, [plan microseconds, update microseconds] per question",
              "source": provenance(["configs/predictive.json", "research/PREDICTIVE_PROTOCOL.md",
              "axiom/compiler/agreement.py", "axiom/router/predictive.py", "axiom/router/precision.py",
              "axiom/compiler/probes.py", "axiom/compiler/marginal.py", "axiom/router/mapping.py",
              "experiments/bit_budget.py", "experiments/predictive.py", "experiments/remap.py",
              "experiments/evidence.py", "experiments/glyph_native.py"])}, compact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.output, args.check)
