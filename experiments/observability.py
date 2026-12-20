"""Which route choices survive every predictive-equivalent readout prior?"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import fixed
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from experiments.binding import save
from experiments.evidence import read, write, space, provenance, stats
from experiments.faces import crossed, parts
from experiments.fixed_faces import FACES, binary, camera_ids, streams, distributions, SOURCES as BASE
from experiments.observation_checks import P, SIGN, certificate
from experiments.sensors_native import checked

STUDY = ROOT/"reports/fixed-faces-v1"
CONFIG = ROOT/"configs/observability.json"
SOURCES = [*BASE, "configs/observability.json", "research/OBSERVABILITY.md",
           "experiments/observation_checks.py", "experiments/observability.py",
           "reports/fixed-faces-v1/receipt.json"]

S = np.array(SIGN, dtype="<i8")
DISTINCT = np.array(P) @ np.array([64, 16, 4, 1])
if not np.array_equal(fixed.PERMS, P) or not np.array_equal(fixed.WORDS[DISTINCT], P):
    raise ValueError("permutation conventions differ")


def interventions(a, b, before, direct=False):
    """Endpoints of the nonnegative segment. Geometry and future states stay fixed."""
    # Validate the domain before any integer products.
    a, b, _ = fixed._validate(a, b)
    if len(a) > 512:
        raise ValueError("scratch limit exceeded")
    w = fixed.PREDICT[fixed._states(before, len(a))]
    if any(not (w[:, S == sign].min(1) == 1).all() for sign in (-1, 1)):
        raise ArithmeticError("wrong parity minimum")
    voice, camera = fixed._product(a), fixed._product(b)
    ordered = camera[:, fixed.INDEX]
    joint = voice*np.einsum("bp,bpx->bx", w, ordered, optimize=False)
    det = camera[:, DISTINCT] @ S
    change = np.zeros_like(joint)
    change[:, DISTINCT] = (det[:, None]*S)*voice[:, DISTINCT]
    if not (change.sum(1) == 0).all() or np.max(np.abs(det)) > fixed.D**4:
        raise ArithmeticError("packet evidence changed")
    centre = joint.argmax(1)
    out = {"determinant": det, "central": centre.astype("u1")}
    for label, endpoint in (("negative", -1), ("positive", 1)):
        proposal = joint+endpoint*change
        if (proposal.min() <= 0 or proposal.max() > 300*fixed.D**6 or
                not np.array_equal(proposal.sum(1), joint.sum(1))):
            raise ArithmeticError("invalid endpoint scores")
        if direct:
            brute = voice*np.einsum("bp,bpx->bx", w+endpoint*S, ordered, optimize=False)
            if not np.array_equal(brute, proposal):
                raise ArithmeticError("determinant and direct summation disagree")
        out[label] = proposal.argmax(1).astype("u1")
    stable = out["negative"] == out["positive"]
    if (stable & (centre != out["positive"])).any():
        raise ArithmeticError("segment does not contain the centre")
    return out


def trial(a, b, states, words, length):
    actual = fixed.memory(fixed.likelihood(a, b).reshape(-1, length, 24))
    if not np.array_equal(actual.ravel(), states):
        raise ValueError("starting trajectories changed")
    before = np.roll(states, 1)
    before[::length] = fixed.RESET
    rows = [interventions(a[s], b[s], before[s], direct=s.start == 0) for s in parts(len(a), length)]
    result = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if not np.array_equal(result["central"], words):
        raise ArithmeticError("centre decision differs from published AXF1")
    result["before"] = before
    return result


def summarize(data, result, cfg):
    out = {}
    for j, name in enumerate(cfg["schedule"]):
        centre = result["central"][:, j]
        different = result["negative"][:, j] != result["positive"][:, j]
        reference = centre == data["truth"]
        uniform = result["before"][:, j] == fixed.RESET
        distinct = np.isin(data["truth"], DISTINCT)
        def cells(x):
            return x.reshape(len(x), cfg["streams"], cfg["length"]).mean(2)
        def condition(mask):
            return {"n": int(mask.sum()), "ambiguous": int(different[mask].sum()),
                    "rate": float(different[mask].mean()) if mask.any() else None}

        report = {"cases": int(centre.size), "ambiguous": int(different.sum()),
                  "stable": int((~different).sum()), "correct": int(reference.sum()),
                  "models": stats(different.mean(1)), "streams": stats(cells(different).mean(0)),
                  "cells": cells(different).tolist(), "uniform": condition(uniform),
                  "nonuniform": condition(~uniform), "all_distinct": condition(np.broadcast_to(distinct, centre.shape)),
                  "repeated": condition(np.broadcast_to(~distinct, centre.shape)),
                  "singular": condition(result["determinant"][:, j] == 0)}
        for key in ("negative", "positive"):
            words = result[key][:, j]
            correct = words == data["truth"]
            report[key] = {"correct": int(correct.sum()), "different_orders": int((centre != words).sum()),
                           "gain": int((~reference & correct).sum()), "loss": int((reference & ~correct).sum()),
                           "paired_order_accuracy": crossed(cells(correct), cells(reference))}
        out[name] = report
    return out


def run(output, check=False):
    start = perf_counter()
    if not check:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
    cfg = read(CONFIG)
    base = read(FACES/"receipt.json")
    source = read(STUDY/"receipt.json")
    if (cfg["protocol"] != "axiom-observability-v1" or cfg["endpoints"] != [-1, 0, 1]
            or source["schedule"] != cfg["schedule"] or source["study_sha256"] != hash_file(FACES/"receipt.json")
            or base["config"]["length"] != 128):
        raise ValueError("invalid observability protocol")
    proofs = certificate(cfg, fixed.PREDICT.tolist())
    record = {"config": cfg, "certificate": proofs, "groups": {}, "source_sha256_fixed": hash_file(STUDY/"receipt.json"),
              "direct_endpoint_frames_per_model_per_schedule": 128, "direct_scores_per_endpoint": 256}
    for key in KEYS:
        info = source["groups"][key]
        meta, data, raw = streams(key, base)
        saved = checked(STUDY/(key+".npz"), info["archive_sha256"])
        rows = []
        for i, model in enumerate(meta["models"]):
            a, camera = distributions(fixed.decode(binary(key, model)), raw, data)
            rows.append([trial(a, camera[camera_ids(data, base["link_order"].index(name))],
                               saved["state"][i, j], saved["word"][i, j], base["config"]["length"])
                         for j, name in enumerate(cfg["schedule"])])
            print(key, model["seed"], "checked", flush=True)
        result = {k: np.array([[r[k] for r in group] for group in rows]) for k in rows[0][0]}
        summary = summarize(data, result, base["config"])
        record["groups"][key] = {"seeds": meta["seeds"], "schedules": summary,
                                 "archive_sha256": save(output/(key+".npz"), result, check)}
        print(key, {k: v["ambiguous"] for k, v in summary.items()}, flush=True)
    if check:
        if read(output/"receipt.json") != record:
            raise ArithmeticError("observability check differs")
    else:
        write(output/"receipt.json", record)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
