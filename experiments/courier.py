"""Precommitted experiments with corrupted instructions and changing camera wiring."""
import argparse
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from axiom.connectome.courier import (METHODS, HAZARD, DECIMALS, WORDS, PERMS, SHIFTS, prepare, predict,
                                     readout, numerical, recurrence)
from axiom.connectome.wiring import FULL
from axiom.router.alignment import POWERS
from axiom.runtime import ROOT
from environments.courier import Courier
from experiments.binding import inputs, CONFIG as BINDING, save
from experiments.evidence import read, write, space, contrast, provenance, stats
from scripts.check_courier import verify_paths, missing_limit

CONFIG = ROOT/"configs/courier.json"
ORDER = (*METHODS, "known_links", "known_task", "forget_walls", "survey")
ORDINAL = ORDER.index("ordinal")
SCHEDULE = ("fixed", "drift", "independent", "forced")
SOURCES = ("configs/courier.json", "research/COURIER_PROTOCOL.md", "research/WIRING_THEOREM.md",
           "configs/binding.json", "axiom/connectome/courier.py", "axiom/connectome/wiring.py",
           "axiom/router/alignment.py", "environments/__init__.py", "environments/courier.py",
           "experiments/binding.py", "experiments/courier.py", "experiments/evidence.py",
           "scripts/check_courier.py", "reports/wiring-v1/certificate.json")
NAV = ("returned", "ticks", "moved", "free_distance", "cargo", "wall_count")


def fixture(cfg, labels, first):
    rng = np.random.default_rng([cfg["seed"], first, 0])
    n = cfg["cases"]
    codes = rng.integers(4, size=(n, 4))
    erased = np.argsort(rng.random((n, 4)), axis=1) < 2
    sources = []
    for y in labels:
        loc = np.empty_like(codes)
        for i in range(4):
            active = codes == i
            loc[active] = rng.choice(np.flatnonzero(y == i), size=active.sum())
        sources.append(loc.astype("<u2"))
    seeds = rng.integers(1 << 30, size=n, dtype="<u4")
    side = np.resize(np.array(cfg["sizes"], dtype="u1"), n)
    links = np.empty((4, n), dtype="u1")
    lag = np.full_like(links, 255)
    for i, schedule in enumerate(SCHEDULE):
        rng = np.random.default_rng([cfg["seed"], first, 1, i])
        for t in range(n):
            if t % cfg["length"] == 0:
                link = rng.integers(24)
            elif schedule == "forced":
                link = (link+rng.integers(1, 24)) % 24
            elif schedule == "independent" or (schedule == "drift" and rng.random() < cfg["hazard"]):
                link = rng.integers(24)
            links[i, t] = link
            if t % cfg["length"]:
                if links[i, t] != links[i, t-1]:
                    lag[i, t] = 0
                elif lag[i, t-1] != 255:
                    lag[i, t] = int(lag[i, t-1])+1
    return {"voice_ids": sources[0], "visual_ids": sources[1], "missing": erased,
            "links": links, "lag": lag, "world_seed": seeds, "side": side,
            "truth": (codes @ POWERS).astype("u1")}


def observed(cases, scores, i):
    """Images at j = pi(k) show item k. No unknown voice reading enters the packet."""
    voice, optical = scores
    positions = np.argsort(PERMS[cases["links"][i]], axis=1)
    ids = np.take_along_axis(cases["visual_ids"], positions, axis=1)
    a = np.full((len(ids), 4, 4), .25)
    available = ~cases["missing"]
    a[available] = voice[cases["voice_ids"][available]]
    return a, optical[ids], cases["missing"]


def trial(cases, scores, length):
    trajectories = []
    for i, links in enumerate(cases["links"]):
        signals = prepare(*observed(cases, scores, i))
        row = predict(signals, length)
        # Only these two privileged controls use task information.
        known = readout(signals, np.eye(24)[links])
        ordinal = row["words"][ORDINAL]
        row["words"] = np.vstack([row["words"], known, cases["truth"], ordinal, ordinal]).astype("u1")
        trajectories.append(row)
    return {k: np.stack([t[k] for t in trajectories]) for k in trajectories[0]}


def board(cases, j, cfg):
    return Courier(int(cases["world_seed"][j]), int(cases["side"][j]), cfg["step_factor"])


def navigation(cfg, arrays):
    """Resolve identical trajectories once, without ever using labels to select them."""
    codes = arrays["words"]
    result = np.empty((*codes.shape, len(NAV)), dtype="<u2")
    unique = 0
    for j in range(cfg["cases"]):
        env = board(arrays, j, cfg)
        for group, mode in ((slice(None, -2), "local"), (slice(-2, -1), "forget"), (slice(-1, None), "survey")):
            ids = codes[:, :, group, j]
            choices, inverse = np.unique(ids.ravel(), return_inverse=True)
            runs = np.array([env.run(WORDS[k], mode) for k in choices], dtype="<u2")
            result[:, :, group, j] = runs[inverse].reshape(*ids.shape, len(NAV))
            unique += len(runs)
    return result, unique


def benchmark(cfg, cases, scores, reference):
    condition = SCHEDULE.index(cfg["primary"])
    a, b, miss = observed(cases, scores, condition)
    signal = prepare(a, b, miss)
    length = cfg["length"]
    n = len(a)
    worlds = [board(cases, j, cfg) for j in range(n)]
    expected = reference["words"][0, condition]

    def run(name):
        if name == "navigation":
            return np.array([w.run(WORDS[k]) for w, k in zip(worlds, expected[ORDINAL], strict=True)])
        if name == "prepare":
            return prepare(a, b, miss).likelihood
        if name == "bayes":
            prior = numerical(signal.likelihood, length)[0]
        elif name == "frame":
            prior = np.ones_like(signal.likelihood)
        elif name == "mask":
            viable = np.empty(n, dtype="u4")
            for t, e in enumerate((signal.possible.astype("u4") << SHIFTS).sum(1).tolist()):
                if not t % length:
                    current = FULL
                active = e or FULL
                current = (current & active) or active
                viable[t] = current
            prior = (viable[:, None] >> SHIFTS) & 1
        else:
            best = recurrence(signal, length, verify=name == "both")[0][:, 2]
            prior = (best[:, None] >> SHIFTS) & 1
        return readout(signal, prior)

    names = ("prepare", "frame", "mask", "ordinal", "both", "bayes", "navigation")
    times = {name: [] for name in names}
    for rep in range(cfg["timing_repeats"]):
        for i in (np.arange(len(names))+rep) % len(names):
            k = names[i]
            start = perf_counter_ns()
            answer = run(k)
            times[k].append((perf_counter_ns()-start)/1000/n)
            if k == "navigation":
                target = reference["nav"][0, condition, ORDINAL]
            elif k == "prepare":
                target = signal.likelihood
            else:
                target = expected[ORDER.index(k if k != "both" else "ordinal")]
            if not np.array_equal(target, answer):
                raise ArithmeticError("timing changed actions")
    return {k: {"us": v, "median_us": float(np.median(v))} for k, v in times.items()}


def summarize(cfg, data):
    rows = {}
    for cond, schedule in enumerate(SCHEDULE):
        words, nav = data["words"][:, cond], data["nav"][:, cond]
        targets = data["truth"]
        exact = words == targets
        delivered = nav[..., 0].astype(bool) & exact
        wins = delivered.mean(2)
        meters = nav[..., 2].astype("f8")
        ratio = nav[..., 3]/np.maximum(1., meters)
        lag = data["lag"][cond]
        views = {"changed": lag == 0, "plus_1": lag == 1, "plus_2_to_4": (lag >= 2) & (lag <= 4),
                 "plus_5_or_more": (lag >= 5) & (lag != 255), "unbroken": lag == 255}
        views.update({f"side_{size}": data["side"] == size for size in cfg["sizes"]})
        summary = {}
        for i, method in enumerate(ORDER):
            complete = delivered[:, i]
            counts = complete.sum(1)
            summary[method] = {"delivery": stats(wins[:, i]), "individual": wins[:, i].tolist(),
                "order_accuracy": stats(exact[:, i].mean(1)),
                "average_correct_slots": stats((WORDS[words[:, i]] == WORDS[targets]).sum(2).mean(1)),
                "mean_ticks": stats(nav[:, i, :, 1].mean(1)),
                "path_efficiency_success": stats((ratio[:, i]*complete).sum(1)/counts) if counts.min() else None,
                "motion_success": stats(nav[:, i, :, 0].mean(1)),
                "views": {name: {"n": int(mask.sum()), "delivery": stats(complete[:, mask].mean(1))}
                          for name, mask in views.items() if mask.any()}}
        masks = data["masks"][:, cond, :, 2]
        ties = (masks & (masks-1)) != 0
        correct = (masks & (np.uint32(1) << data["links"][cond].astype("u4"))) != 0
        rows[schedule] = {"summary": summary, "ordinal_minus": {m: contrast(wins[:, ORDINAL], wins[:, i])
                           for i, m in enumerate(ORDER) if m != "ordinal"},
                           "tie_fraction": stats(ties.mean(1)), "true_link_in_best": stats(correct.mean(1)),
                           "impossible_fraction": stats(data["inconsistent"][:, cond].mean(1))}
    primary = rows[cfg["primary"]]["ordinal_minus"]
    return {"schedules": rows, "gain": primary["frame"]["ci95"][0] > cfg["minimum_gain"],
            "state": primary["mask"]["ci95"][0] > -cfg["state_margin"]}


def run(output, check=False):
    cfg, model_cfg = read(CONFIG), read(BINDING)
    if (cfg["schedule"] != list(SCHEDULE) or cfg["hazard"] != HAZARD or cfg["ties"] != DECIMALS
            or cfg["cases"] != 4*cfg["length"] or cfg["smoothing"] != model_cfg["smoothing"]
            or cfg["missing"] != 2 or cfg["primary"] != "drift"):
        raise ValueError("unsupported configuration")
    if not check:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
    started = perf_counter()
    result = {"config": cfg, "methods": list(ORDER), "nav": list(NAV), "planner": verify_paths(),
              "erasure_ceiling": missing_limit(), "groups": {},
              "state_bytes": {"edge_ranks": 8, "identifier": 3, "mask": 3, "bayes_fp64": 192}}
    timings = {}
    for first in (0, 6):
        key = "".join(map(str, range(first, first+4)))
        labels, bank, meta = inputs(model_cfg, first)
        cases = fixture(cfg, labels, first)
        trials = []
        for (voice, optical), seed in zip(bank, meta["seeds"], strict=True):
            data = trial(cases, (voice, optical), cfg["length"])
            trials.append(data)
            print(key, seed, "all schedules", flush=True)
        arrays = {**cases, **{k: np.stack([row[k] for row in trials]) for k in trials[0]}}
        arrays["nav"], unique = navigation(cfg, arrays)
        if not check:
            timings[key] = benchmark(cfg, cases, bank[0], arrays)
        row = summarize(cfg, arrays)
        result["groups"][key] = {**row, "distinct_paths_simulated": unique, "population": meta,
                                "archive_sha256": save(output/(key+".npz"), arrays, check)}
        print(key, "drift", {k: round(s["delivery"]["mean"], 4) for k, s in
                            row["schedules"]["drift"]["summary"].items()}, flush=True)
    for k in ("gain", "state"):
        result[k+"_gate"] = all(row[k] for row in result["groups"].values())
    if check:
        if read(output/"receipt.json") != result:
            raise ArithmeticError("courier results changed")
    else:
        write(output/"receipt.json", result)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-started,
            "timings": timings, "boundary": "Seed 211, drift, 512 missions. Sensor scores prepared. "
            "Preparation measures shared word tables and emission calculation. Policy measurements "
            "include state updates and route readout, no movement. Ordinal includes recording mask "
            "and strength traces. Both also checks the enumerative code. Navigation excludes setup."})
    print("gain", result["gain_gate"], "state", result["state_gate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
