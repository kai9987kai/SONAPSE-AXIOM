"""Bounded label-free evaluation of the rate-adaptive AXC1 filter."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.marginal import execute_top1
from axiom.memory.contexts import SensorBank
from axiom.router.switching import FilterResult, conditionals, path_penalty, switch
from axiom.runtime import ROOT
from axiom.runtime.switching import build, NativeSwitch
from datasets import CODE, PERM
from datasets.handwriting import digest
from experiments.evidence import contrast, provenance, read, space, stats, write

CONFIG = ROOT / "configs/switching.json"
BANK = ROOT / "reports/context-bank-v1"
METRICS = ("accuracy", "after_switch", "first_eight", "nll", "context_accuracy",
           "mean_rate", "evidence_cost")
NAMES = ("slow", "fast", "memoryless", "static", "adaptive", "privileged")


def sample(cfg, seed, rep, regime, noise):
    # The two extra orientations must match the stored calibration bank.
    centres = [CODE, .2 * CODE + .8 * CODE[:, PERM]]
    for i in (2, 3):
        gen = np.random.default_rng([813767, seed, i])
        q, r = np.linalg.qr(gen.normal(size=(16, 16)))
        centres.append(CODE @ (q*np.sign(r.diagonal())))
    length = cfg["length"]
    gen = np.random.default_rng([cfg["stream_seed"], seed, rep, cfg["regimes"].index(regime)])
    rate = np.full(length, cfg["block_reset"])
    if regime == "alternating":
        rate[(np.arange(length)//cfg["regime_length"] + rep) % 2 == 1] = 1.
    elif regime == "independent":
        rate.fill(1.)
    elif regime == "no_repeat":
        rate.fill(4/3)
    elif regime != "blocks":
        raise ValueError("unknown schedule")
    states = np.empty(length, dtype=int)
    states[0] = gen.integers(4)
    for i in range(1, length):
        if regime == "no_repeat":
            states[i] = (states[i-1] + gen.integers(1, 4)) % 4
        else:
            states[i] = gen.integers(4) if gen.random() < rate[i] else states[i-1]
    ops = gen.integers(4, size=(length, 2))
    values = gen.integers(8, size=(length, 3))
    clean = np.array(centres)[states[:, None], ops]
    observations = clean * gen.uniform(.55, 1.45, clean.shape) + gen.normal(0, noise, clean.shape)
    return observations, values, states, execute_top1(ops, values), rate


def known_rate(e, rate):
    """Privileged access to the transition law, including the off-model exclusion task."""
    p = np.full(e.shape[1], 1/e.shape[1])
    contexts, costs = np.empty_like(e), np.empty(len(e))
    for i, (obs, h) in enumerate(zip(e, rate)):
        prior = (1-p)/(len(p)-1) if h > 1 else (1-h)*p + h/len(p)
        z = obs @ prior
        contexts[i] = p = prior * obs / z
        costs[i] = np.log(z)
    return FilterResult(p[None], contexts, rate[:, None], costs)


def evaluate(cfg, seed, rep, bank, regime, noise, native):
    x, v, labels, y, rate = sample(cfg, seed, rep, regime, noise)
    n = len(x)
    switches = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    windows = np.arange(n) % cfg["regime_length"] < 8 if regime == "alternating" else np.arange(n) < 8
    t = perf_counter()
    e, components = conditionals(bank, x, v)
    timings = {"evidence_and_conditionals_us": (perf_counter()-t)*1e6/n}
    h = cfg["hazards"]
    outputs = {}
    trace = {"input_sha256": digest(x, v, labels, y, rate), "switches": len(switches), "scores": {}}
    for name, rates, share in [("slow", h[:1], 0), ("fast", h[1:2], 0), ("memoryless", h[2:], 0),
                               ("static", h, 0), ("adaptive", h, cfg["share"]), ("privileged", None, None)]:
        t = perf_counter()
        result = switch(e, rates, share) if rates else known_rate(e, rate)
        timings[name+"_filter_us"] = (perf_counter()-t)*1e6/n
        t = perf_counter()
        answers = (result.contexts[:, :, None] * components).sum(axis=1)
        timings[name+"_mix_us"] = (perf_counter()-t)*1e6/n
        actions = answers.argmax(1)
        outputs[name] = actions
        correct = actions == y
        estimated = result.hazards @ rates if rates else rate
        trace["scores"][name] = {
            "accuracy": float(correct.mean()), "after_switch": float(correct[switches].mean()),
            "first_eight": float(correct[windows].mean()),
            "nll": float(-np.log(answers[np.arange(n), y].clip(1e-300)).mean()),
            "context_accuracy": float((result.contexts.argmax(1) == labels).mean()),
            "mean_rate": float(estimated.mean()), "evidence_cost": float(-result.log_evidence.sum()),
            "actions_sha256": digest(actions.astype("u1"), result.contexts.argmax(1).astype("u1"))}
        if name == "adaptive" and native is not None:
            t = perf_counter()
            other = native(e, rates, share)
            timings["c99_filter_us"] = (perf_counter()-t)*1e6/n
            err = max(float(np.max(abs(getattr(result, key)-getattr(other, key)))) for key in vars(result))
            act = (other.contexts[:, :, None]*components).sum(axis=1).argmax(1)
            mismatches = int((act != actions).sum())
            timings.update(c99_mismatch=mismatches, c99_max_error=err)
            if err > 1e-10 or mismatches:
                raise ArithmeticError("C99 switching disagreement")
        if name == "adaptive" and regime == "alternating":
            trace["mean_by_regime"] = {"blocks": float(estimated[rate < 1].mean()),
                                       "independent": float(estimated[rate == 1].mean())}
    loss = [trace["scores"][name]["evidence_cost"] for name in NAMES]
    trace["excess_over_best_supported_fixed"] = loss[4] - min(loss[:3])
    if (trace["excess_over_best_supported_fixed"] > path_penalty(n, 0, len(h), cfg["share"]) + 1e-8
            or loss[3] - min(loss[:3]) > np.log(len(h)) + 1e-8):
        raise ArithmeticError("posterior mixture bound violated")
    actions = np.stack([labels, y, *(outputs[name] for name in NAMES)]).astype("u1")
    return trace, timings, actions


def aggregate(rows):
    summary = {}
    for key in rows[0]["experiments"]:
        group = [r["experiments"][key] for r in rows]
        means = {name: {m: [float(np.mean([t["scores"][name][m] for t in tasks])) for tasks in group]
                        for m in METRICS} for name in NAMES}
        data = {name: {m: stats(x) for m, x in vals.items()} for name, vals in means.items()}
        data["contrasts"] = {name: {m: contrast(means["adaptive"][m], means[name][m]) for m in METRICS}
                             for name in NAMES if name != "adaptive"}
        summary[key] = data
    return summary


def run(output, check=False, cc=None):
    cfg = read(CONFIG)
    if check:
        saved = read(output / "receipt.json")
        if saved["config"] != cfg:
            raise ValueError("protocol drift")
    else:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    native = None
    if cc:
        if check:
            raise ValueError("use a fresh destination for the C99 build")
        lib = output / ("switch.dll" if sys.platform == "win32" else "switch.so")
        native = NativeSwitch(build(cc, lib))
    samples = BANK / "snapshots.npz"
    source = read(BANK / "receipt.json")
    if hash_file(samples) != source["snapshots_sha256"]:
        raise ValueError("unexpected AXC1 calibration")
    timings, arrays, rows = [], {}, []
    start = perf_counter()
    with np.load(samples, allow_pickle=False) as snapshots:
        for row in source["records"]:
            seed = row["seed"]
            bank = SensorBank.restore(snapshots[str(seed)+"-credit"].tobytes())
            conditions = {}
            for regime in cfg["regimes"]:
                for noise in cfg["noise"]:
                    k = f"{regime}-{noise}"
                    conditions[k] = []
                    for r in range(cfg["replicates"]):
                        result, costs, actions = evaluate(cfg, seed, r, bank, regime, noise, native)
                        conditions[k].append(result)
                        arrays[f"{seed}-{k}-{r}"] = actions
                        timings.append(costs)
            rows.append({"seed": seed, "experiments": conditions})
            print(f"Checked switching bank {seed}", flush=True)
    summary = aggregate(rows)
    blocks = summary[f"blocks-{cfg['primary_noise']}"]["contrasts"]
    independent = summary[f"independent-{cfg['primary_noise']}"]["contrasts"]
    criteria = {"independent_ok": independent["memoryless"]["accuracy"]["ci95"][0] > -cfg["margin"],
                "blocks_better": blocks["memoryless"]["accuracy"]["ci95"][0] > 0,
                "blocks_ok": blocks["slow"]["accuracy"]["ci95"][0] > -cfg["margin"]}
    receipt = {"protocol": cfg["protocol"], "config": cfg, "bank_sha256": hash_file(samples),
               "cases": len(arrays)*cfg["length"], "seeds": rows, "summary": summary, "criteria": criteria,
               "action_rows": ["context", "answer", *NAMES], "max_regret_fixed":
               path_penalty(cfg["length"], 0, len(cfg["hazards"]), cfg["share"])}
    actions = output / "actions.npz"
    if check:
        if hash_file(actions) != saved["actions_sha256"]:
            raise ValueError("action archive changed")
        with np.load(actions, allow_pickle=False) as source:
            if set(arrays) != set(source) or any(not np.array_equal(v, source[k]) for k,v in arrays.items()):
                raise ValueError("action replay mismatch")
        receipt["actions_sha256"] = saved["actions_sha256"]
        if receipt != saved:
            raise ValueError("switching replay mismatch")
    else:
        np.savez_compressed(actions, **arrays)
        receipt["actions_sha256"] = hash_file(actions)
        runtime = {"seconds": perf_counter()-start, "timings": timings,
                   "source": provenance(["configs/switching.json", "research/SWITCHING_PROTOCOL.md",
                       "axiom/memory/contexts.py", "axiom/router/switching.py", "axiom/runtime/switching.py",
                       "native/c99/switch.c", "experiments/switching.py", "experiments/evidence.py"]),
                   "median_us": {k: float(np.median([v[k] for v in timings]))
                                 for k in timings[0] if k.endswith("_us")}}
        if native:
            runtime.update(library=lib.name, bytes=os.stat(lib).st_size, sha256=hash_file(lib),
                           mismatches=sum(t["c99_mismatch"] for t in timings),
                           max_error=max(t["c99_max_error"] for t in timings))
        write(output/"receipt.json", receipt, compact=True)
        write(output/"runtime.json", runtime, compact=True)
    print(criteria)
    for k, v in summary.items():
        print(k, {name: round(v[name]["accuracy"]["mean"]*100, 3) for name in NAMES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cc")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.output, args.check, args.cc)
