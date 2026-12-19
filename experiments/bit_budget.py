"""Check whether one extra reply bit transfers to uncertain visual recognition."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation.glyph import decode, encode
from axiom.router.mapping import deployment_posterior, MappingMemory
from axiom.router.precision import observe, plan, STRATEGIES
from axiom.runtime import ROOT
from datasets.handwriting import digest
from experiments.evidence import read, write, space, contrast, stats, provenance
from experiments.glyph_native import archived_model
from experiments.remap import conditional_answers, episodes, scores, FIELDS

CONFIG = ROOT / "configs/bit-budget.json"
CAMPAIGN = ROOT / "reports/outcomes-v1"
COLUMNS = [*FIELDS, "bits"]


def answer(ops, action):
    # Software simulator. Operator labels never enter the learner or query plan.
    y, b, c = action.operands.T
    for f, right in zip(ops.T, (b, c)):
        y = np.choose(f, [(y + right) % (1 << action.width), y ^ right,
                          np.minimum(y, right), np.maximum(y, right)])
    return y


def block(decoder, data, cfg):
    images, support, tests, x, random, truth, oracle, ops, targets, _ = data
    n, length = random.shape
    p = deployment_posterior(decoder.probabilities(images), cfg["uniform_mix"])
    obs, digits = p[support], p[tests]
    mixture = conditional_answers(digits, x)
    log = {}

    def record(key, memory, cost):
        values = scores(memory, digits, x, mixture, truth, ops, targets)
        log[key] = np.column_stack((values, cost))
    record("known", MappingMemory(n, np.eye(24)[truth]), np.zeros(n))
    for name in cfg["policies"]:
        memory, spent, transcript = MappingMemory(n), np.zeros(n), []
        for step in range(length):
            pair = obs[:, step]
            action = plan(memory, pair, step, name, random[:, step])
            y = answer(oracle[:, step], action)
            memory = observe(memory, pair, action, y)
            transcript.append(np.column_stack((action.width, action.operands, y)))
            spent += action.width
            if step+1 in cfg["queries"]:
                record(f"{name}-{step+1}", memory, spent)
        log["trace-"+name] = np.stack(transcript, axis=1).astype("u1")
    return log


def summarize(blocks, cfg):
    data = {k: np.array([b[k].mean(axis=0) for b in blocks]) for k in blocks[0] if not k.startswith("trace-")}
    means = {k: {label: stats(col) for label, col in zip(COLUMNS, a.T)} for k, a in data.items()}
    paired = {}
    for q in cfg["queries"]:
        for name in cfg["policies"]:
            if name == "one_extra":
                continue
            a, b = data[f"one_extra-{q}"], data[f"{name}-{q}"]
            paired[f"{name}-{q}"] = {key: contrast(x, y) for key, x, y in zip(COLUMNS, a.T, b.T)}
    return {"scores": means, "one_extra_minus": paired,
            "primary": bool(paired["wide-2"]["joint"]["ci95"][0] > -cfg["noninferiority_margin"]),
            "first_assignment": bool(paired["three-1"]["mapping"]["ci95"][0] > 0)}


def run(output, check=False):
    start = perf_counter()
    cfg = read(CONFIG)
    source, training = read(CAMPAIGN/"receipt.json"), read(CAMPAIGN/"plan.json")["config"]
    if (training != read(ROOT/"configs/outcomes.json") or source["profile"] != "full"
            or set(cfg["policies"]) != set(STRATEGIES)):
        raise ValueError("expected full outcome archive and all strategies")
    if not check:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    total = 0
    report = {"config": cfg, "protocol": cfg["protocol"], "columns": COLUMNS,
              "trace_columns": ["width", "a", "b", "c", "reply"], "groups": {},
              "source_sha256": hash_file(CAMPAIGN/"receipt.json")}
    for alphabet in training["alphabets"]:
        group = "".join(map(str, alphabet))
        histories, arrays, metadata = [], {}, []
        for seed in training["seeds"]:
            folder = CAMPAIGN / f"seed-{seed}"
            if hash_file(folder/"runs.json") != source["files_sha256"][f"seed-{seed}/runs.json"]:
                raise ValueError("training record changed")
            raw = encode(archived_model(folder, {**training["export"], "alphabet": alphabet}), 8)
            key = cfg["stream_offset"] + 10000*alphabet[0] + seed
            data = episodes({**cfg, "seed": key}, alphabet)
            result = block(decode(raw), data, cfg)
            total += data[-1]["episodes"]
            histories.append(result)
            metadata.append({"model_seed": seed, "episode_seed": key, **data[-1],
                             "model_digest": digest(np.frombuffer(raw, "u1"))})
            arrays.update({f"{seed}-{k}": v for k, v in result.items()})
        archive = output / (group+".npz")
        if check:
            with np.load(archive, allow_pickle=False) as actual:
                if set(actual.files) != set(arrays) or any(not np.array_equal(actual[k], v) for k,v in arrays.items()):
                    raise ValueError("transcript or prediction replay mismatch")
        else:
            np.savez_compressed(archive, **arrays)
        summary = summarize(histories, cfg)
        report["groups"][group] = {"archive_sha256": hash_file(archive), "blocks": metadata, **summary}
        print(group, "two-reply accuracy", {p: round(summary["scores"][p+"-2"]["joint"]["mean"], 5)
                                           for p in STRATEGIES}, "gate", summary["primary"], flush=True)
    report["episodes"] = total
    if check:
        if report != read(output/"receipt.json"):
            raise ValueError("bit budget receipt changed")
    else:
        write(output/"receipt.json", report, compact=True)
        write(output/"runtime.json", {"seconds": perf_counter()-start, "source": provenance([
            "configs/bit-budget.json", "research/BIT_BUDGET_PROTOCOL.md", "axiom/compiler/width.py",
            "axiom/compiler/active.py", "axiom/router/precision.py", "axiom/router/mapping.py",
            "axiom/router/calibration.py", "experiments/bit_budget.py", "experiments/remap.py",
            "experiments/glyph_native.py", "experiments/evidence.py"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.output, args.check)
