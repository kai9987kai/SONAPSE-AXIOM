"""Fresh matched episodes across two visual vocabularies, including corrupted answers."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from axiom.auditing import hash_file
from axiom.compiler.active import IDS, menu, select_small
from axiom.compiler.marginal import execute_top1
from axiom.compiler.probes import catalogue
from axiom.quantisation.glyph import encode, decode
from axiom.router.calibration import response_update
from axiom.router.mapping import MappingMemory, deployment_posterior
from axiom.runtime import ROOT
from datasets.handwriting import digest
from experiments.evidence import contrast, provenance, read, stats, write, space
from experiments.glyph_native import archived_model
from experiments.remap import episodes, conditional_answers, scores, FIELDS

SCENARIOS = {"clean": (False, 0.0), "corrupted": (True, 0.0), "modelled": (True, 0.1)}


def choose(memory, pair, policy, random, step):
    if policy == "random":
        return random[:, step]
    if policy == "fixed":
        return np.full(len(pair), 225)
    if policy == "cycle":
        return np.full(len(pair), IDS[step % 4])
    if policy.startswith("short_"):
        return select_small(pair, memory.weights, policy=policy.split("_", 1)[1])
    return memory.select(pair, policy)


def block(model, data, cfg):
    images, calibration, queries, values, random, context, oracle_ops, ops, target, info = data
    p = deployment_posterior(model.probabilities(images), cfg["uniform_mix"])
    digits = p[queries]
    by_rule = conditional_answers(digits, values)
    n, horizon = random.shape
    noise = np.random.default_rng([cfg["seed"], 79])
    corrupt = noise.random(random.shape) < 0.1
    offset = np.where(corrupt, noise.integers(1, 8, size=random.shape), 0)
    info.update(corruptions=int(corrupt.sum()), offset_sha256=digest(offset))
    log, measured = {}, {}
    oracle = MappingMemory(n, np.eye(24)[context])
    log["known"] = scores(oracle, digits, values, by_rule, context, ops, target)
    # Prepare both design tables before timing the search. Planning excludes the oracle.
    full = catalogue()
    if not np.array_equal(menu(), full.answers[IDS]):
        raise ValueError("wrong small-table answers")
    for mode, (add_noise, assumed) in SCENARIOS.items():
        memories = {k: MappingMemory(n) for k in cfg["policies"]}
        traces = {k: [] for k in cfg["policies"]}
        contradictions = {k: 0 for k in cfg["policies"]}
        ordering = list(memories)
        for step in range(horizon+1):
            pair = p[calibration[:, min(step, horizon-1)]]
            for policy in ordering:
                key = mode+"-"+policy
                memory = memories[policy]
                if step in cfg["queries"]:
                    log[key+f"-{step}"] = scores(memory, digits, values, by_rule, context, ops, target)
                if step == horizon:
                    continue
                if step == 0:
                    measured[key] = {"plan_us": [], "update_us": []}
                    choose(memory, pair, policy, random, step)
                t0 = perf_counter()
                ids = choose(memory, pair, policy, random, step)
                measured[key]["plan_us"].append((perf_counter()-t0)*1e6/n)
                # The oracle and the scoring labels are external to choose() and response_update().
                y = execute_top1(oracle_ops[:, step], full.operands[ids])
                if add_noise:
                    y = (y+offset[:, step]) % 8
                t1 = perf_counter()
                if policy.startswith("short_"):
                    tables = menu()[(ids[:, None] == IDS).argmax(axis=1)]
                else:
                    tables = full.answers[ids]
                impossible = ~(tables == y[:, None]).any(axis=1)
                contradictions[policy] += int(impossible.sum())
                if impossible.any() and not add_noise:
                    raise ValueError("clean simulation returned an impossible response")
                memories[policy] = response_update(memory, pair, tables, y, assumed,
                                                   skip_impossible=add_noise and not assumed)
                measured[key]["update_us"].append((perf_counter()-t1)*1e6/n)
                traces[policy].append(np.stack((ids, y, impossible), axis=1))
            ordering = ordering[1:]+ordering[:1]
        for policy in ordering:
            log["transcript-"+mode+"-"+policy] = np.stack(traces[policy], axis=1).astype("<u2")
        info[mode+"_impossible_replies"] = contradictions
    return log, measured


def summarize(logs, cfg):
    means = {key: np.array([r[key].mean(axis=0) for r in logs]) for key in logs[0]
             if not key.startswith("transcript")}
    conditions = {key: {field: stats(m[:, i]) for i, field in enumerate(FIELDS)} for key, m in means.items()}
    comparisons = {}
    for scenario in SCENARIOS:
        for left, right in (("information", "fixed"), ("information", "random"),
                            ("short_information", "information"), ("short_information", "cycle"),
                            ("short_count", "information")):
            for q in cfg["queries"][1:]:
                a, b = [means[f"{scenario}-{policy}-{q}"] for policy in (left, right)]
                comparisons[f"{scenario}-{left}-minus-{right}-{q}"] = {
                    field: contrast(a[:, j], b[:, j]) for j, field in enumerate(FIELDS)}
    for policy in cfg["policies"]:
        for q in cfg["queries"][1:]:
            a, b = [means[f"{s}-{policy}-{q}"] for s in ("modelled", "corrupted")]
            comparisons[f"noise-update-{policy}-{q}"] = {
                field: contrast(a[:, j], b[:, j]) for j, field in enumerate(FIELDS)}
    bounded = comparisons["clean-short_information-minus-information-2"]["joint"]["ci95"]
    return {"scores": conditions, "paired": comparisons,
            "compact_lower_bound_passed": bool(bounded[0] > -cfg["noninferiority_margin"])}


def run(campaign, output, check=False):
    started = perf_counter()
    cfg = read(ROOT / "configs/transfer.json")
    plan = read(campaign / "plan.json")["config"]
    campaign_summary = read(campaign / "receipt.json")
    if campaign_summary["profile"] != "full" or plan != read(ROOT / "configs/outcomes.json"):
        raise ValueError("requires the full frozen visual campaign")
    if not check:
        output.mkdir(parents=True, exist_ok=False)
        space(output)
    report = {"protocol": cfg["protocol"], "campaign_sha256": hash_file(campaign / "receipt.json"),
              "config": cfg, "fields": list(FIELDS), "alphabets": {}}
    times = {}
    for abc in plan["alphabets"]:
        name = "".join(map(str, abc))
        histories, metadata, blocks = [], [], {}
        times[name] = []
        for seed in plan["seeds"]:
            folder = campaign / f"seed-{seed}"
            if hash_file(folder / "runs.json") != campaign_summary["files_sha256"][f"seed-{seed}/runs.json"]:
                raise ValueError("unregistered run")
            decoder = archived_model(folder, {**plan["export"], "alphabet": abc})
            raw = encode(decoder, 8)
            settings = {**cfg, "seed": cfg["stream_offset"] + 10000*abc[0]+seed}
            data = episodes(settings, abc)
            log, timing = block(decode(raw), data, settings)
            metadata.append({**data[-1], "seed": seed, "episode_seed": settings["seed"],
                             "model_digest": digest(np.frombuffer(raw, dtype=np.uint8))})
            histories.append(log)
            times[name].append(timing)
            blocks.update({f"{seed}-{key}": v for key, v in log.items()})
            print("Verified block", name, seed, flush=True)
        path = output / (name + ".npz")
        if check:
            with np.load(path, allow_pickle=False) as f:
                if set(f.files) != set(blocks) or any(not np.array_equal(f[k], v) for k, v in blocks.items()):
                    raise ValueError("transfer replay mismatch")
        else:
            np.savez_compressed(path, **blocks)
        report["alphabets"][name] = {"blocks": metadata, "archive_sha256": hash_file(path),
                                     **summarize(histories, cfg)}
    report["noninferior"] = all(r["compact_lower_bound_passed"] for r in report["alphabets"].values())
    if check:
        if read(output / "receipt.json") != report:
            raise ValueError("transfer summary mismatch")
    else:
        write(output / "receipt.json", report)
        write(output / "runtime.json", {"seconds": perf_counter()-started, "timings": times,
              "source": provenance(["experiments/transfer.py", "configs/transfer.json", "experiments/remap.py",
                                    "axiom/compiler/active.py", "axiom/router/mapping.py", "experiments/evidence.py",
                                    "axiom/router/calibration.py", "research/TRANSFER_PROTOCOL.md"])}, compact=True)
    print(json.dumps({name: {k: v["joint"]["mean"] for k, v in r["scores"].items()
                             if k.endswith("-2") or k=="known"}
                      for name, r in report["alphabets"].items()}), flush=True)
    print("Compact search passed the prespecified 1 pp check:", report["noninferior"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("reports/outcomes-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.campaign, args.output, args.check)
