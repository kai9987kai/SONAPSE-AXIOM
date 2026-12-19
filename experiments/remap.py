"""A controlled 24-rule problem with separate feedback and scoring images."""
import argparse
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from axiom.auditing import hash_file
from axiom.auditing.mapping import mapping_certificate
from axiom.compiler.marginal import execute_distribution, execute_top1
from axiom.compiler.probes import catalogue
from axiom.quantisation.glyph import encode, decode
from axiom.router.mapping import INVERSE, MAPS, MappingMemory, deployment_posterior
from axiom.runtime import ROOT
from datasets.handwriting import digest, population
from experiments.evidence import contrast, provenance, read, space, stats, write
from experiments.glyph_native import archived_model

FIELDS = ("symbols", "program", "joint", "independent", "greedy", "mapping")


def episodes(config):
    a = [0, 1, 2, 3]
    images, labels, ids = population(a, train=False)
    rng = np.random.default_rng(config["seed"])
    # Deduplicate before partitioning. Split by image identity, without inspecting model output.
    rows = np.unique(images, axis=0, return_index=True)[1]
    order = rng.permutation(np.sort(rows))
    probes, scored = np.split(order, [len(order)//3])
    if set(map(bytes, images[probes])) & set(map(bytes, images[scored])):
        raise ValueError("calibration image leaked into a scored program")
    context = rng.permutation(np.tile(np.arange(24), config["repeats_per_mapping"]))
    n = len(context)
    draws, length = config["tasks_per_episode"], config["length"]
    calibration = np.array([rng.choice(probes, size=(max(config["queries"]), 2), replace=False)
                            for _ in range(n)])
    queries = np.array([rng.choice(scored, size=(draws, length), replace=False) for _ in range(n)])
    values = rng.integers(8, size=(n, draws, length+1))
    random = rng.integers(512, size=calibration.shape[:2])
    ops = MAPS[context[:, None, None], labels[queries]]
    target = execute_top1(ops.reshape(-1, length), values.reshape(-1, length+1)).reshape(n, draws)
    # The simulator, and only the simulator, sees these latent labels.
    oracle_ops = MAPS[context[:, None, None], labels[calibration]]
    evidence = {"episodes": n, "calibration_pool": len(probes), "scoring_pool": len(scored),
                "overlap": 0, "generator_sha256": digest(ids[calibration], ids[queries], values,
                                                       context, target, random, oracle_ops)}
    return images, calibration, queries, values, random, context, oracle_ops, ops, target, evidence


def conditional_answers(p, operands):
    """One distribution per candidate rule, sharing the same rule at every step."""
    n, tasks, length, _ = p.shape
    # [episode,task,length,rule,op] -> [episode,task,rule,length,op]
    by_rule = p[..., INVERSE].swapaxes(2, 3).reshape(-1, length, 4)
    flat = np.repeat(operands.reshape(-1, length+1), 24, axis=0)
    return execute_distribution(by_rule, flat).reshape(n, tasks, 24, 8)


def scores(memory, digits, values, by_rule, context, ops, target):
    # Ground truth is used only for scoring. No information flows into the memory.
    n, tasks, length, _ = digits.shape
    weights = memory.weights
    joint = (by_rule * weights[:, None, :, None]).sum(axis=2).argmax(axis=-1)
    mixed = digits @ memory.marginal_map()[:, None, :, :]
    software = execute_top1(mixed.argmax(axis=3).reshape(-1, length),
                            values.reshape(-1, length+1)).reshape(n, tasks)
    independent = execute_distribution(mixed.reshape(-1, length, 4),
                                       values.reshape(-1, length+1)).argmax(1).reshape(n, tasks)
    exact = mixed.argmax(axis=3) == ops
    return np.column_stack((exact.mean(axis=(1, 2)), exact.all(axis=2).mean(axis=1),
                            (joint == target).mean(axis=1), (independent == target).mean(axis=1),
                            (software == target).mean(axis=1), weights.argmax(axis=1) == context))


def simulate(model, data, config):
    images, calibration, queries, values, random, context, oracle_ops, ops, target, _ = data
    posterior = deployment_posterior(model.probabilities(images), config["uniform_mix"])
    digits = posterior[queries]
    by_rule = conditional_answers(digits, values)
    n, horizon = random.shape
    fixed = catalogue().index((3, 4, 1))
    records, times = {}, {}
    oracle = MappingMemory(n, np.eye(24)[context])
    records["known"] = scores(oracle, digits, values, by_rule, context, ops, target)
    for policy in config["policies"]:
        bank = MappingMemory(n)
        totals, log = 0.0, []
        for q in range(horizon+1):
            if q in config["queries"]:
                records[f"{policy}-{q}"] = scores(bank, digits, values, by_rule, context, ops, target)
            if q == horizon:
                break
            pair = posterior[calibration[:, q]]
            then = perf_counter()
            if policy == "random":
                ids = random[:, q]
            elif policy == "credit":
                ids = np.full(n, fixed)
            else:
                ids = bank.select(pair, policy)
            totals += perf_counter()-then
            answer = execute_top1(oracle_ops[:, q], catalogue().operands[ids])
            bank.observe(pair, ids, answer)
            log.append(np.column_stack((ids, answer)))
        times[policy] = totals*1e6/(n*horizon)
        records[f"transcript-{policy}"] = np.stack(log, axis=1).astype("<u2")
    return records, times


def aggregate(rows, config):
    results = {}
    for key in rows[0]:
        if not key.startswith("transcript"):
            data = np.stack([r[key] for r in rows])
            results[key] = {name: stats(data[:, :, j].mean(1)) for j, name in enumerate(FIELDS)}
    effects = {}
    for q in config["queries"]:
        for left, right in (("credit", "random"), ("information", "credit"), ("future", "credit")):
            a = np.stack([r[f"{left}-{q}"] for r in rows])
            b = np.stack([r[f"{right}-{q}"] for r in rows])
            values = {}
            for i, field in enumerate(FIELDS):
                item = contrast(a[:, :, i].mean(1), b[:, :, i].mean(1))
                episodic = (a[:, :, i]-b[:, :, i]).mean(axis=0)
                # Episode effects are descriptive. The schedule is balanced by construction.
                item.update(episode_mean=float(episodic.mean()), episode_sd=float(episodic.std(ddof=1)),
                            episode_wins=int((episodic>0).sum()), episode_losses=int((episodic<0).sum()))
                values[field] = item
            effects[f"{left}-minus-{right}-{q}"] = values
        for policy in config["policies"]:
            means = np.stack([r[f"{policy}-{q}"] for r in rows]).mean(axis=1)
            effects[f"joint-execution-{policy}-{q}"] = {
                control: contrast(means[:, 2], means[:, FIELDS.index(control)])
                for control in ("independent", "greedy")}
    return {"conditions": results, "effects": effects}


def run(campaign, output, check=False):
    start = perf_counter()
    plan = read(campaign / "plan.json")["config"]
    if read(campaign / "receipt.json")["profile"] != "full":
        raise ValueError("requires the locked full visual campaign")
    cfg = read(ROOT / "configs/remap.json")
    data = episodes(cfg)
    info = {"protocol": cfg["protocol"], "config": cfg, "seeds": plan["seeds"],
            "source_campaign_sha256": hash_file(campaign / "receipt.json"),
            "certificate": mapping_certificate(), "data": data[-1], "fields": FIELDS}
    if not check:
        output.mkdir(parents=True, exist_ok=False)
        space(output)
    rows, logs, timings = [], {}, []
    for seed in plan["seeds"]:
        glyph = archived_model(campaign / f"seed-{seed}", plan["export"])
        record, times = simulate(decode(encode(glyph, 8)), data, cfg)
        rows.append(record)
        timings.append(times)
        logs.update({f"{seed}-{k}": v for k, v in record.items()})
        print("Simulated", seed, flush=True)
    info.update(aggregate(rows, cfg))
    archive = output / "episodes.npz"
    if check:
        saved = read(output / "receipt.json")
        if any(saved.get(k) != v for k, v in json.loads(json.dumps(info)).items()):
            raise ValueError("remapping summary mismatch")
        if hash_file(archive) != saved["episodes_sha256"]:
            raise ValueError("episode archive changed")
        with np.load(archive, allow_pickle=False) as f:
            if set(logs) != set(f.files) or any(not np.array_equal(f[k], v) for k, v in logs.items()):
                raise ValueError("remapping replay mismatch")
        print("Verified all mapping transcripts and episodes.")
    else:
        np.savez_compressed(archive, **logs)
        info.update(episodes_sha256=hash_file(archive), planning_us_per_query=timings,
                    elapsed_seconds=perf_counter()-start, source=provenance([
                        "experiments/remap.py", "configs/remap.json", "axiom/router/mapping.py",
                        "axiom/auditing/mapping.py", "experiments/glyph_native.py", "experiments/evidence.py"]))
        write(output / "receipt.json", info)
    for key, values in info["conditions"].items():
        print(key, {k: round(v["mean"], 4) for k, v in values.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("reports/outcomes-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.campaign, args.output, args.check)
