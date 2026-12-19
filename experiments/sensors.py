"""Ablate the source vote, then calibrate new sensor domains using terminal answers."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.marginal import execute_top1
from axiom.compiler.probes import catalogue, compatible
from axiom.learning import Decoder
from axiom.memory.contexts import SensorBank, labelled, from_answers
from axiom.quantisation import load as load_axm
from axiom.router import Router
from datasets import CODE, load, digest
from datasets.handwriting import digest as array_digest
from experiments.evidence import provenance, read, write, stats, contrast


def arrays(tasks):
    return tuple(np.stack([getattr(t, field) for t in tasks])
                 for field in ("sensor", "values", "symbols", "answer"))


def rotation(seed, domain):
    rng = np.random.default_rng([813767, seed, domain])
    q, r = np.linalg.qr(rng.normal(size=(16, 16)))
    code = CODE @ (q * np.sign(r.diagonal()))
    y = rng.permutation(np.tile(np.arange(4), 16))
    ops = rng.integers(4, size=(512, 4))
    values = rng.integers(8, size=(512, 5))
    def sample(labels):
        s = code[labels]
        return (s * rng.uniform(0.55, 1.45, s.shape) + rng.normal(0, 0.85, size=s.shape)).astype(np.float32)
    return (sample(y), y), (sample(ops), values, ops, execute_top1(ops, values))


def answer_support(sensors, labels, seed, domain, policy):
    # The v1 support is class-cycled. Randomisation prevents the order itself giving labels.
    rng = np.random.default_rng([36733, seed, domain])
    order = rng.permutation(len(labels)).reshape(-1, 2)
    cat = catalogue()
    ids = rng.choice(cat.indices(policy), len(order))
    probes = cat.operands[ids]
    y = execute_top1(labels[order], probes)
    return sensors[order], compatible(probes[:, None], y[:, None]), array_digest(order, probes, y)


def evaluate(output, task, context):
    _, _, symbols, answer = task
    return {"answers": float((output.answers == answer).mean()),
            "symbols": float((output.symbols == symbols).mean()),
            "context": float((output.contexts.argmax(1) == context).mean()),
            "prediction_sha256": array_digest(output.answers, output.symbols)}


def legacy(folder, seed, support, shifted, familiar, historical):
    decoder = Decoder.load(folder / "decoder.npz")
    baselines = {}
    for variant in ("A10", "A3-M"):
        route = Router(decoder, "A10") if variant == "A10" else Router(variant="A3")
        route.enabled.add("memory")
        for t in support:
            route.observe(t.sensor[0], t.symbols[0])
        for key, tasks in (("shift", shifted), ("familiar_after", familiar)):
            decisions = [route.run(t.sensor, t.values) for t in tasks]
            predictions = np.array([d.answer for d in decisions])
            result = float((predictions == [t.answer for t in tasks]).mean())
            if key == "shift":
                old = next(r for r in historical["rows"] if r["variant"] == variant and r["seed"] == seed
                           and r["split"] == "shift")
                if result != old["accuracy"]:
                    raise ValueError(f"legacy result no longer reproducible for {variant}")
            baselines[f"{variant}-{key}"] = result
        if variant == "A3-M":
            # Reuse the same actual retained memory, with precisely the source vote removed.
            s, x, _, y = arrays(shifted)
            means = np.stack([route.memory.semantic[i] for i in range(4)])
            baselines["same32-no-source"] = float((execute_top1((s @ means.T).argmax(2), x) == y).mean())
    return baselines


def block(root, config, historical, seed, shifted, familiar):
    folder = root / f"seed-{seed}"
    support = load("support", config["support"], seed)
    expected = next(t for t in historical["training"] if t["seed"] == seed)
    if (digest(support) != expected["support_sha256"]
            or hash_file(folder / "decoder.npz") != expected["checkpoint_hashes"]["decoder.npz"]
            or hash_file(folder / "axiom-nano/decoder.axm") != expected["package_hashes"]["decoder.axm"]):
        raise ValueError("source package or support drift")
    decoder = load_axm(folder / "axiom-nano/decoder.axm")
    row = {"seed": seed, "legacy": legacy(folder, seed, support, shifted, familiar, historical),
           "support_sha256": digest(support), "conditions": {}}
    s, _, labels, _ = arrays(support)
    studies = [((s[:, 0], labels[:, 0]), arrays(shifted))] + [rotation(seed, i) for i in (2, 3)]
    tasks = [arrays(familiar)] + [item[1] for item in studies]
    row["rotation_hashes"] = [array_digest(*support, *test) for support, test in studies[1:]]
    s, x, _, y = tasks[1]
    means = labelled(*studies[0][0])
    row["legacy"]["all64-no-source"] = float((execute_top1((s @ means.T).argmax(2), x) == y).mean())
    snapshots = {}
    for policy in ("labels", "random", "credit", "guaranteed"):
        memory = SensorBank()
        receipt = {"trace": {}, "stages": []}
        for stage, ((sensor, label), _) in enumerate(studies, 1):
            if policy == "labels":
                vectors = labelled(sensor, label)
            else:
                pairs, allowed, transcript = answer_support(sensor, label, seed, stage, policy)
                receipt["trace"][str(stage)] = transcript
                vectors = from_answers(pairs, allowed)
            memory.append(vectors)
            receipt["stages"].append({str(i): evaluate(memory.infer(*tasks[i][:2], source_decoder=decoder),
                                                      tasks[i], i) for i in range(stage+1)})
        payload = memory.snapshot()
        snapshots[f"{seed}-{policy}"] = np.frombuffer(payload, dtype="u1")
        restored = SensorBank.restore(payload)
        receipt["snapshot_bytes"] = len(payload)
        receipt["active_prototype_bytes"] = memory.directions.nbytes
        receipt["controls"] = {}
        for i, task in enumerate(tasks):
            results = {}
            for method, args in (("software", {}), ("known_context", {"context": i}),
                                 ("hybrid", {"source_decoder": decoder})):
                output = restored.infer(*task[:2], **args)
                results[method] = evaluate(output, task, i)
            receipt["controls"][str(i)] = results
        row["conditions"][policy] = receipt
    return row, snapshots


def summarize(rows):
    out = {"legacy": {name: stats([r["legacy"][name] for r in rows]) for name in rows[0]["legacy"]}}
    def legacy_values(key):
        return [r["legacy"][key] for r in rows]
    out["remove_source"] = contrast(legacy_values("same32-no-source"), legacy_values("A3-M-shift"))
    for policy in rows[0]["conditions"]:
        data = [r["conditions"][policy] for r in rows]
        first = [v["stages"][0]["1"]["answers"] for v in data]
        final = [v["stages"][-1]["1"]["answers"] for v in data]
        out[policy] = {
            "old_shift_before_rotations": stats(first),
            "shift_change_after_rotations": contrast(final, first),
            "shift_minus_A10": contrast(first, legacy_values("A10-shift")),
            "shift_minus_software_64": contrast(first, legacy_values("all64-no-source")),
            "restored": {str(i): {method: {metric: stats([
                r["controls"][str(i)][method][metric] for r in data])
                for metric in ("answers", "symbols", "context")}
                for method in ("software", "hybrid", "known_context")} for i in range(4)}}
    return out


def run(root, output, check=False):
    started = perf_counter()
    historical = read(root / "receipt.json")
    cfg = historical["config"]
    if historical["profile"] != "full" or cfg["support"] != 64:
        raise ValueError("requires the original full protocol")
    if not check:
        output.mkdir(parents=True, exist_ok=False)
    tasks = [load(split, cfg["eval"]) for split in ("shift", "composition")]
    for split, group in zip(("shift", "composition"), tasks):
        if digest(group) != historical["dataset"]["evaluation_hashes"][split]:
            raise ValueError("frozen evaluation data changed")
    records, snapshots = [], {}
    for seed in cfg["seeds"]:
        row, banks = block(root, cfg, historical, seed, *tasks)
        records.append(row)
        snapshots.update(banks)
        print("Replayed and calibrated", seed, flush=True)
    path = output / "snapshots.npz"
    if check:
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(snapshots) or any(not np.array_equal(saved[k], v)
                                                         for k, v in snapshots.items()):
                raise ValueError("sensor bank mismatch")
    else:
        np.savez_compressed(path, **snapshots)
    result = {"protocol": "axiom-sensor-bank-v1", "legacy_sha256": hash_file(root / "receipt.json"),
              "snapshots_sha256": hash_file(path), "calibration": {"labelled_bits": 128,
              "answer_bits": 96, "observations": 64, "em_rounds": 6, "concentration": 12},
              "records": records, "summary": summarize(records)}
    if check:
        if result != read(output / "receipt.json"):
            raise ValueError("sensor replay mismatch")
    else:
        write(output / "receipt.json", result)
        write(output / "runtime.json", {"seconds": perf_counter()-started,
              "source": provenance(["experiments/sensors.py", "axiom/memory/contexts.py",
                                    "axiom/compiler/marginal.py", "axiom/compiler/probes.py",
                                    "axiom/router/__init__.py", "datasets/__init__.py", "experiments/evidence.py"])})
    print(json.dumps({k: v["mean"] for k,v in result["summary"]["legacy"].items()}))
    for policy in records[0]["conditions"]:
        print(policy, result["summary"][policy]["old_shift_before_rotations"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("reports/full"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.root, args.output, args.check)
