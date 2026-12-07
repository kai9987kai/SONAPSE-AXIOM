"""Train and compare models on paired, frozen synthetic problems."""
import argparse
from collections import defaultdict
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
import numpy as np
import torch

from axiom.auditing import exhaust, hash_file, verify_package
from axiom.compiler import SYMBOLS, reference
from axiom.learning import Decoder
from axiom.learning.train import (baseline_bytes, decoder_from, features, load_baseline, predictor,
                                  save_checkpoint, sensors, size, token_network, train)
from axiom.quantisation import encode, decode
from axiom.router import Router
from axiom.runtime import ROOT, Native, build_native, export, native_name
from datasets import load, digest, VERSION
from environments import episode

BASELINES = {"A0": "mlp", "A1": "gru", "A2": "transformer", "A5": "representation"}
ROUTES = ("A3", "A4", "A6", "A7", "A8", "A9", "A10", "A11", "A3-L", "A3-M")
SPLITS = ("in_domain", "composition", "long", "shift")


def write_json(file, value):
    file = Path(file)
    temp = file.with_suffix(file.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, file)


def stats(values):
    x = np.asarray(values, dtype=float)
    if len(x) == 1:
        return {"mean": float(x[0]), "sd": None, "ci95": None, "n": 1}
    sd = x.std(ddof=1)
    # Two-sided Student t, fixed profiles use n=5 and n=10.
    critical = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
                7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(len(x), 2.0)
    half = critical * sd / np.sqrt(len(x))
    return {"mean": float(x.mean()), "sd": float(sd),
            "ci95": [float(x.mean() - half), float(x.mean() + half)], "n": len(x)}


def inference_proxy(model):
    """MAC-like weight touches per full padded task, excluding nonlinearities/normalization."""
    if model.architecture == "mlp":
        return sum(x.weight.numel() for x in model.network if isinstance(x, torch.nn.Linear))
    if model.architecture == "gru":
        return 5 * (model.network.weight_ih_l0.numel() + model.network.weight_hh_l0.numel()) + model.out.weight.numel()
    if model.architecture == "transformer":
        h = model.project.out_features
        return 5 * (model.project.weight.numel() + 8 * h * h) + 2 * 25 * h + model.out.weight.numel()
    return 5 * (model.w1.numel() + model.w2.numel()) + sum(
        x.weight.numel() for x in model.network if isinstance(x, torch.nn.Linear))


def measure_ml(model, tasks):
    x, _ = features(tasks)
    with torch.inference_mode():
        model(x[:1])
        start = perf_counter()
        prediction = [int(model(row[None]).argmax()) for row in x]
        seconds = perf_counter() - start
    return metrics(tasks, prediction, seconds, inference_proxy(model))


def metrics(tasks, prediction, seconds, work):
    good = np.asarray(prediction) == np.asarray([t.answer for t in tasks])
    failures = [{"target_ops": t.operations, "operands": t.values, "expected": t.answer, "actual": p}
                for t, p, ok in zip(tasks, prediction, good) if not ok][:3]
    return {"accuracy": float(good.mean()), "correct": int(good.sum()), "n": len(tasks),
            "single_task_ms": 1000 * seconds / len(tasks), "work_proxy_per_task": work,
            "first_failures": failures}


def make_route(name, decoder, quant, topology="modular"):
    if name == "A3-M":
        route = Router(variant="A3", topology=topology)
        route.enabled |= {"memory"}
        return route
    return Router(quant if name == "A11" else decoder, name, topology=topology)


def measure_route(name, decoder, quant, tasks, support, topology="modular"):
    route = make_route(name, decoder, quant, topology)
    if support:
        for t in support:
            route.observe(t.sensor[0], t.symbols[0])
    route.run(tasks[0].sensor, tasks[0].values)
    start = perf_counter()
    decisions = [route.run(t.sensor, t.values) for t in tasks]
    seconds = perf_counter() - start
    result = metrics(tasks, [d.answer for d in decisions], seconds,
                     float(np.mean([d.work for d in decisions])))
    result["symbol_accuracy"] = float(np.mean([a == b for t, d in zip(tasks, decisions)
                                               for a, b in zip(t.operations, d.operations)]))
    result["memory"] = route.memory.stats()
    return result


def paired(rows, left, right, split, family="parameter"):
    runs = defaultdict(dict)
    for row in rows:
        if row["split"] == split and row["family"] in (family, "shared"):
            runs[row["seed"]][row["variant"]] = row["accuracy"]
    values = [d[left] - d[right] for d in runs.values() if left in d and right in d]
    summary = stats(values)
    sd = summary["sd"]
    return {"left": left, "right": right, "split": split, "family": family,
            "difference": summary, "paired_dz": summary["mean"] / sd if sd else None,
            "seed_differences": values}


def disk_trial(package, native, sensor):
    from experiments.mechanisms import mmap_trial
    return mmap_trial(package, native, sensor)


def native_checks(native, package, tasks):
    sensors_flat = np.concatenate([t.sensor for t in tasks])
    comparison = []
    direct = np.memmap(package, dtype=np.uint8, mode="r")
    expanded = decode(direct)
    for bits, scale in product((2, 4, 8), ("row", "matrix")):
        raw = encode(expanded, bits, scale)
        python = decode(raw)(sensors_flat)
        c99 = native.scores(raw, sensors_flat)
        comparison.append({"bits": bits, "scale": scale, "observations": len(python),
                           "argmax_mismatches": int(np.count_nonzero(python.argmax(1) != c99.argmax(1))),
                           "max_absolute_logit_error": float(np.max(np.abs(python-c99)))})
    operators = 0
    for i, op in enumerate(SYMBOLS):
        for a, b in product(range(8), repeat=2):
            if native.lib.axiom_reference(i, a, b) != reference((op,), (a, b)):
                raise RuntimeError("native operator parity failed")
            operators += 1
    if any(x["argmax_mismatches"] or x["max_absolute_logit_error"] > 1e-4 for x in comparison):
        raise RuntimeError("native perception parity failed")
    observations = [t for t in tasks]
    class NativeDecoder:
        b1, b2, parameters = expanded.b1, expanded.b2, expanded.parameters
        def __call__(self, observation):
            return native.scores(direct, observation[None])[0]
    r1 = Router(expanded, "A11")
    r2 = Router(NativeDecoder(), "A11")
    action_mismatches = sum((a.operations, a.answer) != (b.operations, b.answer)
                            for a, b in ((r1.run(t.sensor, t.values), r2.run(t.sensor, t.values))
                                         for t in observations))
    if action_mismatches:
        raise RuntimeError("hybrid action parity failed")
    return {"decoders": comparison, "exact_operator_cases": operators,
            "end_to_end_tasks": len(observations), "action_mismatches": action_mismatches,
            "scope": "C99 decoder substituted into Python routing and verified graph execution"}


def run(profile, output, compiler=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads((ROOT / "configs" / (profile + ".json")).read_text())
    try:
        version = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        revision = version.stdout.strip() if version.returncode == 0 else None
    except OSError:
        revision = None
    source = {}
    for tree in ("axiom", "benchmarks", "experiments", "datasets", "environments", "configs", "native"):
        for file in (ROOT / tree).rglob("*"):
            if file.suffix in (".py", ".json", ".c") and "__pycache__" not in file.parts:
                source[file.relative_to(ROOT).as_posix()] = hash_file(file)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("experiment directory already contains evidence; use a distinct --output")
    output.mkdir(parents=True, exist_ok=True)
    native = None
    if compiler:
        native_path = build_native(compiler, output / "runtime" / native_name())
        native = Native(native_path)
    tests = {key: load(key, config["eval"]) for key in SPLITS}
    validation = load("validation", config["eval"])
    rows, ledger, grids, precision, topology_rows = [], [], [], [], []
    main_package = None
    for i, seed in enumerate(config["seeds"]):
        torch.manual_seed(seed)
        out = output / f"seed-{seed}"
        out.mkdir()
        corpus = load("train", config["train"], seed)
        support = load("support", config["support"], seed)
        token_data = sensors(corpus)
        teacher, teacher_log = train(token_network(32), token_data, config["epochs"], seed)
        torch.manual_seed(seed + 2000)
        student, student_log = train(token_network(12), token_data, config["epochs"], seed, teacher)
        torch.manual_seed(seed + 2000)
        direct, direct_log = train(token_network(12), token_data, config["epochs"], seed)
        for model, entry in ((teacher, teacher_log), (student, student_log), (direct, direct_log)):
            entry["estimated_training_mac_proxy"] = 3 * entry["samples"] * sum(
                layer.weight.numel() for layer in model if isinstance(layer, torch.nn.Linear))
        student_log["teacher_forward_mac_proxy"] = len(token_data[0]) * (16 * 32 + 32 * 4)
        # Validation is used only for reporting, without selecting the release model.
        vx, vy = sensors(validation)
        with torch.inference_mode():
            kd = {name: float((model(vx).argmax(1) == vy).float().mean())
                  for name, model in (("teacher", teacher), ("distilled", student), ("direct", direct))}
        decoder = decoder_from(student)
        decoder.save(out / "decoder.npz")
        save_checkpoint(teacher, out / "teacher.pt")
        save_checkpoint(student, out / "student.pt")
        save_checkpoint(direct, out / "direct.pt")
        package = out / "axiom-nano"
        package_bytes = export(package, decoder)
        if not verify_package(package)["ok"]:
            raise RuntimeError("release integrity check failed")
        if i == 0:
            main_package = package / "decoder.axm"
        quant = decode((package / "decoder.axm").read_bytes())
        for name, scale in product((2, 4, 8, 16, 32), ("row", "matrix")):
            if name > 8 and scale != "row":
                continue
            if name <= 8:
                raw = encode(decoder, name, scale)
                probe, weight_bytes = decode(raw), len(raw)
            else:
                dtype = np.float16 if name == 16 else np.float32
                probe = Decoder(*(a.astype(dtype).astype(np.float32) for a in vars(decoder).values()))
                weight_bytes = decoder.parameters * (name // 8)
            evaluation = measure_route("A6", probe, quant, tests["composition"], [])
            precision.append({"seed": seed, "bits": name, "scale": scale,
                              "decoder_bytes": weight_bytes, "composition": evaluation["accuracy"]})
        ledger.append({"seed": seed, "teacher": teacher_log, "student": student_log, "direct": direct_log,
                       "validation_symbol_accuracy": kd, "train_sha256": digest(corpus),
                       "support_sha256": digest(support), "package_bytes": package_bytes,
                       "decoder_parameters": decoder.parameters,
                       "checkpoint_hashes": {f.name: hash_file(f) for f in out.iterdir() if f.is_file()},
                       "package_hashes": {f.name: hash_file(f) for f in package.iterdir() if f.is_file()}})
        train_data = features(corpus)
        for family, cap in (("parameter", 1800), ("near_hybrid", decoder.parameters), ("storage", package_bytes)):
            for name, architecture in BASELINES.items():
                if family == "near_hybrid" and name == "A5":
                    continue
                torch.manual_seed(seed)
                model = predictor(architecture, cap, decoder, storage=family == "storage")
                model, log = train(model, train_data, config["epochs"], seed)
                model_path = out / f"{family}-{name}.pt"
                save_checkpoint(model, model_path)
                log["estimated_training_mac_proxy"] = 3 * inference_proxy(model) * log["samples"]
                log["checkpoint_sha256"] = hash_file(model_path)
                deploy_path = model_path.with_suffix(".axb")
                raw = baseline_bytes(model)
                deploy_path.write_bytes(raw)
                log["inference_asset_bytes"] = len(raw)
                log["deployment_sha256"] = hash_file(deploy_path)
                log["budget_cap"] = cap
                log["total_parameters"] = size(model) + (decoder.parameters if name == "A5" else 0)
                ledger[-1].setdefault("baselines", {})[family + "-" + name] = log
                restored = load_baseline(raw)
                with torch.inference_mode():
                    if not torch.equal(restored(train_data[0][:8]), model(train_data[0][:8])):
                        raise RuntimeError("baseline export parity failed")
                for split, tasks in tests.items():
                    rows.append({"seed": seed, "variant": name, "family": family, "split": split,
                                 **measure_ml(model, tasks)})
        for name in ROUTES:
            for split, tasks in tests.items():
                rows.append({"seed": seed, "variant": name, "family": "shared", "split": split,
                             **measure_route(name, decoder, quant, tasks, support if split == "shift" else [])})
        for typ in ("modular", "random", "degree_matched"):
            result = measure_route("A7", decoder, quant, tests["composition"], [], typ)
            topology_rows.append({"seed": seed, "topology": typ, "accuracy": result["accuracy"]})
        for name, memory in (("A3", True), ("A6", True), ("A10", True), ("A11", True), ("A10", False)):
            route = make_route(name, decoder, quant)
            for level in (7, 11):
                results = [episode(route, 80000 + seed * 100 + j, level, 0.95, True, memory)
                           for j in range(config["grid_episodes"])]
                grids.append({"seed": seed, "variant": name, "map_memory": memory, "size": level,
                              "episode_seeds": [80000 + seed * 100 + j for j in range(len(results))],
                              "episodes": results})
        write_json(out / "progress.json", {"seed": seed, "complete": True})
        print(f"seed {seed} complete, AXIOM-NANO required assets: {package_bytes} bytes", flush=True)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["family"], row["variant"], row["split"])].append(row["accuracy"])
    comparisons = [paired(rows, left, right, split, family)
                   for left, right, split, family in [
                       ("A6", "A0", "composition", "parameter"), ("A6", "A0", "composition", "storage"),
                       ("A6", "A0", "composition", "near_hybrid"),
                       ("A6", "A3-L", "composition", "parameter"), ("A7", "A6", "composition", "parameter"),
                       ("A8", "A7", "shift", "parameter"), ("A9", "A8", "shift", "parameter"),
                       ("A10", "A9", "shift", "parameter"), ("A11", "A10", "composition", "parameter"),
                       ("A10", "A3-M", "shift", "parameter")]]
    result = {
        "protocol": "axiom-bounded-hybrid-v1", "profile": profile, "config": config,
        "git_commit": revision,
        "source_sha256": source, "hardware": {"platform": platform.platform(), "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(), "threads": torch.get_num_threads(), "torch": torch.__version__,
        "python": platform.python_version(), "numpy": np.__version__},
        "dataset": {"version": VERSION, "evaluation_hashes": {k: digest(v) for k, v in tests.items()},
                    "validation_hash": digest(validation)},
        "training": ledger, "rows": rows, "grid": grids, "precision": precision, "topology": topology_rows,
        "summaries": [{"family": f, "variant": n, "split": s, **stats(v)}
                      for (f, n, s), v in groups.items()],
        "paired_contrasts": comparisons, "compiler": exhaust(),
        "native": native_checks(native, main_package, tests["composition"]) if native else None,
        "runtime_bytes": native_path.stat().st_size if native else None,
        "runtime_sha256": hash_file(native_path) if native else None,
        "disk": disk_trial(main_package, native, tests["composition"][0].sensor[0]) if native else None}
    write_json(output / "receipt.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "pilot", "full"), default="smoke")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc")
    args = parser.parse_args(argv)
    run(args.profile, args.output, args.cc)


if __name__ == "__main__":
    main()
