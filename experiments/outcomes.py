"""Train, package and evaluate the frozen handwritten instruction experiment offline."""
import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import os
import uuid
import numpy as np
import torch
from axiom.auditing import hash_file
from axiom.auditing.probes import certificate
from axiom.learning.glyph import centroid_logits, centroids, softmax
from axiom.learning.outcomes import fit
from axiom.quantisation.glyph import encode, decode, export, inspect
from axiom.runtime import ROOT
from benchmarks.handwriting import metrics, name, summarize
from datasets.handwriting import HASHES, digest, evaluation, supervision
from experiments.evidence import provenance, read, space, write

SOURCES = ["configs/outcomes.json", "research/OUTCOME_PROTOCOL.md", "datasets/handwriting.py",
           "axiom/compiler/__init__.py", "axiom/compiler/marginal.py", "axiom/compiler/probes.py",
           "axiom/learning/glyph.py", "axiom/learning/outcomes.py", "axiom/auditing/probes.py",
           "axiom/quantisation/__init__.py", "axiom/quantisation/glyph.py", "benchmarks/handwriting.py",
           "experiments/evidence.py", "experiments/outcomes.py"]


def configuration(profile):
    config = read(ROOT / "configs/outcomes.json")
    if profile == "smoke":
        config.update(seeds=config["seeds"][:1], test_cases=32, queries=[32], alphabets=[[0, 1, 2, 3]])
        config["training"]["steps"] = 5
    elif profile == "pilot":
        config.update(seeds=config["seeds"][:5], queries=[128])
    elif profile != "full":
        raise ValueError("unknown profile")
    return config


def score(probabilities, test):
    scores, predictions = metrics(probabilities, test)
    return {"scores": scores, "prediction_sha256": predictions}


def run_seed(folder, config, seed, tests):
    runs, weights = [], {}
    for alphabet, budget, policy in product(config["alphabets"], config["queries"], config["policies"]):
        examples, info = supervision(alphabet, seed, budget, policy)
        key = name(alphabet, budget, policy)
        model, training = fit(examples, seed, config["training"])
        test = tests[tuple(alphabet)]
        centres = centroids(examples)
        arrays = [model.w1, model.b1, model.w2, model.b2]
        for suffix, array in zip(("w1", "b1", "w2", "b2"), arrays, strict=True):
            weights[f"{key}-{suffix}"] = array
        result = {"id": key, "policy": policy, "alphabet": alphabet, "queries": budget,
                  "feedback": info, "training": training, "fp32_sha256": digest(*arrays),
                  "neural": score(model.probabilities(test[0]), test),
                  "centroid": score(softmax(centroid_logits(centres, test[0])), test)}
        plan = config["export"]
        if key == name(plan["alphabet"], plan["queries"], plan["condition"]):
            result["precisions"] = {}
            for bits in (2, 4, 8):
                raw = encode(model, bits)
                packed = decode(raw)
                result["precisions"][f"int{bits}"] = {"decoder_bytes": len(raw),
                                                     **score(packed.probabilities(test[0]), test)}
            if seed == plan["seed"]:
                result["package"] = export(folder / "AXIOM-GLYPH", model, plan["bits"])
        runs.append(result)
    checkpoint = folder / "weights.npz"
    np.savez_compressed(checkpoint, **weights)
    write(folder / "runs.json", {"seed": seed, "runs": runs, "checkpoint_sha256": hash_file(checkpoint)},
          compact=True)
    (folder / "runs.sha256").write_text(hash_file(folder / "runs.json"), encoding="ascii")


def completed(folder, seed):
    result = read(folder / "runs.json")
    if (result["seed"] != seed or hash_file(folder / "runs.json") != (folder / "runs.sha256").read_text()
            or hash_file(folder / "weights.npz") != result["checkpoint_sha256"]):
        raise ValueError(f"invalid seed evidence for {seed}")
    for row in result["runs"]:
        if "package" in row and inspect(folder / "AXIOM-GLYPH") != row["package"]:
            raise ValueError("package changed")
    return result


def run(output, profile, resume=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    config = configuration(profile)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    elif (output / "receipt.json").exists():
        raise ValueError("campaign complete, choose a fresh directory")
    space(output)
    tests = {tuple(a): evaluation(a, config["lengths"], config["test_cases"], config["test_seed"])
             for a in config["alphabets"]}
    test_hashes = {"".join(map(str, a)): {str(k): g.sha256 for k, g in groups.items()}
                   for a, (_, _, groups) in tests.items()}
    meta = provenance(SOURCES)
    header = {"protocol": config["protocol"], "profile": profile, "config": config, "environment": meta,
              "torch": str(torch.__version__), "data_sha256": HASHES, "test_sha256": test_hashes}
    probe_audit = certificate()
    if resume:
        original = read(output / "plan.json")
        # Later documentation commits are safe, source and machine identities must match.
        header["environment"]["revision"] = original["environment"]["revision"]
        if header != original or read(output / "probes.json") != probe_audit:
            raise ValueError("changed experiment plan, environment or code")
    else:
        write(output / "plan.json", header)
        write(output / "probes.json", probe_audit)
    records = []
    hashes = {file: hash_file(output / file) for file in ("plan.json", "probes.json")}
    for n, seed in enumerate(config["seeds"], 1):
        space(output)
        folder = output / f"seed-{seed}"
        if not folder.exists():
            partial = output / f".partial-{seed}-{uuid.uuid4().hex[:8]}"
            partial.mkdir()
            run_seed(partial, config, seed, tests)
            os.rename(partial, folder)
        records.append(completed(folder, seed))
        hashes[f"seed-{seed}/runs.json"] = hash_file(folder / "runs.json")
        print(f"Checked {n}/{len(config['seeds'])} seeds in {perf_counter()-start:.1f}s", flush=True)
    stats = summarize(records, config)
    summary = {"protocol": config["protocol"], "profile": profile, "files_sha256": hashes,
               "training_seconds": sum(r["training"]["seconds"] for e in records for r in e["runs"]),
               "fits": sum(len(e["runs"]) for e in records),
               "last_invocation_seconds": perf_counter()-start, "resumed": resume, **stats}
    write(output / "receipt.json", summary)
    print("Paired difference", summary["primary_difference"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", choices=("smoke", "pilot", "full"), default="smoke")
    parser.add_argument("--resume", action="store_true", help="validate and reuse completed seeds")
    args = parser.parse_args()
    run(args.output, args.profile, args.resume)


if __name__ == "__main__":
    main()
