"""Rebuild transcripts, restore all neural models and recompute paired results offline."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from axiom.auditing import hash_file
from axiom.auditing.probes import certificate
from axiom.compiler.marginal import transitions
from axiom.learning.glyph import Glyph, centroid_logits, centroids, softmax
from axiom.quantisation.glyph import inspect, encode, decode
from axiom.runtime import ROOT
from benchmarks.handwriting import metrics, name, summarize
from datasets.handwriting import HASHES, evaluation, supervision, digest
from experiments.evidence import read, write


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def compare(p, test, saved):
    scores, predictions = metrics(p, test)
    require(predictions == saved["prediction_sha256"], "action or symbol mismatch")
    require(scores.keys() == saved["scores"].keys() and all(
        np.isclose(scores[k], saved["scores"][k], atol=1e-6, rtol=0) for k in scores), "metric mismatch")


def verify(folder, retrain=False):
    start = perf_counter()
    plan = read(folder / "plan.json")
    report = read(folder / "receipt.json")
    cfg = plan["config"]
    require(report["protocol"] == cfg["protocol"] == "axiom-outcomes-v1", "unknown protocol")
    require(plan["profile"] == report["profile"] and plan["data_sha256"] == HASHES, "data mismatch")
    if plan["profile"] == "full":
        require(read(ROOT / "configs/outcomes.json") == cfg, "full campaign changed")
    require(read(folder / "probes.json") == certificate(), "probe certificate mismatch")
    require(np.array_equal(transitions("circuit"), transitions("software")), "transition mismatch")
    require(set(report["files_sha256"]) == {"plan.json", "probes.json"} |
            {f"seed-{seed}/runs.json" for seed in cfg["seeds"]}, "unknown evidence file")
    for path, value in report["files_sha256"].items():
        require(hash_file(folder / path) == value, f"changed evidence at {path}")
    tests = {tuple(a): evaluation(a, cfg["lengths"], cfg["test_cases"], cfg["test_seed"])
             for a in cfg["alphabets"]}
    for alphabet, (_, _, groups) in tests.items():
        key = "".join(map(str, alphabet))
        require(plan["test_sha256"][key] == {str(k): v.sha256 for k, v in groups.items()},
                "frozen test mismatch")
    if retrain:
        import torch
        from axiom.learning.outcomes import fit
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    verified, records = 0, []
    release = cfg["export"]
    deployment = name(release["alphabet"], release["queries"], release["condition"])
    retrained = []
    for seed in cfg["seeds"]:
        path = folder / f"seed-{seed}"
        record = read(path / "runs.json")
        require(record["seed"] == seed and hash_file(path / "weights.npz") == record["checkpoint_sha256"],
                "checkpoint changed")
        require(hash_file(path / "runs.json") == (path / "runs.sha256").read_text(), "seed digest mismatch")
        treatments = list(product(cfg["alphabets"], cfg["queries"], cfg["policies"]))
        require(len(record["runs"]) == len(treatments), "missing runs")
        with np.load(path / "weights.npz", allow_pickle=False) as tensors:
            require(len(tensors.files) == len(treatments)*4, "unexpected tensor count")
            for (abc, n, policy), row in zip(treatments, record["runs"], strict=True):
                key = name(abc, n, policy)
                require((row["alphabet"], row["queries"], row["policy"], row["id"]) == (abc, n, policy, key),
                        "mislabeled trial")
                example, info = supervision(abc, seed, n, policy)
                require(row["feedback"] == info, "transcript mismatch")
                test = tests[tuple(abc)]
                weights = [tensors[key + "-" + s] for s in ("w1", "b1", "w2", "b2")]
                require(digest(*weights) == row["fp32_sha256"], "tensor mismatch")
                decoder = Glyph(*weights)
                compare(decoder.probabilities(test[0]), test, row["neural"])
                compare(softmax(centroid_logits(centroids(example), test[0])), test, row["centroid"])
                require(("precisions" in row) == (key == deployment), "wrong precision sweep")
                require(("package" in row) == (key == deployment and seed == release["seed"]), "wrong export")
                if key == deployment:
                    for bits in (2, 4, 8):
                        raw = encode(decoder, bits)
                        measure = row["precisions"][f"int{bits}"]
                        require(len(raw) == measure["decoder_bytes"], "packed size mismatch")
                        compare(decode(raw).probabilities(test[0]), test, measure)
                    if retrain:
                        fresh, _ = fit(example, seed, cfg["training"])
                        require(encode(fresh, 8) == encode(decoder, 8), "retraining changed INT8 bytes")
                        retrained.append(seed)
                    if seed == release["seed"]:
                        package = path / "AXIOM-GLYPH"
                        require(inspect(package) == row["package"], "package audit mismatch")
                        require((package / "glyph.axg").read_bytes() == encode(decoder, release["bits"]),
                                "incorrect exported weights")
                verified += 1
        records.append(record)
        print(f"Replayed {verified} fits", flush=True)
    summary = summarize(records, cfg)
    require(all(summary[key] == report[key] for key in summary), "paired summary mismatch")
    require(verified == report["fits"], "fit count mismatch")
    return {"protocol": "axiom-outcomes-replay-v1", "campaign_sha256": hash_file(folder / "receipt.json"),
            "verified_models": verified, "centroid_controls": verified, "seeds": cfg["seeds"],
            "retrained_int8": retrained, "replay_seconds": perf_counter()-start,
            "verifier_sha256": hash_file(Path(__file__)), "ok": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--retrain", action="store_true", help="retrain each preselected 512-query decoder")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    result = verify(args.folder, args.retrain)
    if args.output:
        write(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
