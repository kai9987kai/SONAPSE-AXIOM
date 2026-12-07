"""Compare the hybrid against end-to-end baselines under a training operation proxy."""
import argparse
import json
import math
from pathlib import Path
import torch

from axiom.learning.train import features, predictor, train
from benchmarks.run import inference_proxy, measure_ml, stats
from datasets import digest, load


def run(pilot):
    receipt = json.loads((pilot / "receipt.json").read_text(encoding="utf-8"))
    epochs = receipt["config"]["epochs"]
    train_count = receipt["config"]["train"]
    tests = {name: load(name, receipt["config"]["eval"])
             for name in ("composition", "long", "shift")}
    rows = []
    for item in receipt["training"]:
        seed = item["seed"]
        hybrid_cost = (item["teacher"]["estimated_training_mac_proxy"]
                       + item["student"]["estimated_training_mac_proxy"]
                       + item["student"]["teacher_forward_mac_proxy"])
        for style in ("mlp", "gru", "transformer"):
            torch.manual_seed(seed)
            model = predictor(style, 1800)
            cost_per_case = 3 * inference_proxy(model)
            allowed = hybrid_cost // cost_per_case
            passes = max(1, math.ceil(allowed / train_count))
            if passes > 64:
                raise ValueError("matched schedule exceeds 64 epochs")
            examples = allowed // passes
            cases = load("train", examples, seed)
            model, evidence = train(model, features(cases), passes, seed)
            for split, test in tests.items():
                baseline = measure_ml(model, test)
                hybrid = next(row for row in receipt["rows"] if row["seed"] == seed
                              and row["split"] == split and row["variant"] == "A6")
                rows.append({"seed": seed, "architecture": style, "split": split,
                             "budget_proxy": hybrid_cost, "spent_proxy": evidence["samples"] * cost_per_case,
                             "epochs": passes, "unique_training_observations": examples,
                             "training_sha256": digest(cases), "training_seconds": evidence["seconds"],
                             "baseline": baseline, "hybrid_accuracy": hybrid["accuracy"]})
    comparisons = []
    for architecture in ("mlp", "gru", "transformer"):
        for split in tests:
            matched = [r for r in rows if r["architecture"] == architecture and r["split"] == split]
            diff = [r["hybrid_accuracy"]-r["baseline"]["accuracy"] for r in matched]
            comparisons.append({"architecture": architecture, "split": split, "paired_difference": stats(diff)})
    return {"scope": "estimated training MAC-like work; teacher training and teacher forward pass charged",
            "architecture_parameter_ceiling": 1800, "reference": str(pilot),
            "source_schedule_epochs": epochs, "rows": rows, "contrasts": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("reports/pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = run(args.pilot)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    for row in result["contrasts"]:
        if row["split"] == "composition":
            print(f"{row['architecture']}: A6 paired difference {row['paired_difference']['mean']:.4f}")


if __name__ == "__main__":
    main()
