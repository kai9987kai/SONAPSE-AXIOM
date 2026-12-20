"""Produce compact CSV tables from the two read-only study archives."""
import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from scripts.check_gate_scores import digest, read, require

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]/"reports"


def tables():
    rates = StringIO()
    differences = StringIO()
    raw, paired = [csv.writer(f, lineterminator="\n") for f in (rates, differences)]
    raw.writerow(["study", "digits", "schedule", "method", "state_bytes", "seed", "trips", "correct_orders",
                  "deliveries", "order_percent", "delivery_percent"])
    paired.writerow(["study", "digits", "schedule", "primary", "reference", "metric", "primary_percent",
                     "reference_percent", "mean_diff_pp", "lower95_pp", "upper95_pp", "model_sd_pp",
                     "stream_sd_pp", "model_dz", "stream_dz", "model_wins", "model_ties", "model_losses"])
    fits = read(REPORTS/"learn-exchange-v1/receipt.json")["fits"]
    for study, folder, primary in (("EX1", "exchange-v1", "rank"), ("EXG1", "exg-test-v1", "constrained")):
        root = REPORTS/folder
        source = read(root/"receipt.json")
        first = study == "EX1"
        methods = source["methods"]
        state = source["persistent_bytes" if first else "state_bytes"]
        for key, group in source["groups"].items():
            path = root/(key+".npz")
            require(digest(path) == group["archive_sha256"], "study archive")
            models = group["models_sha256"] if first else [m["sensor_sha256"] for m in group["models"]]
            require(models == [r["models"][key] for r in fits], "seed linkage")
            with np.load(path, allow_pickle=False) as f:
                truth = f["truth"]
                arrived = f["navigation"][:, 0].astype(bool) if first else f["returns"][0]
                predictions = f["orders"]
            for j, schedule in enumerate(source["config"]["schedule"]):
                row = group["schedules"][schedule]
                effects = row["paired_effects" if first else "contrasts"]
                right = predictions[:, j] == truth
                delivered = right & arrived
                count = len(truth)
                for i, method in enumerate(methods):
                    label = key[0]+"-"+key[-1]+" digits"
                    for seed, hit, yes in zip(fits, right[:, i].sum(1), delivered[:, i].sum(1), strict=True):
                        raw.writerow([study, label, schedule, method, state[method], seed["seed"], count, hit, yes,
                                      f"{100*hit/count:.8f}", f"{100*yes/count:.8f}"])
                    if method == primary:
                        continue
                    for metric, values in (("order", right), ("delivery", delivered)):
                        name = {"order": "orders", "delivery": "delivered"}[metric] if first else metric
                        entry = effects[name][primary+"_minus_"+method]
                        control = values[:, i].mean()
                        main = values[:, methods.index(primary)].mean()
                        seed, stream = entry["models"], entry["streams"]
                        require(abs(main-control-entry["mean"]) < 1e-12, "paired effect")
                        dz = "paired_dz" if first else "dz"
                        each = (main, control, entry["mean"], *entry["working_ci95"], seed["sd"], stream["sd"])
                        paired.writerow([study, label, schedule, primary, method, metric,
                                         *(f"{100*x:.8f}" for x in each), seed[dz], stream[dz],
                                         seed["wins"], seed["ties"], seed["losses"]])
    return {"exchange-seeds.csv": rates.getvalue().encode("ascii"),
            "exchange-comparisons.csv": differences.getvalue().encode("ascii")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, data in tables().items():
        path = HERE/name
        if args.check:
            require(path.read_bytes() == data, name)
        else:
            with path.open("xb") as out:
                out.write(data)
        print(name, len(data.splitlines())-1, "rows", digest(path))
