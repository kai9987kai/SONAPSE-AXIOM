"""Trace every disagreement in depot returns between the packed bank and waiting.

The HTML recordings are retrospective examples from the original deployment
study. Only Python and NumPy are required to regenerate them from the sensor
inputs. A normal check reads the results without creating any files.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from scripts.route_report import RAW, OUT, LABELS, ROOT, digest, read, check
from scripts.route_stream import produce


def exceptions():
    raw = read(RAW/"receipt.json")
    rows = []
    for group, report in sorted(raw["neural"].items()):
        digits, schedule = group.split("-")
        for index, (name, metadata) in enumerate(sorted(report["shards"].items())):
            check(name == f"{group}-{index:02d}.npz" and digest(RAW/name) == metadata["sha256"], name)
            with np.load(RAW/name, allow_pickle=False) as z:
                metrics, pred, wanted = z["metrics"], z["decisions"][:, 0], z["truth"]
            bank, wait = metrics[:, LABELS.index("bank")], metrics[:, LABELS.index("wait")]
            for i in np.flatnonzero((bank[:, 0] == 0) | (wait[:, 0] == 0)).tolist():
                pos = 1024*index+i
                rows.append({"digits": digits, "schedule": schedule, "trip": pos+1,
                             "stream": pos//128+1, "position": pos%128+1,
                             "prediction": int(pred[i]), "reference": int(wanted[i]), "right": bool(pred[i] == wanted[i]),
                             "bank": bank[i].tolist(), "wait": wait[i].tolist()})
    check(len(rows) == 9, "timeout count")
    return rows


def samples():
    misses = exceptions()
    scores = read(OUT/"receipt.json")
    selected = [("0123", "drift", 1, 49)] + [
        (r["digits"], r["schedule"], r["stream"], r["position"]) for r in misses if r["bank"][0] != r["wait"][0]
    ]
    check(len(selected) == 3, "different example selection")
    examples, files = [], {}
    for digits, schedule, stream, trip in selected:
        data, meta = produce(digits, stream, trip, schedule)
        current = meta["open_trip"]
        name = f"SONAPSE-AXIOM-trip-{current}.html"
        files[name] = data["replay.html"]
        i = trip-1
        order = int(data[schedule+".predictions"].splitlines()[i].split()[0])
        paths = data[schedule+".routes"].decode("ascii").splitlines()[i*8:i*8+8]
        examples.append({"digits": digits, "schedule": schedule, "stream": stream, "position": trip,
                         "trip": current, "prediction": order, "reference": meta["reference_orders"][i],
                         "stream_prediction_changes": meta["different_predictions"],
                         "byte_count": len(files[name]), "file": name, "sha256": sha256(files[name]).hexdigest(),
                         "metrics": {k: list(map(int, line.split()[2:10])) for k, line in zip(LABELS, paths, strict=True)}})
    for arm in ("wait", "bank"):
        result = [g["arms"][arm] for g in scores["groups"].values()]
        check(sum(r[arm][0] == 0 for r in misses) == 81920-sum(r["returned"] for r in result), "return count")
        check(sum(r[arm][0] == 0 and r["right"] for r in misses) ==
              sum(g["correct"] for g in scores["groups"].values())-sum(r["delivered"] for r in result),
              "right order missed")
    manifest = {"format": "axiom-deployment-streams-v1", "seed": 211, "examples": examples,
                "metrics": read(RAW/"receipt.json")["fields"], "bank_or_wait_timeout": misses,
                "scorer_sha256": digest(OUT/"receipt.json"), "generator_sha256": digest(Path(__file__)),
                "renderer_sha256": digest(ROOT/"scripts/route_stream.py"),
                "scope": "The original highlight and both bank versus wait return disagreements. Retrospective "
                         "diagnostics from the deployment data. Each page replays both wiring schedules."}
    files["route-streams.json"] = (json.dumps(manifest, indent=2, sort_keys=True)+"\n").encode()
    return files


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT/"exports")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = samples()
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=True)
        if any((args.output/name).exists() for name in result):
            raise FileExistsError("supply a new location")
    for name, buf in result.items():
        if args.check:
            check((args.output/name).read_bytes() == buf, name)
        else:
            with (args.output/name).open("xb") as fh:
                fh.write(buf)
        print(name, len(buf), sha256(buf).hexdigest())
