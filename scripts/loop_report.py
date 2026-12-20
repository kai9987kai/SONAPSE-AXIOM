"""Recount loop study outcomes using NumPy and the Python standard library only."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT/"reports/loop-v1"
EXTRA = ROOT/"reports/loop-transfer-v1"
OLD = ROOT/"reports/exg-test-v1"
ARMS = ("local", "six", "four", "wait")
METRICS = ("returned", "ticks", "moves", "shortest", "collected", "walls", "trigger")
THRESHOLD = 2.039513446396408
DIGITS = ("0123", "6789")


def check(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def csv_bytes(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def load(folder, group):
    meta = read(folder/"receipt.json")
    check(meta["protocol"] == "axiom-loop-v1" and tuple(meta["arms"]) == ARMS and
          tuple(meta["fields"]) == METRICS, "archive schema")
    runtime = read(folder/"runtime.json")
    for name, recorded in runtime["source"]["source_sha256"].items():
        check(digest(ROOT/name) == recorded, name)
    rows, numbers, streams = [], [], []
    for i in range(32 if group == "fresh" else 20):
        name = f"{group}-{i:02d}.npz"
        path = folder/name
        check(meta["shards"][name] == {"bytes": path.stat().st_size, "sha256": digest(path)}, name)
        with np.load(path, allow_pickle=False) as d:
            cases, m, tape = (d[k] for k in ("cases", "metrics", "tape"))
        check(cases.shape == (1024, 7) and cases.dtype == "<u4", "case layout")
        check(m.shape == (1024, 4, 7) and m.dtype == "<u2", "metric layout")
        check(tape.shape == (1024, 4, 240) and tape.dtype == "uint8", "tape layout")
        returned, tick, moves, shortest, cargo, walls, trigger = m.transpose(2, 0, 1)
        limit = cases[:, 1:2]*12
        check(np.all((returned == 1) | ((returned == 0) & (tick == limit))), "terminal state")
        check(np.all((tick >= 1) & (tick <= limit) & (trigger <= tick)), "tick range")
        check(np.all(shortest == shortest[:, :1]) and
              np.all((returned == 0) | ((moves >= shortest) & (cargo == 4))), "shortest path")
        check(np.all(walls <= cases[:, 1:2]**2//5), "obstacles")
        active = np.arange(240) < tick[..., None]
        check(np.all(np.where(active, tape < 6, tape == 255)), "out of range action")
        check(np.array_equal((tape < 4).sum(-1), moves) and
              np.array_equal((tape == 5).sum(-1), cargo), "movement or collection count")
        ok = returned[:, 0] == 1
        check(np.all(trigger[ok, 1] == 0) and np.array_equal(tape[ok, 1], tape[ok, 0]) and
              np.array_equal(m[ok, 1], m[ok, 0]), "changed prior success")
        check(not trigger[:, (0, 3)].any(), "unexpected intervention")
        for j, length in [(1, 6), (2, 4)]:
            times = trigger[:, j]
            prefix = (np.arange(240) < times[:, None]) | (times[:, None] == 0)
            check(np.array_equal(tape[:, j][prefix], tape[:, 0][prefix]), "prefix differs")
            selected = np.flatnonzero(times)
            check(np.all(times[selected] >= length), "invalid activation")
            run = tape[selected[:, None], j, times[selected, None]+np.arange(-length, 0)]
            check(np.all(run < 4) and np.array_equal(run[:, 1:], run[:, :-1] ^ 2), "witness")
        rows.append(cases)
        numbers.append(m.astype(np.int32))
        streams.append(tape)
    return np.concatenate(rows), np.concatenate(numbers), np.concatenate(streams)


def verify_cases(rows):
    check(rows.shape == (32768, 7), "missing primary cases")
    m = rows.reshape(32, 16, 64, 7)
    for block, layouts in enumerate(m):
        for n, item in enumerate(layouts, 5):
            rng = np.random.default_rng([747163203, block, n])
            check(np.all(item[:, 0] == block) and np.all(item[:, 1] == n), "stratum")
            check(np.array_equal(item[:, 2], rng.integers(0, 4294967296, size=64, dtype="i8")) and
                  np.array_equal(item[:, 3:], rng.integers(0, 4, (64, 4), dtype="i8")), "frozen inputs")


def sample(x):
    values = np.asarray(x, dtype=np.float64)
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    return {"n": len(values), "mean": mean, "sd": sd, "dz": mean/sd if sd else None,
            "positive": int((values > 0).sum()), "negative": int((values < 0).sum()),
            "equal": int((values == 0).sum())}


def paired(diff):
    summary = sample(diff)
    check(summary["n"] == 32, "expected 32 paired blocks")
    half = THRESHOLD*summary["sd"]/np.sqrt(32)
    return {**summary, "ci95": [summary["mean"]-half, summary["mean"]+half]}


def tally(ix, success, ticks, moves, excess, events):
    base = success[ix, 0]
    for a, arm in enumerate(ARMS):
        ok = success[ix, a]
        yes = events[ix, a]
        yield {"arm": arm, "n": len(ok), "success": int(ok.sum()), "rate": float(ok.mean()),
               "wins": int((ok & ~base).sum()), "losses": int((base & ~ok).sum()),
               "events": int(yes.sum()), "events_on_original_success": int((yes & base).sum()),
               "recovered_after_event": int((ok & ~base & yes).sum()),
               "mean_ticks": float(ticks[ix, a].mean()), "mean_moves": float(moves[ix, a].mean()),
               "excess_moves_when_successful": float(excess[ix, a][ok].mean()) if ok.any() else None}


def primary(tables):
    cases, m, tape = load(PRIMARY, "fresh")
    verify_cases(cases)
    counts = {"missions": len(cases), "repeated_seeds": len(cases)-len(set(cases[:, 2])),
              "repeated_inputs": len(cases)-len(np.unique(cases[:, 1:], axis=0)),
              "total_actions": int(m[:, :, 1].sum()), "deadlines": {}}
    for factor in (4, 6, 12):
        budget = cases[:, 1:2].astype("i4") * factor
        ticks = np.minimum(m[:, :, 1], budget)
        success = (m[:, :, 0] == 1) & (m[:, :, 1] <= budget)
        movement = ((tape < 4) & (np.arange(240) < ticks[..., None])).sum(-1)
        events = (m[:, :, 6] > 0) & (m[:, :, 6] <= budget)
        reach = (success.reshape(32, -1, 4)).mean(1)
        view = (success, ticks, movement, movement-m[:, :, 3], events)
        row = {}
        for j, info in enumerate(tally(slice(None), *view)):
            name = info.pop("arm")
            row[name] = {**info, "difference_vs_local": paired(reach[:, j]-reach[:, 0])}
        for k in range(32):
            tables["blocks"].extend({"factor": factor, "block": k, **r}
                                    for r in tally(cases[:, 0] == k, *view))
        for n in range(5, 21):
            tables["grids"].extend({"factor": factor, "side": n, **r}
                                   for r in tally(cases[:, 1] == n, *view))
        counts["deadlines"][str(factor)] = row
    six = counts["deadlines"]["12"]["six"]
    counts["passed"] = bool(six["losses"] == 0 and six["difference_vs_local"]["ci95"][0] > 0)
    def first(mask):
        found = np.flatnonzero(mask)
        return int(found[0]) if found.size else None
    base = m[:, 0, 0].astype(bool)
    counts["first_examples"] = {
        "rescued": first(~base & (m[:, 1, 0] == 1)),
        "triggered_but_failed": first((m[:, 1, 6] > 0) & (m[:, 1, 0] == 0)),
        "missed": first(~base & (m[:, 1, 6] == 0)),
        "four_intervenes_on_success": first(base & (m[:, 2, 6] > 0)),
        "four_loses": first(base & (m[:, 2, 0] == 0)),
        "wait_loses": first(base & (m[:, 3, 0] == 0)),
        "wait_later": first(base & (m[:, 3, 1] > m[:, 0, 1])),
    }
    for factor in (4, 6):
        successful = (m[:, :, 0] == 1) & (m[:, :, 1] <= factor*cases[:, 1:2])
        for k, name in [(2, "four"), (3, "wait")]:
            counts["first_examples"][f"{name}_loses_at_{factor}"] = first(successful[:, 0] & ~successful[:, k])
    return counts


def paired_transfer(diff):
    # Match the earlier conservative crossed fit/stream descriptive interval.
    models, streams = sample(diff.mean(1)), sample(diff.mean(0))
    check(models["n"] == 20 and streams["n"] == 160, "crossed design")
    half = 2.0930240544083087 * (models["sd"]**2/20 + streams["sd"]**2/160)**.5
    mean = float(diff.mean())
    return {"models": models, "streams": streams, "mean": mean, "ci95": [mean-half, mean+half]}


def transfer(key, tables):
    cases, m, tape = load(EXTRA, key)
    del tape
    old = read(OLD/"receipt.json")
    methods = old["methods"]
    seeds = [model["seed"] for model in old["groups"][key]["models"]]
    check(len(methods) == 11 and len(seeds) == 20 and seeds[0] == 211, "EXG1 experiment")
    path = OLD/(key+".npz")
    check(digest(path) == old["groups"][key]["archive_sha256"], "prior data")
    result = {"route_counts": dict(zip(ARMS, m[:, :, 0].sum(0).tolist())),
              "total_actions": int(m[:, :, 1].sum()), "schedules": {}}
    with np.load(path, allow_pickle=False) as d:
        check(np.array_equal(cases[:, 0], np.arange(20480)//128) and
              np.array_equal(cases[:, 1], d["side"]) and np.array_equal(cases[:, 2], d["world_seed"]),
              "terrain identities")
        check(np.array_equal(cases[:, 3:] @ [64, 16, 4, 1], d["truth"]), "word identities")
        check(np.array_equal(m[:, 0, 0], d["returns"][0]), "original deadlines")
        all_orders = d["orders"]
        success = m[:, :, 0].astype(bool)
        for i, name in enumerate(("drift", "independent")):
            check(old["config"]["schedule"][i] == name, "schedule")
            right = all_orders[:, i] == d["truth"]
            baseline = (right & success[:, 0]).reshape(20, 11, 160, 128).sum(-1)
            check(np.array_equal(baseline, d[name+"_delivery"]), "prior per-stream deliveries")
            section = {}
            for k, arm in enumerate(ARMS):
                deliveries = (right & success[:, k]).reshape(20, 11, 160, 128).sum(-1)
                diff = (deliveries - baseline)/128.
                for j, method in enumerate(methods):
                    metadata = {"group": key, "schedule": name, "model": method, "arm": arm}
                    wins = int((right[:, j] & success[:, k] & ~success[:, 0]).sum())
                    losses = int((right[:, j] & ~success[:, k] & success[:, 0]).sum())
                    check(wins-losses == deliveries[:, j].sum()-baseline[:, j].sum(), "net count")
                    row = {"n": 409600, "successful": int(deliveries[:, j].sum()),
                           "rate": float(deliveries[:, j].mean()/128), "gains": wins, "losses": losses,
                           "deployed": int(deliveries[0, j].sum()), "deployed_n": 20480}
                    effect = paired_transfer(diff[:, j])
                    section.setdefault(method, {})[arm] = {**row, "vs_local": effect}
                    tables["controllers"].append({**metadata, **row, "effect": effect["mean"],
                        "lower": effect["ci95"][0], "upper": effect["ci95"][1],
                        "sd_models": effect["models"]["sd"], "sd_streams": effect["streams"]["sd"],
                        "dz_models": effect["models"]["dz"], "dz_streams": effect["streams"]["dz"]})
                    for b, seed in enumerate(seeds):
                        tables["models"].append({**metadata, "seed": seed, "n": 20480,
                            "successful": int(deliveries[b, j].sum()), "original": int(baseline[b, j].sum())})
            result["schedules"][name] = section
    return result


def timing():
    record = read(PRIMARY/"runtime.json")
    updates = record["updates"]["ns_per_update"]
    routes = record["routes"]["us_per_route"]
    return {"median_ns_per_event": {k: statistics.median(v) for k, v in updates.items()},
            "median_us_per_route": {k: {a: statistics.median(v) for a, v in block.items()}
                                    for k, block in routes.items()}}


def build(output, verify):
    if not verify:
        output.mkdir(exist_ok=False, parents=True)
    tables = {k: [] for k in ("blocks", "grids", "controllers", "models")}
    first = primary(tables)
    second = {key: transfer(key, tables) for key in DIGITS}
    files = {k+".csv": csv_bytes(v) for k, v in tables.items()}
    report = {"protocol": "axiom-loop-report-v1", "fresh": first, "transfer": second, "timing": timing(),
              "script_sha256": digest(Path(__file__)),
              "inputs": {p.relative_to(ROOT).as_posix(): digest(p) for p in
                         [PRIMARY/"receipt.json", PRIMARY/"runtime.json", EXTRA/"receipt.json",
                          EXTRA/"runtime.json", OLD/"receipt.json"]},
              "tables": {name: sha256(payload).hexdigest() for name, payload in files.items()}}
    files["receipt.json"] = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    for file, content in files.items():
        if verify:
            check((output/file).read_bytes() == content, file+" bytes differ")
        else:
            with (output/file).open("xb") as fp:
                fp.write(content)
    print("Primary entry checks", first["passed"], "with", first["missions"], "missions")
    for name, arm in first["deadlines"]["12"].items():
        print(name, arm["success"], "wins", arm["wins"], "losses", arm["losses"])
    print("Recounted all 11 archived controllers on both schedules and digit groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"reports/loop-results-v1")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.output, args.check)
