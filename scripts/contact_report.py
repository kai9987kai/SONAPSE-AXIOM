"""Independent array and statistics check of the blocked-step study. No simulation imports."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import numpy as np
from scripts.loop_report import ROOT, PRIMARY, paired, read, digest, check, csv_bytes

INPUT = ROOT/"reports/contact-v1"
RESULT = ROOT/"reports/contact-results-v1"
ARMS = ("local", "six", "wait", "first", "streak", "count", "hybrid", "bank")
FIELDS = ("returned", "ticks", "moves", "cargo", "walls", "trigger", "searches", "senses")


def data():
    meta = read(INPUT/"receipt.json")
    check(meta["seed"] == 1824079117 and tuple(meta["arms"]) == ARMS and tuple(meta["fields"]) == FIELDS,
          "different analysis inputs")
    runtime = read(INPUT/"runtime.json")
    for path, expected in runtime["source"]["source_sha256"].items():
        check(digest(ROOT/path) == expected, path)
    sizes = meta["memory_by_side"]
    for side in range(5, 21):
        check(sizes[str(side)] == {k: (1 if k != "bank" else (3*side+4)//5) for k in ARMS[3:]},
              "state sizes")
    old = read(PRIMARY/"receipt.json")
    cases, measurements, prior, movement = [], [], [], {h: [] for h in (4, 6, 12)}
    for i in range(32):
        filename = f"contact-{i:02d}.npz"
        path = INPUT/filename
        check(meta["shards"][filename] == {"bytes": path.stat().st_size, "sha256": digest(path)}, "raw files")
        with np.load(path, allow_pickle=False) as arrays:
            rows, values, steps = (arrays[f] for f in ("cases", "metrics", "tape"))
        check(rows.dtype == "<u4" and rows.shape == (1024, 10), "input structure")
        check(values.dtype == "<u2" and values.shape == (1024, 8, 8), "metrics structure")
        check(steps.dtype == "u1" and steps.shape == (1024, 8, 240), "movement structure")
        for n, part in enumerate(rows.reshape(16, 64, 10), 5):
            check(np.all(part[:, 0] == i) and np.all(part[:, 1] == n), "grid mix")
            rng = np.random.default_rng([1824079117, i, n])
            check(np.array_equal(part[:, 2], rng.integers(0, 2**32, size=64, dtype="i8")), "random seeds")
            check(np.array_equal(part[:, 3:7], rng.integers(0, 4, (64, 4), dtype="i8")), "random labels")
            check(np.all((part[:, 8] >= 2) & (part[:, 8] <= 2*n-2) & (part[:, 8]%2 == 0)), "period")
            check(np.array_equal(part[:, 7], [rng.integers(int(period)) for period in part[:, 8]]), "phase")
        done, ticks, moves, cargo, walls, trigger, searches, sighted = values.transpose(2, 0, 1)
        bound = rows[:, 1:2]*12
        check(np.all((done == 1) | ((done == 0) & (ticks == bound))), "time limit")
        check(np.all((0 < ticks) & (ticks <= bound) & (trigger <= ticks) & (sighted <= ticks)), "ticks")
        check(np.all(np.where(np.arange(240) < ticks[..., None], steps <= 5, steps == 255)), "step alphabet")
        check(np.array_equal(np.sum(steps < 4, axis=2), moves), "moves")
        check(np.array_equal(np.sum(steps == 5, axis=2), cargo), "collections")
        check(np.all((done == 0) | ((moves >= rows[:, 9:10]) & (cargo == 4))), "distance")
        check(np.all((ticks-cargo <= searches) & (searches <= ticks-cargo+sighted)), "search budget")
        check(np.all(walls <= rows[:, 1:2]**2//5), "excess walls")
        check(not trigger[:, (0, 2)].any(), "unexpected switching")
        ok = done[:, 0] == 1
        for j in (1, 3, 4, 5, 6, 7):
            check(not trigger[ok, j].any() and np.array_equal(steps[ok, j], steps[ok, 0]), "original path changed")
            stop = np.where(trigger[:, j] == 0, 240, trigger[:, j].astype(int)-int(j != 1))
            prefix = np.arange(240) < stop[:, None]
            check(np.array_equal(steps[:, j][prefix], steps[:, 0][prefix]), "changed prefix")
        # A bank activation must precede or coincide with all other contact witnesses
        # on the shared nominal prefix. Never use these methods to relabel the data.
        times = np.where(trigger == 0, 241, trigger)
        check(np.all(times[:, 7:8] <= times[:, 3:7]), "delayed third occurrence")
        check(np.all(times[:, 6] <= times[:, 5]), "hybrid must be no later than count")
        for h in movement:
            movement[h].append(np.sum((steps < 4) & (np.arange(240) < (h*rows[:, 1:2])[..., None]), axis=2))
        earlier = PRIMARY/f"fresh-{i:02d}.npz"
        check(digest(earlier) == old["shards"][earlier.name]["sha256"], "prior sample digest")
        with np.load(earlier, allow_pickle=False) as arr:
            prior.append(arr["cases"])
        cases.append(rows)
        measurements.append(values.astype(np.int32))
    return np.concatenate(cases), np.concatenate(measurements), {h: np.concatenate(x) for h, x in movement.items()}, np.concatenate(prior)


def score(cases, values, movement, earlier, tables):
    tracked = values[..., 5]
    out = {"n": len(cases), "actions": int(values[..., 1].sum()),
           "duplicate_seeds": len(cases)-len(np.unique(cases[:, 2])),
           "duplicate_full_inputs": len(cases)-len(np.unique(cases[:, 1:9], axis=0)),
           "overlapping_previous_seeds": len(set(cases[:, 2]) & set(earlier[:, 2])),
           "overlapping_previous_maps": len(set(map(tuple, cases[:, 1:3])) & set(map(tuple, earlier[:, 1:3]))),
           "phase_zero": int((cases[:, 7] == 0).sum()), "deadlines": {}}
    for h in (12, 6, 4):
        budget = h*cases[:, 1:2].astype("i4")
        ticks = np.minimum(values[..., 1], budget)
        success = (values[..., 0] == 1) & (values[..., 1] <= budget)
        events = (tracked != 0) & (tracked <= budget)
        rates = success.reshape(32, 1024, 8).mean(1)
        def summary_rows(use):
            local = success[use, 0]
            six = success[use, 1]
            for j, arm in enumerate(ARMS):
                done = success[use, j]
                active = events[use, j]
                yield {"policy": arm, "n": len(done), "successes": int(done.sum()), "rate": float(done.mean()),
                       "triggers": int(active.sum()), "gains": int((done & ~local).sum()),
                       "losses": int((local & ~done).sum()), "gains_vs_six": int((done & ~six).sum()),
                       "losses_vs_six": int((six & ~done).sum()), "ticks": float(ticks[use, j].mean()),
                       "moves": float(movement[h][use, j].mean())}
        results = {}
        for j, row in enumerate(summary_rows(slice(None))):
            name = row.pop("policy")
            results[name] = {**row, "vs_local": paired(rates[:, j]-rates[:, 0]),
                             "vs_six": paired(rates[:, j]-rates[:, 1])}
            if h == 12:
                results[name].update(mean_searches=float(values[:, j, 6].mean()),
                                     mean_visible_gate_ticks=float(values[:, j, 7].mean()),
                                     additional_searches=int((values[:, j, 6]-ticks[:, j]+values[:, j, 3]).sum()))
        for b in range(32):
            tables["blocks"].extend({"factor": h, "block": b, **row} for row in summary_rows(cases[:, 0] == b))
        for n in range(5, 21):
            tables["grids"].extend({"factor": h, "side": n, **row} for row in summary_rows(cases[:, 1] == n))
        out["deadlines"][str(h)] = results
    a = out["deadlines"]["12"]["first"]
    out["primary_passed"] = bool(a["losses"] == 0 and a["vs_six"]["ci95"][0] > .001)
    done = values[:, :, 0] == 1
    for j in range(3, 8):
        for gain, mask in (("recovered", ~done[:, 1] & done[:, j]), ("lost", done[:, 1] & ~done[:, j])):
            out.setdefault("examples", {})[ARMS[j]+"_"+gain] = next((int(i)+1 for i in np.flatnonzero(mask)), None)
    # Compact index for seeking failures and disagreements in the original arrays.
    for i in np.flatnonzero(~done[:, 0]):
        tables["misses"].append({"mission": int(i+1), "block": int(cases[i, 0]), "side": int(cases[i, 1]),
            "seed": int(cases[i, 2]), "phase": int(cases[i, 7]), "period": int(cases[i, 8]),
            **{name+"_tick": (int(values[i,j,1]) if done[i,j] else "") for j,name in enumerate(ARMS)},
            **{name+"_trigger": int(tracked[i,j]) for j,name in enumerate(ARMS)}})
    return out


def run(output, verify):
    tables = {"blocks": [], "grids": [], "misses": []}
    report = score(*data(), tables)
    timing = read(INPUT/"runtime.json")["timing"]
    files = {k+".csv": csv_bytes(rows) for k, rows in tables.items()}
    report.update({"protocol": "axiom-contact-results-v1", "recount_sha256": digest(Path(__file__)),
                   "helper_sha256": digest(ROOT/"scripts/loop_report.py"),
                   "evidence": {p.relative_to(ROOT).as_posix(): digest(p)
                                for p in (INPUT/"receipt.json", INPUT/"runtime.json", PRIMARY/"receipt.json",
                                          ROOT/"reports/contact-encoding.json")},
                   "median_us": {k: statistics.median(v) for k, v in timing["us_per_complete_simulation"].items()},
                   "tables": {k: sha256(b).hexdigest() for k, b in files.items()}})
    files["receipt.json"] = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if not verify:
        output.mkdir(parents=True, exist_ok=False)
    for name, data_bytes in files.items():
        if verify:
            check((output/name).read_bytes() == data_bytes, "recount digest "+name)
        else:
            with (output/name).open("xb") as fp:
                fp.write(data_bytes)
    print("Primary passed", report["primary_passed"], "actions", report["actions"])
    for name, row in report["deadlines"]["12"].items():
        print(name, row["successes"], row["gains_vs_six"], row["losses_vs_six"], row["vs_six"]["ci95"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=RESULT)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.output, args.check)
