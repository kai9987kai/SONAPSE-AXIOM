"""Retrospective EXG1 switch analysis. No model fitting, no use of the archived native binaries."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.check_gate_scores import require, digest, limit, read, response, trajectory

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT/"docs/verification/recovery.json"
FIXED = bytes([0x33]*4)
BOUND = Fraction(1, 256)
BLOCK = 32


def matrix(rule):
    # Row-stochastic after division by 12. No failure column in the comparison process.
    return [[int(x) for x in np.bincount(row[1:], minlength=5)] for row in response(rule)]


def crossing(rule):
    k = matrix(rule)
    stationary = limit(rule)
    require(stationary <= BOUND, "eligible program")
    # Act on successive differences of a nondecreasing function.
    d = [[sum(k[i][j:])-sum(k[i-1][j:]) for j in range(1, 5)] for i in range(1, 5)]
    require(min(map(min, d)) >= 0 and all(d[i][i+1] > 0 for i in range(3)), "monotone kernel")
    if stationary == BOUND and any(d[i][i] for i in range(4)):
        # A path of every length ending at threshold 4 implies a strict excess at every finite time.
        return "asymptotic", None, None
    # z[i]/denom = probability of being open after n steps from start i.
    z, denom = [0, 0, 0, 0, 1], 1
    for n in range(1, 4097):
        new = [sum(a*b for a, b in zip(row, z)) for row in k]
        require(new == sorted(new) and new[4] <= z[4]*12, "monotone transient")
        if new[4]*256 <= 12*denom:
            before, after = Fraction(z[4], denom), Fraction(new[4], denom*12)
            require(before > BOUND >= after >= stationary, "minimal crossing")
            return n, str(before), str(after)
        z, denom = new, denom*12
    return "unresolved", None, None


def catalogue(training):
    bank = []
    for hold in product((3, 5, 7, 9), repeat=4):
        if tuple(sorted(hold)) != hold:
            continue
        bounds = [hold[0], *hold[:3]]
        for up in product(*(range(1, min(6, k)+1) for k in bounds)):
            bank.append(bytes(u*16+h for u, h in zip(up, hold)))
    bank.sort()
    approved = {x: crossing(x) for x in bank if limit(x) <= BOUND}
    for group, key in ((bank, "sorted_sha256"), (approved, "eligible_sha256")):
        require(sha256(b"".join(group)).hexdigest() == training["catalogue"][key], "program space")
    distribution = Counter(str(entry[0]) for entry in approved.values())
    finite = [(v[0], r.hex()) for r, v in approved.items() if isinstance(v[0], int)]
    fits = []
    for row in training["fits"]:
        result = row["constrained"]
        rule = bytes.fromhex(result["program"])
        n, before, after = approved[rule]
        path = result["after_shift"]
        if isinstance(n, int) and n < len(path):
            require([before, after] == path[n-1:n+1], "transition bounds")
        fits.append({"seed": row["seed"], "program": rule.hex(), "steps": n,
                     "before": before, "after": after, "stationary": str(limit(rule))})
    longest = max(finite)[0]
    return {"grid": len(bank), "approved": len(approved), "distribution": dict(distribution),
            "boundary": [r.hex() for r in approved if limit(r) == BOUND],
            "fixed": approved[FIXED][0], "maximum_finite": max(finite)[0],
            "longest": [r for n, r in finite if n == longest], "fits": fits}


def replay(programs, thin, ranks, clear=False):
    """Recover the entire level history from the shared support projection and recorded ranks."""
    codes = thin.astype("i4").reshape(20, 40, 128)
    base = np.where(codes < 155, codes, (codes-155) % 24)
    old = np.full_like(base, 154)
    old[:, :, 1:] = base[:, :, :-1]
    rank = ranks.reshape(base.shape)
    require((rank % 2 == 0).all() and np.array_equal(rank > 0, old < 24), "valid ranks")
    events = np.where(old == base, rank//2, 0)
    use = np.zeros_like(events, dtype=bool)
    states = np.empty_like(events, dtype="i4")
    for i, rule in enumerate(programs):
        for a, b in ([(0, 32), (32, 96), (96, 128)] if clear else [(0, 128)]):
            granted, level = trajectory(rule, events[i, :, a:b])
            outgoing = base[i, :, a:b]
            use[i, :, a:b] = granted
            states[i, :, a:b] = np.where(level, 131+24*level.astype("i4")+outgoing, outgoing)
    return use.reshape(thin.shape), states.reshape(thin.shape).astype("u1")


def summarize(delivered):
    cells = delivered.reshape(20, 40, -1).mean(2)
    return {"mean": float(cells.mean()), "seed_sd": float(cells.mean(1).std(ddof=1)),
            "stream_sd": float(cells.mean(0).std(ddof=1)), "per_seed": cells.mean(1).tolist(),
            "per_stream": cells.mean(0).tolist()}


def slices(answers, opened, truth, twin, success):
    stride = np.arange(len(truth)) % 64
    result = []
    for k in range(BLOCK):
        # The matched two truth orientations have the same observables for this decision.
        # Later observations are not used to select it.
        rows = stride == k+BLOCK
        actual, mirrored, ontime = truth[rows], twin[rows], success[rows]
        strict = answers["strict155"][:, rows]
        baseline = answers["frame"][:, rows]
        credit = (baseline == actual).astype("i4") + (baseline == mirrored)
        columns = {"fresh_updates": k, "decisions": int(baseline.size), "methods": {}}
        for name, matrix in answers.items():
            proposed = matrix[:, rows]
            hit = proposed == actual
            diff = hit.astype("i4") + (proposed == mirrored) - credit
            if name == "strict155":
                require(not diff.any(), "strict paired equality")
            cell = {"correct": int(hit.sum()), "delivered": int((hit & ontime).sum()),
                    "paired_order_difference_twice": int(diff.sum())}
            if name in opened:
                permissions = opened[name][:, rows]
                changed = proposed != strict
                require(not (changed & ~permissions).any(), "unpermitted answer")
                cell.update(open=int(permissions.sum()), outside=int(changed.sum()))
            columns["methods"][name] = cell
        result.append(columns)
    return result


def analyse(key, study, train):
    group = study["groups"][key]
    path = ROOT/"reports/exchange-v1"/(key+".npz")
    require(digest(path) == group["archive_sha256"], "EX1 archive")
    require(group["models_sha256"] == [r["models"][key] for r in train["fits"]], "matched frozen sensors")
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in ("thin", "ranks", "orders", "navigation", "truth", "mirror_truth")}
    programs = [bytes.fromhex(row["constrained"]["program"]) for row in train["fits"]]
    choices = study["methods"]
    truth, ontime = data["truth"], data["navigation"][:, 0].astype(bool)
    output = {}
    for j, schedule in enumerate(study["config"]["schedule"]):
        thin, rank = data["thin"][:, j], data["ranks"][:, j]
        y = {name: data["orders"][:, j, choices.index(name)] for name in
             ("frame", "axf", "strict155", "free155", "rank", "repeat", "bayes")}
        grants, states = replay([FIXED]*20, thin, rank)
        def answer(allow):
            return np.where(allow, y["free155"], y["strict155"])
        require(np.array_equal(states, thin) and np.array_equal(answer(grants), y["rank"]), "fixed replay")
        learned, updated = replay(programs, thin, rank)
        y["exg"] = answer(learned)
        opened = {"exg": learned, "rank": grants}
        record = {"level_sha256": sha256(updated.tobytes()).hexdigest(),
                  "orders_sha256": sha256(y["exg"].tobytes()).hexdigest(), "decisions": int(learned.size)}
        if schedule == "bursts":
            cleared, _ = replay(programs, thin, rank, clear=True)
            y["clear_level"] = answer(cleared)
            opened["clear_level"] = cleared
            record["by_lag"] = slices(y, opened, truth, data["mirror_truth"][j], ontime)
        delivered = {k: (v == truth) & ontime for k, v in y.items()}
        record["rates"] = {k: summarize(v) for k, v in delivered.items()}
        record["paired_deltas"] = {k: summarize(delivered["exg"].astype(int)-v)
                                   for k, v in delivered.items() if k != "exg"}
        for k, v in delivered.items():
            if k in choices:
                value = group["schedules"][schedule]["rates"][k]["delivered"]["models"]["mean"]
                require(abs(float(v.mean())-value) < 1e-12, "legacy total")
        output[schedule] = record
    return output


def run():
    directory = ROOT/"reports"
    files = [directory/n/"receipt.json" for n in ("learn-exchange-v1", "exchange-v1")]
    files += [Path(__file__).resolve(), ROOT/"scripts/check_gate_scores.py", RECORD.with_name("RECOVERY_PLAN.md")]
    training, study = map(read, files[:2])
    cfg = study["config"]
    require(cfg["streams"] == 40 and cfg["length"] == 128 and cfg["block"] == BLOCK and
            cfg["schedule"] == ["drift", "independent", "bursts", "swaps"], "switch design")
    result = {"format": "exg-recovery-v1", "inputs": {p.relative_to(ROOT).as_posix(): digest(p) for p in files},
              "bound": catalogue(training), "groups": {k: analyse(k, study, training) for k in ("0123", "6789")}}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    start = perf_counter()
    result = run()
    if args.check:
        require(result == read(RECORD), "recovery receipt")
    else:
        with RECORD.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    print(result["bound"]["distribution"])
    print("Deployment", result["bound"]["fits"][0])
    for key, group in result["groups"].items():
        print(key, {k: round(v["rates"]["exg"]["mean"]*100, 3) for k, v in group.items()})
    print("Seconds", round(perf_counter()-start, 3))
