"""Recount the two released EXG1 studies with NumPy, without importing AXIOM.

Uses archived ranks, support projections, labels and deadlines. Does not
recreate the neural forward pass, planning, or discovery of the supports.
Requires reports/{learn-exchange-v1,exg-test-v1} and exports/AXIOM-GATE-*.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np

GROUPS = ("0123", "6789")
METHODS = ("frame", "axf", "strict251", "free155", "strict155", "rank", "repeat", "rank_wide",
           "bayes", "constrained", "budget_control")
FAMILIES = ("constrained", "budget_control")
SCHEDULES = ("drift", "independent")


def require(condition, field):
    if not condition:
        raise ValueError("inconsistent evidence for "+field)


def near(a, b, field):
    require(isclose(float(a), float(b), abs_tol=1e-12, rel_tol=0), field)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def limit(rule):
    """Balance from the top level back to the reset level, using exact fractions."""
    mass = [Fraction(1)]
    for i in range(3, -1, -1):
        exits = 12-(rule[i] & 15)+(rule[i+1] >> 4 if i < 3 else 0)
        mass.append(mass[-1]*exits/(rule[i] >> 4))
    return 1/sum(mass)


def response(rule):
    # The only positive events are ranks 1..12, when a singleton was retained.
    # Each entry is the next level for one prior level and one possible event.
    return np.asarray([[0]+[
        i+1 if i < 4 and event <= rule[i] >> 4 else
        i if i and event <= (rule[i-1] & 15) else 0
        for event in range(1, 13)] for i in range(5)], dtype="u1")


def trajectory(rule, events):
    lut = response(rule)
    after = np.empty_like(events)
    state = np.zeros(len(events), dtype="u1")
    for j in range(events.shape[1]):
        state = lut[state, events[:, j]]
        after[:, j] = state
    entered = np.zeros_like(events, dtype=bool)
    entered[:, 1:] = after[:, :-1] == 4
    return entered, after


def selections(folder):
    info = read(folder/"receipt.json")
    require(len(info["fits"]) == 20 and info["fits"][0]["seed"] == 211, "fit count or deployment")
    require(digest(folder/"training.npz") == info["archive_sha256"], "training checksum")
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        truth, strict, free, events = [f[k] for k in ("truth", "strict", "free", "events")]
        require(truth.shape == (20, 80, 128) and info["labels"] == truth.size, "training shape")
        for kind in FAMILIES:
            rules = [bytes(row) for row in f[kind+"_programs"]]
            require(len(set(rules)) == len(rules) == 2373, "candidate bank")
            require(rules == sorted(rules, key=lambda b: (limit(b), b)), "tie ordering")
            if kind == "constrained":
                require(all(limit(r)*256 <= 1 for r in rules), "bound")
            scores = f[kind+"_score"]
            for i, fit in enumerate(info["fits"]):
                row = fit[kind]
                rule = rules[int(scores[i].argmax())]
                require(rule.hex() == row["program"] and str(limit(rule)) == row["stationary_bound"], "fit")
                use, _ = trajectory(rule, events[i])
                trace = np.where(use, free[i], strict[i])
                require((trace == truth[i]).sum() == row["correct"] == scores[i].max(), "winning score")
                require(use.sum() == row["visits"], "training exceptions")
    return info


def check_level(program, thin, rank, code, calculated, strict, free):
    """Reconstruct the learned history from the *fixed* controller's support trace."""
    base = thin.astype("i4").reshape(-1, 128)
    require(base.max() <= 250 and rank.max() <= 24 and not (rank % 2).any(), "codes and ranks")
    base = np.where(base < 155, base, (base-155) % 24)
    before = np.full_like(base, 154)
    before[:, 1:] = base[:, :-1]
    passed = rank.reshape(base.shape)//2
    require(np.array_equal(before < 24, passed > 0), "singleton status")
    use, level = trajectory(program, np.where(before == base, passed, 0))
    expected = np.where(level > 0, base + 131 + 24*level.astype("i4"), base)
    require(np.array_equal(code, expected.ravel()), "state recurrence")
    require(np.array_equal(calculated, np.where(use.ravel(), free, strict)), "causal readout")
    return int(use.sum())


def difference(a, b):
    diff = (a.astype("i4")-b.astype("i4"))/128
    # Estimate using the sample variances of both marginal means.
    terms = [np.var(diff.mean(i), ddof=1)/diff.shape[1-i] for i in (0, 1)]
    delta = 2.0930240544083087*sum(terms)**.5
    return [float(diff.mean()), float(diff.mean()-delta), float(diff.mean()+delta)]


def check_world(data):
    require(data["truth"].shape == (20480,) and data["missing"].shape == (20480, 4), "world layout")
    require((data["missing"].sum(1) == 2).all(), "number of erasures")
    words = data["truth"][:, None] >> np.arange(6, -1, -2) & 3
    words[data["missing"]] = words[data["missing"]].reshape(-1, 2)[:, ::-1].ravel()
    require(np.array_equal(words @ [64, 16, 4, 1], data["mirror"]), "counterfactual words")


def scores(data, model_rows, study, j, schedule):
    preds = data["orders"][:, j]
    require(preds.shape == (20, 11, 20480), "decision layout")
    for name, code in [("rank", "thin"), *((k, k) for k in FAMILIES)]:
        idx = METHODS.index(name)
        permissions = []
        for i, fit in enumerate(model_rows):
            program = b"3333" if name == "rank" else bytes.fromhex(fit[name]["program"])
            permissions.append(check_level(program, data["thin"][i, j], data["ranks"][i, j],
                                           data[code][i, j], preds[i, idx], preds[i, 4], preds[i, 3]))
        cell = study["rates"]["order"][name]
        require(cell["per_seed_exceptions"] == permissions and
                sum(permissions) == cell["exceptions"], "exception count")
        require((preds[:, idx] != preds[:, 4]).sum() == cell["outside"], "changed answer count")
    order = preds == data["truth"]
    mirror = preds == data["mirror"]
    for kind in ("order", "delivery"):
        hits = order if kind == "order" else order & data["returns"][0]
        by_stream = hits.reshape(20, 11, 160, 128).sum(-1)
        require(np.array_equal(by_stream, data[schedule+"_"+kind]), "raw counts")
        if schedule == "independent":
            other = mirror if kind == "order" else mirror & data["returns"][1]
            both = by_stream + other.reshape(20, 11, 160, 128).sum(-1)
            require(np.array_equal(both, data[schedule+"_both_"+kind]), "orbit counts")
            if kind == "order":
                for k in (2, 4):
                    require(np.array_equal(both[:, k], both[:, 0]), "strict symmetry identity")
        for i, method in enumerate(METHODS):
            cell = study["rates"][kind][method]
            require(hits[:, i].sum() == cell["correct"], "correct count")
            near(hits[:, i].mean(), cell["models"]["mean"], "rate")
            near(hits[0, i].mean(), cell["deployed_seed"], "deployment")
            if schedule == "independent":
                near(both[:, i].mean()/256, cell["conditional_mean"], "paired rate")
        for tag, effect in study["contrasts"][kind].items():
            left, right = map(METHODS.index, tag.split("_minus_"))
            check = difference(by_stream[:, left], by_stream[:, right])
            for actual, ref in zip(check, [effect["mean"], *effect["working_ci95"]], strict=True):
                near(actual, ref, "paired difference or interval")
            require((hits[:, left] & ~hits[:, right]).sum() == effect["gained"], "gains")
            require((~hits[:, left] & hits[:, right]).sum() == effect["lost"], "losses")
    return int(order[:, 0].size)


def run(root):
    train, test = root/"reports/learn-exchange-v1", root/"reports/exg-test-v1"
    fitted, results = selections(train), read(test/"receipt.json")
    require(fitted["config"] == results["config"] and
            digest(train/"receipt.json") == results["training_sha256"], "training dependency")
    require(list(METHODS) == results["methods"], "method sequence")
    total = 0
    across = []
    for key in GROUPS:
        model = root/"exports"/("AXIOM-GATE-"+key)
        raw, gate = (model/"model.axf").read_bytes(), (model/"rank.exg").read_bytes()
        group = results["groups"][key]
        path = test/(key+".npz")
        require(digest(path) == group["archive_sha256"], "test checksum")
        require(len(raw) == 4976 and len(gate) == 20 and gate == b"EXG1"+bytes.fromhex(
            fitted["fits"][0]["constrained"]["program"])+sha256(gate[:8]+raw).digest()[:12], "deployed files")
        require(digest(model/"model.axf") == group["models"][0]["sensor_sha256"] and
                digest(model/"rank.exg") == group["models"][0]["gate_sha256"]["constrained"], "model hashes")
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        check_world(data)
        for j, schedule in enumerate(SCHEDULES):
            total += scores(data, fitted["fits"], group["schedules"][schedule], j, schedule)
        def lower(against, schedule="drift"):
            tests = group["schedules"][schedule]["contrasts"]["delivery"]
            return tests["constrained_minus_"+against]["working_ci95"][0]
        passed = {"beat_fixed": lower("rank") > 0, "drift_gain": lower("frame") > .15,
                  "fresh_loss": lower("frame", "independent") > -.015, "preserve_axf": lower("axf") > -.02}
        require(group["gates"] == passed, "threshold decisions")
        across.append(passed)
        print(key, passed)
    require({k: all(r[k] for r in across) for k in across[0]} == results["gates"], "overall conclusion")
    print(total, "decisions per policy recounted,", len(METHODS), "policies")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().root)
