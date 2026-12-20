"""Locked test of EXG1 with fresh streams and a paired-world diagnostic."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import fixed
from axiom.router import exchange as ex, ranked
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from experiments.binding import save
from experiments.courier import board, SCHEDULE
from experiments.evidence import read, write, space, provenance
from experiments.exchange import PERMS, WORDS, METHODS as ORIGINAL, STORAGE, camera, twin, prior, decide
from experiments.faces import draw
from experiments.fixed_faces import binary, distributions
from experiments.learn_exchange import CONFIG, KINDS, BANK, SOURCES as BASE, pools

TRAIN = ROOT/"reports/learn-exchange-v1"
SOURCES = [*BASE, "reports/learn-exchange-v1/receipt.json", "reports/learn-exchange-v1/training.npz",
           "experiments/evaluate_exchange.py"]
METHODS = [*ORIGINAL, *KINDS]
PRIMARY = METHODS.index("constrained")
ONE = ("rank", "repeat", *KINDS)
T = {20: 2.0930240544083087, 160: 1.9749962127674756}


def worlds(cfg, labels, first, *, verbose=True):
    """Counterfactual worlds are used only in scoring. No path can affect a prediction."""
    data = draw(dict(cfg, seed=cfg["test_seed"], streams=cfg["test_streams"]), labels, first)
    data.pop("lag")
    data["links"] = data["links"][[SCHEDULE.index(k) for k in cfg["schedule"]]]
    m = data["missing"]
    data["mirror"] = ex.flip(data["truth"], m)
    # Validate the same packet after the hidden exchange, including duplicate readings.
    if not np.array_equal(twin(data["voice_ids"], m)[~m], data["voice_ids"][~m]):
        raise ArithmeticError("audible samples changed")
    for p in PERMS[data["links"]]:
        if not np.array_equal(camera(twin(data["visual_ids"], m), twin(p, m)), camera(data["visual_ids"], p)):
            raise ArithmeticError("camera packet changed")
    data["returns"] = np.empty((2, len(m)), dtype=bool)
    for i, (a, b) in enumerate(zip(data["truth"], data["mirror"], strict=True)):
        env = board(data, i, cfg)
        data["returns"][0, i] = env.run(WORDS[a])[0]
        data["returns"][1, i] = env.run(WORDS[b])[0] if b != a else data["returns"][0, i]
        if verbose and (i+1) % 4096 == 0:
            print("worlds", first, i+1, "of", len(m), flush=True)
    return data


def gate_orders(program, scores, orders, length):
    """Execute the learned gate from its own single-byte state and check replay."""
    evidence = scores.reshape(-1, length, 24)
    state, rank = ranked.stream(program, evidence)
    n = length//2
    post, observed = ranked.stream(program, evidence[:, n:], state[:, n-1].copy())
    if not np.array_equal(state[:, n:], post) or not np.array_equal(rank[:, n:], observed):
        raise ArithmeticError("EXG1 resume changed outputs")
    active = ex.RUN[prior(state, ex.RESET)] == 4
    choice = np.where(active, orders[METHODS.index("free155")], orders[METHODS.index("strict155")])
    return choice, state.ravel()


def trial(a, b, length, programs):
    original = decide(a, b, length)
    predictions = list(original["orders"])
    evidence = fixed.likelihood(a, b)
    states = {}
    for name in KINDS:
        decision, state = gate_orders(programs[name], evidence, original["orders"], length)
        predictions.append(decision)
        states[name] = state
        if not np.array_equal(ranked.BASE[state], ranked.BASE[original["thin"]]):
            raise ArithmeticError("gate changed projected support")
    original.update(orders=np.stack(predictions), **states)
    return original


def sample(x):
    values = np.asarray(x, dtype="f8")
    if values.ndim != 1 or len(values) not in T or not np.isfinite(values).all():
        raise ValueError("expected 20 models or 160 streams")
    sd = float(np.std(values, ddof=1))
    mean = float(np.mean(values))
    half = T[len(values)]*sd/len(values)**.5
    return {"mean": mean, "n": len(values), "sd": sd, "ci95": [mean-half, mean+half]}


def paired(x):
    info = sample(x)
    info.update(wins=int((x > 0).sum()), losses=int((x < 0).sum()), ties=int((x == 0).sum()),
                dz=info["mean"]/info["sd"] if info["sd"] else None)
    return info


def effect(x, y):
    diff = x-y
    models, streams = paired(diff.mean(1)), paired(diff.mean(0))
    se = (models["sd"]**2/models["n"]+streams["sd"]**2/streams["n"])**.5
    mean = float(diff.mean())
    return {"models": models, "streams": streams, "mean": mean,
            "working_ci95": [mean-T[20]*se, mean+T[20]*se]}


def conditional(real, mirror):
    """Differences already paired to a reference, shape (sensor seeds, trips).

    One orientation draw per trip shared by all model seeds, conditional on
    all packets, unordered task pairs, recognisers and boards.
    """
    if real.shape != mirror.shape or real.ndim != 2 or not real.size:
        raise ValueError("expected paired seed by trip arrays")
    spread = (real.astype("i8")-mirror.astype("i8")).sum(0)
    variance_term = int(spread @ spread)
    divisor = 2*real.size
    sd = variance_term**.5/divisor
    shift = int(spread.sum())/divisor
    return {"raw_difference": float(real.mean()),
            "conditional_mean": int(real.sum()+mirror.sum())/divisor,
            "orientation_sd": sd, "raw_minus_conditional": shift,
            "standardised_difference": shift/sd if sd else None,
            "sum_squares": variance_term, "divisor": divisor,
            "nonconstant_missions": int(np.count_nonzero(spread))}


def summarize(data, cfg, j):
    name = cfg["schedule"][j]
    choices = data["orders"][:, j]
    exact = choices == data["truth"]
    delivered = exact & data["returns"][0]
    outputs = {"delivery": delivered, "order": exact}
    paired_worlds = {}
    if name == "independent":
        mirror = choices == data["mirror"]
        paired_worlds = {"delivery": mirror & data["returns"][1], "order": mirror}
    rates, contrasts, counts = {}, {}, {}
    for key, hits in outputs.items():
        totals = hits.reshape(*hits.shape[:2], cfg["test_streams"], cfg["length"]).sum(3, dtype="<u2")
        counts[name+"_"+key] = totals
        cells = totals.astype("f8")/cfg["length"]
        metrics = {method: {"models": sample(cells[:, i].mean(1)), "streams": sample(cells[:, i].mean(0)),
                             "deployed_seed": float(cells[0, i].mean()), "correct": int(hits[:, i].sum())}
                   for i, method in enumerate(METHODS)}
        effect_rows = {}
        for left in ("constrained", "budget_control", "rank", "axf", "strict155", "repeat"):
            i = METHODS.index(left)
            for k, right in enumerate(METHODS):
                if k == i:
                    continue
                row = effect(cells[:, i], cells[:, k])
                row.update(gained=int((hits[:, i] & ~hits[:, k]).sum()),
                           lost=int((~hits[:, i] & hits[:, k]).sum()))
                effect_rows[left+"_minus_"+right] = row
        if key in paired_worlds:
            other = paired_worlds[key]
            combined = totals+other.reshape(*other.shape[:2], cfg["test_streams"], cfg["length"]).sum(3, dtype="<u2")
            counts[name+"_both_"+key] = combined
            if key == "order":
                for rule in ("strict155", "strict251"):
                    if not np.array_equal(combined[:, METHODS.index(rule)], combined[:, 0]):
                        raise ArithmeticError("paired strict equality failed")
            values = combined.astype("f8")/(2*cfg["length"])
            for i, method in enumerate(METHODS):
                metrics[method]["conditional_mean"] = float(values[:, i].mean())
                if i:
                    row = effect(values[:, i], values[:, 0])
                    stat = conditional(hits[:, i].astype("i1")-hits[:, 0], other[:, i].astype("i1")-other[:, 0])
                    if abs(stat["conditional_mean"]-row["mean"]) > 1e-13:
                        raise ArithmeticError("orientation average inconsistent")
                    metrics[method]["paired_minus_frame"] = {**row, "orientation": stat}
        rates[key], contrasts[key] = metrics, effect_rows
    for method in ONE:
        arr = data["thin" if method == "rank" else method][:, j]
        before = prior(arr.reshape(-1, cfg["length"]), ex.RESET).reshape(arr.shape)
        allow = ex.RUN[before] == 4
        ids = choices[:, METHODS.index(method)]
        change = ids != choices[:, METHODS.index("strict155")]
        if (change & ~allow).any():
            raise ArithmeticError("non-exception changed the restricted decision")
        rates["order"][method].update(exceptions=int(allow.sum()), outside=int(change.sum()),
            per_seed_exceptions=allow.sum(1).tolist(), exposure=float(allow.mean()))
    return {"rates": rates, "contrasts": contrasts, "decisions": int(exact[:, 0].size)}, counts


def gates(cfg, results):
    limits = cfg["limits"]
    def lower(schedule, reference):
        return results[schedule]["contrasts"]["delivery"]["constrained_minus_"+reference]["working_ci95"][0]
    return {"drift_gain": lower("drift", "frame") > limits["drift_gain"],
            "fresh_loss": lower("independent", "frame") > -limits["fresh_loss"],
            "preserve_axf": lower("drift", "axf") > -limits["preserve_axf"],
            "beat_fixed": lower("drift", "rank") > limits["beat_fixed"]}


def run(output, check=False):
    start = perf_counter()
    cfg, bank, fit = read(CONFIG), read(BANK), read(TRAIN/"receipt.json")
    if (cfg != fit["config"] or cfg["test_streams"] != 160 or cfg["length"] != 128
            or cfg["schedule"] != ["drift", "independent"] or cfg["test_seed"] == cfg["train_seed"]
            or hash_file(TRAIN/"training.npz") != fit["archive_sha256"]):
        raise ValueError("missing fit or wrong test protocol")
    if not check:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
    record = {"config": cfg, "training_sha256": hash_file(TRAIN/"receipt.json"), "groups": {},
              "methods": METHODS, "state_bytes": {**STORAGE, **{k: 1 for k in KINDS}},
              "model_bytes": fixed.SIZE+ranked.SIZE}
    for key in KEYS:
        raw, labels, meta = pools(key, False)
        data = worlds(cfg, labels, int(key[0]))
        runs, models = [], []
        for i, row in enumerate(fit["fits"]):
            info = bank["groups"][key]["models"][i]
            block = binary(key, info)
            if (row["seed"] != info["seed"] or row["models"][key] != sha256(block).hexdigest()
                    or (i == 0 and block != (ROOT/"exports"/("AXIOM-FACES-"+key)/"model.axf").read_bytes())):
                raise ValueError("unexpected frozen neural bank")
            programs, checksums = {}, {}
            for method in KINDS:
                raw_gate = ranked.bind(bytes.fromhex(row[method]["program"]), block)
                programs[method] = ranked.unpack(raw_gate, block, require_bound=(method == "constrained"))
                checksums[method] = sha256(raw_gate).hexdigest()
            models.append({"seed": row["seed"], "sensor_sha256": info["sha256"], "gate_sha256": checksums})
            a, b = distributions(fixed.decode(block), raw, data)
            runs.append([trial(a, b[camera(data["visual_ids"], p)], cfg["length"], programs)
                         for p in PERMS[data["links"]]])
            print("test", key, row["seed"], flush=True)
        data.update({k: np.stack([[r[k] for r in run] for run in runs]) for k in runs[0][0]})
        schedules = {}
        for j, name in enumerate(cfg["schedule"]):
            schedules[name], counts = summarize(data, cfg, j)
            data.update(counts)
        outcome = gates(cfg, schedules)
        record["groups"][key] = {"schedules": schedules, "population": meta, "models": models, "gates": outcome,
                "archive_sha256": save(output/(key+".npz"), data, check),
                "returned": data["returns"].sum(1).tolist(), "missions": len(data["truth"])}
        print(key, outcome, flush=True)
    record["gates"] = {k: all(x["gates"][k] for x in record["groups"].values()) for k in cfg["limits"]}
    if check:
        if read(output/"receipt.json") != record:
            raise ArithmeticError("EXG1 outcomes differ")
    else:
        write(output/"receipt.json", record, compact=True)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-start})
    print(record["gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
