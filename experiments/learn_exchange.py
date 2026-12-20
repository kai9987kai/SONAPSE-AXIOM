"""Labelled search for a level transition with an explicit independent-wiring limit."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.quantisation import fixed
from axiom.router import exchange as ex, ranked
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from datasets.handwriting import population, digest
from datasets.utterances import corpus
from experiments.binding import save
from experiments.courier import SCHEDULE
from experiments.evidence import read, write, space, provenance
from experiments.exchange import SOURCES as BASE, camera, prior, PERMS
from experiments.exg_bounds import certificate, switch_bound
from experiments.faces import parts, draw
from experiments.fixed_faces import binary, distributions

CONFIG = ROOT/"configs/learn_exchange.json"
BANK = ROOT/"reports/fixed-faces-v1/receipt.json"
SOURCES = [*BASE, "configs/learn_exchange.json", "research/LEARN_EXCHANGE_PROTOCOL.md",
           "experiments/learn_exchange.py", "experiments/exg_bounds.py",
           "axiom/router/ranked.py", "reports/fixed-faces-v1/receipt.json"]
KINDS = ("constrained", "budget_control")


def catalogues(cfg):
    all_programs = sorted(ranked.programs())
    risk = {k: ranked.exposure(k) for k in all_programs}
    eligible = [k for k in all_programs if risk[k] <= ranked.LIMIT]
    n = cfg["pool"]
    if (len(eligible) != n or cfg["risk_denominator"] != 256 or cfg["advance"] != list(range(1, 7))
            or cfg["hold"] != list(ranked.HOLD) or cfg["protocol"] != "axiom-exg1-v1"):
        raise ValueError("unexpected policy space")
    ids = np.random.default_rng(cfg["candidate_seed"]).choice(len(all_programs), n, replace=False)
    free = [all_programs[i] for i in ids]
    return {kind: sorted(group, key=lambda k: (risk[k], k))
            for kind, group in zip(KINDS, (eligible, free), strict=True)}


def pools(key, train):
    audio = corpus(int(key[0]), train)
    visual = population(list(map(int, key)), train=train)
    split = {"voice": digest(*audio), "visual": digest(*visual),
             "rows": [len(audio[0]), len(visual[0])]}
    return (audio[0], visual[0]), (audio[1], visual[1]), split


def training_rows(cfg, model, raw, labels, first, seed):
    """All examples and derived targets use training inputs only."""
    new_seed = int(np.random.SeedSequence([cfg["train_seed"], seed, first]).generate_state(1)[0])
    cases = draw(dict(cfg, seed=new_seed, streams=cfg["train_streams"]), labels, first)
    a, cam = distributions(model, raw, cases)
    perm = PERMS[cases["links"][SCHEDULE.index("drift")]]
    b = cam[camera(cases["visual_ids"], perm)]
    n = cfg["length"]
    states, ranks = ex.stream(fixed.likelihood(a, b).reshape(-1, n, 24))
    events = ranked.tokens(states, ranks)
    incoming = prior(states, ex.RESET)
    rows = [ex.decisions(ex.components(a[s], b[s]), ex.SUPPORT[incoming[s]]) for s in parts(len(a))]
    choices = {name: np.concatenate([r[name] for r in rows]).reshape(-1, n) for name in ("free", "strict")}
    return {"events": events, "truth": cases["truth"].reshape(-1, n), **choices}


def score_bank(tables, events, delta):
    """Table search, with the reward evaluated before observing the current rank."""
    if (events.shape != delta.shape or events.ndim != 2 or tables.shape[1:] != (5, 13)
            or events.dtype != np.uint8 or events.size == 0 or events.max() > 12
            or tables.dtype != np.uint8 or tables.max() > 4 or delta.dtype != np.int8
            or delta.min() < -1 or delta.max() > 1):
        raise ValueError("invalid search arrays")
    level = np.zeros((len(tables), len(events)), dtype="u1")
    score = np.zeros(len(tables), dtype="i4")
    visits = np.zeros_like(score)
    ids = np.arange(len(tables))[:, None]
    for inputs, reward in zip(events.T, delta.T, strict=True):
        active = level == 4
        visits += active.sum(1, dtype="i4")
        score += (active*reward).sum(1, dtype="i4")
        level = tables[ids, level, inputs]
    return score, visits


def select(programs, tables, rows):
    strict = (rows["strict"] == rows["truth"]).astype("i1")
    delta = (rows["free"] == rows["truth"]).astype("i1")-strict
    score, visits = score_bank(tables, rows["events"], delta)
    score += int(strict.sum())
    best = int(score.argmax())
    key = programs[best]
    return {"index": best, "program": key.hex(), "stationary_bound": str(ranked.exposure(key)),
            "after_shift": switch_bound(key), "correct": int(score[best]),
            "strict": int(strict.sum()), "free": int(strict.sum()+delta.sum()),
            "visits": int(visits[best]), "ties": int((score == score[best]).sum()),
            "affected_rows": int((delta != 0).sum())}, score, visits


def run(output, check=False):
    start = perf_counter()
    cfg, bank = read(CONFIG), read(BANK)
    if not check:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
    programs = catalogues(cfg)
    tables = {k: np.array([ranked.table(p) for p in v]) for k, v in programs.items()}
    sources = {k: pools(k, True) for k in KEYS}
    seeds = [row["seed"] for row in bank["groups"][KEYS[0]]["models"]]
    if len(seeds) != 20 or seeds[0] != cfg["deployment_seed"]:
        raise ValueError("incorrect seed bank")
    trials = []
    record = {"config": cfg, "pools": {k: v[2] for k, v in sources.items()},
              "candidates": {k: sha256(b"".join(v)).hexdigest() for k, v in programs.items()},
              "catalogue": certificate(), "seeds": seeds, "fits": [],
              "shared_candidates": len(set.intersection(*(set(v) for v in programs.values())))}
    times = []
    for i, seed in enumerate(seeds):
        t0 = perf_counter()
        train, models = [], {}
        for key, (raw, labels, _) in sources.items():
            info = bank["groups"][key]["models"][i]
            block = binary(key, info)
            if info["seed"] != seed or sha256(block).hexdigest() != info["sha256"]:
                raise ValueError("sensor checkpoint mismatch")
            models[key] = info["sha256"]
            train.append(training_rows(cfg, fixed.decode(block), raw, labels, int(key[0]), seed))
        rows = {k: np.vstack([group[k] for group in train]) for k in train[0]}
        fit = {"seed": seed, "models": models, "labels": rows["truth"].size}
        elapsed = {"seed": seed, "signals": perf_counter()-t0}
        # Alternate evaluation order for timing without changing any score or candidate.
        for kind in KINDS[::1 if i % 2 == 0 else -1]:
            before = perf_counter()
            fit[kind], rows[kind+"_score"], rows[kind+"_visits"] = select(programs[kind], tables[kind], rows)
            elapsed[kind] = perf_counter()-before
        trials.append(rows)
        record["fits"].append(fit)
        times.append(elapsed)
        print(seed, *(fit[k]["program"] for k in KINDS), flush=True)
    arrays = {k: np.stack([row[k] for row in trials]) for k in trials[0]}
    arrays.update({kind+"_programs": np.array([list(p) for p in cat], dtype="u1")
                   for kind, cat in programs.items()})
    record["archive_sha256"] = save(output/"training.npz", arrays, check)
    record["labels"] = int(arrays["events"].size)
    record["transitions_per_search_family"] = record["labels"]*cfg["pool"]
    if check:
        if read(output/"receipt.json") != record:
            raise ArithmeticError("training replay differs")
    else:
        write(output/"receipt.json", record)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-start,
              "per_seed_seconds": times, "scope": "CPU fit of gates on frozen neural sensors. Includes discrete "
              "search. Excludes original AXF1 training, which both controls share."})
    print(record["transitions_per_search_family"], "candidate transitions per family")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
