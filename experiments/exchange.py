"""New streams for exchange-constrained routing. See research/EXCHANGE_PROTOCOL.md."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from axiom.connectome.courier import PERMS, WORDS, numerical, word
from axiom.quantisation import fixed
from axiom.router import exchange as ex
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from datasets.handwriting import population
from datasets.utterances import corpus
from experiments.binding import CONFIG as BINDING, inputs, save
from experiments.courier import board, SCHEDULE
from experiments.evidence import read, write, space, provenance, stats
from experiments.faces import crossed, parts, draw
from experiments.fixed_faces import SOURCES as BASE, binary, distributions

CONFIG = ROOT/"configs/exchange.json"
SOURCES = [*BASE, "research/EXCHANGE_PROTOCOL.md", "configs/exchange.json", "axiom/router/exchange.py",
           "experiments/exchange.py", "experiments/exchange_checks.py"]
STORAGE = {"frame": 0, "axf": 1, "strict251": 1, "free155": 1, "strict155": 1, "rank": 1,
           "repeat": 1, "rank_wide": 2, "bayes": 192}
METHODS = list(STORAGE)
PAIRS = list(combinations(range(4), 2))


def check_config(cfg):
    if (cfg["protocol"] != "axiom-exchange-v1" or cfg["rank_limit"] != ex.RANK
            or cfg["streak"] != ex.STREAK or cfg["hazard"] != .08
            or cfg["length"] != 128 or cfg["streams"] != 40 or cfg["block"] != 32
            or cfg["schedule"] != ["drift", "independent", "bursts", "swaps"]):
        raise ValueError("unexpected study settings")


def twin(x, missing):
    y = x.copy()
    y[missing] = x[missing].reshape(-1, 2)[:, ::-1].ravel()
    return y


def camera(visual, perms):
    return np.take_along_axis(visual, np.argsort(perms, axis=1), axis=1)


def generate(cfg, labels, first):
    base = draw(cfg, labels, first)
    n = len(base["truth"])
    links = base.pop("links")
    base.pop("lag")
    drift, independent = (links[SCHEDULE.index(s)] for s in ("drift", "independent"))
    # Generate the switching and partial change kernels independently of the main cases.
    switching = np.empty_like(drift)
    swaps = np.empty_like(drift)
    masks = np.repeat(base.pop("missing")[None], 4, axis=0)
    table = {tuple(p): i for i, p in enumerate(PERMS)}
    for i in range(cfg["streams"]):
        r1, r2, r3 = [np.random.default_rng([cfg["seed"], first, i, k]) for k in (7, 8, 9)]
        for t in range(cfg["length"]):
            j = i*cfg["length"]+t
            if t == 0 or (t//cfg["block"]) % 2 or r1.random() < cfg["hazard"]:
                active = r1.integers(24)
            switching[j] = active
            if t == 0:
                pair = PERMS[r2.integers(24)].copy()
            elif r2.random() < cfg["swap_chance"]:
                a, b = PAIRS[r2.integers(6)]
                pair[a], pair[b] = pair[b], pair[a]
            swaps[j] = table[tuple(pair)]
            if r3.random() < .75:
                masks[3, j] = [False, False, True, True]
    links = np.stack([drift, independent, switching, swaps])
    # Under the mirrored task swap hidden examples and the corresponding wiring rows.
    # Assert identical packet indices. This also covers physical duplicates of a digit.
    mirror, observed = [], []
    for p, m in zip(PERMS[links], masks, strict=True):
        idx = camera(base["visual_ids"], p)
        if (not np.array_equal(idx, camera(twin(base["visual_ids"], m), twin(p, m)))
                or not np.array_equal(base["voice_ids"][~m], twin(base["voice_ids"], m)[~m])):
            raise ArithmeticError("mirror changed the observation")
        mirror.append(ex.flip(base["truth"], m))
        observed.append(idx)
    base.update(links=links, erasures=masks, mirror_truth=np.stack(mirror), camera_ids=np.stack(observed))
    # Navigation depends on the itinerary and board. Only the true itinerary can yield delivery.
    base["navigation"] = np.array([board(base, j, cfg).run(WORDS[code])
                                   for j, code in enumerate(base["truth"])], dtype="<u2")
    if base["navigation"].shape != (n, 6):
        raise ArithmeticError("bad paths")
    return base


def prior(state, start):
    before = np.full_like(state, start)
    before[:, 1:] = state[:, :-1]
    return before.ravel()


def wide_filter(values, initial=None):
    """Original 251-support recurrence with a separate one-byte run counter."""
    if initial is None:
        initial = (None, np.zeros(len(values), dtype="u1"))
    prev, current = initial
    ids = fixed.memory(values, prev)
    old = prior(ids, fixed.RESET).reshape(ids.shape)
    if prev is not None:
        old[:, 0] = prev
    score = np.take_along_axis(values, np.minimum(old, 23)[:, :, None], axis=2)
    hits = (old < 24) & (old == ids) & ((values >= score).sum(2) <= ex.RANK)
    counts = np.empty_like(ids)
    for t in range(hits.shape[1]):
        current = np.where(hits[:, t], np.minimum(current+1, ex.STREAK), 0).astype("u1")
        counts[:, t] = current
    return ids, counts


def filter_states(values, length):
    e = values.reshape(-1, length, 24)
    half = length//2
    thin, ranks = ex.stream(e)
    repeat, repeat_ranks = ex.stream(e, use_rank=False)
    full, count = wide_filter(e)
    if not np.array_equal(ex.SUPPORT[thin], ex.SUPPORT[repeat]) or not np.array_equal(ranks, repeat_ranks):
        raise ArithmeticError("run counter changed the underlying support")
    for ids, require in ((thin, True), (repeat, False)):
        ids2, ranks2 = ex.stream(e[:, half:], ids[:, half-1].copy(), use_rank=require)
        if not np.array_equal(ids2, ids[:, half:]) or not np.array_equal(ranks2, ranks[:, half:]):
            raise ArithmeticError("EX1 byte restoration failed")
    w2 = wide_filter(e[:, half:], (full[:, half-1].copy(), count[:, half-1].copy()))
    if not all(np.array_equal(whole[:, half:], part) for whole, part in zip((full, count), w2, strict=True)):
        raise ArithmeticError("two-byte restoration failed")
    return {"thin": thin, "repeat": repeat, "full": full, "counter": count, "ranks": ranks}


def decide(a, b, length):
    if (type(length) is not int or not 1 <= length <= 512 or 512 % length
            or len(a) % length):
        raise ValueError("whole streams must tile the 512-row working block")
    values = fixed.likelihood(a, b)
    states = filter_states(values, length)
    before = prior(states["thin"], ex.RESET)
    full = prior(states["full"], fixed.RESET)
    limits = {"rank": ex.RUN[before], "repeat": ex.RUN[prior(states["repeat"], ex.RESET)],
              "rank_wide": prior(states["counter"], 0)}
    choices = np.empty((len(METHODS), len(a)), dtype="u1")
    for s in parts(len(a)):
        block = ex.components(a[s], b[s])
        original = ex.decisions(block, full[s])
        reduced = ex.decisions(block, ex.SUPPORT[before[s]])
        rows = {"frame": block[2], "axf": original["free"], "strict251": original["strict"],
                "free155": reduced["free"], "strict155": reduced["strict"]}
        for name, counter in limits.items():
            pair = original if name == "rank_wide" else reduced
            rows[name] = np.where(counter[s] == ex.STREAK, pair["free"], pair["strict"])
        # Reuse integer likelihoods and products, retain all 24 beliefs in binary64.
        p = numerical(values[s], length)[0]
        rows["bayes"] = word(block[0]*np.einsum("bp,bpx->bx", p, block[1], optimize=False))
        choices[:, s] = np.stack([rows[k] for k in METHODS])
    return {"orders": choices, **{k: v.ravel() for k, v in states.items()}}


def count_visits(data, cfg):
    checked = 0
    for j in range(0, len(data["truth"]), cfg["length"]//4):
        env = board(data, j, cfg)
        for output in np.unique(data["orders"][..., j]):
            returned = env.run(WORDS[output])[0]
            correct = output == data["truth"][j]
            if (correct and returned) != (correct and data["navigation"][j, 0]):
                raise ArithmeticError("delivery factorisation failed")
            checked += 1
    return checked


def compare(cfg, data, offset):
    truth, altered = data["truth"], data["mirror_truth"][offset]
    orders = data["orders"][:, offset]
    exact = orders == truth
    physical = data["navigation"][:, 0].astype(bool)
    delivered = exact & physical
    mirror = orders == altered
    paired = exact.astype("i1") + mirror.astype("i1")
    for method in ("strict251", "strict155"):
        if not np.array_equal(paired[:, METHODS.index(method)], paired[:, 0]):
            raise ArithmeticError("strict paired accuracy changed")
    rates = {}
    alternate = ex.flip(orders[:, 0].ravel(), np.tile(data["erasures"][offset], (len(orders), 1)))
    alternate = alternate.reshape(orders[:, 0].shape)
    views = {"delivered": delivered, "orders": exact}
    cells = {k: v.reshape(len(v), len(METHODS), cfg["streams"], cfg["length"]).mean(-1)
             for k, v in views.items()}
    for j, name in enumerate(METHODS):
        row = {k: {"models": stats(c[:, j].mean(1)), "streams": stats(c[:, j].mean(0)),
                   "per_cell": c[:, j].tolist()} for k, c in cells.items()}
        row.update(mirror_only=float(mirror[:, j].mean()), paired=float(paired[:, j].mean()/2),
                   outside=int(((orders[:, j] != orders[:, 0]) & (orders[:, j] != alternate)).sum()),
                   won=int((delivered[:, j] & ~delivered[:, 0]).sum()),
                   lost=int((~delivered[:, j] & delivered[:, 0]).sum()),
                   by_side={str(s): float(delivered[:, j, data["side"] == s].mean()) for s in cfg["sizes"]},
                   deployment_seed_211=float(delivered[0, j].mean()))
        if name in ("rank", "repeat", "rank_wide"):
            if name == "rank_wide":
                counter = data["counter"][:, offset]
            else:
                counter = ex.RUN[data["thin" if name == "rank" else "repeat"][:, offset]]
            active = prior(counter.reshape(-1, cfg["length"]), 0).reshape(counter.shape) == ex.STREAK
            ref = METHODS.index("strict251" if name == "rank_wide" else "strict155")
            changed = orders[:, j] != orders[:, ref]
            if (changed & ~active).any() or int(changed.sum()) != row["outside"]:
                raise ArithmeticError("invalid exception")
            row["exceptions"] = int(active.sum())
            row["exceptions_fraction"] = float(active.mean())
            row["exceptions_won"] = int((changed & delivered[:, j]).sum())
            row["exceptions_lost"] = int((changed & delivered[:, ref]).sum())
        i = np.arange(len(truth)) % cfg["length"]
        if cfg["schedule"][offset] == "bursts":
            row["switch"] = {}
            for label, trigger in (("fresh", 1), ("persistent", 2)):
                indices = ((i//cfg["block"]) % 2 == trigger % 2) & (i >= cfg["block"])
                row["switch"][label] = {
                    "success": [float(delivered[:, j, indices & (i % cfg["block"] == lag)].mean())
                                for lag in range(cfg["block"])]}
                if name in ("rank", "repeat", "rank_wide"):
                    row["switch"][label]["exceptions"] = [
                        float(active[:, indices & (i % cfg["block"] == lag)].mean()) for lag in range(cfg["block"])]
        rates[name] = row
    contrasts = {event: {left+"_minus_"+right: crossed(c[:, METHODS.index(left)], c[:, METHODS.index(right)])
                 for left in ("rank", "strict155", "strict251", "rank_wide", "axf")
                 for right in METHODS if right != left} for event, c in cells.items()}
    return {"rates": rates, "paired_effects": contrasts, "decisions": int(exact[:, 0].size),
            "navigation": float(physical.mean())}


def criteria(cfg, schedules):
    drift = schedules["drift"]["paired_effects"]["delivered"]
    iid = schedules["independent"]["paired_effects"]["delivered"]
    return {"drift": drift["rank_minus_frame"]["working_ci95"][0] > cfg["minimum_gain"],
            "independent": iid["rank_minus_frame"]["working_ci95"][0] > -cfg["maximum_delivery_loss"],
            "exception": drift["rank_minus_strict155"]["working_ci95"][0] > 0,
            "preserved": drift["rank_minus_axf"]["working_ci95"][0] > -cfg["maximum_stable_loss"]}


def timed(a, b, expected):
    result = []
    for _ in range(7):
        start = perf_counter_ns()
        e = fixed.likelihood(a, b)
        code = ex.stream(e[None])[0]
        before = prior(code, ex.RESET)
        pair = ex.decisions(ex.components(a, b), ex.SUPPORT[before])
        chosen = np.where(ex.RUN[before] == ex.STREAK, pair["free"], pair["strict"])
        result.append((perf_counter_ns()-start)/len(a)/1000)
        if not np.array_equal(chosen, expected):
            raise ArithmeticError("timing changed choices")
    return result


def run(output, check=False):
    from experiments.exchange_checks import certificate

    start = perf_counter()
    cfg = read(CONFIG)
    check_config(cfg)
    if not check:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
    record = {"config": cfg, "methods": METHODS, "persistent_bytes": STORAGE, "groups": {},
              "certificate": certificate(), "axf_model_bytes": fixed.SIZE,
              "numpy_additional_shared_tables": sum(x.nbytes for x in (ex.SUPPORT, ex.RUN, ex.OBJECTIVE))}
    runtime = {"numpy_rank_us": {}}
    for key in KEYS:
        first = int(key[0])
        labels, _, meta = inputs(read(BINDING), first)
        raw = corpus(first, False)[0], population(list(map(int, key)), train=False)[0]
        data = generate(cfg, labels, first)
        cases, models = [], []
        for i, model in enumerate(meta["models"]):
            block = binary(key, model)
            if not i and block != (ROOT/"exports"/("AXIOM-FACES-"+key)/"model.axf").read_bytes():
                raise ValueError("released sensor mismatch")
            models.append(sha256(block).hexdigest())
            sample = fixed.decode(block)
            scored = []
            for j, name in enumerate(cfg["schedule"]):
                a, camera_pool = distributions(sample, raw, {**data, "missing": data["erasures"][j]})
                b = camera_pool[data["camera_ids"][j]]
                predictions = decide(a, b, cfg["length"])
                scored.append(predictions)
                if not i and j == 0 and not check:
                    n = cfg["length"]
                    runtime["numpy_rank_us"][key] = timed(a[:n], b[:n], predictions["orders"][METHODS.index("rank"), :n])
            cases.append(scored)
            print(key, model["seed"], "complete", flush=True)
        data.update({k: np.stack([[case[k] for case in group] for group in cases]) for k in cases[0][0]})
        results = {name: compare(cfg, data, j) for j, name in enumerate(cfg["schedule"])}
        group = {"schedules": results, "models_sha256": models, "population": meta,
                 "gates": criteria(cfg, results), "sampled_paths": count_visits(data, cfg),
                 "archive_sha256": save(output/(key+".npz"), data, check)}
        record["groups"][key] = group
        for name, res in results.items():
            print(key, name, {k: round(v["delivered"]["models"]["mean"], 5)
                              for k, v in res["rates"].items()}, flush=True)
        print("gates", group["gates"], flush=True)
    record["gates"] = {k: all(g["gates"][k] for g in record["groups"].values())
                       for k in record["groups"]["0123"]["gates"]}
    if check:
        if read(output/"receipt.json") != record:
            raise ArithmeticError("exchange evidence differs")
    else:
        write(output/"receipt.json", record, compact=True)
        runtime.update(source=provenance(SOURCES), seconds=perf_counter()-start,
                       scope="Batched integer readout and EX1 update on 128 drift packets. Excludes sensor models, "
                             "tables, simulator, IO and process startup. Total seconds includes experiment and saving.")
        write(output/"runtime.json", runtime)
    print(record["gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
