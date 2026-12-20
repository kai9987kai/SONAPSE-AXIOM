"""Stateless, auditable Courier dashboard. Recompute decisions on a prefix only."""
from functools import lru_cache
from hashlib import sha256
import json
from time import perf_counter_ns

import numpy as np

from axiom import fixed_ui
from axiom.auditing import hash_file
from axiom.connectome import wiring
from axiom.connectome.courier import SHIFTS, WORDS, numerical, prepare, recurrence, word
from axiom.memory import faces, posterior
from axiom.quantisation import courier
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS, pair
from axiom.studio import _integer, _choice
from datasets.handwriting import population
from datasets.utterances import corpus
from environments.courier import Courier, MAPS

CORPORA = {"initial": "courier-v1", "followup": "posterior-v1", "crossed": "faces-v1a"}
SCHEDULES = ("drift", "fixed", "independent", "forced")
MODELS = ("ordinal", "frame", "mask", "confidence", "byte", "graph", "uniform_set", "union", "bayes")
COST = dict(ordinal=3, frame=0, mask=3, confidence=1, byte=1, graph=2, uniform_set=3, union=3, bayes=192, fixed=1)
FIELDS = {"alphabet", "corpus", "case", "schedule", "method", "map", "reset", "block"}


@lru_cache(maxsize=3)
def _report(corpus):
    r = json.loads((ROOT/"reports"/CORPORA[corpus]/"receipt.json").read_bytes())
    cfg = r["config"]
    if corpus == "crossed":
        valid = (cfg["protocol"] == "axiom-faces-v1" and cfg["streams"] == 40
                 and cfg["schedule"] == ["drift", "independent"] and r["steps"] == 5120)
    else:
        valid = cfg["cases"] == 512 and set(cfg["schedule"]) == set(SCHEDULES) and cfg["missing"] == 2
    if not valid or cfg["length"] != 128 or cfg["hazard"] != .08:
        raise ValueError("unexpected mission contract")
    return r


def model_asset(key):
    if key not in KEYS:
        raise ValueError("unknown model")
    path = ROOT/"exports"/("AXIOM-COURIER-"+key)
    raw = (path/"model.axw").read_bytes()
    info = courier.inspect(path)
    if (courier.sections(raw) != pair(key) or info["sha256"] != sha256(raw).hexdigest()
            or _report("initial")["groups"][key]["population"]["models"][0]
            != {"seed": 211, **info["section_sha256"]}):
        raise ValueError("unrecognised courier asset")
    return raw


@lru_cache(maxsize=6)
def _cases(key, corpus):
    path = ROOT/"reports"/CORPORA[corpus]/(key+".npz")
    if hash_file(path) != _report(corpus)["groups"][key]["archive_sha256"]:
        raise ValueError("mission archive hash mismatch")
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in ("missing", "voice_ids", "visual_ids", "side", "world_seed",
                                  "truth", "links", "lag")}
        data.update({k: f[k][0].copy() for k in ("words", "nav")})
        if corpus == "crossed":
            data["codes"] = f["ordinal"][0].copy()
            info = _report(corpus)
            link_indices = [info["link_order"].index(x) for x in info["config"]["schedule"]]
            data["links"] = data["links"][link_indices]
            data["lag"] = data["lag"][link_indices]
            for field in ("byte", "graph", "confidence", "set"):
                data[field] = f[field][0].copy()
        else:
            data["codes"] = f["codes"][0].copy()
    for a in data.values():
        a.flags.writeable = False
    return data


def _observations(data, j, first, last, key):
    # A simulator-only permutation defines the observed camera order. No link,
    # truth or change flag is passed on to the inference functions below.
    sl = slice(first, last+1)
    order = np.argsort(wiring.PERMUTATIONS[data["links"][j, sl]], axis=1)
    ids = np.take_along_axis(data["visual_ids"][sl], order, axis=1)
    missing = data["missing"][sl]
    # Preserve the original matrix dimensions and row positions. Float32
    # kernels can change summation order in a short or uneven batch. Only
    # actually observed examples enter these zero-padded matrices.
    voices = corpus(int(key[0]), False)[0]
    images = population(list(map(int, key)), train=False)[0]
    selected = data["voice_ids"][sl][~missing]
    v, g = np.zeros_like(voices), np.zeros_like(images)
    v[selected] = voices[selected]
    g[ids] = images[ids]
    return v, g, missing, selected, ids


def _methods(signals):
    masks, edges, codes = recurrence(signals, 128)
    def active(m):
        return ((int(m) >> SHIFTS) & 1).astype("f8")

    prior, post = numerical(signals.likelihood, 128)
    methods = {"frame": (np.full(24, 1/24), b""),
               "mask": (active(masks[-1, 1]), int(masks[-1, 1]).to_bytes(3, "little")),
               "ordinal": (active(masks[-1, 2]), codes[-1].tobytes()),
               "bayes": (prior[-1], post[-1].astype("<f8").tobytes())}
    for method in ("confidence", "byte", "graph"):
        priors, states, _ = faces.stream(signals.likelihood[None], method)
        methods[method] = (priors[0, -1], states[0, -1].tobytes())
    for method in ("uniform_set", "union"):
        priors, states, _ = posterior.stream(signals.likelihood, method)
        methods[method] = (priors[-1], states[-1].tobytes())
    return methods, masks, edges, codes


def _decide(signals, prior, block):
    keep = np.ones(24, dtype=bool)
    if block != -1:
        keep = wiring.PERMUTATIONS[:, block//4] != block % 4
    active = keep*prior
    fallback = not active.any()
    if fallback:
        active = keep.astype("f8")
    active /= active.sum()
    raw = signals.speech[-1]*np.einsum("p,px->x", active, signals.images[-1], optimize=False)
    choice = int(word(raw))
    matrix = (active[:, None, None]*(wiring.PERMUTATIONS[:, :, None] == np.arange(4))).sum(0)
    return {"word": choice, "stations": WORDS[choice].tolist(), "mass": float(raw[choice]/raw.sum()),
            "matrix": matrix.tolist(), "support": int((active > 0).sum()), "fallback": fallback,
            "weights": active.tolist()}


def _context(key, source, schedule, case, reset):
    report = _report(source)
    data = _cases(key, source)
    raw = model_asset(key)
    j = report["config"]["schedule"].index(schedule)
    first = case if reset else case-case % 128
    model = courier.decode(raw)
    v, g, missing, selected, ids = _observations(data, j, first, case, key)
    start = perf_counter_ns()
    a = np.full((len(missing), 4, 4), .25)
    a[~missing] = .99*model.speech_model.probabilities(v)[selected]+.0025
    b = .99*model.visual_model.probabilities(g)[ids]+.0025
    v, g = v[selected], g[ids]
    signals = prepare(a, b, missing)
    methods, masks, edges, codes = _methods(signals)
    previous = codes[-2].tobytes() if len(codes) > 1 else bytes(3)
    revealed = int((~missing[-1]) @ (1 << np.arange(4)))
    check = model.predict(revealed, v[-2:], g[-1], previous)
    if (check["code"] != codes[-1].tobytes() or check["best"] != masks[-1, 2]
            or check["word"] != _decide(signals, methods["ordinal"][0], -1)["word"]):
        raise ValueError("standalone decoder disagrees")
    if not reset and not np.array_equal(codes[-1], data["codes"][j, case]):
        raise ValueError("archive and recomputed ordinal memory differ")
    meta = {"frames": len(codes), "model_sha256": sha256(raw).hexdigest(), "model_bytes": len(raw),
            "archive_sha256": report["groups"][key]["archive_sha256"], "seed": 211,
            "ordinal_code": check["code"].hex(), "ordinal_id": int.from_bytes(check["code"], "little"),
            "prior_code": previous.hex(), "strengths": wiring.strengths(edges[-1].tobytes()).tolist(),
            "event": check["event"], "best": check["best"], "inconsistent": bool(check["inconsistent"]),
            "ranks": list(wiring.decode(check["code"])), "active_history": [int(x).bit_count() for x in masks[:, 2]],
            "voice": check["voice"], "camera": check["camera"], "images": g[-1].tolist(),
            "speech_scores": a[-1].tolist(), "camera_scores": b[-1].tolist(),
            "features": v[-2:].tolist(), "revealed": revealed}
    return data, j, meta, signals, methods, start, (v, g, missing)


def trial(cfg):
    if not isinstance(cfg, dict) or cfg.keys()-FIELDS or type(cfg.get("reset", False)) is not bool:
        raise ValueError("unknown intervention")
    key = _choice(cfg, "alphabet", KEYS)
    source = _choice(cfg, "corpus", tuple(CORPORA))
    schedule = _choice(cfg, "schedule", SCHEDULES)
    method = _choice(cfg, "method", (*MODELS, "fixed"))
    mode = _choice(cfg, "map", MAPS)
    crossed = source == "crossed"
    if crossed and schedule not in ("drift", "independent"):
        raise ValueError("40-stream study supports drift and independent schedules")
    case = _integer(cfg, "case", 4, 1, 5120 if crossed else 512)-1
    block = _integer(cfg, "block", -1, -1, 15)
    reset = cfg.get("reset", False)
    axf = fixed_ui.model_asset(key)
    data, j, meta, signals, methods, start, visible = _context(key, source, schedule, case, reset)
    decisions = {m: _decide(signals, methods[m][0], block) for m in MODELS}
    decisions["fixed"], proof = fixed_ui.predict(axf, *visible, block)
    elapsed = (perf_counter_ns()-start)/1e6
    # Labels enter the evaluation only once all ten decisions have been made.
    report = _report(source)
    past = report["groups"][key]["schedules"][schedule]
    historical = past["results" if crossed else "summary"]
    env = Courier(int(data["world_seed"][case]), int(data["side"][case]))
    truth = int(data["truth"][case])
    outcomes = {}
    trace = None
    for m, value in decisions.items():
        itinerary = value["stations"]
        if m == method:
            counts, trace = env.run(itinerary, mode, trace=True)
        else:
            counts = env.run(itinerary, mode)
        y = value["word"]
        ref = "set" if m == "uniform_set" and crossed else m
        known = ref in report["methods"]
        if crossed and not reset and ref in ("set", "byte", "graph", "confidence"):
            if data[ref][j, case].tobytes() != methods[m][1]:
                raise ValueError("recomputed quantised state differs from archive")
        archived = None
        statistic = historical[ref]["models" if crossed else "delivery"] if known else None
        if crossed and m == "fixed":
            archived, statistic = fixed_ui.recorded(key, schedule, case, proof, reset, block,
                                                    counts[0] if mode == "local" else None)
        if known:
            index = report["methods"].index(ref)
            archived = int(data["words"][j, index, case])
            if not reset and block == -1:
                if y != archived or (mode == "local" and tuple(data["nav"][j, index, case]) != counts):
                    raise ValueError("live decision differs from saved reference")
        outcomes[m] = {"word": y, "stations": itinerary, "state_bytes": COST[m], "archive_word": archived,
                       "reached": bool(counts[0]), "ticks": counts[1], "correct": y == truth,
                       "success": y == truth and bool(counts[0]), "fallback": value["fallback"],
                       "historical": statistic}
    chosen = decisions[method]
    state = bytes([proof["after"]]) if method == "fixed" else methods[method][1]
    lag = int(data["lag"][j, case])
    return {"config": {"case": case+1, "alphabet": key, "schedule": schedule, "method": method,
                       "corpus": source, "reset": reset, "map": mode, "block": block},
            "sensors": meta, "world": env.describe(), "history": trace, "methods": outcomes,
            "decision": {**chosen, "state_hex": state.hex()}, "integer": proof,
            "truth": WORDS[truth].tolist(), "lag": None if lag == 255 else lag,
            "reference_link": wiring.PERMUTATIONS[int(data["links"][j, case])].tolist(),
            "inference_ms": elapsed, "protocol": report["config"]["protocol"],
            "crossed": {m: past["comparisons"]["byte_minus_"+m] for m in
                        ("confidence", "frame", "bayes", "ordinal", "graph", "set")} if crossed else None,
            "cases": 5120 if crossed else 512, "corpora": list(CORPORA),
            "scope": "Simulated pairings. Live prefix inference uses zero-padded sensor matrices with "
                     "only visible samples at their original indices. AXF1 uses only the visible rows and "
                     "sequential arithmetic. Timing includes all controllers and decoder checks, excludes "
                     "file reads and movement. Archive means use 20 seeds, "
                     "all missions in this study, original memory, unblocked links and local map."}
