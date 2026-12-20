"""Small, stateless experiments for the local sensor studio. NumPy only."""
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np

from axiom.auditing import hash_file
from axiom.compiler import SYMBOLS, reference
from axiom.compiler.binding import fuse
from axiom.compiler.replies import encode, decode, expected_replies
from axiom.learning.pen import fit
from axiom.quantisation import glyph, speech, joint
from axiom.router.acquisition import acquire
from axiom.router.alignment import WORDS, mass, combine, answers, marginals
from axiom.router.certified import TOTAL, integer_rows, certify, verify
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS, pair
from datasets.handwriting import population
from datasets.pen import shuffled, split
from datasets.utterances import corpus, oracle

ARCHIVE = ROOT/"reports/alignment-v1"
REGIMES = ("aligned", "rotation", "permutation", "unrelated")
METHODS = ("mixture", "voice", "paired", "rotation", "permutation", "fallback", "marginals", "oracle")
LAYOUT = (0, 1, 2, 3) * 2


def _json(path):
    return json.loads(path.read_bytes())


def _integer(cfg, name, default, minimum, maximum):
    x = cfg.get(name, default)
    if type(x) is not int or not minimum <= x <= maximum:
        raise ValueError("out of range " + name)
    return x


def _choice(cfg, name, options):
    value = cfg.get(name, options[0])
    if not isinstance(value, str) or value not in options:
        raise ValueError("unknown " + name)
    return value


@lru_cache(maxsize=1)
def _receipt():
    r = _json(ARCHIVE/"receipt.json")
    cfg = r["config"]
    if (cfg["protocol"] != "axiom-alignment-v1" or tuple(cfg["layout"]) != LAYOUT
            or tuple(cfg["regimes"]) != REGIMES or cfg["cases"] != 2048 or cfg["prior"] != [.25]*4):
        raise ValueError("unsupported sensor experiment")
    return r


@lru_cache(maxsize=2)
def _bank(key):
    r = _receipt()
    meta = r["groups"][key]
    path = ARCHIVE/(key+".npz")
    if hash_file(path) != meta["archive_sha256"]:
        raise ValueError("unrecognised fixture")
    with np.load(path, allow_pickle=False) as d:
        data = {name: d[name] for name in ("voice_ids", "visual_ids", "codes", "truth", "x", *REGIMES[1:])}
        data["saved"] = d["predictions"][0].copy()
    for array in data.values():
        array.flags.writeable = False
    return data


def _worlds(operands):
    states = np.empty((9, 256), dtype=np.int64)
    states[0] = operands[0]
    for i, v in enumerate(LAYOUT):
        a, b = states[i], operands[i+1]
        states[i+1] = np.choose(WORDS[:, v], ((a+b)%8, a^b, np.minimum(a, b), np.maximum(a, b)))
    return states


def _decision_proof(p, operands, name):
    weights = integer_rows(p)
    proof = certify(weights, LAYOUT, operands)
    if not verify(proof, weights, LAYOUT, operands):
        raise ValueError("failed decision certificate")
    return {"method": name, "answer": proof.answer, "bits": proof.bits, "visited": proof.visited,
            "lower": proof.lower[proof.answer]/TOTAL, "upper_rival": proof.upper_rival/TOTAL,
            "integer_weights": weights.tolist(), "lower_integers": [str(i) for i in proof.lower],
            "residual_integer": str(proof.residual), "denominator": str(TOTAL), "verified": True}


def _select_case(cfg, data, region):
    """Optional *display* filter uses frozen results only for choosing an example."""
    index = _integer(cfg, "case", 0, 0, 2047)
    pick = _choice(cfg, "find", ("any", "rescue", "loss", "mistake", "conflict", "both"))
    if pick == "any":
        return index, None
    saved = data["saved"][region]
    mixed, voice, paired = [saved[_receipt()["methods"].index(k)] for k in ("mixture", "voice", "paired")]
    truth = data["truth"]
    mask = {"rescue": (mixed == truth) & (voice != truth),
            "loss": (mixed != truth) & (voice == truth),
            "mistake": mixed != truth, "conflict": mixed != paired,
            "both": (mixed != truth) & (voice != truth)}[pick]
    choices = np.flatnonzero(mask)
    if not len(choices):
        raise ValueError("no cases for this display filter")
    return int(choices[np.searchsorted(choices, index, side="right") % len(choices)]), len(choices)


def model_asset(key):
    """Serve only the two audited, frozen INT8 models from this checkout."""
    if not isinstance(key, str) or key not in KEYS:
        raise ValueError("unknown alphabet")
    folder = ROOT/"exports"/("AXIOM-SENSORS-"+key)
    manifest = joint.inspect(folder)
    reference = _json(ROOT/"reports/joint-v1a/receipt.json")["groups"][key]["models"][0]
    raw = (folder/"model.axj").read_bytes()
    if (reference["seed"] != 211 or sha256(raw).hexdigest() != reference["sha256"][0]
            or manifest["precision"] != [8, 8] or joint.sections(raw) != pair(key)):
        raise ValueError("unexpected AXJ1 package")
    return raw


def _acquisition(key, x, features, images, ids, a, table, optical):
    """Fresh optical requests on the same input. Never pass the panel's dense image scores."""
    raw = model_asset(key)
    reads = []

    def all_images():
        reads.extend(range(4))
        return images[ids]

    decision = joint.decode(raw).predict(x, features, all_images)
    if decision["images"] != len(reads):
        raise ValueError("incorrect AXJ1 read count")
    plans = {"five": {"answer": int(decision["answer"]), "margin": decision["bound"],
                      "requests": reads, "branch": decision["route"]}}
    for policy in ("optimal_discrete", "information", "fixed"):
        requested = []

        def fetch(rows, j):
            if rows.tolist() != [0] or j in requested:
                raise ValueError("invalid optical request")
            requested.append(j)
            return optical.probabilities(images[ids[j:j+1]])

        result = acquire(a, table, fetch, policy)
        if requested != [int(j) for j in result.route[0] if j >= 0]:
            raise ValueError("incorrect read trace")
        plans[policy] = {"answer": int(result.actions[0]), "margin": float(result.minimum_gap[0]),
                         "requests": requested, "fallback": bool(result.fallback[0])}
    return {"plans": plans, "bytes": len(raw), "sha256": sha256(raw).hexdigest(), "guard": joint.GUARD}


def sensor(cfg):
    key = _choice(cfg, "alphabet", KEYS)
    regime = _choice(cfg, "regime", REGIMES)
    method = _choice(cfg, "method", METHODS)
    order = cfg.get("order", [0, 1, 2, 3])
    if (not isinstance(order, list) or len(order) != 4 or any(type(k) is not int for k in order)
            or sorted(order) != [0, 1, 2, 3]):
        raise ValueError("invalid visual permutation")
    swapped = order != [0, 1, 2, 3]
    if swapped and cfg.get("find", "any") != "any":
        raise ValueError("restore the recorded order before using the case filter")
    r = _receipt()
    data = _bank(key)
    region = REGIMES.index(regime)
    index, count = _select_case(cfg, data, region)
    x = data["x"][index].astype(int)
    a_ids = data["voice_ids"][index]
    paired_ids = data["visual_ids"][index]
    b_ids = data[regime if region else "visual_ids"][index][order]
    voices, _, row_a = corpus(int(key[0]), False)
    images, _, row_b = population(list(map(int, key)), train=False)
    va, vb = pair(key)
    model = {"seed": 211, "voice": sha256(va).hexdigest(), "visual": sha256(vb).hexdigest()}
    if model != r["groups"][key]["population"]["models"][0]:
        raise ValueError("unrecognised sensor model")
    voice_model = speech.decode(va)
    a = .99*voice_model.probabilities(voices[a_ids])[None]+.0025
    optical = glyph.decode(vb)
    states = _worlds(x)
    reading = _acquisition(key, x, voices[a_ids], images, b_ids, a, states[-1:], optical)
    # Only the display, controls and replay below unconditionally use all images.
    b = .99*optical.probabilities(images[b_ids])[None]+.0025
    d, regimes = combine(a, b)
    d["paired"] = d["aligned"]
    d["fallback"] = d["voice"] if (a.argmax(2) != b.argmax(2)).any() else d["paired"]
    d["marginals"] = mass(marginals(d["mixture"]))
    # Only the marked oracle control gets privileged access to the correct links.
    ideal = .99*optical.probabilities(images[paired_ids])[None]+.0025
    d["oracle"] = d["voice"] if regime == "unrelated" else combine(a, ideal)[0]["aligned"]
    predictions = {}
    for m in METHODS:
        scores = answers(d[m], states[-1:])[0]
        predictions[m] = {"answer": int(scores.argmax()), "scores": scores.tolist()}
        if not swapped and scores.argmax() != data["saved"][region, r["methods"].index(m), index]:
            raise ValueError("live sensor replay disagrees with the archive")
    if any(p["answer"] != predictions["mixture"]["answer"] for p in reading["plans"].values()):
        raise ValueError("early decision disagrees with full order model")
    weights = d[method]
    trace = [answers(weights, s[None])[0].tolist() for s in states]
    posterior = marginals(weights)[0]
    cert = _decision_proof(fuse(a, b)[0], x, "paired")
    cert_voice = _decision_proof(a[0], x, "voice")
    # Reference labels and the answer enter after all predictions.
    codes = data["codes"][index]
    truth = int(data["truth"][index])
    if truth != reference(tuple(SYMBOLS[codes[i]] for i in LAYOUT), x.tolist()):
        raise ValueError("reference mismatch")
    return {"source": "live local inference on archived UCI features and simulated correspondences",
            "alphabet": key, "regime": regime, "method": method, "case": index, "order": order,
            "frozen_replay": not swapped, "filter_size": count, "model": model,
            "archive_sha256": r["groups"][key]["archive_sha256"],
            "layout": LAYOUT, "operands": x.tolist(), "truth": truth, "codes": codes.tolist(),
            "voice_ids": row_a[a_ids].tolist(), "visual_ids": row_b[b_ids].tolist(),
            "speech_features": voices[a_ids].tolist(), "blocks": images[b_ids].tolist(),
            "standardized": ((voices[a_ids]-voice_model.mean)/voice_model.std).tolist(),
            "voice": a[0].tolist(), "visual": b[0].tolist(), "symbols": posterior.tolist(),
            "regimes": regimes[0].tolist(), "predictions": predictions, "trace": trace,
            "certificates": [cert, cert_voice], "acquisition": reading}


def evidence():
    r = _receipt()
    rows = {}
    for key, meta in r["groups"].items():
        rows[key] = {}
        for name, block in meta["regimes"].items():
            rows[key][name] = {"accuracy": {m: block["summary"][m]["accuracy"] for m in METHODS},
                "brier": {m: block["summary"][m]["brier"] for m in METHODS},
                "delta": {m: {k: block["paired_improvement"]["mixture vs "+m]["accuracy"][k]
                              for k in ("mean", "ci95", "wins", "losses", "ties")}
                          for m in METHODS if m != "mixture"}}
    plan = _json(ROOT/"reports/acquisition-v1a/receipt.json")
    skip = _json(ROOT/"reports/skip-v1/receipt.json")
    cost = {}
    for key in KEYS:
        summary = plan["groups"][key]["regimes"]["average"]["summary"]
        fast = skip["groups"][key]["paths"]["end_to_end"]
        cost[key] = {"programs": plan["config"]["cases"],
                     "skip": fast["mean_skipped"]["five"],
                     "changed": fast["differences_from_full"]["five"],
                     "policies": {m: {"reads": summary[m]["reads"],
                                      "changed": summary[m]["disagreements"]} for m in
                                  ("full", "fixed", "information", "optimal_discrete", "threshold")}}
    return {"source": "historical alignment-v1", "cases": r["config"]["cases"],
            "prior": r["config"]["prior"], "rows": rows,
            "acquisition": {"cases": skip["cases"], "source": "acquisition-v1a and skip-v1", "rows": cost}}


@lru_cache(maxsize=16)
def _allowed(q, width):
    return tuple((i, j, reference((a, b), q, width))
                 for i, a in enumerate(SYMBOLS) for j, b in enumerate(SYMBOLS))


def infer_prefix(n, width, questions):
    """Read only the observed prefix. Reveal a label when its domain is a singleton."""
    domains = [set(range(4)) for _ in range(n)]
    log, edges = [], []
    for i, j, a, b, c, reply in questions:
        choices = [(u, v) for u, v, z in _allowed((a, b, c), width) if z == reply and (i != j or u == v)]
        edges.append((i, j, choices))
        changed = True
        while changed:
            changed = False
            for left, right, allowed in edges:
                valid = [(u, v) for u, v in allowed if u in domains[left] and v in domains[right]]
                if not valid:
                    raise ValueError("impossible observation")
                for k, item in enumerate((left, right)):
                    keep = {t[k] for t in valid}
                    if keep != domains[item]:
                        domains[item] = keep
                        changed = True
        log.append(sum(len(s) == 1 for s in domains))
    return [sorted(s) for s in domains], log


def _evaluate(support, labels, abc):
    if not len(support):
        return None
    _, (x, y, _), _ = split(abc)
    model = fit(support, np.eye(4)[labels], abc[0])
    return {"correct": int((model.predict(x) == y + abc[0]).sum()), "n": len(y), "support": len(labels)}


def lesson(cfg):
    """AXR1 interaction and a fresh ridge fit with a fixed, disjoint writer test split."""
    key = _choice(cfg, "alphabet", KEYS)
    n = _integer(cfg, "n", 16, 4, 48)
    width = _integer(cfg, "width", 4, 2, 4)
    seed = _integer(cfg, "seed", 211, 0, 99999)
    abc = tuple(map(int, key))
    x, y, ids = shuffled(abc, seed, 370921)
    packet, trace = encode(n, width, oracle(y[:n]))
    if decode(packet) != trace:
        raise ValueError("packet replay mismatch")
    questions = trace.transcript.questions
    step = _integer(cfg, "step", len(questions), 0, len(questions))
    domains, log = infer_prefix(n, width, questions[:step])
    known = [i for i, d in enumerate(domains) if len(d) == 1]
    recovered = np.array([domains[i][0] for i in known], dtype=np.int64)
    if not np.array_equal(y[known], recovered) or (step == len(questions) and len(known) != n):
        raise ValueError("reply interpretation differs from reference")
    # Matched numbers of interactions and matched raw reply bits are different controls.
    bits = step*width
    direct = min(n, bits//2)
    scores = {"adaptive": _evaluate(x[known], recovered, abc),
              "single": _evaluate(x[:step], y[:step], abc), "bits": _evaluate(x[:direct], y[:direct], abc)}
    return {"source": "live PenDigits fit, simulated truthful replies, reversed writer split",
            "alphabet": key, "seed": seed, "width": width, "n": n, "steps": len(questions), "step": step,
            "rows": ids[:n].tolist(), "points": x[:n].reshape(n, 8, 2).tolist(),
            "known": len(known), "domains": domains, "log": log, "questions": questions[:step],
            "lengths": trace.lengths[:step], "raw_bits": bits, "coded_bits": sum(trace.lengths[:step]),
            "packet": packet.hex() if step == len(questions) else None, "scores": scores,
            "theory": [{"width": w, "expected": float(expected_replies(n, w)),
                        "asymptotic_rate": rate} for w, rate in ((2, "1"), (3, "19/13"), (4, "7/4"))]}
