"""Bounded, deterministic live experiments for the calibration lab. Inference needs NumPy only."""
from functools import lru_cache
import hashlib
import io
import json
import zipfile
import numpy as np
from axiom.compiler import SYMBOLS, reference
from axiom.compiler.active import IDS, PROBES, menu, select_small
from axiom.compiler.probes import catalogue
from axiom.compiler.width import tables, update as wide_update
from axiom.router.precision import plan
from axiom.quantisation.glyph import decode, inspect
from axiom.router.calibration import response_update, predict
from axiom.router.mapping import MAPS, MappingMemory, deployment_posterior, pair_mass
from axiom.runtime import ROOT
from datasets.handwriting import population

FOLDER = ROOT / "exports/AXIOM-GLYPH"
EXPECTED = "3539d60a8b6a40b77b3077d8a07a330d9ce49a4b690e5a3e69f4a7fde163c141"
PRECISION = ("one_extra", "second", "wide", "gain_wide")
POLICIES = ("short_information", "short_count", "information", "random", "fixed", "manual", *PRECISION)


def _model():
    data = inspect(FOLDER)
    raw = (FOLDER / "glyph.axg").read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("unexpected lab checkpoint")
    return decode(raw), data


def package():
    _, audit = _model()
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted([*audit["manifest"]["assets"], "manifest.json", "README.md"]):
            path = FOLDER / name
            if path.is_file():
                z.writestr(zipfile.ZipInfo(name), path.read_bytes())
    return raw.getvalue()


def _integer(cfg, name, high):
    k = cfg.get(name, 0)
    if type(k) is not int or not 0 <= k <= high:
        raise ValueError(f"{name} must be an integer from 0 to {high}")
    return k


def classify(config):
    model, _ = _model()
    image = config.get("image")
    if (not isinstance(image, list) or len(image) != 64
            or any(type(x) is not int or not 0 <= x <= 16 for x in image)):
        raise ValueError("expected exactly 64 integer counts from 0 to 16")
    distribution = model.probabilities(image)
    return {"source": "live local INT8 inference", "probabilities": distribution.tolist(),
            "digit": int(distribution.argmax()), "model_sha256": EXPECTED}


@lru_cache(maxsize=1)
def _worlds():
    # A separate demonstration schedule. The original UCI test images are reused.
    images, labels, _ = population([0, 1, 2, 3], train=False)
    rng = np.random.default_rng(934257)
    rows = np.sort(np.unique(images, axis=0, return_index=True)[1])
    calibration, scoring = np.split(rng.permutation(rows), [len(rows)//3])
    inputs = np.array([rng.choice(calibration, size=(8, 2), replace=False) for _ in range(96)])
    tasks = np.array([rng.choice(scoring, size=(16, 4), replace=False) for _ in range(96)])
    operands = rng.integers(8, size=(96, 16, 5))
    rule = rng.permutation(np.tile(np.arange(24), 4))
    random = rng.integers(512, size=(96, 8))
    return images, labels, inputs, tasks, operands, rule, random


def _probe(policy, pair, prior, random, custom):
    if policy in ("short_count", "short_information"):
        idx = int(select_small(pair, prior.weights, policy=policy[6:])[0])
    elif policy == "fixed":
        idx = 225
    elif policy == "random":
        idx = int(random)
    elif policy == "manual":
        a, b, c = custom
        idx = 64*a + 8*b + c
    else:
        idx = int(prior.select(pair, "information")[0])
    if idx in IDS:
        location = list(IDS).index(idx)
        return PROBES[location], menu()[location]
    return tuple(map(int, catalogue().operands[idx])), catalogue().answers[idx]


def _oracle(rule, labels, pair, triple, width=3):
    return reference(tuple(SYMBOLS[rule[labels[i]]] for i in pair), triple, width)


def _entropy(p):
    return float(-(p * np.log2(np.maximum(p, 1e-300))).sum())


def _replay(policy, rows, p, labels, rule, random, past, corrupt, custom):
    prior = MappingMemory()
    events = []
    for j, row in enumerate(rows):
        observation = p[row][None, ...]
        width = 3
        if policy in PRECISION:
            action = plan(prior, observation, j, policy)
            width = int(action.width[0])
            triple = tuple(map(int, action.operands[0]))
            query = int(action.indices[0])
            table = tables()[query] if width == 4 else catalogue().answers[query]
        else:
            triple, table = _probe(policy, observation, prior, random[j], custom[j])
        size = 1 << width
        likelihood = pair_mass(observation)[0] @ np.eye(size)[table]
        if corrupt:
            likelihood = 0.9 * likelihood + (1-likelihood) * (0.1/(size-1))
        replies = prior.weights[0] @ likelihood
        gain = _entropy(replies) - sum(w*_entropy(row) for w, row in zip(prior.weights[0], likelihood))
        entry = {"operands": triple, "width": width, "images": row.tolist(), "entropy_before": _entropy(prior.weights),
                 "predicted_answers": replies.tolist(), "expected_gain_bits": max(0.0, gain)}
        if j >= past:
            events.append(entry)
            break
        y = _oracle(rule, labels, row, triple, width)
        # Explicit user-chosen intervention on the first reply in demonstration mode.
        if corrupt and j == 0:
            y = (y+1) % size
        rate = 0.1 if corrupt else 0.0
        if width == 4:
            prior = wide_update(prior, observation, [query], [y], rate)
        else:
            prior = response_update(prior, observation, table[None, :], [y], rate)
        entry.update(answer=int(y), corrupted=bool(corrupt and j == 0), entropy_after=_entropy(prior.weights),
                     top_probability=float(prior.weights.max()))
        events.append(entry)
    return prior, events


def _score(prior, digits, x):
    return predict(MappingMemory(len(x), np.repeat(prior.weights, len(x), axis=0)), digits, x)


def trial(config):
    episode, count = _integer(config, "episode", 95), _integer(config, "count", 8)
    policy = config.get("policy", "short_information")
    corrupt = config.get("corrupt", False)
    reveal = config.get("reveal", False)
    if policy not in POLICIES or type(corrupt) is not bool or type(reveal) is not bool:
        raise ValueError("invalid calibration controls")
    custom = config.get("custom", [[3, 4, 1]] * 8)
    if (not isinstance(custom, list) or len(custom) != 8
            or any(not isinstance(row, list) or len(row) != 3
                   or any(type(v) is not int or not 0 <= v < 8 for v in row) for row in custom)):
        raise ValueError("expected eight triples of integers in 0 to 7")
    model, audit = _model()
    images, labels, inputs, tasks, operands, rules, random = _worlds()
    known = MAPS[rules[episode]]
    pairs, tests, x = inputs[episode], tasks[episode], operands[episode]
    p = deployment_posterior(model.probabilities(images))
    memory, events = _replay(policy, pairs, p, labels, known, random[episode], count, corrupt, custom)
    other = "fixed" if policy == "random" else "random"
    baseline, _ = _replay(other, pairs, p, labels, known, random[episode], count, corrupt, custom)
    proposed = _score(memory, p[tests], x)
    control = _score(baseline, p[tests], x)
    # Score only after query choice and prediction. No target feeds the policy.
    y = np.array([_oracle(known, labels, row, v) for row, v in zip(tests, x)])
    seen = pairs[min(count, 7)]
    for event in events:
        event["images"] = [int(p[i].argmax()) for i in event["images"]]
    return {
        "source": "live replay on UCI test images with a simulated rule", "model_sha256": EXPECTED,
        "asset_bytes": audit["asset_bytes"], "episode": episode, "count": count, "policy": policy,
        "corrupt": corrupt, "events": events, "custom": custom if policy == "manual" else None,
        "pair": [{"pixels": images[i].tolist(), "digit": int(p[i].argmax()),
                  "confidence": float(p[i].max())} for i in seen],
        "distribution": memory.weights[0].tolist(), "matrix": memory.marginal_map()[0].tolist(),
        "confidence": float(memory.weights.max()), "uncertainty_bits": _entropy(memory.weights),
        "rule": known.tolist() if reveal else None, "best_rule": MAPS[memory.weights.argmax()].tolist(),
        "correct": int((proposed.argmax(axis=1) == y).sum()), "cases": len(tests),
        "reply_bits": sum(e["width"] for e in events[:count]), "control_bits": 3*count,
        "control": other, "control_correct": int((control.argmax(axis=1) == y).sum()),
        "tests": [{"digits": p[tests[i]].argmax(1).tolist(), "operands": x[i].tolist(),
                   "expected": int(y[i]), "prediction": int(proposed[i].argmax()),
                   "probabilities": proposed[i].tolist()} for i in range(len(tests))]}


def _report(path):
    return json.loads((ROOT / "reports" / path).read_bytes())


@lru_cache(maxsize=1)
def evidence():
    rep = _report("transfer-v1a/receipt.json")
    proof = _report("probe-theorem/certificate.json")
    study = _report("outcomes-v1/receipt.json")
    timing = _report("transfer-v1a/runtime.json")["timings"]
    bank = _report("context-bank-v1/receipt.json")["summary"]
    if (rep["protocol"] != "axiom-transfer-v1" or proof["protocol"] != "axiom-menu-certificate-v1"
            or study["protocol"] != "axiom-outcomes-v1"):
        raise ValueError("unrecognised evidence")
    return {"source": "historical records", "metrics": {
        key: {k: row["joint"] for k, row in group["scores"].items()}
        for key, group in rep["alphabets"].items()}, "horizons": proof["horizons"],
        "menu": proof["menu"], "primary": study["primary_difference"],
        "shift": {"before": bank["legacy"]["A3-M-shift"], "same_memory": bank["legacy"]["same32-no-source"],
                  "bank": bank["credit"]["restored"]["1"]["software"]["answers"]},
        "timings": {k: {name: float(np.median([np.mean(v["clean-"+name]["plan_us"]) for v in runs]))
                        for name in ("information", "short_information")} for k, runs in timing.items()},
        "seeds": study["primary_difference"]["n"], "queries": rep["config"]["queries"],
        "policies": rep["config"]["policies"]}
