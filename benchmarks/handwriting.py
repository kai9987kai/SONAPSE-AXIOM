"""Frozen outcome evaluation, kept independent of PyTorch."""
from collections import defaultdict
import numpy as np
from axiom.compiler.marginal import execute_distribution, execute_top1
from datasets.handwriting import digest
from experiments.evidence import contrast, stats


def metrics(p, test):
    _, labels, groups = test
    predicted = p.argmax(1)
    result = {"symbol_accuracy": float((predicted == labels).mean()),
              "symbol_nll": float(-np.log(p[np.arange(len(p)), labels].clip(1e-15)).mean())}
    answers = []
    for length, cases in groups.items():
        s = predicted[cases.rows]
        correct_program = (s == labels[cases.rows]).all(axis=1)
        hard = execute_top1(s, cases.values)
        probs = execute_distribution(p[cases.rows], cases.values)
        marginal = probs.argmax(axis=1)
        key = f"length_{length}_"
        result[key + "hard"] = float((hard == cases.answers).mean())
        result[key + "marginal"] = float((marginal == cases.answers).mean())
        result[key + "program"] = float(correct_program.mean())
        result[key + "masked_error"] = float(((hard == cases.answers) & ~correct_program).mean())
        result[key + "nll"] = float(-np.log(probs[np.arange(len(probs)), cases.answers].clip(1e-15)).mean())
        answers.extend([hard, marginal])
    return result, digest(predicted.astype("u1"), np.asarray(answers, dtype="u1"))


def name(alphabet, budget, policy):
    return "".join(map(str, alphabet)) + f"-{budget}-{policy}"


def summarize(records, config):
    groups = defaultdict(list)
    seeds = config["seeds"]
    for seed, record in zip(seeds, records, strict=True):
        if seed != record["seed"]:
            raise ValueError("seed order mismatch")
        for run in record["runs"]:
            groups[run["id"]].append(run)
    summary, paired = {}, {}
    for alphabet in config["alphabets"]:
        for budget in config["queries"]:
            for policy in config["policies"]:
                key = name(alphabet, budget, policy)
                rows = groups[key]
                if len(rows) != len(seeds):
                    raise ValueError("missing condition")
                methods = ["neural", "centroid"] + list(rows[0].get("precisions", []))
                summary[key] = {}
                for method in methods:
                    evaluations = [r[method] if method in r else r["precisions"][method] for r in rows]
                    summary[key][method] = {
                        field: stats([r["scores"][field] for r in evaluations]) for field in evaluations[0]["scores"]}
                if policy != "credit":
                    continue
                def scores(items, metric, model="neural"):
                    return [row[model]["scores"][metric] for row in items]
                paired[key] = {}
                for other in config["policies"]:
                    if other == policy:
                        continue
                    baseline = groups[name(alphabet, budget, other)]
                    paired[key][other] = {
                        field: contrast(scores(rows, field), scores(baseline, field))
                        for field in ("symbol_accuracy", "length_4_marginal", "length_8_marginal")}
                paired[key]["centroid"] = {
                    field: contrast(scores(rows, field), scores(rows, field, "centroid"))
                    for field in ("symbol_accuracy", "length_4_marginal", "length_8_marginal")}
                paired[key]["marginal_minus_hard"] = {
                    str(k): contrast(scores(rows, f"length_{k}_marginal"), scores(rows, f"length_{k}_hard"))
                    for k in config["lengths"]}
    c = config["primary"]
    primary = paired.get(name(c["alphabet"], c["queries"], c["condition"]), {}).get(c["control"], {}).get(c["metric"])
    return {"conditions": summary, "paired": paired, "primary_difference": primary}
