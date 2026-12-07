"""Fixed-budget curriculum and learned-to-verified skill extraction."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from torch import nn

from axiom.compiler import SYMBOLS, bits_of, compile_program, execute, reference
from axiom.learning import Decoder
from axiom.learning.train import save_checkpoint, train
from axiom.memory import Memory
from axiom.router import Router
from datasets import digest, load
from experiments.mechanisms import accuracy

SEEDS = (11, 23, 37, 53, 79)


def curriculum(decoder, support, shifted, familiar, seed, strategy):
    route = Router(decoder, "A8")
    rng = np.random.default_rng(seed)
    pools = [[case for case in support if case.symbols[0] == i] for i in range(4)]
    for bucket in pools:
        rng.shuffle(bucket)
    mistakes = np.ones(4)
    visits = np.ones(4)
    allocation = np.zeros(4, dtype=int)
    order = rng.permutation(len(support))
    before = accuracy(route, familiar)
    for step in range(32):
        if strategy == "fixed":
            chosen = step % 4
            case = pools[chosen].pop()
        elif strategy == "random":
            case = support[order[step]]
            chosen = case.symbols[0]
        else:
            if step % 3 == 0:
                chosen = (step // 3) % 4
            else:
                chosen = int(np.argmax(mistakes / visits + 0.35 / np.sqrt(visits)))
            case = pools[chosen].pop()
        guess = int(route.classify(case.sensor)[0][0])
        visits[chosen] += 1
        mistakes[chosen] += (guess != chosen)
        allocation[chosen] += 1
        route.observe(case.sensor[0], chosen)
    return {"seed": seed, "policy": strategy, "queries": 32, "allocation": allocation.tolist(),
            "shift_accuracy": accuracy(route, shifted), "familiar_before": before,
            "familiar_after": accuracy(route, familiar)}


def crystallise(seed, directory):
    # Share a learned bit policy across the three columns of each word.
    # Only four supervision patterns exist in the one-bit hypothesis.
    torch.manual_seed(seed)
    policy = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
    training_inputs = torch.tensor(list(product([0, 1], repeat=2)), dtype=torch.float32)
    training_targets = torch.tensor([int(a) ^ int(b) for a, b in training_inputs])
    policy, log = train(policy, (training_inputs, training_targets), 360, seed, batch_size=4)
    path = directory / f"xor-bit-policy-seed-{seed}.pt"
    save_checkpoint(policy, path)

    def predict(values):
        x = torch.from_numpy(bits_of(values).swapaxes(-1, -2).copy()).float()
        with torch.inference_mode():
            result = policy(x).argmax(-1).numpy()
        return result @ np.array([1, 2, 4])

    domain = list(product(range(8), repeat=2))
    rng = np.random.default_rng(seed)
    support = [domain[i] for i in rng.permutation(64)[:16]]
    observed = predict(support)
    successful = [(xy, int(y)) for xy, y in zip(support, observed)
                  if reference(("xor",), xy) == y]
    hypotheses = [op for op in SYMBOLS if successful and all(reference((op,), xy) == y for xy, y in successful)]
    report = {"seed": seed, "checkpoint": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "samples": log["samples"], "training_seconds": log["seconds"],
              "parameter_bytes": 4 * log["trainable_parameters"],
              "trajectory_successes": len(successful), "candidates": hypotheses}
    if len(hypotheses) == 1:
        symbol = hypotheses[0]
        candidate = compile_program((symbol,))
        verified = all(execute((symbol,), xy) == reference(("xor",), xy) for xy in domain)
        if verified:
            procedures = Memory()
            procedures.recall(("circuit", (symbol,)), lambda: candidate)
            from axiom.connectome import Connectome
            graph = Connectome()
            graph.graft("verified-" + symbol, (1,))
            report["registered_graft"] = graph.describe()
        actual = predict(domain)
        expected = np.array([reference(("xor",), x) for x in domain])
        report.update(verified=verified, domain_cases=len(domain), graph_gates=len(candidate.nodes),
                      learned_policy_accuracy=float((expected == actual).mean()),
                      fallback_retained=path.is_file())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("reports/pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    familiar, shifted = load("in_domain", 224), load("shift", 224)
    rows, extracted = [], []
    for seed in SEEDS:
        decoder = Decoder.load(args.checkpoints / f"seed-{seed}" / "decoder.npz")
        support = load("support", 144, seed)
        for method in ("fixed", "random", "error"):
            rows.append(curriculum(decoder, support, shifted, familiar, seed, method))
        extracted.append(crystallise(seed, args.output))
    score = {policy: {metric: mean(row[metric] for row in rows if row["policy"] == policy)
                      for metric in ("shift_accuracy", "familiar_before", "familiar_after")}
             for policy in ("fixed", "random", "error")}
    receipt = {"evaluation_hashes": {"shift": digest(shifted), "familiar": digest(familiar)},
               "curriculum": rows, "curriculum_means": score, "learned_crystallisation": extracted}
    (args.output / "results.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(score, indent=2))


if __name__ == "__main__":
    main()
