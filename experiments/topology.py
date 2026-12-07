"""Compare licensed biological-topology aggregation with paired synthetic graphs."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from axiom.connectome import Edge
from axiom.learning import Decoder
from axiom.router import Router
from datasets import digest, load
from experiments.mechanisms import accuracy

SOURCE = ("https://raw.githubusercontent.com/kai9987kai/SONAPSE-ONEIRIS/"
          "941675510fc2b5bec17d763f97f879a3acdd1736/datasets/celegans/")
ASSETS = {
    "celegans_connectome_multiplex.edges": "04ca397e2d46a23def3c5ffb39c4a7ac61e04e9b647bfa15b64e62c6d4839807",
    "celegans_connectome_nodes.txt": "36ad8ddf92d1b340d275ddda602f7af96b506ff19c7df8b34200de4d547d78c8",
    "LICENSE_dbcl-10.txt": "4ba29303b8f63348bd6488219ebf3c7684f5ce16cd2616f3935c94e3c5853380",
    "LICENSE_odbl-10.txt": "d9685b90fa7d223f5cb0e7f57d00d5b63de69638c9de0340be2e7cf4dc6ecab3",
}


def verified_download(name):
    with urlopen(SOURCE + name, timeout=15) as response:
        content = response.read(100_001)
    if len(content) > 100_000 or hashlib.sha256(content).hexdigest() != ASSETS[name]:
        raise ValueError(f"bad topology source digest: {name}")
    return content.decode("utf-8-sig")


def biological():
    nodes = verified_download("celegans_connectome_nodes.txt").splitlines()[1:]
    ranks = sorted(int(row.split()[0]) for row in nodes)
    indexes = {node: i * 4 // len(ranks) for i, node in enumerate(ranks)}
    for name in ("LICENSE_dbcl-10.txt", "LICENSE_odbl-10.txt"):
        verified_download(name)
    edges = verified_download("celegans_connectome_multiplex.edges").splitlines()
    counts = np.zeros((4, 4), dtype=float)
    for row in edges:
        layer, source, target, count = map(int, row.split())
        if layer == 2:
            counts[indexes[target], indexes[source]] += count
    # Normalise each receiver to the same absolute weight and retain positive topology.
    return counts / counts.sum(axis=1, keepdims=True) * 0.405, len(ranks), len(edges)


def evaluate(decoder, matrix, cases):
    router = Router(decoder, "A7")
    if matrix is not None:
        edges = [Edge(source, target, float(matrix[target, source]))
                 for target in range(4) for source in range(4) if matrix[target, source]]
        router.graph.restore((router.graph.names, edges))
    return accuracy(router, cases)


def run(checkpoints):
    matrix, nodes, edges = biological()
    evals = {"composition": load("composition", 192), "shift": load("shift", 192)}
    learned_validation = load("validation", 96)
    outcomes = []
    for seed in (11, 23, 37, 53, 79):
        decoder = Decoder.load(checkpoints / f"seed-{seed}" / "decoder.npz")
        rng = np.random.default_rng([seed, 292])
        degree = np.stack([rng.permutation(row) for row in matrix])
        random = rng.uniform(0.01, 1, (4, 4))
        random *= 0.405 / random.sum(axis=1, keepdims=True)
        candidates = rng.normal(0, 1, (8, 4, 4))
        candidates *= 0.405 / np.sum(np.abs(candidates), axis=2, keepdims=True)
        scores = [evaluate(decoder, candidate, learned_validation) for candidate in candidates]
        fitted = candidates[int(np.argmax(scores))]
        for name, condition in (("biological_grouped", matrix), ("strength_permuted_degree_matched", degree),
                                ("random_dense", random), ("validation_selected", fitted), ("modular", None)):
            for split, cases in evals.items():
                outcomes.append({"seed": seed, "topology": name, "split": split,
                                 "accuracy": evaluate(decoder, condition, cases)})
    return {"source": SOURCE, "source_checksums": ASSETS, "source_nodes": nodes,
            "source_edges_across_layers": edges, "licenses": ["ODbL-1.0", "DbCL-1.0"],
            "scope": "monosynaptic counts aggregate into four groups by node-ID rank; groups do not represent biological cell types",
            "evaluation_hashes": {key: digest(value) for key, value in evals.items()},
            "model_selection_split_hash": digest(learned_validation), "observations": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("reports/pilot"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(run(args.checkpoints), file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
