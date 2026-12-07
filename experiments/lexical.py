"""Train a small spelling-only control on the pinned, group-disjoint SUPERMIX shards."""
import argparse
import gzip
import io
import json
from pathlib import Path
import time
import zlib
import numpy as np
import torch
from torch import nn
from scripts.reproduce_upstream import WORDNET, WORDNET_HASH, fetch

BINS = 512
TERMS = 36


def tokens(word):
    word = "^" + "_".join(word.casefold().split()) + "$"
    grams = [word[i:i+n] for n in (2, 3) for i in range(len(word)-n+1)]
    indexes = [1 + (zlib.crc32(t.encode("utf-8")) % (BINS-1)) for t in grams[:TERMS]]
    return indexes + [0] * (TERMS-len(indexes))


def data():
    manifest = json.loads(fetch(WORDNET + "manifest.json"))
    licence = fetch(WORDNET + "LICENSE-WORDNET.txt", manifest["license_sha256"])
    splits = {}
    for split, expected in WORDNET_HASH.items():
        compressed = fetch(WORDNET + split + ".jsonl.gz", expected)
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as reader:
            raw = reader.read(8_000_001)
        if len(raw) > 8_000_000:
            raise ValueError("shard exceeds decoded size limit")
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != manifest["shards"][split]["rows"]:
            raise ValueError("lexical shard length mismatch")
        features, labels = [], []
        for row in rows:
            assert row["split"] == split
            x = row["input"]
            features.append([tokens(x["lemma"]), *[tokens(c) for c in x["choices"]]])
            labels.append(x["choices"].index(row["target"]["choice"]))
        splits[split] = (rows, torch.tensor(features), torch.tensor(labels))
    groups = [{row["group"] for row in splits[name][0]} for name in splits]
    if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i+1, len(groups))):
        raise ValueError("overlapping lexical groups")
    return splits, manifest["license"], len(licence)


class Spelling(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(BINS, 12, padding_idx=0)
        self.project = nn.Linear(36, 1)

    def forward(self, x):
        encoded = self.embedding(x).sum(-2) / (x != 0).sum(-1, keepdim=True).clamp_min(1)
        query, choices = encoded[:, :1], encoded[:, 1:]
        expanded = query.expand_as(choices)
        return self.project(torch.cat((expanded * choices, (expanded-choices).abs(), choices), dim=-1)).squeeze(-1)


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits, license_name, size = data()
    _, x, y = splits["train"]
    summary = []
    for seed in (11, 23, 37, 53, 79):
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        model = Spelling()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
        begun = time.perf_counter()
        for _ in range(8):
            for idx in torch.randperm(len(x), generator=generator).split(128):
                optimizer.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(model(x[idx]), y[idx]).backward()
                optimizer.step()
        seconds = time.perf_counter() - begun
        scores = {}
        for name in ("validation", "test"):
            rows, features, labels = splits[name]
            with torch.inference_mode():
                probs = model(features)
            top = probs == probs.max(dim=1, keepdim=True).values
            credit = (top[torch.arange(len(labels)), labels] / top.sum(dim=1)).numpy()
            for task in ("synonym", "broader_category"):
                mask = np.array([row["task"] == task for row in rows])
                scores[f"{name}/{task}"] = {"n": int(mask.sum()), "accuracy": float(credit[mask].mean())}
        summary.append({"seed": seed, "training_seconds": seconds, "training_examples": 8*len(x),
                        "fp32_parameter_bytes": 4*sum(p.numel() for p in model.parameters()), "scores": scores})
    return {"source": WORDNET, "splits": WORDNET_HASH, "license": license_name, "license_bytes": size,
            "scope": "learned character hashes, exact group disjointness, no lexical model weights redistributed",
            "runs": summary,
            "mean": {name: float(np.mean([r["scores"][name]["accuracy"] for r in summary]))
                     for name in summary[0]["scores"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(json.dumps(result["mean"], indent=2))


if __name__ == "__main__":
    main()
