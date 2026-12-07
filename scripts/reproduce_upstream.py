"""Replay pinned PICO-1 and audit SUPERMIX WordNet spelling controls."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

# Set BLAS limits before the first NumPy import.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

HF = "https://huggingface.co/Kai9987kai/SONAPSE-PICO-1/resolve/6f08b336d74b6bbbe921de0713c2ad3f4f9f1727/"
WORDNET = ("https://raw.githubusercontent.com/kai9987kai/supermix-dataproject/"
           "950ad8ee3dc1b824007f10dd25bfd606d364cbe1/data/lexical-hard/")
PICO = {"env.py": "61d7ec7699d296c5698bbb278b4d82c92117d21ca042e70db106995e05686e21",
        "runtime.py": "1a1a703726d35be95c0a7c04c39d285bf4c703203df53a6b39a3affaf4f8918b",
        "model.pico": "96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5"}
WORDNET_HASH = {"train": "f05bdd86a229d40bfa13df07d666c64ed9dc1c41119cb95c78639961ad6daa6f",
                "validation": "b61ebc71ff24cdffcf63d16cd9dde57cd7425e400eb299dfc9f6cd0ced49e745",
                "test": "f81c42dfa434ad1339aef1e0a96bf2712f310a9c4f588d8c68c3126ce0678655"}


def fetch(url, expected=None):
    with urlopen(url, timeout=15) as response:
        data = response.read(700_001)
    digest = hashlib.sha256(data).hexdigest()
    if len(data) > 700_000 or (expected and digest != expected):
        raise ValueError("asset failed bounded download or SHA-256 verification")
    return data


def import_pinned(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pico():
    with tempfile.TemporaryDirectory(prefix="axiom-pico-") as temp:
        temp = Path(temp)
        for name, checksum in PICO.items():
            (temp / name).write_bytes(fetch(HF + name, checksum))
        environment = import_pinned("pico_environment", temp / "env.py")
        runtime = import_pinned("pico_runtime", temp / "runtime.py")
        agent = runtime.PicoAgent(temp / "model.pico")
        published = json.loads(fetch(HF + "eval_results.json"))["pico-1"]
        manifest = fetch(HF + "manifest.json")
        observed = {}
        protocols = (("test", 1000, 0.0, 0), ("test_noise05", 500, 0.05, 100_000),
                     ("same_clean_seeds_noise05", 500, 0.05, 0))
        for name, n, noise, offset in protocols:
            worlds = [environment.GridWorld(environment.TEST0 + offset + j, noise=noise) for j in range(n)]
            agent.reset(n)
            for _ in range(worlds[0].max_steps):
                actions = agent.step(np.stack([e.obs() for e in worlds]))
                for world, action in zip(worlds, actions):
                    if not world.done:
                        world.step(int(action))
            successes = sum(e.success for e in worlds)
            expected = published["standalone"].get(name, {}).get("success")
            observed[name] = {"successes": int(successes), "episodes": n, "actual": successes / n,
                              "first_seed": environment.TEST0 + offset, "noise": noise,
                              "reported": expected, "match": successes / n == expected if expected is not None else None}
        return {"source": HF, "verified_hashes": PICO, "protocol": "pinned NumPy GRU with published grid environment",
                "results": observed, "weight_bytes": (temp / "model.pico").stat().st_size,
                "model_and_manifest_bytes": (temp / "model.pico").stat().st_size + len(manifest),
                "published_accounting_bytes": published["package_bytes_measured"]}


def ngrams(text, size):
    text = "".join(text.lower().split())
    return {text[i:i+size] for i in range(len(text)-size+1)}


def tie_accuracy(scores, correct):
    top = max(scores)
    return (1.0 / scores.count(top)) if scores[correct] == top else 0.0


def original_ngrams(lemma, choice):
    scores = []
    for n in (3, 2, 1):
        a, b = ({x[i:i+n] for i in range(len(x)-n+1)} for x in (lemma, choice))
        scores.append(len(a & b) / len(a | b) if a | b else 0.0)
    return tuple(scores)


def wordnet():
    manifest = json.loads(fetch(WORDNET + "manifest.json"))
    licence = fetch(WORDNET + "LICENSE-WORDNET.txt", manifest["license_sha256"])
    data = {}
    for split, sha in WORDNET_HASH.items():
        with gzip.GzipFile(fileobj=io.BytesIO(fetch(WORDNET + split + ".jsonl.gz", sha))) as stream:
            raw = stream.read(8_000_001)
            if len(raw) > 8_000_000:
                raise ValueError("decoded lexical shard exceeds size bound")
        rows = [json.loads(row) for row in raw.splitlines()]
        if len(rows) != manifest["shards"][split]["rows"] or any(row["split"] != split for row in rows):
            raise ValueError("lexical split declaration mismatch")
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("duplicate lexical fixture id")
        data[split] = rows
    group = {key: {row["group"] for row in value} for key, value in data.items()}
    overlap_groups = {f"{left}/{right}": len(group[left] & group[right])
                      for left, right in (("train","test"), ("train","validation"), ("validation","test"))}
    frequency = Counter(r["target"]["choice"] for r in data["train"])
    results = {}
    published = json.loads(fetch(WORDNET + "baseline.json"))["matched"]
    for split in ("validation", "test"):
        metrics = defaultdict(list)
        for row in data[split]:
            lemma = row["input"]["lemma"]
            choices = row["input"]["choices"]
            correct = choices.index(row["target"]["choice"])
            scores = [
                [SequenceMatcher(None, lemma, c, autojunk=False).ratio() for c in choices],
                [sum(len(ngrams(lemma, n) & ngrams(c, n)) for n in (1, 2, 3)) for c in choices],
                [frequency[c] for c in choices],
                [original_ngrams(lemma, c) for c in choices]]
            metrics[row["task"]].append([tie_accuracy(s, correct) for s in scores])
        results[split] = {}
        for task, rows in metrics.items():
            results[split][task] = {"n": len(rows), **dict(zip(
                ("spelling", "character_overlap", "train_frequency", "official_jaccard"),
                np.mean(rows, axis=0).tolist()))}
            measured = results[split][task]
            target = published[split][task]
            measured["published_baselines_match"] = (
                abs(measured["official_jaccard"] - target["ngram_accuracy"]) < 1e-12
                and abs(measured["spelling"] - target["sequence_accuracy"]) < 1e-12)
    return {"source": WORDNET, "sha256": WORDNET_HASH, "licensed_bytes": len(licence),
            "license": manifest["license"], "group_overlap_counts": overlap_groups,
            "results": results, "scoring": "expected top-one accuracy with uniform ties",
            "training_use": "only train answer frequencies; external lexical corpus is not used by AXIOM-NANO"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {"pico1": pico(), "wordnet_spelling_control": wordnet()}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
