"""Verify artifact hashes, corpus identity and end-to-end release traceability."""
import argparse
import hashlib
import json
from pathlib import Path
from axiom.auditing import hash_file, verify_package
from datasets import digest, load


def verify(output, retrain=False):
    with (output / "receipt.json").open(encoding="utf-8") as file:
        receipt = json.load(file)
    for split, expected in receipt["dataset"]["evaluation_hashes"].items():
        if digest(load(split, receipt["config"]["eval"])) != expected:
            raise ValueError(f"frozen dataset mismatch: {split}")
    for entry in receipt["training"]:
        seed = entry["seed"]
        folder = output / f"seed-{seed}"
        for key, count, field in (("train", "train", "train_sha256"),
                                  ("support", "support", "support_sha256")):
            if digest(load(key, receipt["config"][count], seed)) != entry[field]:
                raise ValueError(f"training data mismatch for {folder}: {key}")
        for name, expected in entry["checkpoint_hashes"].items():
            if hash_file(folder / name) != expected:
                raise ValueError(f"checkpoint digest mismatch: {folder / name}")
        for name, expected in entry["package_hashes"].items():
            if hash_file(folder / "axiom-nano" / name) != expected:
                raise ValueError(f"package digest mismatch: {folder / name}")
        if not verify_package(folder / "axiom-nano")["ok"]:
            raise ValueError(f"invalid packaged seed: {seed}")
        if retrain:
            replay_training(receipt["config"], entry)
        for name, evidence in entry["baselines"].items():
            for suffix, key in ((".pt", "checkpoint_sha256"), (".axb", "deployment_sha256")):
                if hash_file(folder / (name+suffix)) != evidence[key]:
                    raise ValueError(f"baseline digest mismatch: {name}")
    if receipt["native"]:
        paths = list((output / "runtime").glob("*.dll")) + list((output / "runtime").glob("*.so"))
        if len(paths) != 1 or hash_file(paths[0]) != receipt["runtime_sha256"]:
            raise ValueError("runtime digest mismatch")
    return len(receipt["training"])


def replay_training(config, entry):
    import torch
    from axiom.learning.train import decoder_from, sensors, token_network, train
    from axiom.quantisation import encode

    seed = entry["seed"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    corpus = sensors(load("train", config["train"], seed))
    torch.manual_seed(seed)
    teacher, _ = train(token_network(32), corpus, config["epochs"], seed)
    torch.manual_seed(seed + 2000)
    student, _ = train(token_network(12), corpus, config["epochs"], seed, teacher)
    packed = encode(decoder_from(student))
    if hashlib.sha256(packed).hexdigest() != entry["package_hashes"]["decoder.axm"]:
        raise ValueError(f"retrained decoder digest mismatch for seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument("--retrain", action="store_true", help="independently retrain and compare every packed decoder")
    args = parser.parse_args()
    for output in args.outputs:
        samples = verify(output, args.retrain)
        training = " and independently retrained packed weights" if args.retrain else ""
        print(f"{output}: verified {samples} seeds, frozen datasets, packages and runtime digest{training}")


if __name__ == "__main__":
    main()
