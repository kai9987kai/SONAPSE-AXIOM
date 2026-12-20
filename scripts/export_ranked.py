"""Export the prespecified seed-211 program and exact sensor files."""
import argparse
from hashlib import sha256
from pathlib import Path

from axiom.auditing import hash_file
from axiom.router import ranked
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from experiments.evidence import read, write

TRAIN = ROOT/"reports/learn-exchange-v1"
DEST = ROOT/"exports"


def model_path(key, output=DEST):
    if key not in KEYS:
        raise ValueError("unknown alphabet")
    return output/("AXIOM-GATE-"+key)


def run(output=DEST, check=False):
    fit = read(TRAIN/"receipt.json")
    if hash_file(TRAIN/"training.npz") != fit["archive_sha256"]:
        raise ValueError("training trace differs")
    deploy = fit["fits"][0]
    if deploy["seed"] != fit["config"]["deployment_seed"] or deploy["seed"] != 211:
        raise ValueError("unexpected deployment seed")
    program = bytes.fromhex(deploy["constrained"]["program"])
    targets = {k: model_path(k, output) for k in KEYS}
    target = output/"exg-models.json"
    if not check and (target.exists() or any(t.exists() for t in targets.values())):
        raise FileExistsError("EXG1 outputs already exist")
    result = {"protocol": "EXG1", "seed": 211, "training_sha256": hash_file(TRAIN/"receipt.json"),
              "models": {}}
    for key, folder in targets.items():
        model = (DEST/("AXIOM-FACES-"+key)/"model.axf").read_bytes()
        if sha256(model).hexdigest() != deploy["models"][key]:
            raise ValueError("changed neural weights")
        pair = ranked.bind(program, model)
        ranked.unpack(pair, model)
        if not check:
            folder.mkdir(parents=True, exist_ok=False)
            for filename, contents in [("model.axf", model), ("rank.exg", pair)]:
                with (folder/filename).open("xb") as fp:
                    fp.write(contents)
        if ranked.assets(folder) != (pair, model):
            raise ValueError("EXG1 export differs")
        result["models"][key] = ranked.inspect(folder)
        print(folder.name, result["models"][key]["asset_bytes"], "bytes", program.hex())
    if check:
        if result != read(target):
            raise ArithmeticError("EXG1 asset record differs")
    else:
        write(target, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
