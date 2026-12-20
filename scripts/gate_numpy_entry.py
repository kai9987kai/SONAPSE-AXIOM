"""Entry point stored as __main__.py in the portable NumPy EXG1 distribution."""
import argparse
from hashlib import sha256
import json
import re
import sys
from zipfile import ZipFile, BadZipFile

import numpy as np

from axiom.router import ranked
from axiom.router.exchange import RESET

KEYS = ("0123", "6789")
FIELDS = ("word", "state", "frame", "mirror", "strict", "streak", "rank", "exception")


def inspect_archive(bundle):
    manifest = json.loads(bundle.read("manifest.json"))
    if (manifest["format"] != "axiom-gate-numpy-v1" or
            sorted(bundle.namelist()) != sorted([*manifest["files"], "manifest.json"])):
        raise ValueError("unknown or unexpected archive contents")
    for name, expected in manifest["files"].items():
        data = bundle.read(name)
        if {"bytes": len(data), "sha256": sha256(data).hexdigest()} != expected:
            raise ValueError("wrong digest for "+name)
    return manifest


def load(bundle, key):
    prefix = "models/AXIOM-GATE-"+key+"/"
    axf, gate = bundle.read(prefix+"model.axf"), bundle.read(prefix+"rank.exg")
    model = ranked.decode(gate, axf)
    if axf[12:16] != bytes(map(int, key)):
        raise ValueError("incorrect model alphabet")
    return model


def predict(model, line, state):
    parts = line.split()
    if (len(line) > 32768 or len(parts) != 465 or
            any(len(x) > 8 or not x.isdigit() for x in parts[:1]+parts[209:]) or
            any(len(x) > 31 or not re.fullmatch(rb"[-+.0-9eE]+", x) for x in parts[1:209])):
        raise ValueError("expected a mask, 208 speech features and 256 optical counts")
    speech = np.asarray([float(x) for x in parts[1:209]], dtype="f8")
    if not np.isfinite(speech).all() or np.any(np.abs(speech) > 32):
        raise ValueError("invalid speech vector")
    return model.predict(int(parts[0]), speech.astype("f4").reshape(2, 104),
                         np.array(parts[209:], dtype=int).reshape(4, 64), state)


def row(answer):
    return " ".join(str(int(answer[name])) for name in FIELDS)


def decoded(answer, key):
    display = dict(answer)
    display["digits"] = [key[i] for i in answer["stations"]]
    for name in ("frame_score", "free_score", "mirror_score"):
        display[name] = str(answer[name])
    return display


def demonstration(bundle, key):
    model = load(bundle, key)
    cases = json.loads(bundle.read("samples/"+key+".json"))
    if len(cases) != 4:
        raise ValueError("missing sample decisions")
    for example in cases:
        answer = predict(model, example["input"].encode("ascii"), example["incoming"])
        if row(answer) != example["expected"]:
            raise ArithmeticError("sample output differs from the evaluation")
        yield {"alphabet": key, "trip": example["trip"], "predicted": decoded(answer, key),
               "correct_order": example["target"], "returned_on_time_if_correct": example["returned"]}


def main():
    p = argparse.ArgumentParser(description="AXIOM Gate with two embedded models. Requires only NumPy.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="audit files and check both sets of example decisions")
    for mode in ("demo", "predict", "sample"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("alphabet", choices=KEYS)
        if mode == "predict":
            cmd.add_argument("--state", type=int, default=RESET)
            cmd.add_argument("--period", type=int, help="reset after each block of this many rows")
            cmd.add_argument("--json", action="store_true", help="return digit strings and diagnostic scores")
    args = p.parse_args()
    try:
        with ZipFile(sys.argv[0]) as bundle:
            manifest = inspect_archive(bundle)
            if args.command == "verify":
                count = sum(len(list(demonstration(bundle, key))) for key in KEYS)
                print(json.dumps({"files_verified": len(manifest["files"]), "samples_checked": count,
                                  "models": manifest["models"], "ok": True}, indent=2))
            elif args.command == "demo":
                for item in demonstration(bundle, args.alphabet):
                    print(json.dumps(item, allow_nan=False))
            elif args.command == "sample":
                for sample in json.loads(bundle.read("samples/"+args.alphabet+".json"))[:2]:
                    print(sample["input"])
            else:
                if not 0 <= args.state <= 250 or args.period is not None and not 1 <= args.period <= 65536:
                    raise ValueError("invalid initial state or period")
                model = load(bundle, args.alphabet)
                state, t = args.state, 0
                while True:
                    line = sys.stdin.buffer.readline(32769)
                    if not line:
                        break
                    answer = predict(model, line, state)
                    t += 1
                    state = RESET if args.period and t % args.period == 0 else answer["state"]
                    output = json.dumps(decoded(answer, args.alphabet), allow_nan=False) if args.json else row(answer)
                    print(output, flush=True)
    except (ValueError, KeyError, OSError, BadZipFile, ArithmeticError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
