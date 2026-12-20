"""Check the two size-reduced glyph executables against the original suite.

Use python -m docs.verification.compact_glyph from the project root.
The models, inference sources, programmes and seeds are unchanged.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import shutil
import subprocess

from datasets.handwriting import evaluation
from docs.verification import rebuild
from experiments.glyph_native import cli_check

ROOT = rebuild.ROOT
HERE = Path(__file__).resolve().parent
REFERENCE = HERE/"rebuilt-commands.json"
PACKAGE = HERE/"SONAPSE-AXIOM-glyph-compact-windows.zip"
MANIFEST = HERE/"compact-glyph.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fp(path):
    return {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}


def rebuild_commands(out, compiler):
    cc = shutil.which(compiler)
    if not cc:
        raise FileNotFoundError(compiler)
    cache = out/"zig"
    cache.mkdir()
    lab = out/"lab"
    lab.mkdir()
    rebuild.materialise(lab, ROOT/"exports", "lab")
    for machine, exe in (("x64", "glyph.exe"), ("arm64", "glyph-arm64.exe")):
        print("Building", machine, flush=True)
        rebuild.build(lab, "glyph", machine, cc, cache, out/exe)


def capture(exe, model, packet, args):
    child = subprocess.run([exe, model, *args], input=packet, capture_output=True, timeout=120, check=True)
    return child.stdout


def compare(out, targets):
    plans = json.loads((ROOT/"reports/outcomes-v1/plan.json").read_bytes())["config"]
    lengths, count, seed = plans["lengths"], plans["test_cases"], plans["test_seed"]
    require((lengths, count, seed) == ([2, 4, 8], 1024, 810017), "unexpected optical protocol")
    tests = []
    for key in ("0123", "6789"):
        task = evaluation(list(map(int, key)), lengths, count, seed)
        images, _, groups = task
        inputs = [" ".join(map(str, [length, *operands, *images[indices].ravel()]))
                  for length, group in groups.items() for indices, operands in zip(group.rows, group.values)]
        packet = ("\n".join(inputs)+"\n").encode("ascii")
        model = ROOT/"exports"/("AXIOM-GLYPH"+("" if key == "0123" else "-6789"))/"glyph.axg"
        for arch, name in (("x64", "glyph.exe"), ("arm64", "glyph-arm64.exe")):
            path = out/name
            original = ROOT/"reports/glyph-native-verified"/name
            require(fp(path)["sha256"] == targets[arch], "fresh build differs from ZIP source rebuild")
            require(fp(original) == json.loads((ROOT/"exports/lab-release.json").read_bytes())
                    ["executables"]["bin/"+name], "unexpected original glyph executable")
            result = cli_check(path, model, task)
            record = {"key": key, "machine": arch, "input_sha256": sha256(packet).hexdigest(),
                      "model": fp(model), "original": fp(original), "compact": result, "stdout": {}}
            for mode, args in (("marginal", []), ("hard", ["--hard"])):
                ref = capture(original, model, packet, args)
                actual = capture(path, model, packet, args)
                info = result[mode]
                require(info["cases"] == len(inputs) == 3072 and not info["mismatches"], "action difference")
                require(len(ref.splitlines()) == len(inputs) and actual == ref, "score stream differs")
                record["stdout"][mode] = {"bytes": len(ref), "sha256": sha256(ref).hexdigest(),
                                           "same_as_original": True}
            print(arch, key, "both modes matched", len(inputs), "tasks each", flush=True)
            tests.append(record)
    return {"protocol": "axiom-compact-glyph-v1", "script": fp(Path(__file__)), "rebuild": fp(REFERENCE),
            "lengths": lengths, "test_cases": count, "seed": seed, "checks": tests}


def targets():
    meta = json.loads(REFERENCE.read_bytes())
    require(meta["script_sha256"] == fp(Path(rebuild.__file__))["sha256"], "different rebuild script")
    return {row["machine"]: row["commands"]["glyph"]["sha256"] for row in meta["rebuilds"]
            if row["bundle"] == "lab"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", type=Path, help="fresh directory for compiled programs and parity report")
    group.add_argument("--check", action="store_true", help="run trusted x64 and ARM64 builds on Windows ARM64")
    parser.add_argument("--cc", default="gcc")
    args = parser.parse_args()
    if args.build:
        args.build.mkdir(exist_ok=False, parents=True)
        out = args.build.resolve()
        rebuild_commands(out, args.cc)
        result = compare(out, targets())
        with (out/"parity.json").open("x", encoding="utf-8", newline="\n") as file:
            json.dump(result, file, allow_nan=False, sort_keys=True, indent=2)
            file.write("\n")
    else:
        info = json.loads(MANIFEST.read_bytes())
        require(fp(PACKAGE) == info["archive"], "compact download differs")
        with TemporaryDirectory(prefix="axg-replay-") as tmp, ZipFile(PACKAGE) as z:
            out = Path(tmp)
            for name in ("glyph.exe", "glyph-arm64.exe"):
                with (out/name).open("xb") as file:
                    file.write(z.read("bin/"+name))
            require(compare(out, targets()) == json.loads(z.read("parity.json")), "replay differs")


if __name__ == "__main__":
    main()
