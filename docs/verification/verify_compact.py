"""Verify an extracted AXIOM-GLYPH compact bundle, optionally running trusted Windows samples."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def verify():
    manifest = json.loads((ROOT/"manifest.json").read_bytes())
    observed = {}
    for entry in ROOT.rglob("*"):
        if entry.is_symlink():
            raise ValueError("unexpected link")
        if entry.is_file() and entry != ROOT/"manifest.json":
            observed[entry.relative_to(ROOT).as_posix()] = {
                "bytes": entry.stat().st_size, "sha256": sha256(entry.read_bytes()).hexdigest()}
    if manifest["format"] != "axiom-compact-glyph-bundle-v1" or observed != manifest["files"]:
        raise ValueError("file set or digest mismatch")
    print(len(observed), "payload files verified")


def execute(arch):
    cmd = ROOT/"bin"/("glyph.exe" if arch == "x64" else "glyph-arm64.exe")
    expected = json.loads((ROOT/"samples/expected.json").read_bytes())
    count = 0
    for key, name in (("0123", "AXIOM-GLYPH"), ("6789", "AXIOM-GLYPH-6789")):
        model = ROOT/"models"/name/"glyph.axg"
        data = (ROOT/"samples"/("glyph-"+key+".txt")).read_bytes()
        rows = subprocess.run([cmd, model], input=data, capture_output=True, timeout=30,
                              check=True).stdout.decode("ascii").splitlines()
        for row, truth in zip(rows, expected[key], strict=True):
            values = list(map(float, row.split()))
            if len(values) != 8 or not all(map(math.isfinite, values)) or values.index(max(values)) != truth:
                raise ValueError("reference mismatch")
            count += 1
    if count != 8:
        raise ValueError("incomplete examples")
    print(arch, count, "sample decisions matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", choices=("x64", "arm64", "both"))
    args = parser.parse_args()
    verify()
    if args.execute:
        for machine in (["x64", "arm64"] if args.execute == "both" else [args.execute]):
            execute(machine)
