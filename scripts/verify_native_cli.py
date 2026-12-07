"""Build and exercise the standalone AXM1 decoder on Windows ARM64 or x64."""
import argparse
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from axiom.auditing import hash_file
from axiom.quantisation import load
from axiom.runtime import ROOT
from datasets import load as dataset

TARGETS = {"arm64": ("aarch64-windows-gnu", 0xAA64), "x64": ("x86_64-windows-gnu", 0x8664)}


def run(model, output, target):
    triple, machine = TARGETS[target]
    output.mkdir(parents=True, exist_ok=False)
    executable = output / f"axiom-decoder-windows-{target}.exe"
    with TemporaryDirectory(prefix="axiom-zig-cache-") as cache:
        environment = os.environ.copy()
        environment["ZIG_GLOBAL_CACHE_DIR"] = cache
        subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", triple, "-std=c99", "-O2",
                        "-Wall", "-Wextra", "-Werror", str(ROOT / "native/c99/axiom.c"),
                        str(ROOT / "native/c99/decoder_cli.c"), "-o", str(executable)],
                       check=True, timeout=90, env=environment)
    raw = executable.read_bytes()
    header = struct.unpack_from("<I", raw, 60)[0]
    if raw[header:header+4] != b"PE\0\0" or struct.unpack_from("<H", raw, header+4)[0] != machine:
        raise ValueError("unexpected executable architecture")
    tasks = dataset("composition", 160)
    observed = np.concatenate([task.sensor for task in tasks])
    payload = "".join(" ".join(format(float(x), ".9g") for x in row) + "\n" for row in observed)
    run = subprocess.run([str(executable.resolve()), str(model.resolve())],
                         capture_output=True, text=True, input=payload, check=True, timeout=20)
    actual = np.array([[float(x) for x in s.split()] for s in run.stdout.splitlines()], dtype=np.float32)
    expected = load(model)(observed)
    if actual.shape != expected.shape:
        raise RuntimeError("native executable emitted wrong shape")
    mismatches = int(np.count_nonzero(expected.argmax(1) != actual.argmax(1)))
    error = float(np.max(np.abs(actual - expected)))
    if mismatches or error > 1e-4:
        raise RuntimeError("standalone decoder parity failed")
    receipt = {"target": triple, "host": platform.machine(), "file": executable.name,
               "bytes": len(raw), "sha256": hash_file(executable), "package_sha256": hash_file(model),
               "observations": len(observed), "argmax_mismatches": mismatches,
               "max_logit_difference": error}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("exports/AXIOM-NANO/decoder.axm"))
    args = parser.parse_args()
    run(args.model, args.output, args.target)


if __name__ == "__main__":
    main()
