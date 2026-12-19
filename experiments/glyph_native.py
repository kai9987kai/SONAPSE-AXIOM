"""Compare AXG1 NumPy, packed C99 and standalone command-line inference."""
import argparse
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys
import os
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import numpy as np
from axiom.auditing import hash_file
from axiom.compiler.marginal import execute_distribution, execute_top1
from axiom.learning.glyph import Glyph, softmax
from axiom.quantisation.glyph import decode, encode, inspect
from axiom.runtime import ROOT
from axiom.runtime.glyph import NativeGlyph, compile_native
from benchmarks.handwriting import name
from datasets.handwriting import evaluation
from experiments.evidence import read, provenance, space, write


def archived_model(folder, plan):
    key = name(plan["alphabet"], plan["queries"], plan["condition"])
    path = folder / "weights.npz"
    if hash_file(path) != read(folder / "runs.json")["checkpoint_sha256"]:
        raise ValueError("checkpoint digest mismatch")
    with np.load(path, allow_pickle=False) as data:
        return Glyph(*(data[f"{key}-{suffix}"] for suffix in ("w1", "b1", "w2", "b2")))


def timing(fn, count):
    fn()
    tests = []
    for _ in range(7):
        then = perf_counter_ns()
        fn()
        tests.append((perf_counter_ns() - then) / (1000 * count))
    return {"median_us_per_task": float(np.median(tests)), "samples": tests}


def compare(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("invalid native output")
    return {"cases": len(expected), "mismatches": int((expected.argmax(1) != actual.argmax(1)).sum()),
            "max_abs_error": float(np.max(np.abs(actual-expected)))}


def compile_arm64(exe):
    with TemporaryDirectory(prefix="axiom-glyph-zig-") as cache:
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=cache)
        sources = [str(ROOT / "native/c99" / source) for source in ("glyph.c", "glyph_cli.c")]
        subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-windows-gnu",
                        "-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                        *sources, "-o", str(exe)], env=env, check=True, timeout=240)
    data = exe.read_bytes()
    header = struct.unpack_from("<I", data, 60)[0]
    if data[header:header+4] != b"PE\0\0" or struct.unpack_from("<H", data, header+4)[0] != 0xAA64:
        raise ValueError("not an ARM64 PE executable")


def cli_check(executable, package, test):
    images, _, groups = test
    model = decode(package.read_bytes())
    p = model.probabilities(images)
    payload, soft, hard = [], [], []
    for length, group in groups.items():
        rows, operands = group.rows, group.values
        for indices, values in zip(rows, operands):
            payload.append(" ".join(map(str, [length, *values, *images[indices].ravel()])))
        soft.append(execute_distribution(p[rows], operands))
        hard.append(np.eye(8)[execute_top1(p[rows].argmax(2), operands)])
    result = {}
    for key, expected, args in (("marginal", soft, []), ("hard", hard, ["--hard"])):
        command = [str(executable.resolve()), str(package.resolve()), *args]
        out = subprocess.run(command, input="\n".join(payload)+"\n", capture_output=True, text=True,
                             timeout=90, check=True)
        actual = np.fromstring(out.stdout, sep=" ").reshape(-1, 8)
        result[key] = compare(actual, np.vstack(expected))
    for bad in ("0\n", "1 8 0\n", "1 0 1 0\n", "8 nope\n"):
        error = subprocess.run(command, input=bad, capture_output=True, text=True, timeout=15)
        if error.returncode != 2:
            raise ValueError("failed to reject malformed input")
    return {"file": executable.name, "bytes": executable.stat().st_size, "sha256": hash_file(executable),
            "invalid_inputs_rejected": 4, **result}


def check(folder, output, cc, arm):
    output.mkdir(parents=True, exist_ok=False)
    space(output)
    cfg = read(folder / "plan.json")["config"]
    plan = cfg["export"]
    seed = folder / f"seed-{plan['seed']}"
    package = seed / "AXIOM-GLYPH"
    audit = inspect(package)
    model = archived_model(seed, plan)
    if (package / "glyph.axg").read_bytes() != encode(model, plan["bits"]):
        raise ValueError("declared package differs from the planned training")
    test = evaluation(plan["alphabet"], cfg["lengths"], cfg["test_cases"], cfg["test_seed"])
    images, _, groups = test
    lib = compile_native(cc, output / ("glyph.dll" if os.name == "nt" else "libglyph.so"))
    native = NativeGlyph(lib)
    cli = compile_native(cc, output / ("glyph.exe" if os.name == "nt" else "glyph"), cli=True)
    cases = []
    for bits in (2, 4, 8):
        raw = encode(model, bits)
        decoder = decode(raw)
        logits = decoder(images)
        expected = softmax(logits)
        entry = {"bits": bits, "bytes": len(raw), "symbols": compare(native.logits(raw, images), logits),
                 "programs": {}}
        for length, group in groups.items():
            values, rows = group.values, group.rows
            x = images[rows]
            p = expected[rows]
            soft = execute_distribution(p, values)
            conventional = execute_distribution(p, values, backend="software")
            if not np.array_equal(soft, conventional):
                raise ValueError("transition-table mismatch")
            hard = np.eye(8)[execute_top1(p.argmax(2), values)]
            row = {"marginal": compare(native.run(raw, x, values), soft),
                   "hard": compare(native.run(raw, x, values, hard=True), hard),
                   "software_table_exact": True, "test_sha256": group.sha256}
            if bits == plan["bits"]:
                def numpy_hard():
                    return execute_top1(decoder(x).argmax(2), values)

                def numpy_soft():
                    return execute_distribution(decoder.probabilities(x), values)
                row["timing"] = {
                    "numpy_hard": timing(numpy_hard, len(x)), "numpy_marginal": timing(numpy_soft, len(x)),
                    "c99_hard": timing(lambda: native.run(raw, x, values, hard=True), len(x)),
                    "c99_marginal": timing(lambda: native.run(raw, x, values), len(x))}
            entry["programs"][str(length)] = row
        cases.append(entry)
    for bad in (raw[:7], raw+b".", raw[:-1], b"AXM1"+raw[4:],
                raw[:8]+np.float32(np.nan).tobytes()+raw[12:],
                raw[:136]+b"\x80"+raw[137:]):
        try:
            native.logits(bad, images[:1])
        except ValueError:
            continue
        raise ValueError("accepted malformed binary")
    standalone = [cli_check(cli, package / "glyph.axg", test)]
    if arm:
        exe = output / "glyph-arm64.exe"
        compile_arm64(exe)
        standalone.append(cli_check(exe, package / "glyph.axg", test))
    tests = [case["symbols"] for case in cases]
    tests += [result[mode] for case in cases for result in case["programs"].values()
              for mode in ("hard", "marginal")]
    tests += [entry[mode] for entry in standalone for mode in ("hard", "marginal")]
    receipt = {"protocol": "axiom-glyph-native-v1", "package": audit, "library": lib.name,
               "library_bytes": lib.stat().st_size, "library_sha256": hash_file(lib),
               "compiler": subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
               "machine": platform.machine(), "malformed_models_rejected": 6,
               "timing_boundary": "batched Python API incl. input checks, classifier and executor, "
                                  "no disk reads or initial model load, seven warm samples",
               "implementations": cases, "standalone": standalone,
               "source": provenance(["native/c99/glyph.c", "native/c99/glyph_cli.c",
                                     "axiom/runtime/glyph.py", "experiments/glyph_native.py"]),
               "pass": all(x["mismatches"] == 0 and x["max_abs_error"] < 1e-4 for x in tests)}
    write(output / "receipt.json", receipt)
    print(json.dumps({"pass": receipt["pass"], "standalone": standalone}, indent=2))
    if not receipt["pass"]:
        raise RuntimeError("native parity check failed, see receipt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("reports/outcomes-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--arm64", action="store_true", help="also build and execute Windows ARM64 CLI with Zig")
    args = parser.parse_args()
    check(args.campaign, args.output, args.cc, args.arm64)


if __name__ == "__main__":
    main()
