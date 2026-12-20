"""Build EX1 from source and compare the three C99 paths with the frozen study."""
import argparse
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import fixed
from axiom.router import exchange as ex
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from datasets.handwriting import population
from datasets.utterances import corpus
from experiments.courier_native import packets
from experiments.evidence import read, write, space, provenance
from experiments.exchange import METHODS, prior, parts, binary, SOURCES
from experiments.fixed_native import ptr, prepare, describe
from experiments.lab_native import FLAGS, cli
from experiments.sensors_native import checked

STUDY = ROOT/"reports/exchange-v1"
NATIVE = ["native/c99/"+k+".c" for k in ("exchange_cli", "exchange", "fixed", "voice", "glyph")]
EXTRA = ["native/c99/exchange.h", "native/c99/fixed.h", "experiments/exchange_native.py",
         "experiments/courier_native.py", "experiments/lab_native.py", "experiments/fixed_native.py",
         "reports/exchange-v1/receipt.json"]
LIB = "exchange.dll" if os.name == "nt" else "exchange.so"
CLI = "axiom-exchange.exe" if os.name == "nt" else "axiom-exchange"
ARM = "axiom-exchange-arm64.exe"
MODES = ("rank", "strict", "free")
FIELDS = ("word", "next", "frame", "mirror", "strict", "incoming_streak", "rank", "exception")


def build(cc, dest, arm=False, shared=False):
    with TemporaryDirectory(prefix="ex1-compile-") as temp:
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=temp, ZIG_LOCAL_CACHE_DIR=temp)
        flags = list(FLAGS)
        if arm:
            driver = [sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-windows-gnu"]
        else:
            compiler = Path(shutil.which(cc) or cc).resolve(strict=True)
            driver = [str(compiler)]
            env["PATH"] = str(compiler.parent)+os.pathsep+env.get("PATH", "")
            if os.name == "nt":
                flags.append("-Wl,--no-insert-timestamp")
        version = subprocess.check_output([*driver, "--version"], text=True, env=env, timeout=30).splitlines()[0]
        sources = NATIVE[1:] if shared else NATIVE
        libs = ["-lm"]
        if shared:
            flags += ["-shared"] if os.name == "nt" else ["-shared", "-fPIC"]
        else:
            libs.append("-lbcrypt" if os.name == "nt" else "-lcrypto")
        exe = Path(temp)/dest.name
        subprocess.run([*driver, *flags, *(str(ROOT/p) for p in sources), *libs, "-o", str(exe)],
                       env=env, cwd=temp, check=True, timeout=420)
        with dest.open("xb") as f:
            f.write(exe.read_bytes())
        if os.name != "nt":
            dest.chmod(0o755)
    return {"compiler": version, "flags": flags, "files": sources, "libraries": libs}


def verify(output, actual, expected):
    if actual.shape != expected.shape or not np.array_equal(actual, expected):
        loc = np.argwhere(actual != expected)[0].tolist() if actual.shape == expected.shape else actual.shape
        raise ArithmeticError(f"mismatch at {loc} for {output}")
    return {"rows": len(actual), "differences": 0, "sha256": sha256(expected.astype("u1").tobytes()).hexdigest()}


def reference(data, i, j, length, mode):
    words = data["orders"][i, j]
    codes = data["thin"][i, j]
    run = ex.RUN[prior(codes.reshape(-1, length), ex.RESET)]
    frame = words[METHODS.index("frame")]
    word = words[METHODS.index(("rank", "strict155", "free155")[mode])]
    return np.column_stack([word, codes, frame, ex.flip(frame, data["erasures"][j]),
                            words[METHODS.index("strict155")], run, data["ranks"][i, j],
                            (run == ex.STREAK) & (mode == 0)]).astype("u1")


def library(path):
    dll = ct.CDLL(str(path.resolve()))
    p, n = ct.c_void_p, ct.c_int
    for name in ("ex1_batch", "axf_batch"):
        f = getattr(dll, name)
        f.argtypes = [p, ct.c_size_t, p, p, p, n, n, n, p]
        f.restype = n
    dll.ex1_integers.argtypes = [p, p, n, n, p]
    dll.ex1_integers.restype = n
    return dll


def stress(dll):
    rng = np.random.default_rng(785177)
    codes = np.tile(np.arange(251, dtype="u1"), 6)
    masks = np.repeat([3, 5, 6, 9, 10, 12], 251)
    results = {}
    for scenario in ("uniform", "dominant", "random", "ties"):
        c = np.full((len(codes), 8, 4), 128, dtype="<u2")
        if scenario == "dominant":
            c[:] = [509, 1, 1, 1]
        elif scenario == "random":
            c[:] = fixed.probabilities(rng.uniform(-8, 8, (len(codes)*8, 4))).reshape(c.shape)
        elif scenario == "ties":
            c[:] = [255, 1, 255, 1]
        c[:, :4][(masks[:, None] & (1 << np.arange(4))) == 0] = 1
        a, b = c[:, :4], c[:, 4:]
        states, ranks = ex.stream(fixed.likelihood(a, b)[:, None], codes)
        pieces = []
        for s in parts(len(c)):
            block = ex.components(a[s], b[s])
            opt = ex.decisions(block, ex.SUPPORT[codes[s]])
            pieces.append(np.column_stack([block[2], block[3], opt["strict"], opt["free"]]))
        frame, mirror, strict, free = np.concatenate(pieces).T
        out = np.empty((len(c), 8), dtype="u1")
        results[scenario] = {}
        for mode, label in enumerate(MODES):
            use = (ex.RUN[codes] == ex.STREAK) & (mode == 0)
            chosen = np.where(use | (mode == 2), free, strict)
            target = np.column_stack([chosen, states, frame, mirror, strict, ex.RUN[codes], ranks, use]).astype("u1")
            if dll.ex1_integers(ptr(c), ptr(codes), len(c), mode, ptr(out)):
                raise ValueError("valid synthetic integer packet rejected")
            results[scenario][label] = verify(label, out, target)
    failures = []
    for k, value in [(0, 0), (25, 512), (24, 1), (15, 4)]:
        bad = c.copy()
        bad[0].flat[k] = value
        failures.append(dll.ex1_integers(ptr(bad), ptr(codes), 1, 0, ptr(out)))
    reserved = codes.copy()
    reserved[0] = 251
    failures.append(dll.ex1_integers(ptr(c), ptr(reserved), 1, 0, ptr(out)))
    failures.append(dll.ex1_integers(ptr(c), ptr(codes), 1, 3, ptr(out)))
    if not all(failures):
        raise ArithmeticError("invalid diagnostic inputs accepted")
    return {"cases": results, "invalid_rejected": len(failures)}


def tables(exe):
    lines = cli(exe, ["tables"]).splitlines()
    shared, scratch = map(int, lines[0].split())
    if len(lines) != 8 or list(map(int, lines[1].split())) != ex.SUPPORT[:155].tolist():
        raise ArithmeticError("wrong mapping table")
    for mask, line in zip((3, 5, 6, 9, 10, 12), lines[2:], strict=True):
        words = np.arange(256)
        m = (mask & (1 << np.arange(4))) == 0
        other = ex.flip(words, np.tile(m, (256, 1)))
        pairs = np.column_stack([words, other])[words <= other]
        if len(pairs) != 160 or list(map(int, line.split())) != pairs.ravel().tolist():
            raise ArithmeticError("bad swap catalogue")
    return {"shared_bytes": shared, "scratch_bytes": scratch, "support_ids": 155, "pairs": 6*160}


def rejects(exe, row, path):
    body = path.read_bytes()
    with TemporaryDirectory(prefix="ex1-negative-") as folder:
        name = Path(folder)/"bad.axf"
        for bad in (body[:-1], body+b"x", body[:-1]+bytes([body[-1] ^ 1]), b"x"*len(body)):
            name.write_bytes(bad)
            cli(exe, [name, "rank"], invalid=True)
    tests = ([path], [path, "unknown"], [path, "rank", 251], [path, "rank", -1],
             [path, "rank", 154, 0], [path, "rank", 154, 65537], [path, "rank", "0x1"])
    for args in tests:
        cli(exe, args, invalid=True)
    packet = row.split()
    lines = ["0 "+" ".join(packet[1:]), " ".join(packet[:-1]), row.strip()+" 1", row.strip()+"\0",
             " ".join([packet[0], "nan", *packet[2:]]), " ".join([*packet[:-1], "17"])]
    for line in lines:
        cli(exe, [path, "rank"], line+"\n", invalid=True)
    return {"bad_models": 4, "bad_arguments": len(tests), "bad_packets": len(lines)}


def command(exe, study):
    result = {**describe(exe), "tables": tables(exe), "groups": {}}
    n = study["config"]["length"]
    for key in KEYS:
        record = study["groups"][key]
        path = ROOT/"exports"/("AXIOM-FACES-"+key)/"model.axf"
        if fixed.inspect(path)["sha256"] != record["models_sha256"][0]:
            raise ValueError("wrong deployment model")
        data = checked(STUDY/(key+".npz"), record["archive_sha256"])
        trials = {}
        for j, name in enumerate(study["config"]["schedule"]):
            rows = packets(key, {**data, "missing": data["erasures"][j]}, j)
            if not j and key == KEYS[0]:
                result["rejections"] = rejects(exe, rows[0], path)
            trials[name] = {}
            for mode, label in enumerate(MODES):
                args = [path, label, ex.RESET, n]
                lines = cli(exe, args, "".join(rows)).splitlines()
                out = np.asarray([list(map(int, line.split())) for line in lines], dtype="i8")
                ref = reference(data, 0, j, n, mode)
                entry = verify(label, out, ref)
                restored = 0
                for stream in (0, len(rows)//n-1):
                    start = stream*n+n//2
                    end = (stream+1)*n
                    state = int(ref[start-1, 1])
                    again = cli(exe, [path, label, state], "".join(rows[start:end])).splitlines()
                    if again != lines[start:end]:
                        raise ArithmeticError("EX1 resume differs")
                    restored += len(again)
                entry["resumed"] = restored
                trials[name][label] = entry
            print(exe.name, key, name, len(rows), flush=True)
        result["groups"][key] = trials
    return result


def benchmark(path, study, timed):
    dll = library(path)
    result = {**describe(path), "stress": stress(dll), "groups": {}}
    timing = {}
    n = study["config"]["length"]
    for key in KEYS:
        rec = study["groups"][key]
        data = checked(STUDY/(key+".npz"), rec["archive_sha256"])
        raw = corpus(int(key[0]), False)[0], population(list(map(int, key)), train=False)[0]
        models = [binary(key, model) for model in rec["population"]["models"]]
        if [sha256(buf).hexdigest() for buf in models] != rec["models_sha256"]:
            raise ValueError("wrong sensor bank")
        for buf in models:
            fixed.sections(buf)
        timings, trials = {}, {}
        for j, name in enumerate(study["config"]["schedule"]):
            arrays = prepare({**data, "missing": data["erasures"][j]}, raw, j)
            pointers = [ptr(x) for x in arrays]
            count = len(arrays[0])
            records = []
            for i, block in enumerate(models):
                buf = ct.create_string_buffer(block, len(block))
                args = (buf, len(block), *pointers, count, n)
                expected = [reference(data, i, j, n, mode) for mode in range(3)]
                out = np.empty((count, 8), dtype="u1")
                base = np.empty((count, 6), dtype="<i8")
                row = {}
                repeats = 8 if timed and i == 0 else 0
                times = {k: [] for k in (*MODES, "axf_guarded")}
                for step in range(repeats+1):
                    for mode in (np.arange(4)+step) % 4:
                        label = list(times)[mode]
                        if mode == 3:
                            ref = data["orders"][i, j, METHODS.index("axf")]
                            start = perf_counter_ns()
                            rc = dll.axf_batch(*args, 2, ptr(base))
                            elapsed = (perf_counter_ns()-start)/1000/count
                            if rc or not np.array_equal(base[:, 0], ref) or not np.array_equal(base[:, 1], data["full"][i, j]):
                                raise ArithmeticError("original AXF1 action or state differs")
                        else:
                            start = perf_counter_ns()
                            rc = dll.ex1_batch(*args, int(mode), ptr(out))
                            elapsed = (perf_counter_ns()-start)/1000/count
                            if rc:
                                raise ArithmeticError("EX1 batch call failed")
                            row[label] = verify(label, out, expected[mode])
                        if step:
                            times[label].append(elapsed)
                if repeats:
                    timings[name] = {"us": times, "median_us": {k: float(np.median(v)) for k, v in times.items()}}
                records.append(row)
            trials[name] = records
            print("batch", key, name, count*len(records), flush=True)
        result["groups"][key] = trials
        timing[key] = timings
    return result, timing


def run(output, cc="gcc", arm64=False, check=False):
    start = perf_counter()
    study = read(STUDY/"receipt.json")
    plans = [(LIB, False, True), (CLI, False, False)]
    if arm64:
        if os.name != "nt":
            raise ValueError("Windows ARM64 requires a compatible host")
        plans.append((ARM, True, False))
    if check:
        record = read(output/"receipt.json")
        binaries = [record["batch"], *record["commands"]]
        if (len(binaries) != len(plans) or any(row["file"] != name or hash_file(output/name) != row["sha256"]
                for row, (name, _, _) in zip(binaries, plans, strict=True))):
            raise ValueError("unexpected binaries or options")
    else:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
        compilers = {}
        for name, arm, shared in plans:
            compilers[name] = build(cc, output/name, arm, shared)
    result = {"fields": list(FIELDS), "study": hash_file(STUDY/"receipt.json"), "commands": []}
    result["batch"], samples = benchmark(output/LIB, study, not check)
    for name, _, _ in plans[1:]:
        result["commands"].append(command(output/name, study))
    if check:
        if read(output/"receipt.json") != result:
            raise ArithmeticError("native replay differs")
    else:
        write(output/"receipt.json", result)
        write(output/"runtime.json", {"source": provenance([*SOURCES, *NATIVE, *EXTRA]),
              "compilers": compilers, "seconds": perf_counter()-start,
              "timing": {"repeats": 8, "samples": samples,
                         "scope": "Microseconds per row, seed 211, interleaved batch calls, includes sensor layers, "
                         "decision, state and shared tables. Excludes process startup, CLI, disk IO and navigation."}})
    print("All exact comparisons passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--arm64", action="store_true")
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
