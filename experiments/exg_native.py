"""Verify EXG1 gate validation, all accepted transitions and native held-out replay."""
import argparse
import ctypes as ct
from fractions import Fraction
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
from axiom.router import exchange as ex, ranked
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from experiments.courier_native import packets
from experiments.evidence import read, write, space, provenance
from experiments.evaluate_exchange import SOURCES as BASE, TRAIN, BANK, PRIMARY, METHODS, binary, pools, prior
from experiments.exchange_native import verify, FIELDS
from experiments.fixed_native import ptr, prepare, describe
from experiments.lab_native import FLAGS, cli
from experiments.sensors_native import checked
from scripts.export_ranked import model_path, run as check_models

STUDY = ROOT/"reports/exg-test-v1"
FILES = ["native/c99/"+k+".c" for k in ("exg_cli", "exg", "exchange", "fixed", "voice", "glyph")]
HEADERS = ["native/c99/"+k+".h" for k in ("exg", "exchange", "fixed")]
SOURCES = [*BASE, *FILES, *HEADERS, "experiments/exg_native.py", "scripts/export_ranked.py",
           "experiments/courier_native.py", "experiments/lab_native.py", "experiments/fixed_native.py",
           "experiments/exchange_native.py", "exports/exg-models.json", "reports/exg-test-v1/receipt.json"]
LIB = "gate.dll" if os.name == "nt" else "gate.so"
EXE = "axiom-gate.exe" if os.name == "nt" else "axiom-gate"
ARM = "axiom-gate-arm64.exe"


def build(cc, dest):
    with TemporaryDirectory(prefix="exg-cc-") as temp:
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=temp, ZIG_LOCAL_CACHE_DIR=temp)
        flags = list(FLAGS)
        if dest.name == ARM:
            driver = [sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-windows-gnu"]
        else:
            compiler = Path(shutil.which(cc) or cc).resolve(strict=True)
            driver = [str(compiler)]
            env["PATH"] = str(compiler.parent)+os.pathsep+env.get("PATH", "")
            if os.name == "nt":
                flags.append("-Wl,--no-insert-timestamp")
        version = subprocess.check_output([*driver, "--version"], text=True, env=env, timeout=30).splitlines()[0]
        sources = FILES[1:] if dest.name == LIB else FILES
        lib = ["-lm"]
        if dest.name == LIB:
            flags += ["-shared"] if os.name == "nt" else ["-shared", "-fPIC"]
        else:
            lib.append("-lbcrypt" if os.name == "nt" else "-lcrypto")
        exe = Path(temp)/dest.name
        subprocess.run([*driver, *flags, *(str(ROOT/p) for p in sources), *lib, "-o", str(exe)],
                       env=env, cwd=temp, check=True, timeout=420)
        with dest.open("xb") as f:
            f.write(exe.read_bytes())
        if os.name != "nt":
            dest.chmod(0o755)
    return {"compiler": version, "flags": flags, "sources": sources, "libraries": lib}


def library(path):
    dll = ct.CDLL(str(path.resolve()))
    p, n, z = ct.c_void_p, ct.c_int, ct.c_size_t
    dll.exg_valid.argtypes = [p, z, p]
    dll.exg_check_transitions.argtypes = [p, z, p]
    dll.exg_batch.argtypes = [p, z, p, z, p, p, p, n, n, p]
    dll.ex1_batch.argtypes = [p, z, p, p, p, n, n, n, p]
    dll.axf_batch.argtypes = [p, z, p, p, p, n, n, n, p]
    return dll


def check_programs(dll):
    ratio = np.zeros(2, dtype="<u4")
    out = np.empty((251, 15), dtype="u1")
    initial = ranked.BASE.astype("i8")
    digest = sha256()
    valid = invalid = 0
    for key in sorted(ranked.programs()):
        buf = ct.create_string_buffer(b"EXG1"+key+bytes(12), 20)
        code = dll.exg_valid(buf, 20, ptr(ratio))
        risk = ranked.exposure(key)
        if (code != (0 if risk <= ranked.LIMIT else 2)
                or Fraction(int(ratio[0]), int(ratio[1])) != risk):
            raise ArithmeticError("native transition bound differs")
        if code:
            invalid += 1
            continue
        valid += 1
        if dll.exg_check_transitions(buf, 20, ptr(out)):
            raise ValueError("transition diagnostic failed")
        levels = ranked.table(key)[ex.RUN].astype("i8")
        levels[initial >= 24] = 0
        here = np.where(levels, 131+24*levels, 0)+initial[:, None]
        expected = np.column_stack([here, np.full(len(here), ex.RESET), (initial+1) % 24])
        if not np.array_equal(out, expected):
            raise ArithmeticError("native transition differs")
        digest.update(key+out.tobytes())
    bad = [b"XXXX3333", b"EXG1\x16\x16\x16\x16", b"EXG1\x35\x33\x35\x35",
           b"EXG1\x65\x33\x35\x39", b"EXG1\x00\x33\x33\x33"]
    for item in bad:
        if dll.exg_valid(ct.create_string_buffer(item+bytes(12)), 20, ptr(ratio)) != 1:
            raise ValueError("malformed instruction accepted")
    return {"accepted": valid, "above_limit": invalid, "malformed": len(bad),
            "transition_checks": valid*out.size, "transition_sha256": digest.hexdigest()}


def expected(data, i, j, length):
    y = data["orders"][i, j]
    state = data["constrained"][i, j]
    run = ex.RUN[prior(state.reshape(-1, length), ex.RESET)]
    return np.column_stack([y[PRIMARY], state, y[0], ex.flip(y[0], data["missing"]),
                            y[METHODS.index("strict155")], run, data["ranks"][i, j], run == 4]).astype("u1")


def targets(study, key):
    row = study["groups"][key]
    data = checked(STUDY/(key+".npz"), row["archive_sha256"])
    info = ranked.inspect(model_path(key))
    if (info["files"]["model.axf"]["sha256"] != row["models"][0]["sensor_sha256"]
            or info["files"]["rank.exg"]["sha256"] != row["models"][0]["gate_sha256"]["constrained"]):
        raise ValueError("deployment files differ from test")
    return data


def execute(dll, sensors, gate, arrays, n, i, j, data, timed):
    count = len(arrays[0])
    model = ct.create_string_buffer(sensors, len(sensors))
    rule = ct.create_string_buffer(gate, len(gate))
    args = (model, len(sensors))
    inputs = (*[ptr(x) for x in arrays], count, n)
    trial = np.empty((count, 8), dtype="u1")
    original = np.empty((count, 6), dtype="<i8")
    out, base_out = ptr(trial), ptr(original)
    gold = expected(data, i, j, n)
    times = {"learned": [], "fixed": [], "axf": []}
    report = None
    for rep in range(10 if timed else 1):
        keys = list(times)
        shift = rep % 3
        for name in keys[shift:]+keys[:shift]:
            if name != "learned" and not timed:
                continue
            t0 = perf_counter_ns()
            if name == "learned":
                err = dll.exg_batch(*args, rule, len(gate), *inputs, out)
            elif name == "fixed":
                err = dll.ex1_batch(*args, *inputs, 0, out)
            else:
                err = dll.axf_batch(*args, *inputs, 2, base_out)
            dt = (perf_counter_ns()-t0)/1000/count
            if err:
                raise ValueError("native batch rejected")
            if name == "learned":
                report = verify(name, trial, gold)
            else:
                order = data["orders"][i, j, METHODS.index("rank" if name == "fixed" else "axf")]
                state = data["thin" if name == "fixed" else "full"][i, j]
                observed = trial if name == "fixed" else original
                if not (np.array_equal(order, observed[:, 0]) and np.array_equal(state, observed[:, 1])):
                    raise ArithmeticError("control failed parity")
            if rep:
                times[name].append(dt)
    return report, times


def evaluate(dll_path, study, timed):
    dll = library(dll_path)
    result = {**describe(dll_path), "bounds": check_programs(dll), "groups": {}}
    bank, fit = read(BANK), read(TRAIN/"receipt.json")
    n = study["config"]["length"]
    timing = {}
    for key in KEYS:
        data = targets(study, key)
        raw, _, _ = pools(key, False)
        result["groups"][key] = {}
        timing[key] = {}
        for j, name in enumerate(study["config"]["schedule"]):
            rows = prepare(data, raw, j)
            reports = []
            for i, info in enumerate(bank["groups"][key]["models"]):
                sensors = binary(key, info)
                gate = ranked.bind(bytes.fromhex(fit["fits"][i]["constrained"]["program"]), sensors)
                ranked.unpack(gate, sensors)
                if sha256(gate).hexdigest() != study["groups"][key]["models"][i]["gate_sha256"]["constrained"]:
                    raise ValueError("gate differs from evaluation")
                row, times = execute(dll, sensors, gate, rows, n, i, j, data, timed and not i)
                reports.append(row)
                if not i and timed:
                    timing[key][name] = {"samples_us": times, "medians_us": {k: float(np.median(v))
                                          for k, v in times.items()}}
            print("batch", key, name, sum(r["rows"] for r in reports), flush=True)
            result["groups"][key][name] = reports
    return result, timing


def rejects(exe, sample):
    model, sidecar = model_path(KEYS[0])/"model.axf", model_path(KEYS[0])/"rank.exg"
    sensor, gate = model.read_bytes(), sidecar.read_bytes()
    forged = ranked.bind(bytes.fromhex("69696969"), sensor)
    tests = [gate[:-1], gate+b"x", bytes(20), forged, *[gate[:j]+bytes([gate[j]^1])+gate[j+1:] for j in range(20)]]
    with TemporaryDirectory(prefix="exg-malformed-") as folder:
        path = Path(folder)/"check.exg"
        for raw in tests:
            path.write_bytes(raw)
            cli(exe, [model, path], invalid=True)
        for raw in [sensor[:-1], sensor+b"x", sensor[:-1]+bytes([sensor[-1]^1])]:
            path.write_bytes(raw)
            cli(exe, [path, sidecar], invalid=True)
    cli(exe, [model_path(KEYS[1])/"model.axf", sidecar], invalid=True)
    for args in [[251], ["-1"], [154, 0], [154, 100000]]:
        cli(exe, [model, sidecar, *args], invalid=True)
    for line in ["1 "+" ".join(sample.split()[1:]), " ".join(sample.split()[:-1]),
                 sample.strip()+" 0", sample.strip()+"\0", " ".join([*sample.split()[:-1], "17"])]:
        cli(exe, [model, sidecar], line+"\n", invalid=True)
    return {"bad_gate": len(tests), "bad_model": 3, "wrong_pair": 1, "bad_args": 4, "bad_packet": 5}


def command(exe, study):
    info = {**describe(exe), "groups": {}}
    n = study["config"]["length"]
    for key in KEYS:
        data = targets(study, key)
        args = [model_path(key)/"model.axf", model_path(key)/"rank.exg"]
        audit = cli(exe, [*args, "audit"]).decode().split()
        program = ranked.inspect(model_path(key))
        if (audit[:2] != ["EXG1", program["program"]] or
                Fraction(int(audit[2]), int(audit[3])) != Fraction(program["bound"])):
            raise ArithmeticError("native audit differs")
        info["tables"], info["scratch"] = map(int, audit[4:])
        reports = {}
        for j, name in enumerate(study["config"]["schedule"]):
            incoming = packets(key, data, j)
            if key == KEYS[0] and not j:
                info["rejections"] = rejects(exe, incoming[0])
            output = cli(exe, [*args, ex.RESET, n], "".join(incoming)).splitlines()
            observations = np.array([list(map(int, line.split())) for line in output], dtype="i8")
            ref = expected(data, 0, j, n)
            row = verify(name, observations, ref)
            resumed = 0
            for i in range(0, len(incoming), 20*n):
                mid = i+n//2
                after = cli(exe, [*args, int(ref[mid-1, 1])], "".join(incoming[mid:i+n])).splitlines()
                if after != output[mid:i+n]:
                    raise ArithmeticError("C99 restart differs")
                resumed += len(after)
            reports[name] = {**row, "resumed": resumed}
            print(exe.name, key, name, len(incoming), flush=True)
        info["groups"][key] = reports
    return info


def run(output, cc="gcc", arm64=False, check=False, prepare_only=False, resume=False):
    start = perf_counter()
    if arm64 and os.name != "nt":
        raise ValueError("Windows ARM64 replay needs a compatible host")
    names = [LIB, EXE]+([ARM] if arm64 else [])
    check_models(check=True)
    manifest = output/"build.json"
    if check or resume:
        built = read(manifest)
        if built["files"] != [describe(output/k) for k in names]:
            raise ValueError("different compiled artifacts")
        if built["sources"] != {k: hash_file(ROOT/k) for k in FILES+HEADERS}:
            raise ValueError("native source changed since build")
    else:
        space(ROOT)
        output.mkdir(exist_ok=False, parents=True)
        compilers = {k: build(cc, output/k) for k in names}
        built = {"compilers": compilers, "files": [describe(output/k) for k in names],
                 "sources": {k: hash_file(ROOT/k) for k in FILES+HEADERS}, "seconds": perf_counter()-start}
        write(manifest, built)
    if prepare_only:
        print(check_programs(library(output/LIB)), flush=True)
        for exe in names[1:]:
            for key in KEYS:
                print(exe, key, cli(output/exe, [model_path(key)/"model.axf",
                      model_path(key)/"rank.exg", "audit"]).decode().strip(), flush=True)
        return
    if not check and (output/"receipt.json").exists():
        raise FileExistsError("refusing to overwrite native evidence")
    study = read(STUDY/"receipt.json")
    result = {"fields": FIELDS, "study_sha256": hash_file(STUDY/"receipt.json"),
              "build_sha256": hash_file(manifest)}
    result["batch"], times = evaluate(output/LIB, study, not check)
    result["commands"] = [command(output/k, study) for k in names[1:]]
    if check:
        result["fields"] = list(result["fields"])
        if read(output/"receipt.json") != result:
            raise ArithmeticError("native evidence differs")
    else:
        write(output/"receipt.json", result)
        write(output/"runtime.json", {"source": provenance(SOURCES), "seconds": perf_counter()-start,
              "samples": times, "repeats": 9, "scope": "Microseconds per row. Rotating order, 20,480-row batches "
              "from seed 211. Sensor arithmetic, gate and table initialisation included. Excludes disk and planner."})
    print("All EXG1 native checks passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm64", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--resume", action="store_true")
    group.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
