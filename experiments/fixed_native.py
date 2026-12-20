"""Verify all AXF1 actions, states, certificate scores and Windows checkpoint restarts."""
import argparse
import ctypes as ct
from hashlib import sha256
from math import factorial, prod
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import fixed
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from experiments.courier_native import EXPORTS, packets
from experiments.evidence import read, write, provenance, space
from experiments.fixed_faces import binary, streams, camera_ids, parts, FACES
from experiments.lab_native import FLAGS, cli, machine
from experiments.sensors_native import checked

NATIVE = ["native/c99/"+k+".c" for k in ("fixed_cli", "fixed", "voice", "glyph")]
STUDY = ROOT/"reports/fixed-faces-v1"
LIB = "faces.dll" if os.name == "nt" else "faces.so"
MODES = ("direct", "histogram", "guarded")
FIELDS = ("word", "state", "strict", "candidate", "candidate_mass", "upper")
SOURCE = [*NATIVE, "native/c99/fixed.h", "research/FIXED_FACES_PROTOCOL.md", "configs/fixed_faces.json",
    "axiom/quantisation/fixed.py", "experiments/fixed_native.py", "experiments/fixed_faces.py",
    "experiments/lab_native.py", "experiments/courier_native.py", "experiments/sensors_native.py",
    "reports/fixed-faces-v1/receipt.json", "reports/faces-v1a/receipt.json",
    *("exports/AXIOM-FACES-"+k+"/model.axf" for k in KEYS)]


def build(cc, dest, arm=False, shared=False):
    with TemporaryDirectory(prefix="axf-compile-") as name:
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=name, ZIG_LOCAL_CACHE_DIR=name)
        flags = list(FLAGS)
        if arm:
            driver = [sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-windows-gnu"]
        else:
            driver = [str(cc)]
            if Path(cc).is_file():
                driver = [str(Path(cc).resolve())]
                env["PATH"] = str(Path(cc).resolve().parent)+os.pathsep+env.get("PATH", "")
            if os.name == "nt":
                flags.append("-Wl,--no-insert-timestamp")
        version = subprocess.check_output([*driver, "--version"], text=True, env=env, timeout=30).splitlines()[0]
        lib = [] if shared else ["-lbcrypt" if os.name == "nt" else "-lcrypto"]
        if shared:
            flags += ["-shared"] if os.name == "nt" else ["-shared", "-fPIC"]
        files = NATIVE[1:] if shared else NATIVE
        exe = Path(name)/dest.name
        subprocess.run([*driver, *flags, *(str(ROOT/p) for p in files), "-lm", *lib, "-o", str(exe)],
                       env=env, cwd=name, check=True, timeout=540)
        with dest.open("xb") as f:
            f.write(exe.read_bytes())
        if os.name != "nt":
            dest.chmod(0o755)
    return {"compiler": version, "flags": flags, "library": lib, "files": files, "arm64": arm}


def describe(path):
    return {"file": path.name, "machine": machine(path), "sha256": hash_file(path), "bytes": path.stat().st_size}


def tables(exe):
    lines = cli(exe, ["tables"]).splitlines()
    if len(lines) != 277:
        raise ValueError("incomplete AXF1 proof tables")
    shared, scratch = map(int, lines[0].split())
    for row, target in zip(lines[1:252], fixed.MASKS.tolist(), strict=True):
        mask, *members = map(int, row.split())
        if mask != target or members != [i for i in range(24) if (target >> i) & 1]:
            raise ArithmeticError("different state identifier")
    for i, row in enumerate(lines[252:276]):
        seq = list(map(int, row.split()))
        if seq != [*fixed.PERMS[i].tolist(), *fixed.INDEX[i].tolist()]:
            raise ArithmeticError("different permutation table")
    mult = [prod(factorial(x.count(i)) for i in range(4)) for x in fixed.WORDS.tolist()]
    if mult != list(map(int, lines[-1].split())):
        raise ArithmeticError("different histogram factor")
    return {"states": 251, "permutations": 24, "word_indices": 6144, "multiplicities": 256,
            "geometry_bytes": shared, "score_scratch_bytes": scratch,
            "table_sha256": sha256(b"\n".join(lines[1:])).hexdigest()}


def compare(out, target, guarded=True):
    fields = FIELDS if guarded else FIELDS[:2]
    if out.shape != target.shape:
        raise ValueError("missing decision rows")
    result = {}
    for i, k in enumerate(fields):
        idx = np.flatnonzero(out[:, i] != target[:, i])
        if len(idx):
            result[k] = {"count": len(idx), "frames": idx.tolist(), "observed": out[idx, i].tolist(),
                         "expected": target[idx, i].tolist()}
    return {"cases": len(out), "different": result,
            "mismatches": sum(v["count"] for v in result.values()),
            "sha256": sha256(out[:, :len(fields)].astype("<i8").tobytes()).hexdigest()}


def oracle(t, i, j):
    return np.column_stack([t[name][i, j] for name in FIELDS]).astype("<i8")


def study(key):
    source = read(FACES/"receipt.json")
    targets = read(STUDY/"receipt.json")
    if targets["study_sha256"] != hash_file(FACES/"receipt.json"):
        raise ValueError("changed study")
    row = targets["groups"][key]
    case = checked(FACES/(key+".npz"), source["groups"][key]["archive_sha256"])
    saved = checked(STUDY/(key+".npz"), row["archive_sha256"])
    path = EXPORTS/("AXIOM-FACES-"+key)/"model.axf"
    if fixed.inspect(path.parent) != row["deployment"] or row["models"][0]["sha256"] != hash_file(path):
        raise ValueError("uncertified model file")
    return source, targets, path, case, saved


def evaluate(exe, key):
    source, targets, path, case, saved = study(key)
    n = source["config"]["length"]
    report = {}
    for j, name in enumerate(targets["schedule"]):
        rows, restart, restored = [], [], 0
        packets_in = packets(key, case, source["link_order"].index(name))
        for start in range(0, len(packets_in), n):
            chunk = packets_in[start:start+n]
            original = cli(exe, [path], "".join(chunk)).splitlines()
            if len(original) != n:
                raise ValueError("missing stream row")
            rows.extend(original)
            cut = n//2
            again = cli(exe, [path, original[cut-1].split()[1].decode("ascii")], "".join(chunk[cut:])).splitlines()
            if again != original[cut:]:
                restart.append(start+cut)
            restored += len(again)
        out = np.array([list(map(int, row.split())) for row in rows], dtype="<i8")
        report[name] = {**compare(out, oracle(saved, 0, j)), "resumed_rows": restored,
                        "restart_failures": restart, "certificates": int(out[:, 2].sum())}
    return {"sha256": hash_file(path), "schedules": report}


def rejects(exe, folder):
    path = EXPORTS/"AXIOM-FACES-0123/model.axf"
    raw = path.read_bytes()
    bad = folder/"malformed.axf"
    invalid = [raw[:-1], raw+b"\0", bytes(len(raw)), raw[:36], raw[:-1]+bytes([raw[-1]^1]),
               (EXPORTS/"AXIOM-COURIER-0123/model.axw").read_bytes()]
    for index in (*range(32), 32, 37, 3688, 3694):
        body = raw[:index]+bytes([raw[index]^1])+raw[index+1:-32]
        invalid.append(body+sha256(body).digest())
    for index in (1064, 3824):
        body = raw[:index]+bytes([128])+raw[index+1:-32]
        invalid.append(body+sha256(body).digest())
    for data in invalid:
        bad.write_bytes(data)
        cli(exe, [bad], invalid=True)
    row = "3 "+"0 "*463+"0"
    malformed = ["0", "3", "7"+row[1:], "15"+row[1:], "3 nan"+row[3:], "3 33"+row[3:],
                 row[:-1]+"17", row[:-1]+"1.2", row[:-1]+"\0", row+" 1", "\n", " "*32769]
    for x in malformed:
        cli(exe, [path], x, invalid=True)
    codes = ("251", "252", "253", "254", "255", "256", "999999999", "-1", "0x00", "1.", "a")
    for code in codes:
        cli(exe, [path, code], invalid=True)
    for code in ("0", "250"):
        if not cli(exe, [path, code], row).strip():
            raise ArithmeticError("valid identifier rejected")
    return {"model": len(invalid), "packet": len(malformed), "start": len(codes)}


def verify(exe):
    report = {**describe(exe), "tables": tables(exe), "groups": {}}
    for key in KEYS:
        report["groups"][key] = evaluate(exe, key)
        print(exe.name, key, "complete", flush=True)
    with TemporaryDirectory(prefix="axf-reject-") as tmp:
        report["rejections"] = rejects(exe, Path(tmp))
    report["mismatches"] = sum(r["mismatches"]+len(r["restart_failures"])
        for g in report["groups"].values() for r in g["schedules"].values())
    return report


def library(path):
    dll = ct.CDLL(str(path.resolve()))
    ptr, integer = ct.c_void_p, ct.c_int
    dll.axf_batch.argtypes = [ptr, ct.c_size_t, ptr, ptr, ptr, integer, integer, integer, ptr]
    dll.axf_integers.argtypes = [ptr, ptr, integer, integer, ptr]
    dll.axf_probabilities.argtypes = [ptr, integer, ptr]
    return dll


def ptr(array):
    if not array.flags.c_contiguous:
        raise ValueError("expected packed buffer")
    return array.ctypes.data_as(ct.c_void_p)


def prepare(data, raw, order):
    active = ~data["missing"]
    masks = np.ascontiguousarray(active @ (1 << np.arange(4)), dtype="u1")
    audio = np.ascontiguousarray(raw[0][data["voice_ids"][active]], dtype="<f4")
    images = np.ascontiguousarray(raw[1][camera_ids(data, order)], dtype="u1")
    if (audio.shape != (2*len(masks), 104) or images.shape != (len(masks), 4, 64)
            or not (active.sum(1) == 2).all()):
        raise ValueError("unexpected inputs")
    return masks, audio, images


def sample(count, invoke, target, repeats):
    out = np.empty((count, 6), dtype="<i8")
    result, measurements = {}, {k: [] for k in MODES}
    for step in range(repeats+1):
        for offset in range(3):
            i = (step+offset) % 3
            key = MODES[i]
            start = perf_counter_ns()
            err = invoke(i, ptr(out))
            us = (perf_counter_ns()-start)/1000/count
            if err:
                raise ArithmeticError("C99 rejected a valid packet")
            if step:
                measurements[key].append(us)
                if sha256(out[:, :6 if i == 2 else 2].tobytes()).hexdigest() != result[key]["sha256"]:
                    raise ArithmeticError("non-deterministic native output")
            else:
                result[key] = compare(out, target, i == 2)
    timing = None
    if repeats:
        medians = {k: float(np.median(v)) for k, v in measurements.items()}
        timing = {"us": measurements, "median_us": medians,
                  "speedup_direct_to_histogram": medians["direct"]/medians["histogram"],
                  "speedup_histogram_to_guarded": medians["histogram"]/medians["guarded"],
                  "speedup_direct_to_guarded": medians["direct"]/medians["guarded"]}
    return result, timing


def stress(dll, repeats):
    rng = np.random.default_rng(89437)
    logits = rng.uniform(-50, 50, (16384, 4)).astype("<f4")
    logits[:4] = [[0]*4, [0, 0, 0, -100], [100, 0, 0, 0], [0, -.5/16384, -1.5/16384, -32]]
    out = np.empty_like(logits, dtype="<u2")
    if dll.axf_probabilities(ptr(logits), len(logits), ptr(out)) or not np.array_equal(out, fixed.probabilities(logits)):
        raise ArithmeticError("score apportionment differs")
    states = np.tile(np.arange(251, dtype="u1"), 6)
    results, timings = {}, {}
    for scenario in ("uniform", "dominant", "random", "two_way_ties"):
        c = np.full((len(states), 8, 4), 128, dtype="<u2")
        if scenario == "dominant":
            c[:] = [509, 1, 1, 1]
        elif scenario == "random":
            c[:] = rng.multinomial(508, [.25]*4, size=(len(states), 8))+1
        elif scenario == "two_way_ties":
            c[:] = [255, 1, 255, 1]
        masks = np.repeat([3, 5, 6, 9, 10, 12], 251)
        c[:, :4][(masks[:, None] & (1 << np.arange(4))) == 0] = 1
        scores = fixed.likelihood(c[:, :4], c[:, 4:])
        s = fixed.memory(scores[:, None], states)
        groups = [fixed.decide(c[r, :4], c[r, 4:], states[r]) for r in parts(len(c))]
        answers = {**{k: np.concatenate([v[k] for v in groups]) for k in groups[0]}, "state": s[:, 0]}
        expected = np.column_stack([answers[k] for k in FIELDS]).astype("<i8")
        data_ptr, state_ptr = ptr(c), ptr(states)

        def run(mode, target):
            return dll.axf_integers(data_ptr, state_ptr, len(c), mode, target)

        result, times = sample(len(c), run, expected, repeats if scenario == "uniform" else 0)
        results[scenario] = {"certified": int(answers["strict"].sum()), "modes": result}
        if times:
            timings[scenario] = times
    failures = []
    for bad, index in [(0, (0, 0, 0)), (512, (0, 6, 1)), (1, (0, 7, 0)), (2, (0, 3, 1))]:
        x = c.copy()
        x[index] = bad
        failures.append(dll.axf_integers(ptr(x), ptr(states), len(c), 2, ptr(expected)))
    reserved = states.copy()
    reserved[-1] = 251
    failures.append(dll.axf_integers(ptr(c), ptr(reserved), len(c), 2, ptr(expected)))
    if not all(failures):
        raise ArithmeticError("bad integer fixture accepted")
    return {"probability_rows": len(out), "integer_rejections": len(failures), "tests": results}, timings


def benchmark(path, timing):
    dll = library(path)
    repeats = read(STUDY/"receipt.json")["config"]["timing_repeats"] if timing else 0
    fixtures, times = stress(dll, repeats)
    result = {**describe(path), "stress": fixtures, "groups": {}}
    different = sum(row["mismatches"] for t in fixtures["tests"].values() for row in t["modes"].values())
    for key in KEYS:
        source, targets, deployed, _, saved = study(key)
        meta, data, raw = streams(key, source)
        length = source["config"]["length"]
        groups = {}
        times[key] = {}
        for j, name in enumerate(targets["schedule"]):
            frames = prepare(data, raw, source["link_order"].index(name))
            buffers = [ptr(v) for v in frames]
            n = len(frames[0])
            runs = []
            for i, model in enumerate(meta["models"]):
                block = binary(key, model)
                fixed.sections(block)
                if (sha256(block).hexdigest() != targets["groups"][key]["models"][i]["sha256"]
                        or (not i and block != deployed.read_bytes())):
                    raise ValueError("changed binary input")
                buf = ct.create_string_buffer(block, len(block))

                def invoke(mode, out):
                    return dll.axf_batch(buf, len(block), *buffers, n, length, mode, out)

                trial, samples = sample(n, invoke, oracle(saved, i, j), repeats if not i else 0)
                different += sum(row["mismatches"] for row in trial.values())
                runs.append({"seed": model["seed"], "modes": trial})
                if samples:
                    times[key][name] = samples
            groups[name] = runs
            print(key, name, "x64 batches", len(runs)*n, "differences to date", different, flush=True)
        result["groups"][key] = groups
    result["mismatches"] = different
    return result, times


def run(output, cc="gcc", arm64=False, check=False):
    start = perf_counter()
    if check:
        record = read(output/"receipt.json")
        for row in [record["batch"], *record["commands"]]:
            if row["file"] not in (LIB, "axiom-faces.exe", "axiom-faces-arm64.exe", "axiom-faces"):
                raise ValueError("unexpected binary")
            exe = output/row["file"]
            if exe.is_symlink() or hash_file(exe) != row["sha256"]:
                raise ValueError("different recorded binary")
            actual = benchmark(exe, False)[0] if row["file"] == LIB else verify(exe)
            if actual != row:
                raise ArithmeticError("native receipt replay differs")
    else:
        if arm64 and os.name != "nt":
            raise ValueError("requires an ARM64 Windows host")
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
        compilers = [build(cc, output/LIB, shared=True)]
        batch, times = benchmark(output/LIB, True)
        commands = []
        for cross in ([False, True] if arm64 else [False]):
            exe = output/("axiom-faces-arm64.exe" if cross else
                          "axiom-faces.exe" if os.name == "nt" else "axiom-faces")
            compilers.append(build(cc, exe, arm=cross))
            if cross and machine(exe) != "arm64":
                raise ValueError("incorrect cross-build")
            commands.append(verify(exe))
        record = {"protocol": "axiom-fixed-native-v1", "source": provenance(SOURCE),
                  "compilers": compilers, "commands": commands, "batch": batch,
                  "timing": {"samples": times, "repeats": 9, "unit": "microseconds per frame",
                             "scope": "Batch ABI, model decoding per sample, table generation per batch, "
                                      "projection and search. Uniform stress uses counts only. "
                                      "Excludes CLI text, disk, checksum, simulation and board planning."},
                  "seconds": perf_counter()-start}
        write(output/"receipt.json", record)
    for row in [record["batch"], *record["commands"]]:
        print(row["file"], row["bytes"], "bytes", row["mismatches"], "differences")
        if row["mismatches"]:
            raise ArithmeticError("AXF1 failed native parity, inspect receipt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--arm64", action="store_true")
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
