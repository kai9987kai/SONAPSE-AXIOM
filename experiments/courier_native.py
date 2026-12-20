"""Check AXW1 state enumeration, streaming, restart and reception against archived decisions."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.connectome import wiring
from axiom.quantisation import courier
from axiom.runtime import ROOT
from axiom.runtime.sensors import pair, KEYS
from datasets.handwriting import population
from datasets.utterances import corpus
from experiments.courier import SCHEDULE, ORDINAL, observed
from experiments.evidence import read, write, provenance, space
from experiments.lab_native import FLAGS, machine, cli
from experiments.sensors_native import checked, sensor_rows

NATIVE = ["native/c99/"+name+".c" for name in ("courier_cli", "wiring", "voice", "glyph")]
SOURCE = NATIVE + ["native/c99/wiring.h", "research/EDGE_CODEC.md", "reports/wiring-v1/certificate.json",
    "reports/courier-v1/receipt.json", "experiments/courier_native.py", "experiments/lab_native.py",
    "experiments/sensors_native.py", "experiments/courier.py", "axiom/connectome/courier.py",
    "axiom/connectome/wiring.py", "axiom/quantisation/courier.py", "axiom/runtime/sensors.py",
    *("exports/AXIOM-COURIER-"+k+"/model.axw" for k in KEYS)]
STUDY = ROOT/"reports/courier-v1"
EXPORTS = ROOT/"exports"


def build(cc, exe, arm):
    with TemporaryDirectory(prefix="axw-compile-") as name:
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
        lib = "-lbcrypt" if os.name == "nt" else "-lcrypto"
        binary = Path(name)/exe.name
        subprocess.run([*driver, *flags, *(str(ROOT/p) for p in NATIVE), "-lm", lib, "-o", str(binary)],
                       cwd=name, env=env, check=True, timeout=540)
        with exe.open("xb") as f:
            f.write(binary.read_bytes())
        if os.name != "nt":
            exe.chmod(0o755)
    return {"compiler": version, "flags": flags, "library": lib}


def graph(exe):
    expected = read(ROOT/"reports/wiring-v1/certificate.json")
    count, digest, shared, tmp, chain = cli(exe, ["identifiers"]).decode("ascii").split()
    if int(count) != expected["roundtrips"] or digest != expected["encoding_sha256"]:
        raise ArithmeticError("identifier enumeration differs")
    nodes = wiring.catalogue()
    rows = cli(exe, ["catalogue"], "".join(f"{i}\n" for i in nodes)).splitlines()
    arcs = 0
    for node, row in zip(nodes, rows, strict=True):
        parent, size, n, *children = map(int, row.split())
        if (parent != node or nodes[node][:2] != (size, tuple(children)) or n != len(children)):
            raise ArithmeticError("subtree mismatch")
        if node == wiring.FULL and tuple(children+[node]) != wiring.alphabet():
            raise ArithmeticError("alphabet mismatch")
        arcs += n
    return {"roundtrips": int(count), "encoding_sha256": digest, "nodes": len(rows), "arcs": arcs,
            "events": len(wiring.alphabet()), "shared_bytes": int(shared),
            "scratch_menu_bytes": int(tmp), "chain_bytes": int(chain)}


def packets(key, cases, j):
    voices, images = sensor_rows(key)
    order = np.argsort(wiring.PERMUTATIONS[cases["links"][j]], axis=1)
    image_ids = np.take_along_axis(cases["visual_ids"], order, axis=1)
    lines = []
    for available, ids, lookup in zip(~cases["missing"], cases["voice_ids"], image_ids, strict=True):
        mask = int(available @ (1 << np.arange(4)))
        lines.append(" ".join([str(mask), *(voices[i] for i in ids[available]), *(images[i] for i in lookup)])+"\n")
    return lines


def compare(lines, expected, edges):
    bad = {}
    for t, (row, target) in enumerate(zip(lines, expected, strict=True)):
        y, state, best, event, inconsistent, *labels = row.split()
        got = [int(y), state if edges else int(state), int(best), int(event), int(inconsistent),
               list(map(int, labels[:4])), list(map(int, labels[4:]))]
        for field, a, b in zip(("word", "state", "best", "event", "invalid", "voice", "camera"),
                               got, target, strict=True):
            if a != b:
                bad.setdefault(field, []).append({"frame": t, "got": a, "expected": b})
    return bad


def evaluate(exe, key):
    receipt = read(STUDY/"receipt.json")
    report = receipt["groups"][key]
    n = receipt["config"]["length"]
    data = checked(STUDY/(key+".npz"), report["archive_sha256"])
    folder = EXPORTS/("AXIOM-COURIER-"+key)
    path = folder/"model.axw"
    meta = courier.inspect(folder)
    raw = path.read_bytes()
    if (courier.sections(raw) != pair(key) or report["population"]["models"][0]
            != {"seed": 211, **meta["section_sha256"]}):
        raise ValueError("incorrect deployed model pair")
    model = courier.decode(raw)
    audio = corpus(int(key[0]), False)[0]
    images = population(list(map(int, key)), train=False)[0]
    scores = (.99*model.speech_model.probabilities(audio)+.0025, .99*model.visual_model.probabilities(images)+.0025)
    out = {}
    for j, name in enumerate(SCHEDULE):
        a, b, missing = observed(data, scores, j)
        voice = np.where(missing, -1, a.argmax(2)).tolist()
        camera = b.argmax(2).tolist()
        lines = packets(key, data, j)
        expected = data["words"][0, j, ORDINAL]
        complete = (data["nav"][0, j, ORDINAL, :, 0] > 0) & (expected == data["truth"])
        modes = {}
        for edges in (False, True):
            args = [path, "edges"] if edges else [path]
            rows, resumed = [], 0
            for left in range(0, len(lines), n):
                chunk = lines[left:left+n]
                original = cli(exe, args, "".join(chunk)).decode("ascii").splitlines()
                if len(original) != n:
                    raise ArithmeticError("missing native decision")
                rows.extend(original)
                if not edges:
                    cut = n//2
                    key_state = original[cut-1].split()[1]
                    replay = cli(exe, [path, key_state], "".join(chunk[cut:])).decode("ascii").splitlines()
                    if original[cut:] != replay:
                        raise ArithmeticError("restored wire stream diverged")
                    resumed += len(replay)
            targets = []
            for i, y in enumerate(expected):
                state = (data["edges"][0, j, i].tobytes().hex() if edges else
                         int.from_bytes(data["codes"][0, j, i].tobytes(), "little"))
                event, _, best = map(int, data["masks"][0, j, i])
                targets.append([int(y), state, best, event, int(data["inconsistent"][0, j, i]),
                                voice[i], camera[i]])
            differences = compare(rows, targets, edges)
            modes["edges" if edges else "code"] = {"n": len(rows), "restored": resumed,
                "trace_sha256": sha256(("\n".join(rows)+"\n").encode("ascii")).hexdigest(),
                "mismatch_counts": {k: len(v) for k, v in differences.items()}, "differences": differences}
        out[name] = {"modes": modes, "reference_delivery": int(complete.sum()),
                     "reference_order": int((expected == data["truth"]).sum()), "n": len(expected)}
    return {"sha256": meta["sha256"], "bytes": meta["asset_bytes"], "schedules": out}


def rejects(exe, work):
    path = EXPORTS/"AXIOM-COURIER-0123/model.axw"
    raw = path.read_bytes()
    bad = work/"wrong.axw"
    invalid = [raw[:-1], raw+b"\0", bytes(len(raw)), raw[:36], raw[:-1]+bytes([raw[-1]^1])]
    for index in (*range(32), 32, 37, 3688, 3694):
        body = raw[:index]+bytes([raw[index]^1])+raw[index+1:-32]
        invalid.append(body+sha256(body).digest())
    body = raw[:1064]+bytes([128])+raw[1065:-32]
    invalid.append(body+sha256(body).digest())
    for v in invalid:
        bad.write_bytes(v)
        cli(exe, [bad], invalid=True)
    row = "3 "+"0 "*463+"0"
    malformed = ["0", "3", "7"+row[1:], "15"+row[1:], "3 nan"+row[3:], "3 33"+row[3:],
                 row[:-1]+"17", row[:-1]+"1.2", row[:-1]+"\0", row+" 1", "\n", " "*32769]
    for v in malformed:
        cli(exe, [path], v, invalid=True)
    codes = ("899375", "1048575", "16777215", "-1", "0x00", "1.", "a")
    for v in codes:
        cli(exe, [path, v], invalid=True)
    if not cli(exe, [path, "899374"], row).strip():
        raise ArithmeticError("largest valid state rejected")
    return len(invalid)+len(malformed)+len(codes)


def verify(exe):
    result = {"file": exe.name, "machine": machine(exe), "bytes": exe.stat().st_size,
              "sha256": hash_file(exe), "graph": graph(exe), "groups": {}}
    for key in KEYS:
        result["groups"][key] = evaluate(exe, key)
        print(exe.name, key, "checked", flush=True)
    with TemporaryDirectory(prefix="axw-reject-") as tmp:
        result["rejections"] = rejects(exe, Path(tmp))
    result["mismatches"] = sum(sum(row["mismatch_counts"].values()) for group in result["groups"].values()
                               for task in group["schedules"].values() for row in task["modes"].values())
    return result


def run(output, cc="gcc", arm64=False, check=False):
    start = perf_counter()
    if check:
        record = read(output/"receipt.json")
        for row in record["verified"]:
            if row["file"] not in ("axiom-courier.exe", "axiom-courier-arm64.exe", "axiom-courier"):
                raise ValueError("unknown binary name")
            exe = output/row["file"]
            if exe.is_symlink() or hash_file(exe) != row["sha256"] or verify(exe) != row:
                raise ValueError("native wire replay differs")
    else:
        if arm64 and os.name != "nt":
            raise ValueError("requires an ARM64 Windows host")
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
        compilers, checks = [], []
        for cross in ([False, True] if arm64 else [False]):
            exe = output/("axiom-courier-arm64.exe" if cross else
                          "axiom-courier.exe" if os.name == "nt" else "axiom-courier")
            compilers.append(build(cc, exe, cross))
            if cross and machine(exe) != "arm64":
                raise ValueError("invalid cross build")
            checks.append(verify(exe))
        record = {"protocol": "axiom-courier-c99-v1", "source": provenance(SOURCE),
                  "compilers": compilers, "verified": checks, "seconds": perf_counter()-start}
        write(output/"receipt.json", record)
    print([(v["machine"], v["bytes"], v["rejections"], v["mismatches"]) for v in record["verified"]])
    if any(v["mismatches"] for v in record["verified"]):
        raise ArithmeticError("native parity failed, inspect the record")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--arm64", action="store_true")
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
