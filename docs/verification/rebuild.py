"""Rebuild the six sensor commands using only source from the three frozen ZIPs.

The original executables are never extracted or executed. The verifier uses the
Python standard library and a C99 compiler. See REPRODUCTION_GUIDE.md for flags.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = {
    "lab": "2963b3dcb690ab313ef041bd705c11ae935ee4cc3dd131be1b08a65a8599632a",
    "courier": "dfc3c11bfc87b6d7700da9066b5a9bf938f11b2b3d0ecb99e8dc4768789fd793",
    "faces": "5d03a8d6be24d5bad06d9a7d7627253097fcd956829c0e2202b8586a740291e9",
}
PROGRAMS = {
    "lab": {"glyph": ("glyph_cli", "glyph"),
            "axiom-lab": ("lab_cli", "geometry", "pen", "annotation", "glyph", "questions", "switch"),
            "axiom-sensors": ("sensors_cli", "glyph", "voice", "orbits", "parallel"),
            "axiom-joint": ("joint_cli", "glyph", "voice", "orbits")},
    "courier": {"axiom-courier": ("courier_cli", "wiring", "voice", "glyph")},
    "faces": {"axiom-faces": ("fixed_cli", "fixed", "voice", "glyph")},
}
CHECK_DIGEST = {"axiom-joint", "axiom-courier", "axiom-faces"}
FLAGS = ["-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-s"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def materialise(folder, source, name):
    archive = source/("SONAPSE-AXIOM-"+name+"-windows.zip")
    require(sha256(archive.read_bytes()).hexdigest() == ARCHIVES[name], "wrong source archive")
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        for path, entry in manifest["files"].items():
            if path.split("/")[0] not in ("src", "models", "samples"):
                continue
            dest = folder/path
            require(folder in dest.resolve().parents and not dest.exists(), "bad member name")
            data = z.read(path)
            require(entry == {"bytes": len(data), "sha256": sha256(data).hexdigest()}, "digest mismatch")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as file:
                file.write(data)
    require(not (folder/"bin").exists(), "unexpected binaries")
    return manifest


def build(folder, name, machine, cc, cache, target):
    cmd = [cc]
    env = dict(os.environ)
    if machine == "arm64":
        cmd = [sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-windows-gnu"]
        env.update(ZIG_GLOBAL_CACHE_DIR=str(cache), ZIG_LOCAL_CACHE_DIR=str(cache))
    else:
        # MinGW subprocesses need the same bin directory as the driver.
        cmd = [str(Path(cc).resolve())]
        env["PATH"] = str(Path(cc).resolve().parent)+os.pathsep+env.get("PATH", "")
    sources = ["src/"+s+".c" for s in PROGRAMS[folder.name][name]]
    flags = FLAGS + (["-Wl,--no-insert-timestamp"] if machine == "x64" else [])
    libs = ["-lm"]
    if name in CHECK_DIGEST:
        libs.append("-lbcrypt" if os.name == "nt" else "-lcrypto")
    subprocess.run([*cmd, *flags, *sources, *libs, "-o", str(target)],
                   cwd=folder, env=env, check=True, timeout=420)
    data = target.read_bytes()
    if machine != "host":
        offset = int.from_bytes(data[60:64], "little")
        require(data[offset:offset+4] == b"PE\0\0", "missing PE signature")
        actual = int.from_bytes(data[offset+4:offset+6], "little")
        require(actual == {"x64": 0x8664, "arm64": 0xaa64}[machine], "wrong architecture")
    return {"sources": sources, "flags": flags, "libraries": libs,
            "bytes": len(data), "sha256": sha256(data).hexdigest()}


def samples(folder, programs):
    expected = json.loads((folder/"samples/expected.json").read_bytes())
    counts = {}

    def run(tool, args, data):
        completed = subprocess.run([programs[tool], *args], cwd=folder, input=data,
                                   capture_output=True, timeout=60, check=True)
        return completed.stdout.decode("ascii").splitlines()

    for key in ("0123", "6789"):
        wanted = expected[key]
        if folder.name != "lab":
            name = folder.name
            ext = "axw" if name == "courier" else "axf"
            asset = f"models/AXIOM-{name.upper()}-{key}/model.{ext}"
            packet = (folder/"samples"/(key+".txt")).read_bytes().splitlines(keepends=True)
            full = wanted["code"] if name == "courier" else wanted
            tasks = [("start", [], packet, full), ("resume", [full[3].split()[1]], packet[4:], full[4:])]
            if name == "courier":
                tasks.append(("edges", ["edges"], packet, wanted["edges"]))
            for label, flags, rows, ref in tasks:
                out = run("axiom-"+name, [asset, *flags], b"".join(rows))
                require(out == ref, "wrong "+name+" "+label+" state or answer")
                counts[key+"-"+label] = len(out)
            continue

        def evaluate(kind, tool, args):
            data = (folder/"samples"/(kind+"-"+key+".txt")).read_bytes()
            return [line.split() for line in run(tool, args, data)]

        visual = "models/AXIOM-GLYPH"+("" if key == "0123" else "-6789")+"/glyph.axg"
        voice = f"models/AXIOM-VOICE-{key}/voice.axs"
        pen = f"models/AXIOM-PEN-{key}/pen.axk"
        joint = f"models/AXIOM-SENSORS-{key}/model.axj"
        for kind, tool, args, columns in (
                ("pen", "axiom-lab", ["pen", pen], 5),
                ("voice", "axiom-sensors", ["voice", voice], 5),
                ("glyph", "glyph", [visual], 8),
                ("orbit", "axiom-sensors", ["orbit", voice, visual], 13)):
            rows = evaluate(kind, tool, args)
            for row, actual in zip(rows, wanted[kind], strict=True):
                scores = list(map(float, row))
                require(len(scores) == columns and all(map(isfinite, scores)), "bad score row")
                answer = scores.index(max(scores)) if kind == "glyph" else scores[0]
                require(answer == actual, "wrong "+kind+" answer")
            counts[key+"-"+kind] = len(rows)
        lines = iter(evaluate("joint", "axiom-joint", [joint]))
        for expected_value, expected_skip in wanted["joint"]:
            if not expected_skip:
                require(next(lines) == ["?", "4"], "wrong image request")
            tag, value, skip, margin = next(lines)
            require((tag, int(value), int(skip)) == ("=", expected_value, expected_skip), "wrong joint decision")
            require(isfinite(float(margin)) and (not expected_skip or float(margin) > 1e-8), "bad skip bound")
        require(next(lines, None) is None, "additional joint output")
        counts[key+"-joint"] = len(wanted["joint"])
    return counts


def check(args):
    if args.record and args.record.exists():
        raise FileExistsError("choose an unused receipt name")
    machines = ["x64", "arm64"] if args.arch == "both" else [args.arch]
    if (os.name == "nt") != ("host" not in machines):
        raise ValueError("use x64 or arm64 for Windows and host for POSIX")
    cc = None if machines == ["arm64"] else shutil.which(args.cc)
    if machines != ["arm64"] and cc is None:
        raise FileNotFoundError(args.cc)
    result = {"script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "archives": ARCHIVES, "platform": platform.platform(), "rebuilds": [],
              "scope": "Fresh builds from ZIP sources and golden sample checks. "
                       "Original executables remain inside the archives. No full campaign replay here."}
    if cc:
        result["cc"] = subprocess.check_output([cc, "--version"], text=True, timeout=30).splitlines()[0]
    if "arm64" in machines:
        result["ziglang"] = version("ziglang")
    with TemporaryDirectory(prefix="axiom-build-") as tmp:
        work = Path(tmp).resolve()
        require(shutil.disk_usage(work).free > 500_000_000, "insufficient compiler workspace")
        cache = work/"zig"
        cache.mkdir()
        for bundle, programs in PROGRAMS.items():
            folder = work/bundle
            folder.mkdir()
            manifest = materialise(folder, args.exports, bundle)
            for machine in machines:
                start = perf_counter()
                output = folder/("new-"+machine)
                output.mkdir()
                exes, builds = {}, {}
                for name in programs:
                    ext = {"x64": ".exe", "arm64": "-arm64.exe", "host": ""}[machine]
                    target = output/(name+ext)
                    print("Building", machine, name, flush=True)
                    record = build(folder, name, machine, cc, cache, target)
                    if machine != "host":
                        shipped = manifest["files"]["bin/"+target.name]
                        record["same_bytes_as_release"] = record["sha256"] == shipped["sha256"]
                    builds[name] = record
                    exes[name] = target
                decisions = samples(folder, exes)
                result["rebuilds"].append({"bundle": bundle, "machine": machine, "commands": builds,
                                           "cases": decisions, "seconds": perf_counter()-start})
                print(bundle, machine, sum(decisions.values()), "matched decisions", flush=True)
    if args.record:
        with args.record.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(result, file, sort_keys=True, indent=2)
            file.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="gcc" if os.name == "nt" else "cc")
    parser.add_argument("--arch", choices=("x64", "arm64", "both", "host"),
                        default="x64" if os.name == "nt" else "host")
    parser.add_argument("--exports", type=Path, default=ROOT/"exports")
    parser.add_argument("--record", type=Path)
    check(parser.parse_args())
