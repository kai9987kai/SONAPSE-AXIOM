"""Rebuild EXG1 from only the ZIP sources, with no third-party Python imports.

Never extracts or runs the distributed executables. Optionally use ziglang to
build a second command for a Windows ARM64 host with x64 emulation.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ARCHIVE = Path(__file__).resolve().parents[2]/"exports/SONAPSE-AXIOM-gate-windows.zip"
PIN = "b66bcd71ee057b6bfe5ef7ae8f2b7ddc86b030d3d6861be0734d547ce2b9ae30"
SOURCE = ("exg_cli.c", "exg.c", "exchange.c", "fixed.c", "voice.c", "glyph.c")
FLAGS = ("-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-s")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def materialise(archive, root):
    require(archive.stat().st_size == 166086 and sha256(archive.read_bytes()).hexdigest() == PIN, "archive digest")
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))["files"]
        for name, entry in manifest.items():
            if name.split("/")[0] not in ("models", "samples", "src"):
                continue
            path = root/name
            require(root in path.resolve().parents and not path.exists(), "unexpected entry")
            payload = z.read(name)
            require(entry == {"bytes": len(payload), "sha256": sha256(payload).hexdigest()}, "component digest")
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as out:
                out.write(payload)
    require(not (root/"bin").exists() and not list(root.rglob("*.exe")), "unwanted binary")
    return manifest


def compile_and_test(root, host, compiler, manifest):
    env = dict(os.environ)
    flags = list(FLAGS)
    if host == "arm64":
        cache = root/"cache"
        env.update(ZIG_GLOBAL_CACHE_DIR=str(cache), ZIG_LOCAL_CACHE_DIR=str(cache))
        driver = [sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-windows-gnu"]
        name = "axiom-gate-arm64.exe"
    else:
        cc = Path(shutil.which(compiler) or compiler).resolve(strict=True)
        driver = [str(cc)]
        env["PATH"] = str(cc.parent)+os.pathsep+env.get("PATH", "")
        name = "axiom-gate"
        if os.name == "nt":
            flags.append("-Wl,--no-insert-timestamp")
            name += ".exe"
    exe = root/name
    libraries = ["-lm", "-lbcrypt" if os.name == "nt" else "-lcrypto"]
    version = subprocess.check_output([*driver, "--version"], cwd=root, text=True, env=env,
                                      timeout=30).splitlines()[0]
    subprocess.run([*driver, *flags, *("src/"+s for s in SOURCE), *libraries, "-o", name],
                   check=True, cwd=root, env=env, timeout=420)
    data = exe.read_bytes()
    actual = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
    same = None
    if os.name == "nt":
        offset = int.from_bytes(data[60:64], "little")
        require(data[offset:offset+4] == b"PE\0\0", "missing executable header")
        arch = int.from_bytes(data[offset+4:offset+6], "little")
        require(arch == {"x64": 0x8664, "arm64": 0xaa64}[host], "different Windows target")
        same = actual == manifest["bin/"+name]
    answers = json.loads((root/"samples/expected.json").read_bytes())
    total = 0
    for key in ("0123", "6789"):
        path = root/"models"/("AXIOM-GATE-"+key)
        rows = (root/"samples"/(key+".txt")).read_bytes().splitlines(keepends=True)
        require(len(rows) == 32, "missing examples")
        def invoke(options, stream):
            result = subprocess.run([exe, path/"model.axf", path/"rank.exg", *options], cwd=root,
                                    input=b"".join(stream), capture_output=True, check=True, timeout=30)
            return result.stdout.decode("ascii").splitlines()
        require(invoke(["audit"], [])[0].split()[:4] == ["EXG1", "23232727", "16", "5201"], "audit")
        require(invoke([], rows) == answers[key], "full sample")
        # Resume at every possible boundary in both sample streams.
        for i in range(1, len(rows)):
            require(invoke([answers[key][i-1].split()[1]], rows[i:]) == answers[key][i:], "resume")
        require(invoke(["154", "32"], rows*2) == answers[key]*2, "periodic reset")
        total += sum(range(1, len(rows)+1)) + 2*len(rows)
    print(host, total, "rows matched. Identical binary:", same, flush=True)
    return {"architecture": host, "compiler": version, "flags": flags, "libraries": libraries,
            **actual, "same_binary": same, "sample_predictions_including_restarts": total,
            "resumed_boundaries": 62, "differences": 0}


def run(args):
    if args.record and args.record.exists():
        raise FileExistsError("use a new receipt path")
    if args.arm64 and os.name != "nt":
        raise ValueError("--arm64 additionally builds and runs a Windows ARM64 target")
    start = perf_counter()
    rows = []
    with TemporaryDirectory(prefix="axiom-exg-c-") as temp:
        root = Path(temp).resolve()
        data = materialise(args.zip, root)
        for host in (["x64", "arm64"] if args.arm64 else ["x64" if os.name == "nt" else "host"]):
            rows.append(compile_and_test(root, host, args.cc, data))
    result = {"scope": "Built from ZIP sources only, all 32 rows per alphabet, every nonempty resumed suffix "
                       "and two repeated sample streams. No distributed executable extracted.",
              "archive_sha256": PIN, "source_files": list(SOURCE), "builds": rows, "seconds": perf_counter()-start,
              "checker_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "platform": platform.platform(), "utc": datetime.now(timezone.utc).isoformat()}
    if args.record:
        with args.record.open("x", encoding="utf8", newline="\n") as out:
            json.dump(result, out, sort_keys=True, indent=2)
            out.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", type=Path, default=ARCHIVE)
    p.add_argument("--cc", default="gcc")
    p.add_argument("--arm64", action="store_true")
    p.add_argument("--record", type=Path)
    run(p.parse_args())
