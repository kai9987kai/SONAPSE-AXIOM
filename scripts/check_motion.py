"""Check released motion records and optionally repeat the entire navigation comparison."""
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
from time import perf_counter

from axiom.runtime import ROOT


def commands(args):
    yield "monitor", ["-c", "from experiments.loop_checks import smoke; smoke()"]
    yield "recount", ["-m", "scripts.loop_report", "--check"]
    yield "misses", ["-m", "experiments.loop_failures", "--check"]
    if args.tests:
        yield "pytest", ["-m", "pytest", "-q", "--disable-warnings"]
    if args.full:
        for phase, folder in (("fresh", "loop-v1"), ("transfer", "loop-transfer-v1")):
            native = ["--cc", args.cc] if args.cc else []
            yield phase, ["-m", "experiments.loop", "--phase", phase, "--output", "reports/"+folder,
                          "--check", *native]


def snapshot():
    files = [p for p in (ROOT/"reports").glob("loop-*/*") if p.is_file()]
    files.extend([ROOT/"reports/loop-diagnosis.json", Path(__file__), ROOT/"scripts/loop_report.py",
                  ROOT/"experiments/loop_failures.py"])
    return {p.resolve().relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--cc", help="with --full, additionally compare C99 on each mission")
    p.add_argument("--tests", action="store_true", help="also run the entire repository test suite")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.cc and not args.full:
        p.error("--cc requires --full")
    if args.list:
        for name, command in commands(args):
            print(name, command)
        return
    if args.record and args.record.exists():
        raise FileExistsError(args.record)
    if shutil.disk_usage(ROOT).free < 150_000_000:
        raise OSError("insufficient working space")
    start = perf_counter()
    original = snapshot()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    results = []
    for name, command in commands(args):
        print("Checking", name, flush=True)
        then = perf_counter()
        try:
            proc = subprocess.run([sys.executable, "-u", *command], cwd=ROOT, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=7300)
            log, code = proc.stdout, proc.returncode
        except subprocess.TimeoutExpired as exc:
            log, code = exc.stdout or b"", -1
        print(log.decode("utf8", errors="replace").strip(), flush=True)
        results.append({"name": name, "args": command, "exit": code, "log_sha256": sha256(log).hexdigest(),
                        "seconds": perf_counter()-then})
    record = {"format": "axiom-motion-check-v1", "jobs": results, "same_files": snapshot() == original,
              "evidence": original, "system": platform.platform(), "machine": platform.machine(),
              "python": platform.python_version(), "seconds": perf_counter()-start,
              "utc": datetime.now(timezone.utc).isoformat()}
    if args.record:
        with args.record.open("x", encoding="utf8", newline="\n") as out:
            json.dump(record, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
    if any(r["exit"] for r in results) or not record["same_files"]:
        raise RuntimeError("motion check failed")
    print("Verified", len(results), "jobs and preserved", len(original), "files")


if __name__ == "__main__":
    main()
