"""Run the frozen core checks and the later independent decision and packaging checks.

Use --list first to inspect all commands. --native executes bundled code on a
trusted Windows ARM64 installation with x64 compatibility. Ordinary checks
require no native execution. Each record filename must be new.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def additional(native):
    base = "docs/verification/"
    yield "action_codes", [base+"action_codes.py", "--check"]
    yield "action_value", [base+"action_value.py", "--check"]
    yield "compact_package", [base+"package_compact.py", "--check", *(["--execute", "both"] if native else [])]
    if native:
        yield "compact_glyph", ["-m", "docs.verification.compact_glyph", "--check"]
    # The historic core reports a source missing from Git at index creation.
    # Resolve it against the separately archived original bytes.
    yield "source_resolution", [base+"check_history.py"]


def run(options):
    cmd = ["-m", "scripts.check_research"]
    for key in ("full", "native", "retrain"):
        if getattr(options, key):
            cmd.append("--"+key)
    with_core = not options.supplement_only
    if options.list:
        if with_core:
            subprocess.run([sys.executable, *cmd, "--list"], check=True, cwd=ROOT)
        for name, args in additional(options.native):
            print(name, "python", *args)
        return
    if options.native and os.name != "nt":
        raise RuntimeError("Windows native binaries requested on a different OS")
    if options.record and options.record.exists():
        raise FileExistsError("choose a fresh receipt path")

    rows = []
    env = {**os.environ, **THREADS}
    start = perf_counter()
    if with_core:
        with TemporaryDirectory(prefix="axiom-core-log-") as work:
            log = Path(work)/"core.json"
            child = subprocess.run([sys.executable, "-u", *cmd, "--record", log], env=env, cwd=ROOT)
            if not log.is_file():
                raise RuntimeError("core verification stopped before creating a receipt")
            core = json.loads(log.read_bytes())
            if bool(core["failures"]) != bool(child.returncode):
                raise RuntimeError("core status disagrees with its record")
            rows.extend({**r, "component": "core", "argv": ["-m", *r["argv"]]} for r in core["jobs"])
    for name, args in additional(options.native):
        print("Checking", name, flush=True)
        then = perf_counter()
        try:
            job = subprocess.run([sys.executable, "-u", *args], env=env, cwd=ROOT, timeout=1200,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            rc, log_bytes = job.returncode, job.stdout
        except subprocess.TimeoutExpired as e:
            rc, log_bytes = -1, e.stdout or b""
        print(log_bytes.decode(errors="replace").strip(), flush=True)
        rows.append({"component": "supplement", "name": name, "argv": args, "exit_code": rc,
                     "log_sha256": sha256(log_bytes).hexdigest(), "seconds": perf_counter()-then})
    failed = [r["name"] for r in rows if r["exit_code"]]
    record = {"format": "axiom-verification-suite-v1", "python": sys.version, "platform": platform.platform(),
              "finished_utc": datetime.now(timezone.utc).isoformat(), "seconds": perf_counter()-start,
              "threads": THREADS, "jobs": rows, "failures": failed,
              "suite_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "index_sha256": sha256((ROOT/"reports/research-index.json").read_bytes()).hexdigest()}
    if options.record:
        with options.record.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(record, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
    if failed:
        raise RuntimeError("checks failed: "+", ".join(failed))
    print(len(rows), "checks passed, including historical source verification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="include core portable studies")
    mode.add_argument("--supplement-only", action="store_true", help="run only the decision and release checks")
    parser.add_argument("--native", action="store_true", help="run trusted Windows ARM64 and x64 binaries")
    parser.add_argument("--retrain", action="store_true", help="include original decoder, optical and speech fits")
    parser.add_argument("--record", type=Path)
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    if options.retrain and options.supplement_only:
        parser.error("--retrain requires core checks")
    run(options)
