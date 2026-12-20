"""One-command offline reproduction of EX1 and EXG1, without overwriting research evidence."""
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

from scripts.check_research import digest, validate, INDEX as CORE, THREADS, ROOT

INDEX = ROOT/"docs/verification/exchange-index.json"
FORMAT = "sonapse-axiom-exchange-v1"


def read(path):
    return json.loads(path.read_bytes())


def inventory():
    index = read(INDEX)
    if (index["format"] != FORMAT or digest(CORE) != index["core_index"]
            or not isinstance(index["files"], dict) or not index["files"]):
        raise ValueError("different release manifest")
    for filename, required in index["files"].items():
        local = ROOT/filename
        if local.relative_to(ROOT).as_posix() != filename or digest(local) != required:
            raise ValueError("unexpected artifact "+filename)
    print("Verified", len(index["files"]), "exchange study files")
    validate(CORE)
    return digest(INDEX)


def commands(full=False, native=False, tests=False, legacy=False):
    # All arguments are fixed here. No instructions from receipts are executed.
    if legacy:
        yield "previous_release", ["-m", "docs.verification.suite", *(["--native"] if native else [])]
    else:
        yield "source_history", ["docs/verification/check_history.py"]
    if tests:
        yield "tests", ["-m", "pytest", "-q", "--disable-warnings"]
    yield "symmetry", ["-m", "experiments.exchange_checks"]
    yield "program_bounds", ["-m", "experiments.exg_bounds"]
    yield "recount", ["scripts/check_gate_scores.py"]
    yield "deployment", ["-m", "scripts.export_ranked", "--check"]
    yield "bundle", ["-m", "scripts.package_gate", "--check", *(["--execute", "both"] if native else [])]
    if full:
        for name, folder in [("exchange", "exchange-v1"), ("learn_exchange", "learn-exchange-v1"),
                             ("evaluate_exchange", "exg-test-v1")]:
            yield name, ["-m", "experiments."+name, "--output", "reports/"+folder, "--check"]
    if native:
        for name, folder in [("exchange_native", "exchange-native-v1a"), ("exg_native", "exg-native-v1")]:
            yield name, ["-m", "experiments."+name, "--output", "reports/"+folder, "--arm64", "--check"]


def run(args):
    jobs = list(commands(args.full, args.native, args.tests, args.legacy))
    if args.list:
        for name, command in jobs:
            print(name, "python", *command)
        return
    if args.record and args.record.exists():
        raise FileExistsError("choose a new receipt filename")
    if args.native and os.name != "nt":
        raise RuntimeError("bundled programs require a compatible Windows ARM64 host")
    if shutil.disk_usage(ROOT).free < 150_000_000:
        raise OSError("insufficient disk space for the offline checks")
    start = perf_counter()
    before = inventory()
    rows = []
    env = {**os.environ, **THREADS, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    for name, command in jobs:
        print("Checking", name, flush=True)
        now = perf_counter()
        try:
            result = subprocess.run([sys.executable, "-u", *command], cwd=ROOT, env=env, timeout=7200,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            rc, log = result.returncode, result.stdout
        except subprocess.TimeoutExpired as e:
            rc, log = -1, e.stdout or b""
        print(log.decode("utf8", errors="replace").strip(), flush=True)
        rows.append({"name": name, "argv": command, "exit_code": rc, "seconds": perf_counter()-now,
                     "log_sha256": sha256(log).hexdigest()})
    after = inventory()
    if before != after:
        raise ValueError("the inventory changed during replay")
    failed = [r["name"] for r in rows if r["exit_code"]]
    record = {"format": "sonapse-axiom-exchange-checks-v1", "jobs": rows, "failures": failed,
              "index_sha256": before["sha256"], "core_index_sha256": digest(CORE)["sha256"],
              "platform": platform.platform(), "python": sys.version, "processor": platform.processor(),
              "threads": THREADS, "seconds": perf_counter()-start,
              "utc": datetime.now(timezone.utc).isoformat()}
    if args.record:
        with args.record.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(record, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
    if failed:
        raise RuntimeError("failed checks "+", ".join(failed))
    print(len(rows), "jobs passed, evidence hashes unchanged")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="regenerate EX1, fit both gate families and redo EXG1")
    p.add_argument("--tests", action="store_true", help="include the full project pytest suite")
    p.add_argument("--legacy", action="store_true", help="include the 0.2 quick suite and decision checks")
    p.add_argument("--native", action="store_true", help="run trusted x64 and ARM64 Windows binaries")
    p.add_argument("--record", type=Path)
    p.add_argument("--list", action="store_true")
    run(p.parse_args())
