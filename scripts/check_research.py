"""Offline AXIOM release integrity and bounded research replay.

Default checks do not execute prebuilt native programs. Use --native only on a
trusted distribution. For byte-identical reproduction use the recorded environment.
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

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT/"reports/research-index.json"
ALGORITHM = "sonapse-axiom-research-v2"
AREAS = {"axiom", "benchmarks", "configs", "dashboard", "datasets", "environments", "experiments",
         "exports", "native", "reports", "research", "scripts", "tests"}
PILOT = ("pilot", "full", "workbench-90013b34b6", "workbench-c24781f4b4")
# These original pilot reports were committed as LF before the repository
# switched reports/** to -text. The original author's working copies are CRLF.
# Never silently normalise other reports, source code or binary payloads.
LEGACY_TEXT = frozenset("reports/"+name+".json" for name in (
    "adaptation/results", "ascent-reproduction", "lexical-learning", "matched-compute", "mechanisms",
    "native-arm64-final/receipt", "native-graph/receipt", "topology", "upstream-reproduction-final",
    "upstream-reproduction-pinned", "upstream-reproduction"))
PORTABLE = {
    "remap": "remap-v1", "transfer": "transfer-v1a", "width": "width-v1", "bit_budget": "bit-budget-v1",
    "predictive": "predictive-v1", "sensors": "context-bank-v1", "streams": "streams-v1.json",
    "switching": "switching-v1", "external": "external-v1", "rate": "rate-v1", "channels": "channels-v1",
    "annotation": "annotation-v1", "speech": "speech-v1", "binding": "binding-v1",
    "alignment": "alignment-v1", "acquisition": "acquisition-v1a", "joint": "joint-v1a",
    "deferred": "deferred-v1", "wiring": "wiring-v1", "courier": "courier-v1",
    "posterior": "posterior-v1", "faces": "faces-v1a", "ties": "ties-v1", "fixed_faces": "fixed-faces-v1",
    "observability": "observability-v1"}
NATIVE = {"certification": "certification-v1", "parallel": "parallel-v1", "skip": "skip-v1",
          "lab_native": "lab-native-v1", "sensors_native": "sensors-native-v1",
          "joint_native": "joint-native-v1", "courier_native": "courier-native-v1",
          "fixed_native": "fixed-native-v1"}
THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def digest(path):
    if path.is_symlink() or not path.is_file() or ROOT not in path.resolve().parents:
        raise ValueError(f"missing or unsafe file {path.name}")
    h = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            h.update(block)
    return {"bytes": path.stat().st_size, "sha256": h.hexdigest()}


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(record, file, indent=2, allow_nan=False, sort_keys=True)
        file.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE, timeout=60)


def legacy_choices(content):
    if b"\r" in content or b"\n" not in content:
        raise ValueError("expected the original LF report from Git")
    return [{"bytes": len(data), "sha256": sha256(data).hexdigest()}
            for data in (content, content.replace(b"\n", b"\r\n"))]


def historical(name, expected, revision):
    """Look up source by content. A recorded HEAD need not match an uncommitted working tree."""
    revisions = git("log", "--format=%H", "--", name).decode().splitlines()
    if revision and revision not in revisions:
        revisions.insert(0, revision)
    for rev in revisions:
        try:
            content = git("show", rev+":"+name)
        except subprocess.CalledProcessError:
            continue
        if sha256(content).hexdigest() == expected:
            return rev
    return None


def sources(value):
    if not isinstance(value, dict):
        return
    hashes = value.get("source_sha256")
    if isinstance(hashes, dict):
        yield value.get("revision") or value.get("git_commit"), hashes
    for name in ("source", "runtime", "provenance", "environment"):
        yield from sources(value.get(name))


def make_index(path):
    if git("diff", "--name-only", "HEAD", "--", *sorted(AREAS)):
        raise ValueError("commit source and results before generating an index")
    names = git("ls-files", "-z").decode().strip("\0").split("\0")
    files, campaigns, exceptions, variants = {}, {}, [], {}
    for name in names:
        if name == "reports/research-index.json":
            continue
        if name.split("/")[0] in AREAS or name in ("LICENSE", "pyproject.toml"):
            files[name] = digest(ROOT/name)
            if name in LEGACY_TEXT:
                canonical, original = legacy_choices(git("show", "HEAD:"+name))
                if files[name] not in (canonical, original):
                    raise ValueError("unrecognised working copy of "+name)
                files[name], variants[name] = canonical, original
    for name in files:
        if not name.startswith("reports/") or not name.endswith(".json") or name.count("/") > 2:
            continue
        obj = read(ROOT/name)
        if not isinstance(obj, dict):
            continue
        group = name.split("/")[1]
        row = campaigns.setdefault(group, {"receipts": [], "source_entries": 0, "revisions": []})
        row["receipts"].append(name)
        for revision, hashes in sources(obj):
            if revision and revision not in row["revisions"]:
                row["revisions"].append(revision)
            for filename, expected in hashes.items():
                row["source_entries"] += 1
                if files.get(filename, {}).get("sha256") == expected:
                    continue
                if filename not in files:
                    raise ValueError(f"missing source {filename} for {name}")
                snapshot = historical(filename, expected, revision)
                exceptions.append({"receipt": name, "source": filename, "original_sha256": expected,
                    "recorded_head": revision, "matching_revision": snapshot})
    record = {"format": ALGORITHM, "source_revision": git("rev-parse", "HEAD").decode().strip(),
              "files": files, "campaigns": campaigns, "historical_source_differences": exceptions,
              "original_crlf_copies": variants,
              "scope": "Tracked code, tests, protocols, data, experiments, native libraries, dashboards, models "
                       "and results before indexing. Excludes this index, local jobs and publication notes."}
    save(path, record)
    print("Created", path.name, len(files), "files", len(exceptions), "historical source differences")


def validate(index):
    record = read(index)
    if record["format"] != ALGORITHM or not record["files"]:
        raise ValueError("unrecognised index")
    local = []
    for name, expected in record["files"].items():
        path = ROOT/name
        if path.relative_to(ROOT).as_posix() != name:
            raise ValueError("invalid file name in index")
        actual = digest(path)
        if actual == expected:
            continue
        if name not in LEGACY_TEXT or record.get("original_crlf_copies", {}).get(name) != actual:
            raise ValueError("release content differs for "+name)
        if legacy_choices(path.read_bytes().replace(b"\r\n", b"\n")) != [expected, actual]:
            raise ValueError("unexpected difference in historical report "+name)
        local.append(name)
    if local:
        print("Original Windows pilot reports matching pinned CRLF copies", len(local))
    unresolved = [v for v in record["historical_source_differences"] if not v["matching_revision"]]
    print("Verified", len(record["files"]), "file digests against", index.name,
          "· historical source differences", len(record["historical_source_differences"]),
          "· unresolved original sources", len(unresolved), flush=True)
    for change in unresolved:
        print("Missing historical source snapshot", change["receipt"], change["source"])
    return record


def jobs(full=False, native=False, retrain=False):
    """All process arguments are fixed here, never loaded from a receipt or model."""
    train = ["--retrain"] if retrain else []
    yield "legacy", ["scripts.check_receipts", *("reports/"+p for p in PILOT), *train]
    for name in ("lab", "courier", "faces"):
        yield "package_"+name, ["scripts.package_"+name, "--check", *(["--execute", "both"] if native else [])]
    if full or retrain:
        yield "outcomes", ["scripts.check_outcomes", "reports/outcomes-v1", *train]
    if full:
        yield "proof", ["scripts.check_research", "--proof-only"]
    for name, folder in PORTABLE.items():
        if not full and not (retrain and name == "speech"):
            continue
        module = "scripts.check_wiring" if name == "wiring" else "experiments."+name
        export = ["--export-root", "exports"] if name in ("speech", "annotation", "joint") else []
        yield name, [module, "--output", "reports/"+folder, "--check", *export,
                     *(train if name == "speech" else [])]
    if native:
        yield "nano", ["scripts.check_release"]
        yield "glyph", ["scripts.check_research", "--glyph-only"]
        for name, folder in NATIVE.items():
            yield name, ["experiments."+name, "--output", "reports/"+folder, "--check"]


def proof():
    from experiments.proof import prove
    with TemporaryDirectory(prefix="axiom-proof-") as work:
        destination = Path(work)/"proof"
        prove(destination)
        for file in ("certificate.json", "independent.json"):
            old = read(ROOT/"reports/probe-theorem"/file)
            new = read(destination/file)
            for key in ("seconds", "environment"):
                old.pop(key, None)
                new.pop(key, None)
            if old != new:
                raise ArithmeticError("different decision certificate")


def glyph():
    from datasets.handwriting import evaluation
    from experiments.glyph_native import cli_check
    base = ROOT/"reports/glyph-native-verified"
    cfg = read(ROOT/"reports/outcomes-v1/plan.json")["config"]
    test = evaluation(cfg["export"]["alphabet"], cfg["lengths"], cfg["test_cases"], cfg["test_seed"])
    for expected in read(base/"receipt.json")["standalone"]:
        name = expected["file"]
        if name not in ("glyph.exe", "glyph-arm64.exe") or digest(base/name)["sha256"] != expected["sha256"]:
            raise ValueError("invalid glyph runtime")
        row = cli_check(base/name, ROOT/"exports/AXIOM-GLYPH/glyph.axg", test)
        if row != expected:
            raise ArithmeticError("native glyph results differ")
        print(name, row["marginal"], row["hard"])


def run(args):
    selection = list(jobs(args.full, args.native, args.retrain))
    if args.list:
        for name, cmd in selection:
            print(name, "python -m", *cmd)
        return
    if args.only:
        unknown = set(args.only)-{k for k, _ in selection}
        if unknown:
            raise ValueError("enable the relevant suite first or check task names: "+str(sorted(unknown)))
        selection = [(k, cmd) for k, cmd in selection if k in args.only]
    if args.record and args.record.exists():
        raise FileExistsError("use a new receipt filename")
    if shutil.disk_usage(ROOT).free < 150_000_000:
        raise OSError("insufficient working space")
    index = validate(args.index)
    if args.native and os.name != "nt":
        raise RuntimeError("archived Windows executable replay requires a Windows host")
    t0 = perf_counter()
    rows = []
    for name, params in selection:
        start = perf_counter()
        print(f"[{len(rows)+1}/{len(selection)}] {name}", flush=True)
        command = [sys.executable, "-u", "-m", *params]
        try:
            result = subprocess.run(command, cwd=ROOT, env={**os.environ, **THREADS}, capture_output=True,
                                    check=False, timeout=5400)
            rc = result.returncode
            log = result.stdout+result.stderr
        except subprocess.TimeoutExpired as e:
            rc, log = -1, (e.stdout or b"")+(e.stderr or b"")
        elapsed = perf_counter()-start
        rows.append({"name": name, "argv": params, "exit_code": rc, "seconds": elapsed,
                     "log_sha256": sha256(log).hexdigest()})
        if rc:
            print(log[-3600:].decode(errors="replace"))
        print("PASS" if not rc else "FAILED", name, f"{elapsed:.2f}s", flush=True)
    bad = [r["name"] for r in rows if r["exit_code"]]
    summary = {"index_sha256": sha256(args.index.read_bytes()).hexdigest(),
               "source_revision": index["source_revision"], "total_seconds": perf_counter()-t0,
               "finished_utc": datetime.now(timezone.utc).isoformat(), "threads": THREADS,
               "python": sys.version, "platform": platform.platform(), "jobs": rows, "failures": bad}
    if args.record:
        save(args.record, summary)
    if bad:
        raise RuntimeError("failed research checks: "+", ".join(bad))
    print(len(rows), "research checks passed", f"{summary['total_seconds']:.2f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write-index", action="store_true", help="create a new release index from clean tracked files")
    p.add_argument("--index", type=Path, default=INDEX)
    p.add_argument("--full", action="store_true", help="recompute the portable campaigns and certificates")
    p.add_argument("--native", action="store_true", help="run trusted shipped binaries, Windows ARM64 with x64 emulation")
    p.add_argument("--retrain", action="store_true", help="retrain pilot, planned optical models and speech bank on CPU")
    p.add_argument("--list", action="store_true", help="show selected replay commands")
    p.add_argument("--only", nargs="+", help="restrict replay to the named checks in the selected suite")
    p.add_argument("--record", type=Path, help="save timings and exit codes to a new JSON file")
    p.add_argument("--proof-only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--glyph-only", action="store_true", help=argparse.SUPPRESS)
    opts = p.parse_args()
    if opts.write_index:
        make_index(opts.index)
    elif opts.proof_only:
        proof()
    elif opts.glyph_only:
        glyph()
    else:
        run(opts)
