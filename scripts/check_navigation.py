"""Check motion studies and deployment from a trusted source checkout.

The default runs with Python and NumPy. Explicit --arch executes released
Windows programs. Only --full regenerates the large simulation batches.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tarfile import open as open_tar
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / "docs/verification"
INDEX = VERIFY / "navigation-index.json"
BASE = "50807a114a11ca0fe04c8253f9509f21556dd557"
WINDOWS = "64a0dd689f5dc961276d24058b19ce3343ad4e6e"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_files(index):
    require(index["format"] == "axiom-navigation-index-v1" and index["base"] == BASE, "index")
    require(re.fullmatch("[0-9a-f]{40}", index["through"]), "revision")
    for name, info in index["files"].items():
        path = ROOT/name
        require(path.is_file() and not path.is_symlink() and ROOT in path.resolve().parents, name)
        require(info == {"bytes": path.stat().st_size, "sha256": digest(path)}, name)
    require(sum(x["bytes"] for x in index["files"].values()) == index["bytes"], "total bytes")


def index_at(tip):
    """Recreate the inventory of additions from the Git objects, without importing their code."""
    require(re.fullmatch("[0-9a-f]{40}", tip), "revision")
    for older, later in ((BASE, tip), (tip, "HEAD")):
        subprocess.run(["git", "merge-base", "--is-ancestor", older, later], cwd=ROOT, check=True)
    entries = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-status", "-z", BASE, tip], cwd=ROOT
    ).decode("utf-8").rstrip("\0").split("\0")
    added = set()
    for kind, name in zip(entries[0::2], entries[1::2], strict=True):
        if kind == "A":
            added.add(name)
        else:
            require(kind == "M" and name.endswith(".md"), "unexpected change to "+name)
    archive = subprocess.check_output(["git", "archive", "--format=tar", tip, "--", *sorted(added)], cwd=ROOT)
    contents = {}
    with open_tar(fileobj=BytesIO(archive), mode="r:") as tar:
        for entry in tar:
            if entry.isdir():
                continue
            require(entry.isfile() and entry.name in added and entry.name not in contents, entry.name)
            with tar.extractfile(entry) as src:
                contents[entry.name] = {"bytes": entry.size, "sha256": sha256(src.read()).hexdigest()}
    require(set(contents) == added, "navigation index coverage")
    return {"format": "axiom-navigation-index-v1", "base": BASE, "through": tip,
            "files": contents, "bytes": sum(r["bytes"] for r in contents.values())}


def check_release():
    from docs.verification.published_models import verify
    require(verify() == read(VERIFY/"hub-to-motion.json")["result"], "Hub-to-motion identity")
    release = read(ROOT/"exports/motion-release.json")
    public = read(VERIFY/"motion-public.json")
    require(public["revision"] == WINDOWS and len(public["files"]) == 20, "deployment revision")
    for name, info in public["files"].items():
        path = ROOT/name
        require(ROOT in path.resolve().parents and info["status"] == 200 and
                path.stat().st_size == info["bytes"] and digest(path) == info["sha256"], name)
    require(sum(v["bytes"] for v in public["files"].values()) == public["total_bytes"], "download size")
    builds = read(ROOT/"reports/route-win-v1/build.json")["programs"]
    rebuilt = read(VERIFY/"rebuilt-motion.json")
    require(rebuilt["sha256"] == release["sha256"] and
            rebuilt["manifest_sha256"] == release["manifest_sha256"] and
            rebuilt["verifier_sha256"] == digest(ROOT/"scripts/verify_motion.py"), "rebuild source")
    require(set(builds) == set(rebuilt["programs"]) == {"x64", "arm64"}, "platforms")
    checked = set()
    for arch, pair in rebuilt["programs"].items():
        require(pair["examples"]["routes"] == 600 and pair["examples"]["actions"] == 41954, "demo")
        for name, info in pair["binaries"].items():
            binary = "bin/"+name
            require(info == {**release["binary_files"][binary], "byte_identical": True}, "rebuilt "+binary)
            checked.add(binary)
        cli = builds[arch]
        require(cli["name"] in pair["binaries"] and cli["sha256"] == pair["binaries"][cli["name"]]["sha256"]
                and cli["tests"]["word_cases"] == 256 and cli["tests"]["invalid_rejected"] == 45, "CLI tests")
    require(checked == set(release["binary_files"]) and len(checked) == 4, "binary coverage")
    ui = read(VERIFY/"delivery-ui.json")
    require(ui["checker_sha256"] == digest(VERIFY/"check_delivery_ui.py") and
            ui["html_sha256"] == digest(ROOT/"exports/SONAPSE-AXIOM-deliveries.html") and
            ui["filter_policy_pairs"] == 40 and ui["verified_downloads"] == 4 and
            ui["duplicate_rejected"] and not ui["external_requests"] and not ui["errors"], "offline explorer")


def check_recorded_routes():
    """Join the independent JS solver logs to the exact bytes used by both native commands."""
    raw = read(ROOT/"reports/route-parity-v1/receipt.json")
    assigned = {f"contact-{i:02d}.npz": row for i, row in enumerate(raw["assigned"])}
    neural = {name: info["canonical"] for g in raw["neural"].values() for name, info in g["shards"].items()}
    require(len(assigned) == 32 and len(neural) == 80, "shards")
    for phase, expected in (("assigned", assigned), ("neural", neural)):
        report = read(VERIFY/f"route-js-{phase}.json")
        require(report["phase"] == phase and report["format"] == "axiom-route-js-replay-v1", phase)
        for field, path in (("viewer", ROOT/"exports/SONAPSE-AXIOM-route.html"),
                            ("core", ROOT/"dashboard/offline/check.js"),
                            ("checker", VERIFY/"check_route_js.py")):
            require(report[field+"_sha256"] == digest(path), field)
        batches = report["batches"]
        require(len(batches) == len(expected) and {v["name"] for v in batches} == set(expected), "coverage")
        for v in batches:
            ref = expected[v["name"]]
            require(v["canonical"] == {k: ref[k] for k in ("boards", "routes")}, "actions "+v["name"])
            require(v["routes"] == 8192 and 0 <= v["done"] <= v["routes"], "batch")
            if phase == "assigned":
                require(v["actions"] == ref["actions"], "assigned actions")
        require(sum(b["routes"] for b in batches) == report["routes"] == raw[phase+"_rows"]*8, "routes")
        require(sum(b["actions"] for b in batches) == report["actions"] == raw[phase+"_actions"], "actions")
        print(phase, report["routes"], "recorded routes,", report["actions"], "actions per target")


def commands(a):
    yield "previous release", ["docs.verification.exchange_preflight", *(["--git"] if a.git else [])]
    yield "historical sources", ["docs.verification.check_history"]
    if a.tests:
        yield "all tests", ["pytest", "-q", "--disable-warnings"]
    compiler = ["--cc", a.cc] if a.cc else []
    yield "movement monitor", ["scripts.check_motion", *(["--full"] if a.full else []), *compiler]
    yield "contact scores", ["scripts.contact_report", "--check"]
    yield "recurrence witnesses", ["scripts.contact_witnesses", "--check"]
    if a.full:
        yield "contact transitions", ["experiments.contact_checks", "--check", *compiler]
        yield "random phases", ["experiments.contact", "--check", "--output", "reports/contact-v1", *compiler]
    yield "deployed scores", ["scripts.route_report", "--check"]
    yield "paired examples", ["scripts.stream_samples", "--check"]
    yield "offline report", ["scripts.deployment_report", "--check"]
    yield "bundle", ["scripts.package_motion", "--check", *(["--execute", a.arch] if a.arch else [])]
    if a.arch:
        yield "native commands", ["experiments.route_parity", "--arch", a.arch, "--check" if a.full else "--quick"]
    if a.js:
        for phase in ("assigned", "neural"):
            yield phase+" solver", ["docs.verification.check_route_js", "--phase", phase,
                                    *([] if a.full else ["--preview"])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true", help="list jobs without invoking them")
    p.add_argument("--git", action="store_true", help="requires the Git history through the indexed revision")
    p.add_argument("--tests", action="store_true", help="run pytest including the earlier studies")
    p.add_argument("--full", action="store_true", help="regenerate all trajectories in the enabled jobs")
    p.add_argument("--cc", help="C99 compiler to add to the full Python studies")
    p.add_argument("--arch", choices=("x64", "arm64", "both"), help="run the trusted Windows commands")
    p.add_argument("--js", action="store_true", help="run Node on one batch per mode, or all with --full")
    p.add_argument("--record", type=Path, help="new output file for this check")
    a = p.parse_args()
    if a.cc and not a.full:
        p.error("--cc requires --full")
    if a.list:
        for label, args in commands(a):
            print(label, "- python -m", *args)
        return
    if a.arch and os.name != "nt":
        p.error("--arch requires Windows")
    if a.record and a.record.exists():
        raise FileExistsError(a.record)
    require(shutil.disk_usage(ROOT).free > 200_000_000, "insufficient free space")
    start = perf_counter()
    original = digest(INDEX)
    index = read(INDEX)
    check_files(index)
    if a.git:
        require(index_at(index["through"]) == index, "inventory differs from Git")
    check_release()
    check_recorded_routes()
    print("Verified", len(index["files"]), "indexed files. Checking selected jobs.", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    for key in ("PYTHONPATH", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    jobs = []
    for name, cmd in commands(a):
        then = perf_counter()
        print("Checking", name, flush=True)
        proc = subprocess.run([sys.executable, "-u", "-m", *cmd], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15600)
        print(proc.stdout.decode("utf-8", errors="replace").strip(), flush=True)
        jobs.append({"name": name, "args": cmd, "exit": proc.returncode,
                     "seconds": perf_counter()-then, "log_sha256": sha256(proc.stdout).hexdigest()})
        if proc.returncode:
            break
    require(digest(INDEX) == original, "changed index")
    check_files(index)
    record = {"format": "axiom-navigation-check-v1", "jobs": jobs, "index_sha256": original,
              "through": index["through"], "files_checked_twice": len(index["files"]),
              "git_check": a.git, "system": platform.platform(), "python": platform.python_version(),
              "seconds": perf_counter()-start, "utc": datetime.now(timezone.utc).isoformat()}
    if a.record:
        with a.record.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(record, out, sort_keys=True, indent=2)
            out.write("\n")
    require(all(job["exit"] == 0 for job in jobs), "navigation check failed")
    print("Passed", len(jobs), "jobs in", f"{record['seconds']:.2f}s")


if __name__ == "__main__":
    main()
