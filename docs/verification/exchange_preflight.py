"""Check release membership and source citations without importing a saved model.

Use --git in a full Git clone to independently check previous revisions. A ZIP
can verify the actual current experiment files without access to Git history.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

from scripts.check_research import ROOT, INDEX, digest, validate
from scripts.check_gate_scores import require, read

HERE = Path(__file__).resolve().parent
PILOT = "55ba38aed4ee82a7f2648b21d90d3994dc640687"
LAB = "882cb07606d90761d2fd89d1b757f086ec827b7d"
COLD = "e3f62c66ec1d56a9307ffe8b7f8bf0b104158a33"
OUT = HERE/"exchange-preflight.json"
STUDIES = ("exchange-v1", "exchange-native-v1a", "learn-exchange-v1", "exg-test-v1", "exg-native-v1")
ADDITIONS = (
    "docs/GATE_NUMPY.md", "scripts/gate_numpy_entry.py", "scripts/package_gate_numpy.py",
    "exports/gate-numpy.json", "exports/SONAPSE-AXIOM-gate-numpy.zip",
    "docs/verification/exchange-index.json", "docs/verification/exchange_preflight.py",
    "docs/verification/RECOVERY_PLAN.md", "docs/verification/RECOVERY.md",
    "docs/verification/recovery.json", "docs/verification/recovery.py",
    "docs/verification/recovery-lab.html", "docs/verification/check_recovery_ui.py",
    "docs/verification/recovery-ui.json", "docs/verification/check_numpy.py",
    "docs/verification/numpy-replay.json", "docs/verification/exchange-replay.json",
    "docs/verification/rebuilt-gate.json", "docs/verification/rebuild_gate.py",
    "docs/verification/exchange_tables.py", "docs/verification/exchange-comparisons.csv",
    "docs/verification/exchange-seeds.csv", "research/EXCHANGE_RESULTS.md")
REGISTRY = HERE/"exchange-index.json"


def git(*args, payload=None):
    return subprocess.run(["git", *args], input=payload, cwd=ROOT, capture_output=True, check=True).stdout


def tree(rev):
    rows = {}
    for entry in git("ls-tree", "-r", "-z", rev).split(b"\0"):
        if entry:
            meta, name = entry.split(b"\t", 1)
            rows[name.decode("utf8")] = meta.decode("ascii")
    return rows


def compare(old, new):
    deleted = sorted(set(old)-set(new))
    changed = sorted(k for k in old.keys() & new.keys() if old[k] != new[k])
    require(not deleted and all(k.endswith(".md") or k == ".gitattributes" for k in changed),
            "preserved release")
    return {"previous": len(old), "added": len(new.keys()-old.keys()),
            "identical": len(old)-len(changed), "removed": deleted, "modified": changed}


def history(snapshot, jobs):
    """Read raw Git blobs at their cited commits and compare their actual bytes."""
    snapshot_tree, cold = tree(snapshot), tree(COLD)
    pilot, lab = tree(PILOT), tree(LAB)
    retained = {k: v for k, v in pilot.items() if k.startswith(("exports/", "reports/"))}
    require(len(retained) == 543 and all(snapshot_tree[k] == v for k, v in retained.items()), "pilot assets")
    checks = {}
    for job in jobs.values():
        rev = job["revision"]
        git("merge-base", "--is-ancestor", rev, snapshot)
        for name, sha in job["source_sha256"].items():
            key = rev+":"+name
            require(checks.setdefault(key, sha) == sha, "same historical source")
    stream = io.BytesIO(git("cat-file", "--batch", payload="".join(k+"\n" for k in checks).encode()))
    for key, expected in checks.items():
        header = stream.readline().split()
        require(len(header) == 3 and header[1] == b"blob", "missing revision "+key)
        raw = stream.read(int(header[2]))
        require(stream.read(1) == b"\n" and sha256(raw).hexdigest() == expected, "historical blob "+key)
    require(not stream.read(), "unexpected bytes")
    return {"snapshot_files": len(snapshot_tree), "identical_pilot_reports_and_exports": len(retained),
            "source_blobs": len(checks), "vs_lab": compare(lab, snapshot_tree),
            "vs_clean_replay": compare(cold, snapshot_tree)}


def verify(snapshot, with_git):
    base = validate(INDEX)
    main = read(REGISTRY)
    require(main["core_index"] == digest(INDEX), "core index")
    require(not set(base["files"]) & set(main["files"]), "distinct core and new inventories")
    for path, entry in main["files"].items():
        require(digest(ROOT/path) == entry, path)
    jobs = {name: read(ROOT/"reports"/name/"runtime.json")["source"] for name in STUDIES}
    studies = {}
    for name, source in jobs.items():
        for path, expected in source["source_sha256"].items():
            require(digest(ROOT/path)["sha256"] == expected, path)
        studies[name] = {"sources": len(source["source_sha256"]), "revision": source["revision"]}
    ui = read(HERE/"recovery-ui.json")
    for path, expected in ui["sources"].items():
        require(digest(ROOT/path)["sha256"] == expected, path)
    replay = read(HERE/"numpy-replay.json")["result"]
    require(replay["checker_sha256"] == digest(HERE/"check_numpy.py")["sha256"], "NumPy checker")
    require(replay["archive"] == digest(ROOT/"exports/SONAPSE-AXIOM-gate-numpy.zip"), "NumPy archive")
    require(replay["native_sha256"] == digest(ROOT/"reports/exg-native-v1/receipt.json")["sha256"],
            "native receipt")
    require(replay["test_sha256"] == digest(ROOT/"reports/exg-test-v1/receipt.json")["sha256"],
            "evaluation receipt")
    rows = [row for group in replay["groups"].values() for row in group.values()]
    require(len(rows) == 4 and all(row["mismatches"] == 0 and row["rows"] == 20480 for row in rows),
            "deployment parity")
    rebuild = read(HERE/"rebuilt-gate.json")
    require(rebuild["checker_sha256"] == digest(HERE/"rebuild_gate.py")["sha256"], "rebuild checker")
    require(rebuild["archive_sha256"] == digest(ROOT/"exports/SONAPSE-AXIOM-gate-windows.zip")["sha256"],
            "source ZIP")
    require([b["architecture"] for b in rebuild["builds"]] == ["x64", "arm64"], "target architectures")
    deployed = read(ROOT/"exports/gate-release.json")["executables"]
    for build in rebuild["builds"]:
        binary = "bin/axiom-gate" + ("-arm64" if build["architecture"] == "arm64" else "") + ".exe"
        require(build["same_binary"] is True and
                deployed[binary] == {k: build[k] for k in ("bytes", "sha256")}, "recorded binary")
        require(build["differences"] == 0 and build["resumed_boundaries"] == 62 and
                build["sample_predictions_including_restarts"] == 1184, "rebuilt outputs")
    summary = read(HERE/"exchange-replay.json")
    require(summary["source"]["commit"] == COLD and not summary["verification"]["failures"] and
            all(job["exit_code"] == 0 for job in summary["verification"]["jobs"]), "clean replay")
    require(summary["verification"]["index_sha256"] == digest(REGISTRY)["sha256"], "clean archive index")
    result = {"format": "exg-preflight-v1", "snapshot": snapshot, "base": LAB, "cold": COLD,
              "core_index": digest(INDEX), "core_files": len(base["files"]), "experiment_files": len(main["files"]),
              "supplement": {name: digest(ROOT/name) for name in ADDITIONS}, "studies": studies,
              "runtime_source_entries": sum(v["sources"] for v in studies.values())}
    if with_git:
        result["git"] = history(snapshot, jobs)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true", help="verify Git history for the recorded snapshot")
    p.add_argument("--record", action="store_true", help="maintainer use only on a clean, new release")
    args = p.parse_args()
    if args.record:
        require(args.git and not git("status", "--porcelain") and not OUT.exists(), "clean new release")
        snapshot = git("rev-parse", "HEAD").strip().decode()
        result = verify(snapshot, True)
        with OUT.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(result, fp, indent=2, sort_keys=True)
            fp.write("\n")
    else:
        original = read(OUT)
        if not args.git:
            original.pop("git")
        result = verify(original["snapshot"], args.git)
        require(result == original, "preflight receipt")
    print("Verified", result["core_files"], "core files,", result["experiment_files"], "new files,",
          len(result["supplement"]), "supplements and", result["runtime_source_entries"], "source references")
