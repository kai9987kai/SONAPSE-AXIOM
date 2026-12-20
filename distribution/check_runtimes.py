"""Exercise a trusted CPU kit in fresh folders. Native execution requires explicit selection."""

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
import time
from zipfile import ZipFile

from verify_release import digest, require, verify


HERE = Path(__file__).resolve().parent
KIT = "SONAPSE-AXIOM-CPU-kit.zip"
PIN = "37a3007d050b2e59fd3c0ea0b5d84a6b22e34ad74d83af5dc63498ea15d65531"


def check(kit, arch):
    result = verify(kit, PIN)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    jobs = []

    def run(label, cwd, *args):
        start = time.perf_counter()
        p = subprocess.run([sys.executable, "-I", *args], cwd=cwd, env=env,
                           capture_output=True, timeout=120)
        if p.returncode:
            print(p.stdout.decode(errors="replace"))
            print(p.stderr.decode(errors="replace"), file=sys.stderr)
            raise RuntimeError(label)
        output = p.stdout.decode().strip()
        print(label, output, flush=True)
        jobs.append({"name": label, "exit": p.returncode, "output": output,
                     "seconds": round(time.perf_counter() - start, 4)})

    with TemporaryDirectory(prefix="axiom-kit-") as work:
        root = Path(work)
        with ZipFile(kit) as archive:
            # No extraction or execution until the member table and every digest match
            # the separately pinned kit index. Recheck each nested ZIP before use.
            index = archive.read("kit-index.json")
            require(sha256(index).hexdigest() == PIN, "Index changed during check")
            for name, expected in json.loads(index)["files"].items():
                if name.endswith(".zip") or name == "releases/release-manifest.json":
                    raw = archive.read(name)
                    require(digest(raw) == expected, name)
                    (root / Path(name).name).write_bytes(raw)
        bundles = sorted(root.glob("*.zip"))
        require(len(bundles) == 8, "Runtime count")
        for path in bundles:
            name = path.stem.removeprefix("SONAPSE-AXIOM-")
            if name == "gate-numpy":
                run(name, root, path, "verify")
                for alphabet in ("0123", "6789"):
                    run(name + "-" + alphabet, root, path, "demo", alphabet)
            elif arch == "portable":
                continue
            elif name == "nano-windows-x64":
                if arch in ("x64", "both"):
                    run(name, root, HERE.parent / "scripts" / "check_release.py", "--exports", root)
            else:
                dest = root / name
                with ZipFile(path) as z:
                    z.extractall(dest)
                flag = "--run" if name == "lab-windows" else "--execute"
                run(name, dest, "verify.py", flag, arch)
    return {"format": "axiom-kit-commands-v1", "scope": "Sample replays from pinned runtime archives",
            "arch": arch, "python": platform.python_version(), "system": platform.platform(),
            "kit": digest(kit.read_bytes()), "index": result, "jobs": jobs,
            "utc": datetime.now(timezone.utc).isoformat()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", nargs="?", type=Path, default=HERE / KIT)
    parser.add_argument("--arch", choices=("portable", "x64", "arm64", "both"), default="portable",
                        help="ARM64 only skips the x64 NANO library. Both requires x64 emulation.")
    parser.add_argument("--record", type=Path, help="optional fresh JSON path")
    args = parser.parse_args()
    if args.record and args.record.exists():
        parser.error("choose a new record path")
    if args.arch != "portable" and sys.platform != "win32":
        parser.error("native builds require Windows")
    receipt = check(args.kit, args.arch)
    if args.record:
        with args.record.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(len(receipt["jobs"]), "checks passed")
