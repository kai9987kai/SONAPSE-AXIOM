"""Shared, bounded receipt utilities for paired AXIOM campaigns."""
from pathlib import Path
import json
import os
import platform
import shutil
import subprocess
import sys
import numpy as np

from axiom.auditing import hash_file
from axiom.runtime import ROOT


def write(path, data, *, compact=False):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to replace evidence {path}")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, allow_nan=False, indent=None if compact else 2,
                  separators=(",", ":") if compact else None, sort_keys=True)
        out.write("\n")
    tmp.rename(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def space(directory, reserve=150_000_000):
    if shutil.disk_usage(directory).free < reserve:
        raise OSError(f"less than {reserve:,} free bytes")


def provenance(paths):
    files = {name: hash_file(ROOT / name) for name in sorted(set(paths))}
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        head = None
    env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    return {"revision": head, "source_sha256": files, "system": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(), "logical_cpu": os.cpu_count(),
            "python": sys.version, "numpy": np.__version__, "threads": env}


def stats(values):
    x = np.array(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid observations")
    if len(x) == 1:
        return {"mean": float(x[0]), "sd": None, "ci95": None, "n": 1}
    critical = {5: 2.776445, 10: 2.262157, 20: 2.093024, 30: 2.045230, 40: 2.022691}
    if len(x) not in critical:
        raise ValueError("unregistered seed count")
    sd = x.std(ddof=1)
    half = critical[len(x)] * sd / np.sqrt(len(x))
    return {"mean": float(x.mean()), "sd": float(sd),
            "ci95": [float(x.mean()-half), float(x.mean()+half)], "n": len(x)}


def contrast(a, b):
    if len(a) != len(b):
        raise ValueError("incomplete paired sample")
    delta = np.subtract(a, b)
    result = stats(delta)
    result.update(paired_dz=result["mean"]/result["sd"] if result["sd"] else None,
                  wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), losses=int((delta < 0).sum()),
                  differences=delta.tolist())
    return result
