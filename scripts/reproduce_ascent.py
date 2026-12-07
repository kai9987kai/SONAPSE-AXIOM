"""Independently replay the pinned PICO-ASCENT Core28 packed bias and filter evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISION = "81e0e51669c0667c80bf7016ff7dccf004269fb9"
BASE = "https://raw.githubusercontent.com/kai9987kai/SONAPSE-PICO-ASCENT/" + REVISION + "/"
TREE = "https://api.github.com/repos/kai9987kai/SONAPSE-PICO-ASCENT/git/trees/" + REVISION + "?recursive=1"
MODEL = "models/finalists/ascent_core28_5k.pico"
META = "models/finalists/ascent_core28_5k.manifest.json"
FILES = ("LICENSE", MODEL, META, "src/ascent/__init__.py", "src/ascent/pico.py",
         "src/ascent/splits.py", "src/ascent/env.py", "src/ascent/filters.py", "src/ascent/policy.py",
         "src/ascent/runtime/__init__.py", "src/ascent/runtime/build.py", "src/ascent/runtime/verify.py",
         *("runtimes/c99/" + x for x in ("ascent_cli.c", "ascent_v2.c", "ascent_v2.h",
             "ascent_stream.c", "ascent_stream.h", "asce_filter.c", "asce_filter.h",
             "vendor/pico_runtime.c", "vendor/pico_runtime.h", "vendor/LICENSE-sonapse-pico-c99")))

DRIVER = """
import json
from ascent.env import GridWorld
from ascent.filters import OriginalGate, CompactGate
from ascent.policy import GRUAgent
from ascent.runtime.build import build, COMPACT
from ascent.runtime.verify import verify
from ascent import pico

model = 'models/finalists/ascent_core28_5k.pico'
_, weights = pico.load(model)
exe, messages = build('c548')
seeds = list(range(2_000_000, 2_000_050))
rows = []
for precision in (True, False):
    result = verify(model, exe, None, 'none', seeds, 0.0, packed=precision)
    rows.append(dict(mode='packed' if precision else 'fp32', filter='none', noise=0, **result))
for name in ('none', 'original', 'c548'):
    py_gate, c_gate = (None, 'none') if name == 'none' else (
        (OriginalGate(), 'orig') if name == 'original' else (CompactGate(*COMPACT['c548'], name='c548'), 'compact'))
    result = verify(model, exe, py_gate, c_gate, seeds, 0.05, packed=True)
    successes = 0
    for seed in seeds:
        world = GridWorld(seed, noise=0.05)
        policy = GRUAgent(weights)
        policy.reset(1)
        if py_gate:
            py_gate.reset(1)
        while not world.done:
            x = world.obs()[None]
            if py_gate:
                x = py_gate.step(x)[0]
            world.step(int(policy.step(x)[0]))
        successes += bool(world.success)
    rows.append(dict(mode='packed', filter=name, noise=0.05, task_successes=successes, **result))
print(json.dumps({'runs': rows,'seed_start': seeds[0], 'seed_count': len(seeds)}))
"""


def get(url, limit):
    with urlopen(url, timeout=18) as response:
        data = response.read(limit+1)
    if len(data) > limit:
        raise ValueError(f"external file exceeded {limit} bytes")
    return data


def run(cc):
    tree = json.loads(get(TREE, 600_000))
    entries = {row["path"]: row for row in tree["tree"]}
    with TemporaryDirectory(prefix="axiom-ascent-") as temp:
        root = Path(temp)
        def download(name):
            source = entries[name]
            data = get(BASE + name, min(150_000, source["size"]))
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if blob != source["sha"]:
                raise ValueError("Git blob hash mismatch for " + name)
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return name, hashlib.sha256(data).hexdigest()
        with ThreadPoolExecutor(max_workers=6) as pool:
            hashes = dict(pool.map(download, FILES))
        if hashes[MODEL] != "89bffac63bdcbe52fb4a35d40748ed0b3c07f5fd7c75293870d43aceb2f84453":
            raise ValueError("Core28 model checksum mismatch")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(root / "src")
        environment["CC"] = Path(cc).name
        environment["PATH"] = str(Path(cc).absolute().parent) + os.pathsep + environment["PATH"]
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            environment[key] = "1"
        result = json.loads(subprocess.check_output([sys.executable, "-c", DRIVER],
                                                    cwd=root, env=environment, timeout=90))
        result.update(revision=REVISION, sources_sha256=hashes,
                      model_bytes=(root / MODEL).stat().st_size,
                      model_and_manifest_bytes=(root / MODEL).stat().st_size + (root / META).stat().st_size)
    result["matches_published_clean_counts"] = all(
        x["steps"] == 2287 and x["action_eq"] == 2287 for x in result["runs"] if x["noise"] == 0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.cc)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(json.dumps({"runs": [(r["mode"], r["filter"], r["action_eq"], r["steps"])
                               for r in result["runs"]],
                      "matches_published_clean_counts": result["matches_published_clean_counts"]}))


if __name__ == "__main__":
    main()
