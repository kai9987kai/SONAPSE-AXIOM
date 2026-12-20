"""Replay every frozen deployment input through the actual standalone ZIP in a scratch directory."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np

from experiments.exg_native import STUDY, packets, expected, targets
from scripts.check_gate_scores import require, digest, read
from scripts.package_gate_numpy import NAME, MANIFEST, KEYS, DEST
from scripts.package_lab import isolated, fingerprint

NATIVE = STUDY.parent/"exg-native-v1/receipt.json"
RECEIPT = Path(__file__).with_name("numpy-replay.json")


def run():
    study, native = read(STUDY/"receipt.json"), read(NATIVE)
    raw = (DEST/NAME).read_bytes()
    require(fingerprint(raw)["sha256"] == read(DEST/MANIFEST)["sha256"], "portable archive")
    require(native["study_sha256"] == digest(STUDY/"receipt.json"), "original test digest")
    n = study["config"]["length"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    result = {"format": "exg-numpy-replay-v1", "archive": fingerprint(raw), "groups": {},
              "checker_sha256": digest(Path(__file__)), "native_sha256": digest(NATIVE),
              "test_sha256": native["study_sha256"], "seed": 211, "isolated": True}
    with isolated() as scratch:
        package = scratch/NAME
        package.write_bytes(raw)
        for key in KEYS:
            data = targets(study, key)
            result["groups"][key] = {}
            for j, schedule in enumerate(study["config"]["schedule"]):
                ref = expected(data, 0, j, n)
                stream_digest, output_digest = sha256(), sha256()
                positions = 0
                for start in range(0, len(ref), 16*n):
                    sl = slice(start, start+16*n)
                    block = {k: data[k][sl] for k in ("voice_ids", "visual_ids", "missing")}
                    block["links"] = data["links"][:, sl]
                    packet = "".join(packets(key, block, j)).encode("ascii")
                    stream_digest.update(packet)
                    proc = subprocess.run([sys.executable, "-I", package, "predict", key, "--period", str(n)],
                                          cwd=scratch, env=env, input=packet, capture_output=True,
                                          check=True, timeout=300)
                    values = np.array([list(map(int, line.split())) for line in proc.stdout.splitlines()])
                    require(np.array_equal(values, ref[sl]), f"decision {key} {schedule} {start}")
                    output_digest.update(values.astype("u1").tobytes())
                    positions += len(values)
                for cli in native["commands"]:
                    other = cli["groups"][key][schedule]
                    require(positions == other["rows"] and output_digest.hexdigest() == other["sha256"],
                            "recorded Windows results")
                result["groups"][key][schedule] = {"rows": positions, "mismatches": 0,
                    "inputs_sha256": stream_digest.hexdigest(), "outputs_sha256": output_digest.hexdigest()}
                print(key, schedule, positions, "matched", flush=True)
        require(list(scratch.iterdir()) == [package] and package.read_bytes() == raw, "scratch directory")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    start = perf_counter()
    if not args.check and RECEIPT.exists():
        raise FileExistsError("use --check for existing record")
    evidence = run()
    if args.check:
        require(read(RECEIPT)["result"] == evidence, "NumPy replay")
    else:
        report = {"result": evidence, "seconds": perf_counter()-start,
                  "utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
                  "python": sys.version, "numpy": np.__version__,
                  "scope": "Seed 211 on the same machine, includes startup, packet formatting and subprocess I/O."}
        with RECEIPT.open("x", encoding="utf8", newline="\n") as out:
            json.dump(report, out, allow_nan=False, indent=2, sort_keys=True)
            out.write("\n")
    print("All isolated ZIP outputs reproduced", round(perf_counter()-start, 2), "s")
