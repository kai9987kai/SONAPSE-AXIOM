"""Predeclared motion comparison on new maps and frozen EXG1 missions."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter, perf_counter_ns
import numpy as np

from axiom.runtime import ROOT
from environments import MOVES
from environments.courier import Courier
from environments.loop import run as simulate, ARMS
from experiments.evidence import read, write, space, provenance
from experiments.loop_checks import audit, cost, require
from experiments.loop_native import run_native

SEED = 747163203
STUDY = ROOT/"reports/exg-test-v1"
KEYS = ("0123", "6789")
SOURCES = ["research/LOOP_PROTOCOL.md", "research/LOOP_PROOF.md", "environments/__init__.py",
           "environments/courier.py", "environments/loop.py", "axiom/compiler/__init__.py",
           "axiom/compiler/loop.py", "native/c99/loop.c", "experiments/loop_native.py",
           "experiments/loop_checks.py", "experiments/loop.py", "experiments/evidence.py"]
FIELDS = ("returned", "ticks", "moves", "shortest", "collected", "walls", "trigger")


def cases():
    """Rows form (block, side, case), with 64 new maps for each side in each block."""
    columns = []
    for block in range(32):
        for side in range(5, 21):
            rng = np.random.Generator(np.random.PCG64([SEED, block, side]))
            seeds = rng.integers(2**32, size=64)
            labels = rng.integers(4, size=(64, 4))
            columns.append(np.column_stack([np.full(64, block), np.full(64, side), seeds, labels]))
    return np.concatenate(columns).astype("<u4")


def exg_cases(key):
    study = read(STUDY/"receipt.json")
    path = STUDY/(key+".npz")
    require(sha256(path.read_bytes()).hexdigest() == study["groups"][key]["archive_sha256"], "EXG1 archive")
    with np.load(path, allow_pickle=False) as ds:
        station = (ds["truth"][:, None] >> np.array([6, 4, 2, 0])) & 3
        rows = np.column_stack([np.arange(len(station))//128, ds["side"], ds["world_seed"], station])
        return rows.astype("<u4"), ds["returns"][0]


def reference(env, word):
    metrics, trace = env.run(word, trace=True)
    steps = bytearray()
    for row in trace:
        if row["action"] == "move":
            delta = tuple(a-b for a, b in zip(row["position"], row["previous"]))
            steps.append(MOVES.index(delta))
        else:
            steps.append({"wait": 4, "collect": 5}[row["action"]])
    return metrics, bytes(steps)


def costs(lib, rows):
    # Timing includes decisions and simulation, excludes map generation and trace checking.
    # One block evenly covers all 16 grid sizes. Interleave controllers and architectures.
    boards = [(Courier(int(seed), int(side)), tuple(map(int, word)))
              for _, side, seed, *word in rows[:1024:8]]
    functions = {"Python": lambda arm: [simulate(e, word, arm) for e, word in boards]}
    if lib is not None:
        args = [lib.setup(e, word) for e, word in boards]
        functions["C99"] = lambda arm: [lib.episode(a, arm) for a in args]
    result = {k: {arm: [] for arm in ARMS} for k in functions}
    for r in range(-1, 8):
        for k in list(functions)[::(-1 if r % 2 else 1)]:
            for i in range(len(ARMS)):
                arm = ARMS[(r+i)%len(ARMS)]
                start = perf_counter_ns()
                out = functions[k](arm)
                duration = perf_counter_ns()-start
                require(len(out) == 128, "timing batch")
                if r >= 0:
                    result[k][arm].append(duration/128000)
    return {"us_per_route": result, "batch": 128, "warmup": 1, "rotations": 8,
            "scope": "Mission simulation with prebuilt boards. Includes action tape output. C99 includes FFI."}


def evaluate(rows, lib):
    results = np.empty((len(rows), len(ARMS), len(FIELDS)), dtype="<u2")
    tape = np.full((len(rows), len(ARMS), 240), 255, dtype=np.uint8)
    for i, (_, side, seed, *labels) in enumerate(rows):
        env = Courier(int(seed), int(side))
        word = tuple(int(k) for k in labels)
        metrics, baseline = reference(env, word)
        args = lib.setup(env, word) if lib else None
        for j, arm in enumerate(ARMS):
            measurements, trigger, actions = simulate(env, word, arm)
            if arm == "local" and (measurements, actions) != (metrics, baseline):
                raise ArithmeticError("legacy path mismatch", i, rows[i])
            if arm == "six" and metrics[0] and (trigger or measurements != metrics or baseline != actions):
                raise ArithmeticError("counterexample on an original success", i, rows[i])
            if arm in ("six", "four"):
                stop = trigger or len(baseline)
                require(actions[:stop] == baseline[:stop], "movement changed before detection")
                if trigger:
                    require(trigger >= (6 if arm == "six" else 4), "premature trigger")
                else:
                    require(actions == baseline, "untouched path")
            if lib:
                actual, native = lib.episode(args, arm)
                expected = (*measurements[:3], *measurements[4:], trigger)
                if (actual, native) != (expected, actions):
                    raise ArithmeticError("native mismatch", i, rows[i], arm, actual, expected)
            results[i, j] = (*measurements, trigger)
            tape[i, j, :len(actions)] = np.frombuffer(actions, dtype=np.uint8)
    return {"cases": rows, "metrics": results, "tape": tape}


def shard(path, arrays, check):
    if check:
        with np.load(path, allow_pickle=False) as f:
            require(set(f.files) == set(arrays), "array names")
            for name, expected in arrays.items():
                got = f[name]
                require(got.dtype == expected.dtype and np.array_equal(got, expected), path.name+" "+name)
    else:
        temp = path.with_suffix(".tmp")
        with temp.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        if path.exists():
            raise FileExistsError(path)
        temp.rename(path)
    return {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}


def study(output, phase, check, lib=None):
    started = perf_counter()
    if not check:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    sources = SOURCES.copy()
    if phase == "fresh":
        groups = {"fresh": (cases(), None)}
    else:
        groups = {k: exg_cases(k) for k in KEYS}
        sources.extend("reports/exg-test-v1/"+f for f in ("0123.npz", "6789.npz", "receipt.json"))
    snapshot = provenance(sources)
    record = {"protocol": "axiom-loop-v1", "phase": phase, "audit": audit(lib), "arms": list(ARMS),
              "fields": list(FIELDS), "seed": SEED if phase == "fresh" else None, "shards": {},
              "rows": {k: len(rows) for k, (rows, _) in groups.items()}}
    timing = {"source": snapshot, "native": lib.build if lib else None, "shard_seconds": {}}
    if not check and phase == "fresh":
        timing["updates"] = cost(lib)
        timing["routes"] = costs(lib, groups["fresh"][0])
    for key, (rows, old) in groups.items():
        for offset in range(0, len(rows), 1024):
            if perf_counter()-started > 7000:
                raise TimeoutError("motion study exceeded time budget")
            space(output, 100_000_000)
            name = f"{key}-{offset//1024:02d}.npz"
            now = perf_counter()
            arrays = evaluate(rows[offset:offset+1024], lib)
            if old is not None:
                require(np.array_equal(old[offset:offset+1024], arrays["metrics"][:, 0, 0]), "EXG1 routes")
            record["shards"][name] = shard(output/name, arrays, check)
            duration = perf_counter()-now
            timing["shard_seconds"][name] = duration
            print(name, "routes verified", len(arrays["cases"]), f"{duration:.2f}s", flush=True)
    require(provenance(sources)["source_sha256"] == snapshot["source_sha256"], "source files changed")
    timing["seconds"] = perf_counter()-started
    if check:
        require(read(output/"receipt.json") == record, "immutable replay")
        require(read(output/"runtime.json")["source"]["source_sha256"] == snapshot["source_sha256"],
                "study source differs")
    else:
        write(output/"receipt.json", record)
        write(output/"runtime.json", timing)
    print(phase, sum(record["rows"].values()), "original missions and", len(ARMS), "policies checked",
          "with C99" if lib else "in Python", f'{timing["seconds"]:.2f}s')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", required=True, choices=["fresh", "transfer"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cc", help="also compile and compare the C99 reference on every movement")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    fields = (args.output, args.phase, args.check)
    if args.cc:
        run_native(study, fields, cc=args.cc)
    else:
        study(*fields)


if __name__ == "__main__":
    main()
