"""Prospective, paired local interventions with a randomly phased gate."""
import argparse
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from axiom.memory.contacts import Contacts, MODES
from axiom.runtime import ROOT
from environments.contact import ARMS, FIELDS, run
from environments.courier import Courier
from experiments.contact_native import native
from experiments.evidence import read, write, provenance, space
from experiments.loop import reference, shard
from experiments.loop_checks import require

SEED = 1824079117
SOURCES = ["research/CONTACT_PROTOCOL.md", "axiom/memory/contacts.py", "environments/contact.py",
           "axiom/compiler/__init__.py", "axiom/compiler/loop.py", "environments/__init__.py",
           "environments/loop.py", "environments/courier.py", "experiments/loop.py",
           "experiments/evidence.py", "experiments/loop_checks.py", "experiments/loop_native.py",
           "experiments/contact.py", "experiments/contact_native.py", "native/c99/loop.c",
           "native/c99/contact.c"]


def layouts(block):
    for n in range(5, 21):
        rng = np.random.Generator(np.random.PCG64([SEED, block, n]))
        seeds = rng.integers(2**32, size=64)
        labels = rng.integers(4, size=(64, 4))
        worlds = [Courier(int(s), n) for s in seeds]
        for seed, order, env in zip(seeds, labels, worlds, strict=True):
            phase = int(rng.integers(len(env.track)))
            env.track = env.track[phase:]+env.track[:phase]
            word = tuple(map(int, order))
            yield env, word, (block, n, int(seed), *word, phase, len(env.track))


def check_layout(env, word, host):
    baseline, path = reference(env, word)
    args = host.setup(env, word) if host else None
    records, actions = [], []
    for arm in ARMS:
        metrics, tape = run(env, word, arm)
        completed, ticks, moves, cargo, walls, trigger, searches, senses = metrics
        if host and host.mission(args, arm) != (metrics, tape):
            raise ArithmeticError("native disagreement", arm, word)
        if arm == "local":
            if (tape, (completed, ticks, moves, cargo, walls)) != (path, (*baseline[:3], *baseline[4:])):
                raise ArithmeticError("original mismatch")
        if completed and (moves < baseline[3] or ticks < baseline[3]+4 or cargo != 4):
            raise ArithmeticError("impossible finish")
        if searches < ticks-cargo or searches > ticks-cargo+senses:
            raise ArithmeticError("invalid search count")
        if arm != "wait":
            if baseline[0] and (trigger or tape != path):
                raise ArithmeticError("successful route changed", arm)
            cut = trigger-int(arm in MODES)
            if trigger and tape[:cut] != path[:cut]:
                raise ArithmeticError("action mismatch before intervention", arm)
            if not trigger and tape != path:
                raise ArithmeticError("unexplained path change", arm)
        records.append(metrics)
        actions.append(tape)
    return baseline[3], records, actions


def block_results(entries, host):
    inputs = np.zeros((len(entries), 10), dtype="<u4")
    measurements = np.zeros((len(entries), len(ARMS), len(FIELDS)), dtype="<u2")
    tape = np.full((len(entries), len(ARMS), 240), 255, dtype="uint8")
    for i, (env, word, row) in enumerate(entries):
        try:
            shortest, values, moves = check_layout(env, word, host)
        except ArithmeticError as error:
            raise ArithmeticError("input row", row, *error.args) from error
        inputs[i] = (*row, shortest)
        measurements[i] = values
        for j, actions in enumerate(moves):
            tape[i, j, :len(actions)] = np.frombuffer(actions, dtype="u1")
    return {"cases": inputs, "metrics": measurements, "tape": tape}


def benchmark(host):
    # Development-only timing. Independent of the locked test generator.
    batch = []
    for i in range(128):
        env = Courier(960010020+i, 5+i%16)
        shift = (5*i+3) % len(env.track)
        env.track = env.track[shift:]+env.track[:shift]
        batch.append((env, (i%4, (i//4)%4, (i//16)%4, (i//64)%4)))
    if host:
        args = [host.setup(e, word) for e, word in batch]
        def invoke(mode):
            return [host.mission(a, mode) for a in args]
    else:
        # Collect explanatory histories for all Python methods to equalise instrumentation.
        def invoke(mode):
            return [run(e, word, mode, trace=True) for e, word in batch]
    samples = {name: [] for name in ARMS}
    for r in range(-1, 16 if host else 8):
        for i in range(len(ARMS)):
            name = ARMS[(i+r)%len(ARMS)]
            now = perf_counter_ns()
            outputs = invoke(name)
            elapsed = perf_counter_ns()-now
            require(len(outputs) == 128, "timing")
            if r >= 0:
                samples[name].append(elapsed/128000)
    return {"implementation": "C99 with ctypes" if host else "Python with observation trace",
            "batch": len(batch), "us_per_complete_simulation": samples,
            "scope": "One warmup and rotating order. Prebuilt maps, sensing, planning, "
                     "state updates and copying the full action tape. Timeouts included."}


def development(host=None):
    for i in range(64):
        env = Courier(810088018+i, 5+i%16)
        offset = i % len(env.track)
        env.track = env.track[offset:]+env.track[:offset]
        check_layout(env, (0, 3, 2, i%4), host)
    print("64 development layouts matched", host.build if host else "Python")


def study(output, check, host=None):
    start = perf_counter()
    space(ROOT)
    if not check:
        output.mkdir(exist_ok=False, parents=True)
    origin = provenance(SOURCES)
    record = {"protocol": "axiom-contact-v1", "arms": list(ARMS), "fields": list(FIELDS), "seed": SEED,
              "input": ["block", "side", "seed", "a", "b", "c", "d", "phase", "period", "static_distance"],
              "shards": {}, "memory_by_side": {str(n): {k: len(Contacts(k, n).snapshot()) for k in MODES}
                                              for n in range(5, 21)}}
    runtime = {"source": origin, "native": host.build if host else None, "blocks": []}
    if not check:
        runtime["timing"] = benchmark(host)
    for block in range(32):
        space(output, 100_000_000)
        if perf_counter()-start > 6900:
            raise TimeoutError("study exceeded wall budget")
        now = perf_counter()
        name = f"contact-{block:02d}.npz"
        arrays = block_results(list(layouts(block)), host)
        record["shards"][name] = shard(output/name, arrays, check)
        runtime["blocks"].append(perf_counter()-now)
        print(name, len(arrays["cases"]), "paired missions checked", f'{runtime["blocks"][-1]:.2f}s', flush=True)
    runtime["seconds"] = perf_counter()-start
    require(provenance(SOURCES)["source_sha256"] == origin["source_sha256"], "sources changed")
    if check:
        require(read(output/"receipt.json") == record, "different contact receipt")
        require(read(output/"runtime.json")["source"]["source_sha256"] == origin["source_sha256"],
                "different contact sources")
    else:
        write(output/"receipt.json", record)
        write(output/"runtime.json", runtime)
    print("Passed 32768 missions across eight policies", "with C99" if host else "in Python",
          f'{runtime["seconds"]:.2f}s')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cc", help="also build and compare C99")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.cc:
        native(study, (args.output, args.check), args.cc)
    else:
        study(args.output, args.check)
