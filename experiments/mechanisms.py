"""Resource-matched disk I/O and bounded adaptation experiments."""
import argparse
import ctypes
import json
import mmap
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import numpy as np

from axiom.compiler import SYMBOLS, execute, reference
from axiom.learning import Decoder
from axiom.router import Router
from axiom.runtime import Native
from datasets import load


def process_memory():
    if sys.platform == "win32":
        from ctypes import wintypes as types

        class Counters(ctypes.Structure):
            _fields_ = [("cb", types.DWORD), ("faults", types.DWORD),
                        *[(k, ctypes.c_size_t) for k in ("peak_working", "working", "peak_paged",
                           "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]]
        data = Counters()
        data.cb = ctypes.sizeof(data)
        handle = ctypes.windll.kernel32.GetCurrentProcess
        handle.restype = types.HANDLE
        report = ctypes.windll.psapi.GetProcessMemoryInfo
        report.argtypes = [types.HANDLE, ctypes.POINTER(Counters), types.DWORD]
        if not report(handle(), ctypes.byref(data), data.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return {"page_faults": data.faults, "rss_bytes": data.working,
                "peak_rss_bytes": data.peak_working}
    import resource
    data = resource.getrusage(resource.RUSAGE_SELF)
    return {"page_faults": data.ru_minflt + data.ru_majflt, "major_page_faults": data.ru_majflt,
            "peak_rss_bytes": data.ru_maxrss * (1 if sys.platform == "darwin" else 1024)}


def disk_worker(path, dll, payload, allocation, mapped):
    native = Native(dll)
    observation = np.zeros((1, 16), dtype=np.float32)
    before = process_memory()
    started = perf_counter()
    with Path(path).open("rb") as file:
        if mapped:
            bank = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        else:
            bank = file.read()
        initialise_ms = (perf_counter() - started) * 1000
        loaded = process_memory()
        checksum = 0
        start = perf_counter()
        for index in np.random.default_rng(61).integers(0, allocation, 1024):
            offset = int(index) * 4096
            result = native.scores(bank[offset:offset + payload], observation)
            checksum += int(result.argmax())
        result = {"initialise_ms": initialise_ms, "query_ms": (perf_counter() - start) * 1000,
                  "faults_initialise": loaded["page_faults"] - before["page_faults"],
                  "counters_before": before, "counters_loaded": loaded,
                  "counters_after": process_memory(), "checksum": checksum}
        result["faults_query"] = result["counters_after"]["page_faults"] - loaded["page_faults"]
        if mapped:
            bank.close()
    return result


def mmap_trial(package, native, observation):
    """Single resident package and a separate 16 MiB sparse-access model bank."""
    path = Path(package).resolve()
    raw = path.read_bytes()
    direct = np.memmap(path, dtype=np.uint8, mode="r")
    x = np.tile(observation, (1024, 1))
    single = {}
    for name, content in (("bytes", raw), ("mmap", direct)):
        start = perf_counter()
        logits = native.scores(content, x)
        single[name] = {"ms": (perf_counter() - start) * 1000, "checksum": int(logits.argmax(1).sum())}
    bank_slots = 4096
    trials = {name: [] for name in ("bytes", "mmap")}
    with tempfile.TemporaryDirectory(prefix="axiom-disk-") as directory:
        bank = Path(directory) / "bank.dat"
        with bank.open("wb") as stream:
            page = raw.ljust(4096, b"\0")
            for _ in range(bank_slots):
                stream.write(page)
        for pair in range(4):
            order = ("mmap", "bytes") if pair % 2 == 0 else ("bytes", "mmap")
            for mode in order:
                command = [sys.executable, "-m", "experiments.mechanisms", "disk-worker",
                           str(bank), str(Path(native.lib._name).resolve()), str(len(raw)), str(bank_slots), mode]
                trials[mode].append(json.loads(subprocess.check_output(command, timeout=30)))
    checks = {item["checksum"] for records in trials.values() for item in records}
    return {"single_package": single, "bank_bytes": bank_slots * 4096, "queries_per_trial": 1024,
            "trials": trials, "parity": len(checks) == 1,
            "access_scope": "cache uncontrolled; bank reads one 4 KiB slot per request, with no forced cache eviction"}


def accuracy(route, tasks):
    return float(np.mean([route.run(t.sensor, t.values).answer == t.answer for t in tasks]))


def structural(route, support):
    """Graft a bounded recurrent auxiliary detector driven by errors on labeled adaptation data."""
    mistakes = np.zeros(4, dtype=int)
    for task in support:
        selected = route.classify(task.sensor)[0][0]
        if selected != task.symbols[0]:
            mistakes[task.symbols[0]] += 1
    focus = int(mistakes.argmax())
    if mistakes[focus] < 2:
        return None
    from axiom.connectome import Edge
    old = route.graph.snapshot()
    route.graph.graft("error-specialist", (focus, (focus+1) % 4))
    nodes, edges = route.graph.snapshot()
    route.graph.restore((nodes, (*edges, Edge(len(nodes)-1, focus, 0.18))))
    return old


def experiments(decoder, seeds=(11, 23, 37, 53, 79)):
    holdout = load("shift", 192)
    familiar = load("in_domain", 192)
    rng = np.random.default_rng(702)
    comparative = []
    for seed in seeds:
        fixed = Router(decoder, "A10")
        adapted = Router(decoder, "A10")
        structural_only = Router(decoder, "A7")
        support = load("support", 32, seed)
        saved = structural(structural_only, support)
        grown = accuracy(structural_only, holdout)
        if saved:
            structural_only.graph.restore(saved)
        for task in support:
            adapted.observe(task.sensor[0], task.symbols[0])
        comparative.append({"seed": seed, "graft_installed": saved is not None, "grown": grown,
                            "restored": accuracy(structural_only, holdout),
                            "static_shift": accuracy(fixed, holdout), "adapted_shift": accuracy(adapted, holdout),
                            "static_familiar": accuracy(fixed, familiar),
                            "after_adaptation_familiar": accuracy(adapted, familiar)})
    # Extract four nearest-centroid templates from high-margin teacher successes.
    samples = load("train", 512, 117)
    inputs = np.concatenate([x.sensor for x in samples])
    labels = np.array([label for x in samples for label in x.symbols])
    scores = decoder(inputs)
    gap = np.sort(scores, axis=1)[:, -1] - np.sort(scores, axis=1)[:, -2]
    successful = (scores.argmax(1) == labels) & (gap >= 1.5)
    prototypes = np.stack([inputs[successful & (labels == i)].mean(axis=0) for i in range(4)])
    target = np.concatenate([x.sensor for x in holdout + familiar])
    actual = np.array([label for x in holdout + familiar for label in x.symbols])
    guess = (target @ prototypes.T).argmax(1)
    teacher = decoder(target).argmax(1)
    extraction = {"train_tokens": len(inputs), "selected_successful_tokens": int(successful.sum()),
                  "fidelity": float(np.mean(guess == teacher)), "accuracy": float(np.mean(guess == actual)),
                  "teacher_accuracy": float(np.mean(teacher == actual)),
                  "template_bytes": prototypes.nbytes, "teacher_bytes": 4 * decoder.parameters,
                  "evaluation_tokens": len(actual)}
    # Finite algebraic crystallisation uses an enumerated support subset and checks the entire declared domain.
    cases = [(a, b) for a in range(8) for b in range(8)]
    shuffled = rng.permutation(len(cases))
    train_cases = [cases[i] for i in shuffled[:16]]
    target_op = "xor"
    candidates = [op for op in SYMBOLS if all(reference((op,), state) == reference((target_op,), state)
                                              for state in train_cases)]
    exact = len(candidates) == 1 and all(execute((candidates[0],), state) == reference((target_op,), state)
                                         for state in cases)
    return {"online": comparative, "reverse_decoder": extraction,
            "bounded_crystallisation": {"support": train_cases, "candidates": candidates,
                                       "verified": exact, "exhaustive_cases": len(cases),
                                       "trajectory_source": "known algorithm fixture, no learned policy graft"}} 


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    worker = subs.add_parser("disk-worker")
    worker.add_argument("bank")
    worker.add_argument("dll")
    worker.add_argument("bytes", type=int)
    worker.add_argument("slots", type=int)
    worker.add_argument("mode", choices=("bytes", "mmap"))
    probe = subs.add_parser("research")
    probe.add_argument("decoder")
    probe.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "disk-worker":
        print(json.dumps(disk_worker(args.bank, args.dll, args.bytes, args.slots, args.mode == "mmap")))
    else:
        result = experiments(Decoder.load(args.decoder))
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
