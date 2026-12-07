"""Compare threshold graph execution with an ordinary C99 interpreter on matched exact inputs."""
import argparse
import ctypes
from itertools import product
from pathlib import Path
import hashlib
import json
import statistics
from time import perf_counter
import numpy as np
from axiom.compiler import SYMBOLS, bits_of, compile_program, compile_primitive, from_bits
from axiom.runtime.graph import GraphRuntime, build_graph, graph_library_name


def trial(graph, conventional):
    groups = []
    repetitions = 30
    for depth in (1, 2, 4):
        if depth < 4:
            data = list(product(range(8), repeat=depth+1))
            programs = list(product(SYMBOLS, repeat=depth))
        else:
            rng = np.random.default_rng(691309)
            data = [tuple(int(x) for x in row) for row in rng.integers(0, 8, (512, depth+1))]
            programs = [tuple(SYMBOLS[int(i)] for i in row) for row in rng.integers(0, 4, (16, depth))]
        rows = np.asarray(data, dtype=np.int32)
        bits = bits_of(rows).reshape(len(rows), -1)
        expected_rows = {}
        for program in programs:
            output = np.empty(len(rows), dtype=np.int32)
            ops = np.array([SYMBOLS.index(op) for op in program], dtype=np.int32)
            # Compiled native program interpreter operates in one call per batch.
            if conventional.axiom_reference_batch(len(rows), depth, ops.ctypes.data,
                                                  rows.ctypes.data, output.ctypes.data):
                raise RuntimeError("ordinary native interpreter rejected valid operands")
            expected_rows[program] = (ops, output)
        latencies = {"native_graph": [], "native_software": [], "numpy_graph": []}
        case_counts = 0
        for program in programs:
            circ = compile_program(program)
            run_graph = graph.compile(circ)
            ops, expected = expected_rows[program]
            scratch = np.empty_like(expected)
            def software():
                status = conventional.axiom_reference_batch(len(rows), depth, ops.ctypes.data,
                                                            rows.ctypes.data, scratch.ctypes.data)
                if status:
                    raise RuntimeError("ordinary native interpreter failed")
            if not np.array_equal(from_bits(run_graph(bits)), expected):
                raise ValueError("native graph parity mismatch")
            case_counts += len(bits)
            for name, run in (("native_graph", lambda: run_graph(bits)),
                              ("native_software", software), ("numpy_graph", lambda: circ(bits))):
                start = perf_counter()
                for _ in range(repetitions):
                    run()
                elapsed = perf_counter() - start
                latencies[name].append(1e6 * elapsed / (repetitions * len(bits)))
        groups.append({"steps": depth, "cases": case_counts, "programs": len(programs),
                       "coverage": "exhaustive" if depth < 4 else "seeded sample",
                       "microseconds_per_case_by_timing_boundary":
                           {name: statistics.median(times) for name, times in latencies.items()}})
    primitive = compile_primitive("grid_reach", 3)
    masks = np.array(list(product((0, 1), repeat=9)))
    actual = graph.compile(primitive)(masks)
    if not np.array_equal(actual, primitive(masks, "boolean")):
        raise RuntimeError("native grid reachability failed")
    return {"parity": groups, "grid_masks": len(masks),
            "timing_scope": "Python dispatch, input validation, buffers and native/library computation; excludes integer-to-bit encoding for graph inputs"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    library = build_graph(args.cc, args.output / graph_library_name())
    runtime = ctypes.CDLL(str(library))
    runtime.axiom_reference_batch.argtypes = [ctypes.c_size_t, ctypes.c_size_t] + [ctypes.c_void_p] * 3
    runtime.axiom_reference_batch.restype = ctypes.c_int
    result = trial(GraphRuntime(library), runtime)
    result["runtime_bytes"] = library.stat().st_size
    result["runtime_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
    (args.output / "receipt.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
