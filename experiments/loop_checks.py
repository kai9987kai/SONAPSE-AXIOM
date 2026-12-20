"""Exhaustive monitor equivalence, clock checks and comparisons of CPU cost."""
from hashlib import sha256
import json
from time import perf_counter_ns
import numpy as np

from axiom.compiler import bits_of, from_bits
from axiom.compiler.loop import EMPTY, LATCH, STATES, transition, compile_loop
from experiments.loop_native import U16


def require(condition, description):
    if not condition:
        raise ArithmeticError(description)


def transition_table():
    """Derive each row by appending to a concrete move history and scanning suffixes."""
    out = []
    for event in range(512):
        state, direction = event & 31, (event >> 5) & 3
        if state not in STATES:
            out.append(0)
        elif state == LATCH:
            out.append(32+LATCH)
        elif not event & 128:
            out.append(32)
        else:
            last = state % 4
            prefix = [last ^ (2*(i % 2)) for i in reversed(range(state//4))]
            path = ([] if event & 256 else prefix)+[direction]
            for length in reversed(range(1, len(path)+1)):
                if all(abs(x-y) == 2 for x, y in zip(path[-length:], path[len(path)-length+1:])):
                    break
            out.append(32 + (LATCH if length == 6 else length*4+direction))
    return np.array(out, dtype=np.uint8)


def scalar(event):
    state = event & 31
    if state not in STATES:
        return 0
    return 32 + transition(state, (event >> 5) & 3 if event & 128 else None, bool(event & 256))


def minimality():
    """Reachability and pairwise language distinguishability by partition refinement."""
    events = [(d, fresh) for d in (0, 1, 2, 3, None) for fresh in (False, True)]
    table = {q: tuple(transition(q, *event) for event in events) for q in STATES}
    seen = {EMPTY}
    while True:
        new = seen | {s for q in seen for s in table[q]}
        if new == seen:
            break
        seen = new
    require(seen == set(STATES), "unreachable state")
    parts = {q: int(q == LATCH) for q in STATES}
    steps = [2]
    while True:
        labels = {}
        parts = {q: labels.setdefault((parts[q], *(parts[s] for s in table[q])), len(labels)) for q in STATES}
        if len(labels) == steps[-1]:
            break
        steps.append(len(labels))
    require(steps[-1] == 22, "equivalent states")
    return steps


def clocks():
    counts = [0, 0, 0]
    for size in range(2, 21):
        track = [*range(size), *range(size-2, 0, -1)]
        period = len(track)
        for j in range(period):
            for d in range(1, 241):
                counts[0] += 1
                if track[j] == track[(j+d)%period] == track[(j+2*d)%period]:
                    counts[1] += 1
                    require(2*d % period == 0, "phase recurrence")
                    if d == 2:
                        counts[2] += 1
    return dict(zip(("instances", "equal_triples", "stride_two_equal_triples"), counts))


def audit(lib=None):
    graph = compile_loop()
    expected = transition_table()
    encoded = bits_of(np.arange(512), 9)
    python = [scalar(x) for x in range(512)]
    require(np.array_equal(python, expected), "scalar table")
    if lib is not None:
        require(np.array_equal([lib.update(x) for x in range(512)], expected), "C99 table")
    scores = {}
    for mode in ("boolean", "int8", "threshold", "soft"):
        result = graph(encoded, mode=mode)
        got = from_bits(result >= .5)
        scores[mode] = int(np.count_nonzero(got != expected))
        if mode != "soft":
            require(scores[mode] == 0, mode)
    info = graph.describe()
    payload = json.dumps(info, sort_keys=True, separators=(",", ":")).encode()
    return {"encoding_cases": len(expected), "valid_cases": int((expected >= 32).sum()),
            "partition_sizes": minimality(), "clock": clocks(), "mismatches": scores,
            "transition_table_sha256": sha256(expected.tobytes()).hexdigest(),
            "graph": {k: info[k] for k in ("gates", "depth", "connections", "precision", "inputs")},
            "graph_json_bytes": len(payload), "graph_json_sha256": sha256(payload).hexdigest()}


def smoke(lib=None):
    print(audit(lib))
    if lib is not None:
        print(lib.build)


def cost(lib):
    """Independent updates with the same validity mix. Timings exclude input preparation."""
    graph = compile_loop()
    events = list(range(512))*32
    inp = bits_of(np.array(events), 9)
    packed = (U16*len(events))(*events)
    table = transition_table().tobytes()
    expected = sum(table)*32
    methods = {
        "Python": lambda: sum(map(scalar, events)),
        "Python_LUT": lambda: sum(table[x] for x in events),
        "NumPy_I8_circuit": lambda: int(from_bits(graph(inp)).sum()),
    }
    reps = {m: 1 for m in methods}
    if lib is not None:
        methods["C99"] = lambda: lib.batch(packed, len(events), 64)
        reps["C99"] = 64
    names = list(methods)
    result = {m: [] for m in names}
    for i in range(-1, 12):
        offset = i % len(names)
        for name in names[offset:]+names[:offset]:
            start = perf_counter_ns()
            checksum = methods[name]()
            elapsed = perf_counter_ns()-start
            require(checksum == expected*reps[name], name+" timing checksum")
            if i >= 0:
                result[name].append(elapsed/(reps[name]*len(events)))
    return {"inputs": len(events), "repeats_within_sample": reps, "ns_per_update": result,
            "note": "Pre-encoded independent updates, including output reduction. The live policy updates serially."}
