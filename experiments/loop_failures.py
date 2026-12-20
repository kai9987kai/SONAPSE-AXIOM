"""Exploratory diagnosis of every original long-deadline miss after the six-move intervention."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from environments.courier import Courier
from environments.loop import run
from experiments.evidence import read, write
from scripts.loop_report import PRIMARY, ROOT, load, digest


def recurrence(history, period):
    """Audit with privileged simulator phase after decisions are fixed.

    Use the wall count in a single trace. Equality suffices within one
    trajectory because the known set can only grow, never shrink.
    """
    seen = {}
    for row in history:
        key = row["after"], row["cargo"], row["known"], row["tick"] % period
        if key in seen:
            return seen[key], row["tick"]-seen[key]
        seen[key] = row["tick"]
    return None, None


def build():
    rows, metrics, actions = load(PRIMARY, "fresh")
    failures = np.flatnonzero(metrics[:, 1, 0] == 0)
    result, types = [], Counter()
    for i in failures:
        _, side, seed, *word = map(int, rows[i])
        env = Courier(seed, side, 50)
        old, _, original, history = run(env, word, "local", trace=True)
        start, period = recurrence(history, len(env.track))
        guarded, trigger, changed = run(env, word, "six")
        wait = run(env, word, "wait")[0]
        for j, tape in enumerate((original, changed)):
            if tape[:12*side] != actions[i, j, :12*side].tobytes():
                raise ArithmeticError("different short trajectory")
        if period:
            if old[0]:
                raise ArithmeticError("nominal recurrence reached the end")
            witness = list(original[start:start+period])
            if any(k != witness[j % period] for j, k in enumerate(original[start:])):
                raise ArithmeticError("nonperiodic suffix")
        else:
            witness = []
        if trigger and trigger <= 12*side:
            kind = "late_after_intervention" if guarded[0] else "unresolved_after_intervention"
        elif period:
            kind = "other_cycle_"+str(period)
        else:
            kind = "late_without_cycle" if old[0] else "unresolved"
        types[kind] += 1
        result.append({"mission": int(i+1), "side": side, "seed": seed, "word": word, "limit": 12*side,
                       "gate_period": len(env.track), "from_tick": start, "period": period,
                       "cycle_directions": witness, "classification": kind, "trigger_extended": trigger,
                       "extended_completions": {name: case[1] if case[0] else None for name, case in
                                                [("original", old), ("six", guarded), ("wait", wait)]}})
    return {"protocol": "loop-retrospective-v1", "source_sha256": digest(Path(__file__)),
            "data_sha256": digest(PRIMARY/"receipt.json"), "counts": dict(types),
            "rows": result, "scope": "After inspecting primary outcomes. Gate phase used only for diagnosis. "
                "Original prefixes replayed. Limit extended from 12 to 50 times side. Missing values reflect "
                "noncompletion within the extended budget. No change to the original endpoints."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT/"reports/loop-diagnosis.json")
    args = p.parse_args()
    record = build()
    if args.check:
        if read(args.output) != record:
            raise ArithmeticError("retrospective replay differs")
    else:
        write(args.output, record)
    print("Retrospective diagnosis", record["counts"])
