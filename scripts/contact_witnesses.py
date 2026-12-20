"""Check the actual recurrence behind each saved intervention with full state after the fact."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from environments import MOVES, neighbours, path
from environments.contact import run
from environments.courier import Courier
from experiments.evidence import write
from scripts.contact_report import ARMS, INPUT, RESULT
from scripts.loop_report import ROOT, digest, read, check, csv_bytes

OUT = ROOT/"reports/contact-witnesses-v1"


def inspect(board, word, tape):
    """Ignore each monitor's internals. Use coordinates, ordinary BFS and unbounded lists.

    Replay the original agent alone. Its actions are the common prefix of every
    contact-triggered intervention. Allow full state comparison here only.
    """
    n, p = board["side"], board["start"]
    track, walls = board["gate"], set(board["walls"])
    targets = [board["stations"][i] for i in word]+[board["depot"]]
    known, cargo, tokens = set(), 0, []
    states, events, triggered = [], defaultdict(list), {}
    by_state = {}
    repeat = pair = None
    for tick, action in enumerate(tape, 1):
        idx = (tick-1) % len(track)
        near = set(neighbours(p, n))
        discovered = (near & walls)-known
        known.update(discovered)
        goal = targets[cargo]
        state = (p, idx, frozenset(known), cargo)
        if state in by_state and not repeat:
            repeat = (by_state[state], tick)
            length = tick-repeat[0]
            check(tape[tick-1:] == tape[repeat[0]-1:len(tape)-length], "nonperiodic action suffix")
        by_state[state] = tick
        states.append(state)
        if discovered or action == 5:
            tokens.clear()
            events.clear()
        if action == 5:
            check(p == goal and cargo < 4, "wrong pickup")
            cargo += 1
            continue
        check(goal != p, "missed pickup")
        step = path(p, goal, n, known)[0]
        if track[idx] == step:
            key = p[1]*3 + p[0]-step[0]+1
            tokens.append(key)
            events[key].append(tick)
            if len(events[key]) == 3 and not pair:
                a, b, c = events[key]
                x, y = next((x, y) for x, y in ((a, b), (a, c), (b, c)) if states[x-1] == states[y-1])
                pair = (key, a, b, c, x, y)
            criteria = {
                "first": tokens.count(tokens[0]) >= 3,
                "streak": tokens[-3:] == [key]*3,
                "count": len(tokens) > 6*n,
                "hybrid": len(tokens) > 6*n or tokens[:3] == [tokens[0]]*3,
                "bank": len(events[key]) >= 3,
            }
            for name, matched in criteria.items():
                if matched:
                    check(pair is not None and repeat is not None, "switch before recurrence")
                    triggered.setdefault(name, tick)
            options = path(p, goal, n, known | {step})
            step = options[0] if options else p
        action_observed = 4 if step == p else MOVES.index((step[0]-p[0], step[1]-p[1]))
        check(action == action_observed, "disagreement with original controller")
        p = step
    return triggered, pair, repeat


def build():
    ref, summary = read(INPUT/"receipt.json"), read(RESULT/"receipt.json")
    check(digest(INPUT/"receipt.json") == summary["evidence"]["reports/contact-v1/receipt.json"], "manifest")
    verified, periods, cases, extended = Counter(), Counter(), [], []
    all_rows = 0
    for block in range(32):
        name = f"contact-{block:02d}.npz"
        check(digest(INPUT/name) == ref["shards"][name]["sha256"], name)
        with np.load(INPUT/name, allow_pickle=False) as arr:
            layouts, stats, tapes = arr["cases"], arr["metrics"], arr["tape"]
        all_rows += len(layouts)
        check(not stats[stats[:,0,0] == 1, 3:, 5].any(), "trigger on successful trip")
        for i in np.flatnonzero(stats[:, 0, 0] == 0).tolist():
            _, n, seed, *word, phase, length, _ = map(int, layouts[i])
            env = Courier(seed, n, 50)
            env.track = env.track[phase:]+env.track[:phase]
            check(length == len(env.track), "cycle length")
            num = block*1024+i+1
            original = bytes(tapes[i,0,:12*n])
            fired, proof, repeated = inspect(env.describe(), word, original)
            for j, key in enumerate(ARMS[3:], 3):
                trigger = fired.get(key, 0)
                check(trigger == stats[i,j,5], "mismatched switch")
                if trigger:
                    check(tapes[i,j,:trigger-1].tobytes() == original[:trigger-1], "different prefix")
                    verified[key] += 1
            if proof:
                periods[proof[5]-proof[4]] += 1
            cases.append(dict(mission=num, **dict(zip(("token", "a", "b", "c", "same_start", "same_end"),
                              proof or ("",)*6, strict=True)), first_recurrence=repeated[1] if repeated else "",
                              **{k:fired.get(k,"") for k in ARMS[3:]}))
            if not stats[i,-1,0]:
                detail = {"mission": num, "limit": n*12, "extended_limit": n*50,
                          "original_repeats_within_limit": bool(repeated), "bank_trigger": fired.get("bank")}
                for j in (0, 1, 2, 7):
                    m, tape = run(env, word, ARMS[j])
                    check(tape[:12*n] == tapes[i,j,:min(12*n,len(tape))].tobytes(), "extension prefix")
                    detail[ARMS[j]+"_finish"] = m[1] if m[0] else None
                extended.append(detail)
    primary = summary["deadlines"]["12"]
    check(len(cases) == all_rows-primary["local"]["successes"] and all_rows == 32768, "selection")
    check(all(verified[k] == primary[k]["triggers"] for k in ARMS[3:]), "missing interventions")
    table = csv_bytes(cases)
    source = ["scripts/contact_witnesses.py", "scripts/contact_report.py", "scripts/loop_report.py",
              "environments/__init__.py", "environments/courier.py", "environments/contact.py",
              "environments/loop.py", "axiom/memory/contacts.py", "axiom/compiler/loop.py"]
    return table, {"format":"axiom-contact-witnesses-v1", "verified":dict(verified),
                   "missions":all_rows, "original_misses":len(cases),
                   "original_misses_with_recurrence":sum(bool(d["first_recurrence"]) for d in cases),
                   "repeated_contact_lags":dict(sorted((str(k), v) for k,v in periods.items())),
                   "bank_misses_extended":extended, "summary_sha256":digest(RESULT/"receipt.json"),
                   "source_sha256":{k:digest(ROOT/k) for k in source}, "table_sha256":sha256(table).hexdigest(),
                   "scope":"Retrospective full-state audit on all original misses. First exact contact "
                   "triplicate in a stable epoch. Same-start and same-end are equal pre-action states. "
                   "Lags need not be minimal periods. Extended deadlines used only to diagnose bank misses."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    table, receipt = build()
    target = args.output/"witnesses.csv"
    if args.check:
        check(target.read_bytes() == table and read(args.output/"receipt.json") == receipt, "different witnesses")
    else:
        args.output.mkdir(exist_ok=False, parents=True)
        target.write_bytes(table)
        write(args.output/"receipt.json", receipt)
    print("Confirmed", receipt["verified"], "across", receipt["original_misses"], "original misses")
