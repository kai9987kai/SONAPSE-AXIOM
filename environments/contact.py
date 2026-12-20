"""Simulate blocked-step policies on the original locally sensed terrain."""
from operator import index

from axiom.memory.contacts import Contacts, MODES, token
from environments.courier import advance, location
from environments.loop import run as previous

ARMS = ("local", "six", "wait", *MODES)
FIELDS = ("returned", "ticks", "moves", "cargo", "walls", "trigger", "searches", "senses")


def run(env, itinerary, arm, *, trace=False):
    """Return terminal metrics, action sequence and optional explanatory contact trace.

    Senses counts ticks with a visible adjacent gate. Searches counts planner calls.
    The six-movement control triggers after its tick, the contact policies before
    executing theirs. Wait never needs a trigger.
    """
    if arm in ARMS[:3]:
        entry = previous(env, itinerary, arm, trace=True)
        info, at, tape, steps = entry
        row = (*info[:3], *info[4:], at, info[1]-info[4], sum(s["gate_seen"] is not None for s in steps))
        return (row, tape, steps) if trace else (row, tape)
    word = tuple(index(i) for i in itinerary)
    if len(word) != 4 or min(word) < 0 or max(word) > 3:
        raise ValueError("four station labels required")
    n, p = env.side, env.start
    tracker = Contacts(arm, n)
    known = cargo = trigger = movements = searches = senses = 0
    directions = {n: 0, 1: 1, -n: 2, -1: 3}
    tape, history = bytearray(), []
    for t in range(env.limit):
        prior = p
        visible = sum(env.near[p])
        new = env.walls & visible & ~known
        known |= new
        seen = env.track[t % len(env.track)] & visible
        senses += bool(seen)
        target = env.stations[word[cargo]] if cargo < 4 else env.depot
        event = None
        if trace:
            before = tracker.snapshot()
        if cargo < 4 and p == target:
            action = 5
            cargo += 1
            tracker.observe(reset=True)
        else:
            preferred = advance(p, target, known, n)
            searches += 1
            # An unaffected static shortest step is still the first shortest
            # step when a different neighbour is temporarily unavailable.
            if preferred == seen:
                x, y = location(p, n)
                event = token(n, y, x-location(seen, n)[0])
            triggered = tracker.observe(event, reset=bool(new))
            if triggered and not trigger:
                trigger = t+1
            if event is not None:
                if not triggered:
                    p = advance(p, target, known | seen, n)
                    searches += 1
            else:
                p = preferred
            if prior == p:
                action = 4
            else:
                if not p & visible or p & (known | seen):
                    raise ArithmeticError("invalid movement")
                action = directions[p.bit_length()-prior.bit_length()]
                movements += 1
        tape.append(action)
        if trace:
            history.append({"tick": t+1, "before": location(prior, n), "after": location(p, n),
                            "action": action, "cargo": cargo, "known": known.bit_count(),
                            "gate_seen": location(seen, n) if seen else None, "target": location(target, n),
                            "wall_change": bool(new), "token": event, "active": tracker.active,
                            "incoming": before.hex(), "outgoing": tracker.snapshot().hex()})
        finished = cargo == 4 and p == env.depot
        if finished:
            break
    result = (int(finished), t+1, movements, cargo, known.bit_count(), trigger, searches, senses)
    return (result, bytes(tape), history) if trace else (result, bytes(tape))
