"""Optional motion policies for exogenous, locally observed courier missions."""
from operator import index

from axiom.compiler.loop import LATCH, transition
from environments.courier import advance, location

ARMS = ("local", "six", "four", "wait")


def choose(position, goal, remembered, visible_gate, side, fallback):
    """Select a legal neighbour or wait. No access to unseen walls or future phases."""
    blocked = remembered if fallback else remembered | visible_gate
    candidate = advance(position, goal, blocked, side)
    return position if candidate & visible_gate else candidate


def run(env, itinerary, arm="six", *, trace=False):
    """Evaluate one proposed itinerary on the original simulator's geometry.

    Returns the six Courier.run measurements, the one-based trigger tick
    (0 if no trigger), and the direction tape. South/east/north/west are
    0..3, waiting is 4, collection is 5. Optionally add the visible trace.
    """
    word = tuple(index(k) for k in itinerary)
    if arm not in ARMS or len(word) != 4 or min(word) < 0 or max(word) > 3:
        raise ValueError("unknown controller or itinerary")
    side, position, known = env.side, env.start, 0
    directions = {side: 0, 1: 1, -side: 2, -1: 3}
    cargo = movement = state = trigger = 0
    span = 6 if arm == "six" else 4
    monitor = arm in ("six", "four")
    tape, history = bytearray(), []
    complete = False
    for tick in range(1, env.limit+1):
        old = position
        visible = sum(env.near[position])
        discovered = env.walls & visible & ~known
        known |= discovered
        observed_gate = env.track[(tick-1) % len(env.track)] & visible
        target = env.stations[word[cargo]] if cargo < 4 else env.depot
        incoming = state
        fallback = state == LATCH or arm == "wait"
        if cargo < 4 and position == target:
            cargo += 1
            action = 5
        else:
            position = choose(position, target, known, observed_gate, side, fallback)
            if old == position:
                action = 4
            else:
                if not position & visible or position & (known | observed_gate):
                    raise ArithmeticError("invalid entry")
                action = directions[position.bit_length()-old.bit_length()]
                movement += 1
        tape.append(action)
        if monitor and state != LATCH:
            state = transition(state, action if action < 4 else None, bool(discovered), span=span)
            if state == LATCH:
                trigger = tick
        if trace:
            history.append({"tick": tick, "action": action, "before": location(old, side),
                            "after": location(position, side), "target": location(target, side),
                            "cargo": cargo, "known": known.bit_count(),
                            "wall_change": bool(discovered), "incoming": incoming, "outgoing": state,
                            "gate_seen": location(observed_gate, side) if observed_gate else None,
                            "fallback": fallback})
        complete = cargo == 4 and position == env.depot
        if complete:
            break
    places = (0, *(i+1 for i in word), 5)
    shortest = sum(env.distances[i][j] for i, j in zip(places, places[1:]))
    if complete and (movement < shortest or tick < shortest+4):
        raise ArithmeticError("violated static lower bound")
    result = ((int(complete), tick, movement, shortest, cargo, known.bit_count()), trigger, bytes(tape))
    return (*result, history) if trace else result
