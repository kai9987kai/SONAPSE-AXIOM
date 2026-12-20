"""Detect a restricted navigation loop with a 22-state transducer.

The interface depends on movement history and newly discovered walls only.
A proof of the interpretation of this event is in research/LOOP_PROOF.md.
"""
from functools import lru_cache

from axiom.compiler import Builder

EMPTY, LATCH = 0, 24
STATES = (EMPTY, *range(4, 24), LATCH)


def transition(state, direction, discovery=False, *, span=6):
    """One monitor step. Movement order is south, east, north, west. None breaks a run.

    Codes 4*k+d represent a run of k movements ending in direction d.
    A reset on discovery precedes the current action. The latch persists.
    The four-action control is available for comparisons only.
    """
    if (type(state) is not int or type(span) is not int or span not in (4, 6) or
            (state not in (EMPTY, LATCH) and not 4 <= state < 4*span)):
        raise ValueError("invalid monitor state or span")
    if type(discovery) is not bool or (direction is not None and
            (type(direction) is not int or not 0 <= direction < 4)):
        raise ValueError("expected a wall-discovery flag and a direction or None")
    if state == LATCH:
        return LATCH
    if direction is None:
        return EMPTY
    count, last = divmod(state, 4)
    length = count+1 if not discovery and last == direction ^ 2 else 1
    return LATCH if length == span else length*4 + direction


@lru_cache(maxsize=1)
def compile_loop():
    """Lower the six-action monitor to a recurrent Boolean / threshold transition.

    Bits 0..4 encode incoming state. 5..6 encode the direction, 7 is move,
    8 says a wall was discovered. Emit five state bits and a validity bit.
    Invalid incoming states always emit six zero bits. Direction bits are
    ignored on a non-movement. A true latch is cleared only at mission reset.
    """
    b = Builder(9)
    d0, d1, move, discovery = 5, 6, 7, 8
    def inv(x):
        return b.gate("not", x)

    def both(x, y):
        return b.gate("and", x, y)

    def either(x, y):
        return b.gate("or", x, y)

    previous_direction = either(0, 1)
    empty_count = inv(either(2, either(3, 4)))
    high = both(3, 4)
    # Count 7 is invalid. For counts 0 and 6 the only canonical direction is zero.
    invalid = either(both(high, 2), both(either(empty_count, high), previous_direction))
    valid = inv(invalid)
    reverse = both(inv(b.xor(0, d0)), b.xor(1, d1))
    extend = both(reverse, inv(discovery))
    # Increment the three-bit count, or take 1 if the sequence was broken.
    low = inv(both(extend, 2))
    mid = both(extend, b.xor(2, 3))
    top = both(extend, b.xor(both(2, 3), 4))
    latch = both(valid, either(high, both(move, both(mid, top))))
    ordinary = both(both(move, valid), inv(latch))
    bits = [both(ordinary, x) for x in (d0, d1, low)]
    bits += [either(latch, both(ordinary, x)) for x in (mid, top)]
    return b.build("six alternating steps on one edge with stable wall memory", bits+[valid], 5)
