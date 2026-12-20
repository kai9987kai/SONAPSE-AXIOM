"""AXN1 interchange for a simulator board, distinct from sensor input and requested order."""
from environments.contact import ARMS, run
from environments.courier import Courier

SYMBOLS = b"SENW.P"


def word(value):
    if type(value) is not int or not 0 <= value <= 255:
        raise ValueError("order must fit in one byte")
    return tuple((value >> i) & 3 for i in (6, 4, 2, 0))


def encode(board):
    """Serialise a Courier. No itinerary, identity labels or feedback enter AXN1."""
    if not isinstance(board, Courier):
        raise TypeError("expected a courier board")
    d = board.describe()
    n = d["side"]
    def cell(point):
        return n*point[1]+point[0]
    stops = list(map(cell, (d["start"], d["depot"], *d["stations"])))
    column, rows = d["gate"][0][0], [p[1] for p in d["gate"]]
    low, high = min(rows), max(rows)
    if high <= low:
        raise ValueError("no gate motion")
    period = 2*(high-low)
    # An upstroke starts after the bottom of the segment.
    phase = rows[0]-low if rows[1]>rows[0] else period-(rows[0]-low)
    cycle = [(column,low+min(k, period-k)) for k in range(period)]
    if phase >= period or cycle[phase:]+cycle[:phase] != d["gate"]:
        raise ValueError("expected a single vertical gate without pauses")
    factor, extra = divmod(d["limit"], n)
    mask = ["0"]*(n*n)
    for p in d["walls"]:
        mask[cell(p)] = "1"
    if (extra or not 1 <= factor <= 50 or len(stops)!=6 or len(set(stops))!=6 or
            any(mask[p] != "0" for p in stops+list(map(cell,cycle)))):
        raise ValueError("incompatible board")
    parts = ["AXN1", n, factor, *stops, column, low, high, phase, "".join(mask)]
    return (" ".join(map(str, parts))+"\n").encode("ascii")


def output(arm, value, metrics, actions):
    """Canonical output for direct comparison with the separate C99 planner."""
    if arm not in ARMS or len(metrics)!=8 or len(actions)!=metrics[1]:
        raise ValueError("invalid route summary")
    return (" ".join(map(str, (arm, value, *metrics)))+" ").encode("ascii")+bytes(
        SYMBOLS[j] for j in actions)+b"\n"


def simulate(env, value, policy="all"):
    """Return all actions, including missions on incorrect predictions."""
    order = word(value)
    lines, stats = [], []
    for arm in ARMS if policy == "all" else (policy,):
        measurements, actions = run(env, order, arm)
        lines.append(output(arm, value, measurements, actions))
        stats.append(measurements)
    return b"".join(lines), stats
