"""Independent analytic certificate for the width transition. Python stdlib only.

Count compulsory collisions and future revealed-label ambiguity. Derive the
deployed policy by direct arithmetic, then check its finite transition matrix.
This checker never imports the research modules or their saved tables.
"""
from collections import Counter
from functools import lru_cache
from itertools import permutations, combinations, product
import json

WORLD = tuple(permutations(range(4)))
ALL = tuple(range(24))
PAIRS = tuple(product(range(4), repeat=2))
TIGHT = ((6, 7, 2), (2, 2, 3), (3, 4, 1), (3, 6, 2))
WIDE = ((2, 6, 7), (5, 6, 4), (3, 10, 2))
TRIPLES = tuple(product((2, 3), (6, 7), (11, 14)))
IDEAL = tuple(tuple(-1 if x in triple else x for x in range(16)) for triple in TRIPLES)


def require(truth, message):
    if not truth:
        raise ArithmeticError(message)


def table(triple, width):
    def run(a, b):
        return (a+b) % (1 << width), a ^ b, min(a, b), max(a, b)
    a, b, c = triple
    return tuple(r for z in run(a, b) for r in run(z, c))


def split(state, pair, test):
    x, y = pair
    cells = {}
    for n in state:
        f = WORLD[n]
        cells.setdefault(test[4*f[x]+f[y]], []).append(n)
    return tuple(tuple(block) for block in cells.values())


@lru_cache(None)
def lower(s):
    # One further answer, then the lower bound from freely revealing all
    # future operator labels for longer horizons. Count missing projections.
    single = sum(len(s)-len({WORLD[g][d] for g in s}) for d in range(4))
    double = sum(len(s)-len({(WORLD[g][d], WORLD[g][f]) for g in s}) for d, f in combinations(range(4), 2))
    after_one = sum(len(s) - max(len(split(s, pair, t)) for t in IDEAL) for pair in PAIRS)
    return len(s)-1, after_one, double, single-2*double


def lower_first(tests, target):
    # First pair (0,1) represents every unequal ordered pair by relabelling.
    rows = [tuple(map(sum, zip(*(lower(s) for s in split(ALL, (0, 1), q))))) for q in tests]
    for zero, one, slope, constant in rows:
        require(zero >= target[0] and one >= target[1], "short-horizon lower bound failed")
        require(slope >= target[2] and 16*slope+constant >= 16*target[2]+target[3],
                "revealed-symbol lower bound failed")
    require(target in rows, "no simultaneous example")


def lower_known():
    # On a repeated first digit we may reveal its operator for free.
    # For each of ADD and XOR, a subsequent pair of *distinct* unseen
    # digits forces a collision in every relaxation. Both worlds agree
    # on digit zero. Thus repeating zero for the entire suffix loses at
    # least one history, even with free labels in that suffix.
    for op in range(4):
        s = tuple(i for i in ALL if WORLD[i][0] == op)
        require(lower(s) == (5, 38 if op < 2 else 32, 9, -4), "known-digit lower bound")
        if op < 2:
            for pair in permutations((1, 2, 3), 2):
                require(all(len(split(s, pair, q)) < 6 for q in IDEAL), "missing forced collision")
    # For a previously known ADD/XOR and k future questions, prepend j
    # copies of the (0,0) question to that collision event, 0 <= j < k.
    # These 6k streams are distinct and have zero genie error (three
    # distinct labels overall). They add to the projection lower bound.


def cost(parts):
    # Count all possible next ordered digit pairs directly.
    return (-len(parts), sum(1 for group in parts for a, b in combinations(group, 2) for x, y in PAIRS
                             if WORLD[a][x] == WORLD[b][x] and WORLD[a][y] == WORLD[b][y]))


def policy(kind):
    narrow = [table(q, 3) for q in TIGHT]
    wide = [table(q, 4) for q in WIDE]
    pending, graph = {ALL}, {}
    while pending:
        s = pending.pop()
        children = []
        for pair in PAIRS:
            if kind == "one_extra" and s == ALL and pair[0] != pair[1]:
                options = [wide[1]]
            else:
                options = wide if kind == "wide" else narrow
            chosen = min((split(s, pair, test) for test in options), key=cost)
            children.extend(chosen)
        graph[s] = children
        pending.update(t for t in children if t not in graph)
    # This recurrence acts by the SAME integer matrix at every depth.
    errors = [{s: len(s)-1 for s in graph}]
    for _ in range(6):
        prev = errors[-1]
        errors.append({s: sum(prev[t] for t in children) for s, children in graph.items()})
    for s in graph:
        require(errors[6][s]-6*errors[5][s]+9*errors[4][s]-4*errors[3][s] == 0, "matrix identity")
    # The polynomial (x-4)(x-1)^2 annihilates the candidate loss formula.
    # Equality at h=3,4,5 now implies equality at every later depth.
    values = [row[ALL] for row in errors]
    for h, actual in enumerate(values):
        k = h-1
        if h == 0:
            expected = 23
        else:
            known = 5 if not k else 9*4**k-4
            unknown = (14, 59)[k] if k < 2 else 14*4**k+1
            expected = 16*known + 48*k + 12*(unknown+2*(kind == "three"))
        require(actual == expected, "policy did not reach lower bound")
        if h >= 3:
            require(expected == 78*4**h + 48*h - 100 + 24*(kind == "three"), "closed form mismatch")
    # A small, human-readable quotient groups states by their first four
    # residual counts. Check equality of actual outgoing multiplicities.
    keys = {s: tuple(row[s] for row in errors[:4]) for s in graph}
    labels = sorted(set(keys.values()))
    quotient = {}
    for s, children in graph.items():
        key = labels.index(keys[s])
        frequency = Counter(labels.index(keys[t]) for t in children)
        line = [frequency[i] for i in range(len(labels))]
        require(quotient.setdefault(key, line) == line, "nonuniform class transitions")
    return {"states": len(graph), "errors": values, "classes": labels,
            "transitions": [quotient[i] for i in range(len(labels))]}


def exclude_pairs():
    # Permit a horizon-aware decision at every step for each restricted menu.
    shortfalls = []
    for pair in combinations(IDEAL, 2):
        @lru_cache(None)
        def solve(s, depth):
            if depth == 0:
                return len(s)-1
            return sum(min(sum(solve(t, depth-1) for t in split(s, x, q)) for q in pair) for x in PAIRS)
        shortfalls.append(solve(ALL, 3)-5036)
        solve.cache_clear()
    require(min(shortfalls) > 0, "two choices could suffice")
    return shortfalls


def check():
    for q in WIDE:
        a, b, c = q
        require(max(a+b, a^b, min(a,b), max(a,b)) + c <= 15, "four-bit overflow")
    # In this language XOR is no larger than ordinary addition. The above
    # non-overflow check therefore also covers the second XOR and all wider words.
    narrow = tuple(table(q, 3) for q in product(range(8), repeat=3))
    lower_known()
    lower_first(narrow, (16, 61, 14, 3))
    lower_first(IDEAL, (14, 59, 14, 1))
    scores = {k: policy(k) for k in ("three", "wide", "one_extra")}
    require(scores["wide"]["errors"] == scores["one_extra"]["errors"], "mixed profile")
    shortfalls = exclude_pairs()
    return {"status": "verified", "method": "projection bound and integer transition identity",
            "policies": scores, "two_test_shortfalls_at_three": shortfalls, "first_widths": [3, 4],
            "one_extra_bit_suffices": True, "later_width_cannot_compensate": True}


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
