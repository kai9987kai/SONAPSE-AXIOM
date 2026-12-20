"""Exact checks for the four-slot predictive memory argument. No neural inference."""
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import combinations, permutations, product
from math import gcd

P = tuple(permutations(range(4)))
MASKS = tuple(combinations(range(4), 2))
SIGN = tuple((-1)**sum(a > b for a, b in combinations(p, 2)) for p in P)


def require(condition):
    if not condition:
        raise ArithmeticError("observability invariant failed")


def packet_checks():
    edges = set()
    supports = set()
    hard = [0, 0]
    legal = tested = 0
    two_steps = 0
    for camera in product(range(4), repeat=4):
        words = [tuple(camera[k] for k in p) for p in P]
        for mask in MASKS:
            cases = defaultdict(list)
            for j, x in enumerate(words):
                cases[tuple(x[i] for i in mask)].append(j)
            tested += 16
            for group in cases.values():
                legal += 1
                require(sum(SIGN[j] for j in group) == 0)
                supports.add(tuple(group))
                scores = [Counter(words[j] for j in group if SIGN[j] == sign) for sign in (1, -1)]
                if len(set(camera)) < 4:
                    require(scores[0] == scores[1])
                hard[0] += max((scores[0]+scores[1]).values())
                hard[1] += sum(max(v.values()) for v in scores)
                if len(group) == 2:
                    edges.add(tuple(group))
                if len(set(camera)) == 4:
                    other = sorted(set(range(4))-set(mask))
                    require(len(group) == 2)
                    for j in group:
                        compatible = [k for k in group if all(P[k][i] == P[j][i] for i in other)]
                        require(compatible == [j])
                        two_steps += 1
    total = 256*6*24
    rates = [Fraction(v, total) for v in hard]
    require(rates[1]-rates[0] == Fraction(3, 64))
    adjacent = [[] for _ in P]
    for i, j in sorted(edges):
        require(SIGN[i]+SIGN[j] == 0 and sum(a != b for a, b in zip(P[i], P[j])) == 2)
        adjacent[i].append(j)
        adjacent[j].append(i)
    # A connected spanning tree of pair sums has one free root value.
    tree = []
    queue = deque([0])
    visited = {0}
    while queue:
        parent = queue.popleft()
        for j in adjacent[parent]:
            if j not in visited:
                visited.add(j)
                tree.append((parent, j))
                queue.append(j)
    require(len(tree) == 23 and len(edges) == 72)
    return {"packets": tested, "possible": legal, "distinct_supports": len(supports),
            "opposite_pairs": len(edges), "separating_two_step_tests": two_steps,
            "rank": len(tree), "tree": [list(v) for v in tree], "null_vector": list(SIGN),
            "correct": hard, "total": total, "blind_accuracy": str(rates[0]),
            "parity_accuracy": str(rates[1]), "gap": str(rates[1]-rates[0])}


def recover(tree, pair_sums):
    """Reconstruct from the 23 pair sums, using the parity minima constraint."""
    t = [0]*24
    for (i, j), value in zip(tree, pair_sums, strict=True):
        t[j] = value-t[i]
    a, b = (min(x for x, sign in zip(t, SIGN) if sign == wanted) for wanted in (1, -1))
    return [x+sign*Fraction(b-a, 2) for x, sign in zip(t, SIGN)]


def graph_checks(tree, deployed):
    """Build supports directly from row-major adjacency. Check all 65,536 graphs."""
    masks = [sum(1 << (4*i+p[i]) for i in range(4)) for p in P]
    groups = {tuple(int(g & m == m) for m in masks) for g in range(65536)}
    groups.remove((0,)*24)
    require(len(groups) == 7443)
    for row in groups:
        require(tuple(recover(tree, [row[i]+row[j] for i, j in tree])) == row)
    signatures = set()
    for w in deployed:
        v = tuple(int(x == max(w)) for x in w)
        require(v in groups)
        values = [w[i]+w[j] for i, j in tree]
        require(recover(tree, values) == w)
        signatures.add(tuple(Fraction(x, sum(w)) for x in values))
    require(len(signatures) == len(deployed) == 251)
    return {"graphs": 65536, "matching_supports_recovered": len(groups), "deployed_signatures": len(signatures)}


def transition(v):
    total = sum(v)
    return [276*x+total for x in v]


def pivots(cols):
    """Greedily find an independent subset of columns by rational elimination."""
    basis, kept = {}, []
    for idx, col in enumerate(cols):
        v = list(map(Fraction, col))
        for i in range(len(v)):
            if not v[i]:
                continue
            if i not in basis:
                basis[i] = [x/v[i] for x in v]
                kept.append(idx)
                break
            v = [x-v[i]*y for x, y in zip(v, basis[i])]
    return kept


def determinant(cols):
    """Independent fraction-free determinant on the chosen square minor."""
    m = [list(row) for row in zip(*cols, strict=True)]
    n = len(m)
    require(n == len(cols))
    sign, prev = 1, 1
    for j in range(n-1):
        if not m[j][j]:
            pivot = next((k for k in range(j+1, n) if m[k][j]), None)
            if pivot is None:
                return 0
            m[pivot], m[j] = m[j], m[pivot]
            sign = -sign
        for i in range(j+1, n):
            for k in range(j+1, n):
                value = m[i][k]*m[j][j]-m[i][j]*m[j][k]
                m[i][k], rem = divmod(value, prev)
                require(rem == 0)
            m[i][j] = 0
        prev = m[j][j]
    return sign*m[-1][-1]


def soft_checks(cfg):
    roles, rows = cfg["roles"], cfg["likelihoods"]
    require(cfg["hazard"] == [2, 25] and roles == [[0, 1], [2, 3]]*2)
    i, j = [P.index(tuple(x)) for x in cfg["tie_permutations"]]
    require((i, j) == (0, 1))
    # Column zero is the radial vector. Other columns are derivatives
    # with respect to 3 log odds for each visible measurement.
    cols = [[1]*24]
    rank, witness = [], []
    for t, ((r, s), values) in enumerate(zip(roles, rows, strict=True)):
        f, g = map(list, values)
        if t:
            cols = [transition(v) for v in cols]
        if t == 3:
            u = cols[0]
            num, den = u[j]*g[2], u[i]*g[3]
            unit = gcd(num, den)
            f = [f[0]*(den//unit), f[1]*(den//unit), num//unit, den//unit]
        require(min(f+g) > 0)
        witness.append([f, g])
        likelihood = [f[p[r]]*g[p[s]] for p in P]
        cols = [[x*y for x, y in zip(col, likelihood)] for col in cols]
        for role in (r, s):
            for digit in range(3):
                cols.append([x*int(p[role] == digit) for p, x in zip(P, cols[0])])
        rank.append(len(pivots(cols))-1)
    chosen = pivots(cols)
    minor = determinant([cols[k] for k in chosen])
    require(len(chosen) == 24 and chosen[0] == 0 and minor != 0)
    prediction = transition(cols[0])
    require(prediction[i] == prediction[j] and min(prediction) > 0)
    require([k for k, p in enumerate(P) if p[:2] == (0, 1)] == [i, j])
    return {"observed_slots": roles, "positive_weight_ratios": witness, "simplex_ranks": rank,
            "radial_and_derivative_columns": chosen, "signed_minor": str(minor),
            "predictive_integer_weights": prediction,
            "tie_probability_each": str(Fraction(prediction[i], sum(prediction)))}


def certificate(cfg, weights):
    hard = packet_checks()
    return {"hard": hard, "graph": graph_checks(hard["tree"], weights), "soft": soft_checks(cfg)}
