"""Independent pure-Python proof checker. No project imports or numerical libraries.

Rebuild the arithmetic from the contract. Quotient by renaming visual symbols,
derive the unrestricted optimum, check the all-horizon identity and separately
verify the four choices and the exclusion of every menu of size three or less.
"""
import argparse
from functools import lru_cache
from itertools import combinations, permutations, product
import json
from pathlib import Path
from time import perf_counter

WORDS = tuple(product(range(8), repeat=3))
MAPPINGS = tuple(permutations(range(4)))
ALL = tuple(range(24))
DIGITS = tuple(product(range(4), repeat=2))
CANDIDATE = ((6, 7, 2), (2, 2, 3), (3, 4, 1), (3, 6, 2))
CHOSEN = tuple(WORDS.index(q) for q in CANDIDATE)
RENAME = tuple(tuple(MAPPINGS.index(tuple(m[d] for d in g)) for m in MAPPINGS) for g in MAPPINGS)


def require(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def execute(a, b):
    return ((a+b) % 8, a ^ b, min(a, b), max(a, b))


def outcomes(x):
    a, b, c = x
    return tuple(z for value in execute(a, b) for z in execute(value, c))


TABLE = tuple(outcomes(x) for x in WORDS)
REPLIES = tuple(tuple(tuple(t[4*m[i]+m[j]] for m in MAPPINGS) for t in TABLE) for i, j in DIGITS)


@lru_cache(None)
def orbit(state):
    # Digit names are exchangeable and the next pair is uniform.
    return min(tuple(sorted(p[w] for w in state)) for p in RENAME)


def split(state, pair, q):
    cells = {}
    mapping = REPLIES[pair][q]
    for w in state:
        cells.setdefault(mapping[w], []).append(w)
    return tuple(sorted(tuple(block) for block in cells.values()))


def indistinguishable(parts):
    # Record every unordered pair of worlds giving the same response.
    return sum(1 << (24*i+j) for cell in parts for i, j in combinations(cell, 2))


def choices(state, pair):
    """Inspect all 512 options. A strict subset of collisions gives a refinement."""
    raw = {split(state, pair, q) for q in range(512)}
    signatures = sorted((indistinguishable(p), p) for p in raw)
    kept = []
    for bits, cells in signatures:
        # Every subset is numerically <= the superset.
        if any(x & bits == x for x in kept):
            continue
        kept.append(bits)
        yield tuple(orbit(t) for t in cells)


def collect():
    pending, graph = {ALL}, {}
    while pending:
        state = pending.pop()
        graph[state] = [tuple(choices(state, j)) for j in range(16)]
        pending.update(t for actions in graph[state] for p in actions for t in p if t not in graph)
    return graph


def advance(v):
    a, b, c = v
    return 4*a, b, c+b


def total(values):
    return tuple(map(sum, zip(*values)))


def dominates(candidate, alternative):
    # 4**k is convex. The first nondecreasing step locates the global minimum.
    u, v, w = (x-y for x, y in zip(alternative, candidate))
    if u < 0 or (u == 0 and v < 0):
        return False
    power, line = u, w
    while 3*power < -v:
        power *= 4
        line += v
    return power+line >= 0


def derive(graph):
    # Start from residual mistakes at zero queries. Work exclusively in integers.
    errors = [{s: len(s)-1 for s in graph}]
    for _ in range(5):
        previous = errors[-1]
        errors.append({s: sum(min(sum(previous[u] for u in branch) for branch in options)
                              for options in pairs) for s, pairs in graph.items()})
    coeff = {}
    for s in graph:
        d, e, f = [r[s] for r in errors[3:]]
        a = d-2*e+f
        coeff[s] = a, 9*(e-d)-3*a, 9*d-a
    for s, pairs in graph.items():
        certificate = []
        for options in pairs:
            vectors = [total(coeff[t] for t in choice) for choice in options]
            candidate = min(vectors)
            require(all(dominates(candidate, x) for x in vectors), "value crossing")
            certificate.append(candidate)
        require(total(certificate) == advance(coeff[s]), "unrestricted recurrence")
    require(coeff[ALL] == (44928, 432, 612), "root formula")
    return errors, coeff


def policy(s, j):
    def cost(parts):
        # Explicitly count future pairs on which two remaining maps agree.
        agreement = sum(1 for block in parts for i, k in combinations(block, 2)
                        for a, b in DIGITS if MAPPINGS[i][a] == MAPPINGS[k][a]
                        and MAPPINGS[i][b] == MAPPINGS[k][b])
        return -len(parts), agreement

    return min((split(s, j, q) for q in CHOSEN), key=cost)


def validate_policy(errors, coeff):
    pending, seen = {ALL}, set()
    while pending:
        s = pending.pop()
        seen.add(s)
        children = [child for j in range(16) for child in policy(s, j)]
        pending.update(child for child in children if child not in seen)
        for h in (1, 2, 3):
            require(sum(errors[h-1][orbit(t)] for t in children) == errors[h][orbit(s)], "base failed")
        require(total(coeff[orbit(t)] for t in children) == advance(coeff[orbit(s)]), "policy recurrence")
    return len(seen)


def bound(graph, errors):
    def optimizers(state, j, depths):
        # Values for renamed states are available. At maximum cardinality,
        # no strictly finer partition exists. The successors are in the graph.
        actions = list(choices(state, j))
        targets = [min(sum(errors[h][t] for t in p) for p in actions) for h in range(depths)]
        result = {}
        for q in range(512):
            groups = split(state, j, q)
            if len(state)-len(groups) != targets[0]:
                continue
            require(all(orbit(t) in graph for t in groups), "unrepresented child")
            if all(sum(errors[h][orbit(t)] for t in groups) == targets[h] for h in range(1, depths)):
                result[q] = groups
        return result

    first = [optimizers(ALL, j, 3) for j in (0, 1)]
    required = [set(x) for x in first]
    for choices_at_root in first:
        partitions = set(choices_at_root.values())
        require(len(partitions) == 1, "root has multiple response partitions")
        for s in next(iter(partitions)):
            for j in range(16):
                required.append(set(optimizers(s, j, 2)))
    require(all(set(CHOSEN) & r for r in required), "candidate misses a necessary decision")
    # A smaller menu must contain an optimal action for the distinct-digit root.
    # Brute force any two additional actions, including redundant ones.
    cover = [sum(1 << i for i, r in enumerate(required) if q in r) for q in range(512)]
    full = (1 << len(required))-1
    count = 0
    for a in first[1]:
        for b, c in combinations(range(512), 2):
            require((cover[a] | cover[b] | cover[c]) != full, "possible three-probe rival")
            count += 1
    return count


def check():
    graph = collect()
    errors, coeff = derive(graph)
    n = validate_policy(errors, coeff)
    count = bound(graph, errors)
    return {"independent_verifier": "standard library, ordinary arithmetic, canonical digit orbits",
            "status": "verified", "state_orbits": len(graph), "policy_states": n,
            "cover_checks": count, "minimum_menu": 4, "root_errors_0_to_5": [v[ALL] for v in errors],
            "all_horizon_root_coefficients": list(coeff[ALL])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    result = check()
    result["seconds"] = perf_counter()-start
    print(json.dumps(result), flush=True)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
