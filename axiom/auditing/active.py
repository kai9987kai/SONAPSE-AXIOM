"""Exact all-horizon evaluation of calibration policies on a noiseless permutation task.

Integer Bellman recurrence. Restriction to maximal refinements is lossless because
a policy can merge replies and reproduce every subsequent action of a coarser one.
"""
from functools import lru_cache
from itertools import product
from math import comb
from time import perf_counter
import numpy as np

from axiom.compiler.active import IDS, PROBES, menu, rank
from axiom.compiler.probes import catalogue
from axiom.router.mapping import MAPS

ROOT = (1 << 24) - 1
PAIRS = tuple(product(range(4), repeat=2))


def _refines(left, right):
    return all(any((a & b) == a for b in right) for a in left)


def _maximal(partitions):
    kept = []
    unique = set(partitions)
    for candidate in sorted(unique, key=lambda p: (-len(p), p)):
        if not any(_refines(finer, candidate) for finer in kept):
            kept.append(candidate)
    return tuple(kept)


def _intersect(worlds, parts):
    return tuple(sorted(m & worlds for m in parts if m & worlds))


def _indices(mask):
    return [k for k in range(mask.bit_length()) if mask & (1 << k)]


def _partitions():
    # Q[digit pair][operand triple] is a partition of the 24 mappings into answer cells.
    groupings = []
    for a, b in PAIRS:
        y = catalogue().answers[:, 4*MAPS[:, a] + MAPS[:, b]]
        groups = (y[:, None, :] == np.arange(8)[None, :, None]) @ (1 << np.arange(24))
        groupings.append([tuple(sorted(int(k) for k in row if k)) for row in groups])
    return groupings


def _min_cover(constraints, upper):
    """A hitting set, branching over every choice in a smallest remaining constraint."""
    ordered = sorted(set(constraints), key=lambda x: (x.bit_count(), x))
    essential = []
    for mask in ordered:
        if not mask:
            raise ValueError("no common maximiser")
        if not any((i & mask) == i for i in essential):
            essential.append(mask)

    @lru_cache(None)
    def search(remaining, budget):
        if not remaining:
            return ()
        if not budget:
            return None
        for i in _indices(remaining[0]):
            residual = tuple(m for m in remaining if not m & (1 << i))
            answer = search(residual, budget-1)
            if answer is not None:
                return (i, *answer)
        return None

    for k in range(1, upper+1):
        witness = search(tuple(essential), k)
        if witness is not None:
            return {"minimum": k, "necessary_conditions": len(essential), "cover_example": list(witness),
                    "conditions": [_indices(mask) for mask in essential]}
    raise ValueError("no menu meeting the claimed upper bound")


def _lower_bound(raw, values, options):
    """Necessary root and second-step probe sets for a horizon-independent policy.

    Horizons 1–3 require the same first decision to be optimal for 1, 2 and 3.
    For every positive-probability reply, step two must then be optimal at both
    remaining horizons 1 and 2. A single representative of each root pair type
    suffices for a lower bound on a global menu. Check root partition uniqueness.
    """
    constraints, children, roots = [], set(), []
    for j in (0, 1):
        optimum = [max(sum(v[t] for t in p) for p in options(ROOT, j)) for v in values[:3]]
        candidates = [k for k, p in enumerate(raw[j]) if len(p) == optimum[0] and
                      all(sum(v[t] for t in p) == best for v, best in zip(values[:3], optimum))]
        unique = {raw[j][k] for k in candidates}
        if len(unique) != 1:
            raise ValueError("root partition is ambiguous")
        children.update(next(iter(unique)))
        constraints.append(sum(1 << k for k in candidates))
        roots.append(candidates)
    for s in sorted(children):
        for j in range(16):
            best, later = [max(sum(v[t] for t in p) for p in options(s, j)) for v in values[:2]]
            parts = [_intersect(s, p) for p in raw[j]]
            # Every maximum-cardinality partition survives strict refinement pruning.
            choices = [k for k, p in enumerate(parts) if len(p) == best and
                       sum(values[1][t] for t in p) == later]
            constraints.append(sum(1 << k for k in choices))
    return {"root_choices_equal_then_distinct": roots, **_min_cover(constraints, len(PROBES))}


def _policy_values(raw, steps, lookahead):
    """Traverse the deployed policy from scratch, independent of Bellman pruning."""
    @lru_cache(None)
    def policy(s):
        members = _indices(s)
        decisions = []
        for j, pair in enumerate(PAIRS):
            k = int(IDS[rank(members, pair, lookahead=lookahead)])
            decisions.append(_intersect(s, raw[j][k]))
        return decisions

    @lru_cache(None)
    def count(s, h):
        if h == 0:
            return 1
        if s.bit_count() == 1:
            return 16**h
        return sum(count(t, h-1) for p in policy(s) for t in p)

    return [count(ROOT, h) for h in range(steps+1)]


def nonnegative(a, b, c):
    """Exact test for a*4**k + b*k + c >= 0 at every nonnegative integer k."""
    if a < 0:
        return False
    if a == 0:
        return b >= 0 and c >= 0
    # Forward differences 3*a*4**k+b strictly increase. Evaluate the minimum.
    k = 0
    while 3*a*4**k + b < 0:
        k += 1
    return a*4**k + b*k + c >= 0


def _induction(values, options, raw):
    """Generate a candidate from h=3,4,5. Verify its Bellman identity symbolically."""
    coeff = {}
    for s in values[0]:
        # Residual = number of (mapping, stream) histories reconstructed incorrectly.
        d, e, f = [s.bit_count()*16**h - values[h][s] for h in (3, 4, 5)]
        a = f - 2*e + d
        coeff[s] = a, 9*(e-d)-3*a, 9*d-a

    def shift(s):
        a, b, c = coeff[s]
        return 4*a, b, c+b

    def add(vectors):
        return tuple(map(sum, zip(*vectors)))

    # For each state and ordered incoming pair establish a minimiser for every k.
    # Lexicographic order gives a candidate at infinity. The integer test below
    # also checks all finite k, including transient alternatives.
    comparisons = 0
    for s in coeff:
        selected = []
        for j in range(16):
            alternatives = [add(coeff[t] for t in p) for p in options(s, j)]
            best = min(alternatives)
            for other in alternatives:
                if not nonnegative(*(x-y for x, y in zip(other, best))):
                    raise ValueError("crossing Bellman branches")
                comparisons += 1
            selected.append(best)
        if add(selected) != shift(s):
            raise ValueError("Bellman coefficient recurrence failed")

    # For the smaller policy prove equality on every one of its reachable states,
    # with the same coefficients as the upper bound. Explicitly check the bases.
    visited, pending = {ROOT}, [ROOT]
    while pending:
        s = pending.pop()
        next_states = []
        for j, pair in enumerate(PAIRS):
            q = int(IDS[rank(_indices(s), pair)])
            next_states.extend(_intersect(s, raw[j][q]))
        for h in (1, 2, 3):
            if sum(values[h-1][t] for t in next_states) != values[h][s]:
                raise ValueError("compact policy missed a base case")
        if add(coeff[t] for t in next_states) != shift(s):
            raise ValueError("compact policy failed symbolic induction")
        pending.extend(set(next_states)-visited)
        visited.update(next_states)
    if coeff[ROOT] != (44928, 432, 612):
        raise ValueError("unexpected initial polynomial")
    return {"base_queries": [0, 1, 2, 3], "polynomial_origin": 3,
            "basis": "9 * error_count(3+k) = a * 4**k + b * k + c, k >= 0",
            "root_coefficients": list(coeff[ROOT]), "distinct_polynomials": len(set(coeff.values())),
            "branches_checked": comparisons, "policy_states": len(visited),
            "all_horizons": True, "root_errors_for_h_ge_3": "78 * 4**h + 48 * h - 76"}


def certify(steps=8):
    if type(steps) is not int or not 5 <= steps <= 8:
        raise ValueError("the induction needs 5–8 explicitly computed depths")
    start = perf_counter()
    if not np.array_equal(catalogue().answers[IDS], menu()):
        raise ValueError("compact menu differs from full compiler")
    raw = _partitions()
    full = [_maximal(rows) for rows in raw]

    @lru_cache(None)
    def options(s, j):
        if s == ROOT:
            return full[j]
        if s.bit_count() == 1:
            return ((s,),)
        return _maximal(_intersect(s, p) for p in full[j])

    seen, pending = {ROOT}, [ROOT]
    while pending:
        state = pending.pop()
        for j in range(16):
            for partition in options(state, j):
                for t in partition:
                    if t not in seen:
                        pending.append(t)
                        seen.add(t)

    # V_h(S) counts the maximum number of successful (world, future-pair-stream)
    # combinations, with the next pair visible before each probe is chosen.
    values = [{s: 1 for s in seen}]
    for _ in range(steps):
        last = values[-1]
        values.append({s: sum(max(sum(last[t] for t in p) for p in options(s, j))
                              for j in range(16)) for s in seen})
    optimum = [v[ROOT] for v in values]
    small = _policy_values(raw, steps, True)
    naive = _policy_values(raw, steps, False)
    if small != optimum:
        raise ValueError("four-probe policy lost optimality")
    lower = _lower_bound(raw, values, options)
    if lower["minimum"] != len(PROBES):
        raise ValueError("matching lower bound not established")
    return {"protocol": "axiom-menu-certificate-v1", "menu": [list(p) for p in PROBES],
            "query_addresses": IDS.tolist(), "ordinary_and_circuit_tables_equal": True,
            "scope": "perfect glyph identity, iid uniform ordered digit pairs with replacement, uniform "
                     "fixed mapping, truthful replies, choose operands after observing each pair, "
                     "maximise final MAP recovery of the complete mapping",
            "states": len(seen), "all_queries": 512, "worlds": 24,
            "state_histogram": np.bincount([s.bit_count() for s in seen]).tolist(),
            "maximal_partitions_by_pair": list(map(len, full)),
            "horizons": [{"queries": h, "denominator": 24*16**h,
                          "optimal_correct": v, "four_probe_correct": small[h],
                          "without_tie_break_correct": naive[h], "accuracy": v/(24*16**h)}
                         for h, v in enumerate(optimum)],
            "shared_policy_lower_bound": lower, "induction": _induction(values, options, raw),
            "excluded_smaller_menus": sum(comb(512, k) for k in range(1, lower["minimum"])),
            "seconds": perf_counter()-start}
