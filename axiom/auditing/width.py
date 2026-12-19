"""Upper bound at every accumulator width via eight relaxed response partitions.

For each arithmetic question (a,b,c), let r_i be the first result for operator i.
For i=add or xor, at least one of min(r_i,c), max(r_i,c) equals c. At least
one of max(min(a,b),c), min(max(a,b),c) equals c. Keep those three compulsory
collisions, declare every other ordered pair distinguishable, and grant exact
identities for every repeated-symbol question. This can only improve recovery.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np

from axiom.auditing.active import ROOT, PAIRS, _indices, nonnegative
from axiom.compiler.probes import circuit_answers
from axiom.compiler.width import CHOICES, COLLISIONS, REALIZED, choose, tables, optimum
from axiom.router.mapping import MAPS


def verify_probes():
    data = tables()
    for w in range(4, 17):
        if not np.array_equal(circuit_answers(CHOICES, w), data):
            raise ValueError("widening changed the question")
    for t, key in zip(data, REALIZED):
        if len(set(t[::5])) != 4:
            raise ValueError("repeated symbols lost")
        rivals = [(i, j) for i, j in combinations(range(16), 2) if i % 5 and j % 5 and t[i] == t[j]]
        if rivals != list(combinations(COLLISIONS[key], 2)):
            raise ValueError("unexpected ambiguity")


def certify():
    verify_probes()
    patterns = [[{} for _ in COLLISIONS] for _ in PAIRS]
    for j, (a, b) in enumerate(PAIRS):
        for m, triple in enumerate(COLLISIONS):
            groups = patterns[j][m]
            for i, world in enumerate(MAPS):
                op = int(4*world[a] + world[b])
                answer = -1 if op in triple else op
                groups[answer] = groups.get(answer, 0) | 1 << i

    @lru_cache(None)
    def decisions(state, j):
        return tuple(tuple(t & state for t in partition.values() if t & state) for partition in patterns[j])

    states, todo = {ROOT}, [ROOT]
    while todo:
        s = todo.pop()
        for j in range(16):
            for partition in decisions(s, j):
                for child in partition:
                    if child not in states:
                        states.add(child)
                        todo.append(child)
    errors = [{s: s.bit_count()-1 for s in states}]
    for _ in range(5):
        last = errors[-1]
        errors.append({s: sum(min(sum(last[t] for t in children) for children in decisions(s, j))
                              for j in range(16)) for s in states})

    def add(items):
        return tuple(map(sum, zip(*items)))

    coeff = {}
    for s in states:
        d, e, f = (row[s] for row in errors[3:])
        a = f - 2*e + d
        coeff[s] = a, 9*(e-d)-3*a, 9*d-a

    def shift(s):
        a, b, c = coeff[s]
        return 4*a, b, c+b

    checked = 0
    for s in states:
        winners = []
        for j in range(16):
            totals = [add(coeff[t] for t in children) for children in decisions(s, j)]
            best = min(totals)
            for v in totals:
                if not nonnegative(*(x-y for x, y in zip(v, best))):
                    raise ValueError("unresolved crossing")
                checked += 1
            winners.append(best)
        if add(winners) != shift(s):
            raise ValueError("unrestricted coefficient identity failed")

    actual, todo = {ROOT}, [ROOT]
    while todo:
        s = todo.pop()
        outcomes = [t for j, pair in enumerate(PAIRS)
                    for t in decisions(s, j)[REALIZED[choose(_indices(s), pair)]]]
        for depth in (1, 2, 3):
            if sum(errors[depth-1][t] for t in outcomes) != errors[depth][s]:
                raise ValueError("small policy missed base case")
        if add(coeff[t] for t in outcomes) != shift(s):
            raise ValueError("policy induction failed")
        todo.extend(set(outcomes)-actual)
        actual.update(outcomes)
    if coeff[ROOT] != (44928, 432, 396):
        raise ValueError("unexpected width-independent solution")
    for h, loss in enumerate(errors):
        correct, size = optimum(h)
        if size-correct != loss[ROOT]:
            raise ValueError("accounting error")

    def restricted(pair):
        @lru_cache(None)
        def solve(state, h):
            if h == 0:
                return state.bit_count()-1
            return sum(min(sum(solve(t, h-1) for t in decisions(state, j)[q]) for q in pair)
                       for j in range(16))
        ans = [solve(ROOT, h) for h in (1, 2, 3)]
        solve.cache_clear()
        return ans

    pairs = []
    for pair in combinations(range(8), 2):
        losses = restricted(pair)
        if all(x == e[ROOT] for x, e in zip(losses, errors[1:])):
            raise ValueError("a pair remains competitive")
        pairs.append({"menu": list(pair), "errors": losses})
    return {"protocol": "axiom-width-universal-v1", "lower_bound_words": 3,
            "minimum_fixed_menu": 3, "min_width_for_witness": 4, "maximum_intermediate": 15,
            "scope": "uniform mapping, iid perfectly recognised ordered pairs, truthful response, "
                     "unbounded unsigned widths >=4, complete assignment accuracy",
            "menu": [list(q) for q in CHOICES], "tables": tables().tolist(),
            "compulsory_collisions": [list(t) for t in COLLISIONS],
            "realized": list(REALIZED), "policy_states": len(actual), "relaxed_states": len(states),
            "checked_branches": checked, "tested_circuit_widths": list(range(4,17)),
            "all_horizon_coefficients": list(coeff[ROOT]),
            "errors_0_to_5": [loss[ROOT] for loss in errors], "two_choice_checks": pairs,
            "root_errors_h_at_least_3": "78 * 4**h + 48*h - 100",
            "accuracy_gain_over_three_bits_h_positive": "16**(-h)"}
