"""Independent exact checks for the action cost of a one-packet forecast.

Run from a checkout with python docs/verification/action_codes.py --check.
No model, downloaded library or executable is loaded. Only the Python standard
library and the two JSON proof inputs are used. Words use row-major lexicographic
order. The message always precedes the new packet.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "configs/observability.json"
REFERENCE = ROOT / "reports/observability-v1/receipt.json"
RESULT = HERE / "action-code-result.json"
DIGITS = tuple(range(4))
MASKS = tuple(combinations(DIGITS, 2))
WIRES = tuple(permutations(DIGITS))
N = len(WIRES)


def check(ok):
    if not ok:
        raise ArithmeticError("action code invariant failed")


def parity(p):
    return (-1) ** sum(p[i] > p[j] for i, j in MASKS)


SIGN = tuple(map(parity, WIRES))


def events():
    """All feasible packets. Group their wires according to the requested word."""
    for camera in product(DIGITS, repeat=4):
        words = [tuple(camera[k] for k in p) for p in WIRES]
        for i, j in MASKS:
            by_report = defaultdict(lambda: defaultdict(list))
            for w, x in enumerate(words):
                by_report[x[i], x[j]][x].append(w)
            for _, groups in sorted(by_report.items()):
                words_sorted = tuple(tuple(group) for x, group in sorted(groups.items()))
                edge = None
                if len(set(camera)) == 4:
                    check(tuple(map(len, words_sorted)) == (1, 1))
                    first, second = (x[0] for x in words_sorted)
                    edge = (first, second) if SIGN[first] == 1 else (second, first)
                    check(SIGN[edge[0]] == 1 and SIGN[edge[1]] == -1)
                else:
                    check(all(sum(SIGN[i] for i in g) == 0 for g in words_sorted))
                yield edge, words_sorted


def fit_forecast(pair_sums):
    """Decode a representative q with q[0]=0 from scaled observable pair sums.

    This representative need not be nonnegative. The true weights satisfy
    w = q + w[0] * SIGN. All values use a common positive scale.
    """
    q = {0: 0}
    while len(q) < N:
        before = len(q)
        for (i, j), total in pair_sums.items():
            if i in q:
                q[j] = total-q[i]
            if j in q:
                q[i] = total-q[j]
        check(len(q) > before)
    check(all(q[i]+q[j] == mass for (i, j), mass in pair_sums.items()))
    cuts = {e: q[e[1]]-q[e[0]] for e in pair_sums}
    table = sorted(set(cuts.values()))
    ranks = {e: bisect_left(table, v) for e, v in cuts.items()}
    return tuple(q[i] for i in range(N)), table, ranks


def encode(table, weight0):
    left = bisect_left(table, 2*weight0)
    right = bisect_right(table, 2*weight0)
    return right, left+right


def decode(q, ranks, event, message, exact):
    """Return index of one best word. With exact=True use lexical tie breaking."""
    edge, groups = event
    if edge is None:
        # Repeated camera digits cancel the unknown coordinate word by word.
        masses = [sum(q[k] for k in g) for g in groups]
        return masses.index(max(masses))
    j = ranks[edge]
    if exact and message == 2*j+1:
        return 0  # the two words have already been sorted
    even = message > (2*j+1 if exact else j)
    return int(groups[0][0] != edge[0 if even else 1])


def compare_exact(packets):
    orientations = defaultdict(set)
    for edge, g in packets:
        if edge:
            orientations[edge].add(SIGN[g[0][0]])
    check(len(orientations) == 72 and all(v == {-1, 1} for v in orientations.values()))
    # Distinct signed differences by the unique smallest power of two.
    base = tuple(4*((1 << 25)+(1 << k)) for k in range(N))
    forecast = {(i, j): base[i]+base[j] for i, j in orientations}
    q, table, ranks = fit_forecast(forecast)
    cuts = [v//2-base[0] for v in table]
    check(len(cuts) == 72 and all(v % 2 == 0 for v in table))
    samples = [cuts[0]-1]
    for k, v in enumerate(cuts):
        samples.extend([v, (v+cuts[k+1])//2 if k+1 < len(cuts) else v+1])
    check(len(set(samples)) == 145 and samples == sorted(samples))
    signatures = [set(), set(), set()]
    codes = [set(), set()]
    counts = Counter()
    for ix, t in enumerate(samples):
        w = tuple(v+t*s for v, s in zip(base, SIGN))
        check(min(w)*300 > sum(w) and sum(w) == sum(base))
        check(tuple(q[i]+SIGN[i]*w[0] for i in range(N)) == w)
        any_code, lex_code = encode(table, w[0])
        check((any_code, lex_code) == ((ix+1)//2, ix))
        codes[0].add(any_code)
        codes[1].add(lex_code)
        a, b, c = bytearray(), bytearray(), bytearray()
        for event in packets:
            edge, groups = event
            ref = [sum(w[k] for k in g) for g in groups]
            check(sum(ref) == sum(q[k] for g in groups for k in g))
            best = max(ref)
            picked = decode(q, ranks, event, any_code, False)
            lexical = decode(q, ranks, event, lex_code, True)
            check(ref[picked] == best and lexical == ref.index(best))
            if edge:
                check(SIGN[groups[picked][0]] == (1 if ref[0] == ref[1] else SIGN[groups[lexical][0]]))
                check((lex_code == 2*ranks[edge]+1) == (ref[0] == ref[1]))
                counts["two_word_ties"] += int(ref[0] == ref[1])
                c.append((ref[0] == best)+2*(ref[1] == best))
            counts["packet_prior_cases"] += 1
            counts["tie_rule_changes"] += int(lexical != picked)
            a.append(picked)
            b.append(lexical)
        for out, keys in zip((a, b, c), signatures):
            keys.add(bytes(out))
    check(list(map(len, codes)) == [73, 145])
    check(list(map(len, signatures)) == [73, 145, 145])
    # A distinct packet is sufficient to separate adjacent strict regions.
    check(counts["two_word_ties"] == 72*24 and counts["tie_rule_changes"] == 72*12)
    return {"raw_packets": 256*6*16, "possible_packets": len(packets),
            "distinct_digit_packets": sum(e is not None for e, _ in packets),
            "oriented_edges": len(orientations), "pair_thresholds": cuts,
            "prior_samples": len(samples), "codes_used": list(map(len, codes)),
            "decision_maps_any_lex_all": list(map(len, signatures)), **counts}


def finite_history():
    """Three packets in an explicitly different, coarsened pair channel."""
    r, a, b = F(23, 25), F(1, 2), F(1, 2)
    u = [1 if x < y else -1 for x, y, z, w in WIRES]
    v = [parity((*sorted(set(DIGITS)-{z, w}), z, w)) for x, y, z, w in WIRES]
    check(Counter(zip(u, v)) == {(i, j): 6 for i, j in product((-1, 1), repeat=2)})
    check([x*y for x, y in zip(u, v)] == list(SIGN))
    beta = r*b*(r-r**4*a*a)/(1-r**4*a*a)
    gamma = r**3*a*b*(1-r)/(1-r**4*a*a)
    priors, masses = [], []
    for sign in (1, -1):
        p, mass = [F(1, N)]*N, F(1)
        for feature, e in [(u, sign*a), (v, b), (u, -sign*r*r*a)]:
            scores = [x*(1+e*y)/2 for x, y in zip(p, feature)]
            mass *= sum(scores)
            p = [r*x/sum(scores)+(1-r)/N for x in scores]
        check(all(p[i] == (1+beta*v[i]+sign*gamma*SIGN[i])/N for i in range(N)))
        priors.append(p)
        masses.append(mass)
    check(masses[0] == masses[1] > 0)
    p, q = priors
    decisions = 0
    for i, j in MASKS:
        for x, y in permutations(DIGITS, 2):
            group = [k for k, w in enumerate(WIRES) if w[i] == x and w[j] == y]
            check(len(group) == 2 and sum(p[k]-q[k] for k in group) == 0)
            if (i, j) == (2, 3):
                first, second = group
                check((p[first]-p[second])*(q[first]-q[second]) < 0)
                decisions += 1
    check(decisions == 12)
    return {"persistence": str(r), "beta": str(beta), "gamma": str(gamma),
            "equal_report_probability_given_masks_modes_cameras": str(masses[0]),
            "opposite_winners_mask_23_distinct_camera": decisions,
            "conditional_information_gain": str(gamma/2)}


def prefix_distribution(roles, values, doubled=None):
    """Sum products over independently enumerated contiguous reset segments.

    Units are unnormalised integers. A retained transition weighs 276 and
    a reset to a specified new assignment weighs 1. Rebuild from scratch.
    """
    rows = []
    for step, (mask, pair) in enumerate(zip(roles, values)):
        row = []
        for pi in WIRES:
            weight = 1
            for channel, role in enumerate(mask):
                d = pi[role]
                weight *= pair[channel][d]
                if doubled == (step, channel, d):
                    weight *= 2
            row.append(weight)
        rows.append(row)
    result = [0]*N
    for resets in product((0, 1), repeat=len(rows)-1):
        coeff = 276**resets.count(0)
        block = rows[0]
        for split, row in zip(resets, rows[1:]):
            if split:
                coeff *= sum(block)
                block = row
            else:
                block = [a*b for a, b in zip(block, row)]
        result = [a+coeff*b for a, b in zip(result, block)]
    return result


def independent_rank(columns):
    """Ordinary rational elimination of a rectangular matrix."""
    matrix = [list(map(F, row)) for row in zip(*columns)]
    pivot, volume = 0, F(1)
    for j in range(len(columns)):
        choices = [i for i in range(pivot, N) if matrix[i][j]]
        if not choices:
            continue
        k = choices[-1]
        if k != pivot:
            matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
            volume *= -1
        a = matrix[pivot]
        volume *= a[j]
        for i in range(pivot+1, N):
            b = matrix[i]
            if b[j]:
                ratio = b[j]/a[j]
                matrix[i] = [y-ratio*x for x, y in zip(a, b)]
        pivot += 1
    check(volume.denominator == 1)
    return pivot, int(volume)


def reachability():
    cfg = json.loads(CONFIG.read_bytes())
    ref = json.loads(REFERENCE.read_bytes())["certificate"]["soft"]
    values = ref["positive_weight_ratios"]
    check(cfg["hazard"] == [2, 25] and cfg["roles"] == ref["observed_slots"])
    check(cfg["likelihoods"][:3] == values[:3] and all(x > 0 for p in values for r in p for x in r))
    ranks = []
    for n in range(1, 5):
        roles = cfg["roles"][:n]
        q = prefix_distribution(roles, values[:n])
        cols = [q]
        for parameter in product(range(n), range(2), range(3)):
            twice = prefix_distribution(roles, values[:n], doubled=parameter)
            cols.append([x-y for x, y in zip(twice, q)])
        ranks.append(independent_rank(cols)[0]-1)
    check(ranks == [6, 12, 18, 23] == ref["simplex_ranks"])
    rank, volume = independent_rank([cols[k] for k in ref["radial_and_derivative_columns"]])
    check(rank == N and str(volume) == ref["signed_minor"])
    after = [276*x+sum(q) for x in q]
    check(after == ref["predictive_integer_weights"] and after[0] == after[1])
    return {"simplex_ranks": ranks, "signed_minor": str(volume),
            "tie": str(F(after[0], sum(after))), "reset_paths_at_step_four": 8}


def soft_family():
    """Many rational priors with one hard-decision code, distinguished by soft packets."""
    i, j = [WIRES.index(p) for p in ((0, 1, 2, 3), (0, 2, 1, 3))]
    check(SIGN[i] == 1 and SIGN[j] == -1)
    base = [2 if k in (i, j) else 1 for k in range(N)]
    samples = [F(k, 256) for k in range(1, 64)]
    groups = {(a, b): base[a]+base[b] for a in range(N) for b in range(N)
              if SIGN[a] == 1 and sum(x != y for x, y in zip(WIRES[a], WIRES[b])) == 2}
    _, table, _ = fit_forecast(groups)
    codes = set()
    patterns = set()
    for t in samples:
        weights = [x+t*s for x, s in zip(base, SIGN)]
        codes.add(encode(table, weights[0]))
        check(all(weights[a]+weights[b] == v for (a, b), v in groups.items()))
        choices = []
        for lo, hi in zip(samples, samples[1:]):
            threshold = (lo+hi)/2
            x = [1, F(1, 8), F(1, 8), F(1, 8)]
            y = [F(1, 8), 2-threshold, 2+threshold, F(1, 8)]
            scores = [w*x[p[0]]*y[p[1]] for w, p in zip(weights, WIRES)]
            check(scores[i]-scores[j] == 4*(t-threshold))
            winner = i if t > threshold else j
            check(all(k == winner or scores[winner] > z for k, z in enumerate(scores)))
            choices.append(winner)
        patterns.add(tuple(choices))
    check(len(codes) == 1 and len(patterns) == len(samples))
    return {"priors": len(samples), "hard_code_pairs": len(codes), "soft_decision_maps": len(patterns)}


def compute():
    packets = list(events())
    check(len(packets) == 9528)
    return {"format": "axiom-action-codes-v1",
            "inputs": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__).resolve(), CONFIG, REFERENCE)},
            "hard": compare_exact(packets), "three_packet": finite_history(),
            "rank_replay": reachability(), "soft_example": soft_family()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = compute()
    if args.check:
        check(data == json.loads(RESULT.read_bytes()))
        print("All action codes, ties, finite histories and independent minor checks passed")
    elif args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as fp:
            json.dump(data, fp, sort_keys=True, indent=2)
            fp.write("\n")
        print("Wrote", args.output)
    else:
        print(json.dumps(data, sort_keys=True, indent=2))
