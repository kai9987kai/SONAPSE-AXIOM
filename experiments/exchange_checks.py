"""Independent finite checks for the exchange argument, without sensor or EX1 imports."""
from itertools import combinations, permutations, product
from fractions import Fraction


def swap(x, pair):
    a = list(x)
    i, j = pair
    a[i], a[j] = a[j], a[i]
    return tuple(a)


def image(x, p):
    return tuple(x[p.index(i)] for i in range(4))


def certificate():
    tasks = list(product(range(4), repeat=4))
    perms = list(permutations(range(4)))
    pairs = list(combinations(range(4), 2))
    states = packets = tested = checks = 0
    for pair in pairs:
        audible = sorted(set(range(4))-set(pair))
        feasible = {}
        for x in tasks:
            mirror = swap(x, pair)
            for p in perms:
                c = image(x, p)
                packet = (c, x[audible[0]], x[audible[1]])
                feasible.setdefault(packet, set()).add(x)
                if (c != image(mirror, swap(p, pair)) or
                        any(x[i] != mirror[i] for i in audible)):
                    raise ArithmeticError("hidden transposition changed an observation")
                states += 1
        for actions in feasible.values():
            x = min(actions)
            if actions != {x, swap(x, pair)}:
                raise ArithmeticError("hard readings admit more than one orbit")
            packets += 1
        # Paired exact-match credit at every possible baseline answer and hidden truth.
        for y in tasks:
            z = swap(y, pair)
            for x in tasks:
                v = swap(x, pair)
                if (x == y)+(v == y) != (x == z)+(v == z):
                    raise ArithmeticError("pair identity failed")
                tested += 1
        # Any fixed assignment on the two visible rows becomes a uniform ordered pair
        # under a common permutation of the four columns.
        for p in perms:
            pairs_seen = {}
            for perm in perms:
                choice = tuple(perm[p[i]] for i in audible)
                pairs_seen[choice] = pairs_seen.get(choice, 0)+1
                checks += 1
            if len(pairs_seen) != 12 or set(pairs_seen.values()) != {2}:
                raise ArithmeticError("row-pair multiplicities failed")
    # The pooled likelihood depends only on the ordered pair. Sorted tie runs
    # are fully described by the 11 possible cuts between its twelve values.
    hist = {}
    for flags in product((0, 1), repeat=11):
        score = [0]
        for flag in flags:
            score.append(score[-1]-flag)
        ranks = [2*sum(y >= x for y in score) for x in score]
        passes = 2*sum(r <= 6 for r in ranks)
        if passes > 6:
            raise ArithmeticError("too many passes in a tie pattern")
        hist[passes] = hist.get(passes, 0)+1
    # Starting from any state, a miss resets the streak and a hit increments it.
    # For every incoming streak the only four-test pattern allowing an exception
    # at the next decision is all hits.
    patterns = 0
    for start in range(5):
        for events in product((0, 1), repeat=4):
            run = start
            for passed in events:
                run = min(4, run+1) if passed else 0
            if (run == 4) != all(events):
                raise ArithmeticError("four-test condition failed")
            patterns += 1
    return {"matches": tested, "hidden_swaps": states, "hard_packets": packets,
            "group_actions": checks, "weak_order_patterns": sum(hist.values()),
            "passes_histogram": {str(k): hist[k] for k in sorted(hist)},
            "counter_patterns": patterns, "pure_independent_bound": str(Fraction(6, 24)**4)}


if __name__ == "__main__":
    print(certificate())
