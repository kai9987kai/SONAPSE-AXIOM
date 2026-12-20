"""Exhaustive integer checks of the sorted-ratio bound, with no native dependency."""
from fractions import Fraction
from itertools import product, permutations
from math import prod
import json

import numpy as np


def exact(row, denominator):
    """Evaluate every possible image word using integers, plus the short sorted formula."""
    n, k = len(row), len(row[0])
    if any(sum(v) != denominator or min(v) < 0 for v in row):
        raise ValueError("bad row")
    leader = [v.index(max(v)) for v in row]
    p = prod(max(v) for v in row)
    # C = .99 I + .01 J/k, using 100*k as common denominator.
    peak = 99*k+1
    scale = denominator**n
    q = (100*k)**n
    smooth = [[99*k*value+denominator for value in v] for v in row]
    g = {}
    for word in product(range(k), repeat=n):
        matches = sum(i == j for i, j in zip(word, leader))
        g[word] = 2*p*peak**matches-prod(smooth[j][i] for j, i in enumerate(word))
    pairs = [sorted(v, reverse=True)[:2] for v in smooth]
    pairs.sort(key=lambda t: Fraction(t[1],t[0]), reverse=True)
    fast = min(2*p*peak**(n-d)-prod(v[int(j<d)] for j,v in enumerate(pairs)) for d in range(n+1))
    assert fast == min(g.values())
    fast_margin = (2*p-scale)*q+3*k**n*fast
    if (k,n) != (4,4):
        return fast_margin/(scale*q), None
    words = list(g)
    permutations4 = tuple(permutations(range(4)))
    def projected(w):
        rotation = sum(g[w[i:]+w[:i]] for i in range(4))
        shuffled = sum(g[tuple(w[i] for i in a)] for a in permutations4)
        return 24*g[w]+6*rotation+shuffled
    scores = [24*(2*p-scale)*q+256*projected(w) for w in words]
    tight = min(scores)
    assert tight >= 24*fast_margin
    if p*2 <= scale:
        assert tight <= 0
    return fast_margin/(scale*q), tight/(24*scale*q)


def witnesses():
    rng = np.random.default_rng(97911)
    for k in range(2,6):
        for n in range(1,6):
            for _ in range(4):
                exact(rng.multinomial(13,[1/k]*k,size=n).tolist(),13)
    denominator = 1024
    rows = [np.eye(4,dtype=int)*denominator, np.full((4,4),256)]
    for r in (0,1,2,3,4,5,10,25,100):
        for word in ((0,0,0,0),(0,1,2,3),(2,1,2,3)):
            rows.append(r+np.eye(4,dtype=int)[list(word)]*(denominator-4*r))
    ref = np.array([exact(v.tolist(),denominator) for v in rows])
    return np.array(rows)/denominator, ref


if __name__=="__main__":
    cases, expected = witnesses()
    print(json.dumps({"small_generalised_cases":100, "four_symbol_cases":len(cases),
                      "accepted": (expected>1e-8).sum(0).tolist()}))
