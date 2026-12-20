"""Standalone integer checks for the 19/13 exact annotation theorem. No project imports."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod
import json


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def ops(a,b):
    return ((a+b)%8, a^b, min(a,b), max(a,b))


def table(a,b,c):
    return tuple(ops(x,c) for x in ops(a,b))


def check():
    # For uniform independent labels H = 4 - log2(product n**n)/16.
    # H > 17/6 iff (product n**n)**3 < 2**56. No floating-point entropy comparison.
    exceptional, least = [], 16**16
    for q in product(range(8), repeat=3):
        y = table(*q)
        sizes = Counter(r for row in y for r in row)
        denominator = prod(n**n for n in sizes.values())
        least = min(least, denominator)
        require(denominator >= 2**18, "information exceeds 23/8")
        if denominator**3 < 2**56:
            exceptional.append(q)
            require(sorted(sizes.values()) == [1,1,2,2,2,2,2,4], "unexpected cell sizes")
            r = max(sizes,key=sizes.get)
            cells = [(u,v) for u,v in product(range(4),repeat=2) if y[u][v]==r]
            require(len({u for u,v in cells}) == 4, "left projection not uniform")
            right_counts = sorted(Counter(v for u,v in cells).values())
            require(right_counts in ([4],[1,3]), "invalid right projection")
    require(least == 2**18 and len(exceptional)==16, "unexpected extremal family")
    # A 3:1 projection and a uniform coordinate give at most
    # 4 - 3/4 log2(3) bits. This is below 17/6 precisely when 3^9 > 2^14.
    require(3**9 > 2**14, "skewed projection inequality")

    a,b = table(3,6,7), table(2,6,7)
    require(len({a[i][i] for i in range(4)}) == 4, "one item")
    require(len({(b[i][j], a[j][i]) for i,j in product(range(4),repeat=2)})==16, "two-item resolution")
    require(sum(v==1 for v in Counter(x for r in b for x in r).values()) == 4, "two-item cost")
    pivot = {}
    lengths = []
    for r in range(8):
        live = [(i,j) for i,j in product(range(4),repeat=2) if a[i][j]==r]
        lengths.append(len(live))
        if r==7:
            require(live == [(i,3) for i in range(4)], "carry case")
        elif len(live)==2:
            axes = [k for k in range(2) if len({b[t][row[k]] for t in range(4) for row in live})==8]
            require(len(axes)==1, "missing or ambiguous choice of coordinate")
            pivot[r]=axes[0]
        else:
            require(len(live)==1, "unknown outcome")
    require(sorted(lengths)==[1,1,2,2,2,2,2,4], "incorrect sequence law")
    costs = [Fraction(0), Fraction(1), Fraction(7,4)]
    reward = [Fraction(0), Fraction(1)]
    for n in range(2,257):
        reward.append((19+3*reward[-1]+5*reward[-2])/8)
        require(reward[-1] == Fraction(19*n,13) - Fraction(48,169)*(1-Fraction(-5,8)**n),
                "finite fixed-budget expectation")
        if n>=3:
            costs.append((13 + 2*costs[-1] + costs[-2] + 5*costs[-3])/8)
        require(0 <= costs[-1]-Fraction(13*n,19) <= Fraction(29,76), "finite completion overhead")
    return {"status":"verified","questions":512,"independent_label_pairs":16,
            "high_entropy_questions":exceptional,"carry_reply":7,
            "finish_with_coordinate":{str(y):k for y,k in pivot.items()},
            "start_table":a,"finish_table":b,"rate":"19/13",
            "uniform_budget_64":str(reward[64]),"uniform_128_items":str(costs[128])}


if __name__ == "__main__":
    print(json.dumps(check(),sort_keys=True))
