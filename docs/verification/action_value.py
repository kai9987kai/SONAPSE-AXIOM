"""Exact examples for action compression with a one-packet forecast.

This program checks the supporting-line construction over continuous intervals
of rational hard beliefs. It also integrates a soft subexperiment analytically.
Python standard library only. No model files or native code needed.
"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "action-value-result.json"
WIRES = list(permutations(range(4)))
EVEN = [sum(a > b for a, b in combinations(pi, 2)) % 2 == 0 for pi in WIRES]
EDGES = [(i, j) for i, a in enumerate(WIRES) if EVEN[i]
         for j, b in enumerate(WIRES) if sum(x != y for x, y in zip(a, b)) == 2]
DISTINCT = F(3, 32)


def require(value):
    if not value:
        raise ArithmeticError("action value check failed")


def hard_curve(w):
    """Expected MAP accuracy conditional on distinct camera digits.

    Each edge corresponds to one visible pair and one feasible reply. The
    remaining uncertainty runs over the full segment of equal forecasts.
    Return the vertices (x, value, left slope, right slope) on [0,1].
    """
    a, b = [min(w[i] for i in range(24) if EVEN[i] == flag) for flag in (True, False)]
    start = [F(v-a if EVEN[i] else v+a, sum(w)) for i, v in enumerate(w)]
    length = F(a+b, sum(w))
    require(len(EDGES) == 72 and 0 < length <= F(1, 12))
    roots = [(start[j]-start[i])/(2*length) for i, j in EDGES]
    active = sorted({F(0), F(1)} | {x for x in roots if 0 < x < 1})
    vertices = []
    for x in active:
        y = sum(max(start[i]+x*length, start[j]-x*length) for i, j in EDGES)/6
        left = sum(1 if x > r else -1 for r in roots)*length/6
        right = sum(1 if x >= r else -1 for r in roots)*length/6
        require(0 <= y <= 1 and -1 <= left <= right <= 1)
        vertices.append((x, y, right if x == 0 else left, left if x == 1 else right))
    for (x, y, _, g), (u, v, h, _) in zip(vertices, vertices[1:]):
        require(g == h and v-y == g*(u-x))
    return vertices


def tangent_table(vertices, k):
    """The policy for any interior slope randomises only at tied decisions."""
    points = []
    for x, y, low, high in vertices:
        for slope in sorted({low, high}):
            points.append((x+(slope+1)/2, x, y, slope))
    table = []
    for i in range(k):
        z = min(max(F(2*i+1, k), points[0][0]), points[-1][0])
        for (a, x, y, g), (b, u, v, h) in zip(points, points[1:]):
            if a <= z <= b:
                require(b > a and (x == u or g == h))
                t = (z-a)/(b-a)
                pos = x+t*(u-x)
                value = y+t*(v-y)
                slope = g+t*(h-g)
                line = (slope, value-slope*pos)
                require(all(slope*xx+line[1] <= yy for xx, yy, _, _ in vertices))
                table.append(line)
                break
    require(len(table) == k)
    return sorted(set(table))


def worst_loss(vertices, lines):
    """The maximum gap is at an endpoint or a change of active lower line."""
    points = {F(0), F(1)}
    for (g, b), (h, c) in combinations(lines, 2):
        if g != h and 0 < (c-b)/(g-h) < 1:
            points.add((c-b)/(g-h))
    true_lines = {(s, y-s*x) for x, y, a, b in vertices for s in (a, b)}
    loss = F(0)
    for t in points:
        true = max(g*t+v for g, v in true_lines)
        compressed = max(g*t+v for g, v in lines)
        require(0 <= compressed <= true)
        loss = max(loss, true-compressed)
    return DISTINCT*loss


def soft_lower(k):
    """Check likelihood normalisation and integrate the pairwise decision loss."""
    length = F(1, 4)
    # Density of reporting tau in [0,1/4] at the second slot is
    # [1/8, 2-tau, 2+tau, 1/8]. Remaining probability produces a fallback.
    integrated = [length/8, 2*length-length**2/2, 2*length+length**2/2, length/8]
    require(all(0 < p < 1 for p in integrated))
    # Probability of the soft mode, specified camera and specified mask.
    mass = F(1, 2*256*6)
    # At the endpoints of one grid cell, the two optimal responses conflict
    # throughout the cell. For a common policy the sum of regrets is bounded
    # below by two equal triangular areas with slope 4/26.
    width = length/k
    half = width/2
    triangle = F(4, 26)*half*half/2
    lower = mass*(triangle+triangle)/2
    require(lower == F(1, 2555904*k*k))
    return lower


def compute():
    curves = {
        "uniform": hard_curve([1]*24),
        "separated": hard_curve([2**25+2**i for i in range(24)]),
        "clustered": hard_curve([2+(7*i*i+5*i) % 11 for i in range(24)]),
        "staggered": hard_curve([20+(17*i+7*i*i) % 37 for i in range(24)]),
    }
    results = []
    for k in (1, 2, 3, 4, 5, 8, 12, 16, 32, 64, 73):
        upper = DISTINCT*F(1, 2*k*k)
        losses = {}
        for name, curve in curves.items():
            lines = tangent_table(curve, k)
            loss = worst_loss(curve, lines)
            require(loss <= upper)
            if name == "uniform":
                require(loss == (upper if k == 1 else 0))
            losses[name] = {"lines": len(lines), "maximum_accuracy_loss": str(loss)}
        results.append({"messages": k, "upper_bound": str(upper),
                        "soft_family_lower_bound": str(soft_lower(k)), "hard_examples": losses})
    return {"format": "axiom-action-value-v1", "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "scope": "Exact worst-case loss of constructed tangents on four hard forecast segments. "
                     "Soft entry checks the constant in an analytic lower bound. No neural model evaluation.",
            "vertices": {key: len(v) for key, v in curves.items()}, "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path)
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    record = compute()
    if args.check:
        require(record == json.loads(OUTPUT.read_bytes()))
        print("Exact tangent bounds and integrated soft constant verified")
    elif args.output:
        with args.output.open("x", newline="\n", encoding="utf-8") as f:
            json.dump(record, f, sort_keys=True, indent=2)
            f.write("\n")
    else:
        print(json.dumps(record, indent=2))
