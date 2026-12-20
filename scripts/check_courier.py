"""Independent queue planner and exact erasure controls for the courier study."""
from itertools import combinations, product
from math import comb
import json

import numpy as np

from environments import path
from environments.courier import bit, advance, Courier, MAPS


def verify_paths():
    rng = np.random.default_rng(2121)
    checks = []
    for side in (7, 11):
        cells = [(i, j) for i in range(side) for j in range(side)]
        for _ in range(512):
            start, goal = [cells[i] for i in rng.choice(len(cells), size=2, replace=False)]
            known = {p for p in cells if rng.random() < .23 and p != start}
            blocked = sum(bit(p, side) for p in known)
            actual = advance(bit(start, side), bit(goal, side), blocked, side)
            route = path(start, goal, side, known)
            if actual != bit(route[0] if route else start, side):
                raise ArithmeticError("bitboard step differs from queue")
            checks.append(bool(route))
    steps = 0
    for i in range(12):
        side = (7, 11)[i % 2]
        env = Courier(i+15423, side)
        for mode in MAPS:
            metrics, timeline = env.run((2, 2, 1, 3), mode, trace=True)
            if metrics != env.run((2, 2, 1, 3), mode):
                raise ArithmeticError("replay mismatch")
            for tick in timeline:
                known = set(tick["known"])
                x, y = tick["previous"]
                h, k = tick["gate"]
                if abs(x-h)+abs(y-k) == 1:
                    known.add((h, k))
                exact = path((x, y), tick["target"], side, known)
                if tick["position"] != (exact[0] if exact else (x, y)):
                    raise ArithmeticError("trajectory differs from local BFS")
                steps += 1
    return {"queue_comparisons": len(checks), "reachable": sum(checks), "trajectory_steps": steps}


def missing_limit():
    """Exact success with noiseless unordered images and r known erasure locations."""
    counts = {}
    for r in range(5):
        for unknown in combinations(range(4), r):
            groups = {}
            for word in product(range(4), repeat=4):
                obs = (tuple(sorted(word)), tuple(x for i, x in enumerate(word) if i not in unknown))
                groups.setdefault(obs, set()).add(word)
            # One winning word for any deterministic best guess in each group.
            n = len(groups)
            if n != comb(3+r, 3)*4**(4-r):
                raise ArithmeticError("incorrect quotient by missing labels")
            counts[str(r)] = {"correct": n, "of": 256}
    return counts


if __name__ == "__main__":
    print(json.dumps({"planner": verify_paths(), "missing": missing_limit()}))
