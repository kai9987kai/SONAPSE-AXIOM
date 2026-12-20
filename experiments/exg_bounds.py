"""Check all EXG1 comparison kernels by finite integer identities."""
from hashlib import sha256
from itertools import product
from fractions import Fraction

import numpy as np

from axiom.router import ranked


def certificate():
    # Independently enumerate threshold vectors, including every allowed repeated hold.
    space = set()
    for v1, v2, v3, v4 in product((3, 5, 7, 9), repeat=4):
        if v1 <= v2 <= v3 <= v4:
            for u0, u1, u2, u3 in product(range(1, 7), repeat=4):
                if max(u0, u1) <= v1 and u2 <= v2 and u3 <= v3:
                    space.add(bytes((16*u0+v1, 16*u1+v2, 16*u2+v3, 16*u3+v4)))
    seq = sorted(space)
    if seq != sorted(ranked.programs()):
        raise ArithmeticError("candidate catalogue differs")
    approved = []
    for key in seq:
        tab = ranked.table(key).astype("i8")
        # The kernel must be nondecreasing in initial state, nonincreasing in
        # rank, and reset on the special failed-singleton event numbered zero.
        if np.any(tab[:, 0]) or np.any(np.diff(tab, axis=0) < 0) or np.any(np.diff(tab[:, 1:]) > 0):
            raise ArithmeticError("monotonicity failure")
        transition = np.array([np.bincount(row, minlength=5) for row in tab[:, 1:]], dtype="i8")
        for state in range(5):
            limit = (key[state-1] & 15) if state else (key[0] >> 4)
            high = (key[state] >> 4) if state < 4 else 0
            expected = [0]+[state+1]*high+[state]*(limit-high)+[0]*(12-limit)
            if expected != tab[state].tolist():
                raise ArithmeticError("incorrect threshold map")
        # Solve the stationary equations by elimination using the actual kernel.
        # Across each cut j, only j-1 can move upward. Every higher state can
        # reset to zero. Compute the weights from the top rather than the bottom.
        mass = [Fraction(1) for _ in range(5)]
        for j in range(4, 0, -1):
            down = sum(mass[k]*int(transition[k, 0]) for k in range(j, 5))
            mass[j-1] = down/int(transition[j-1, j])
        w = np.array(ranked.weights(key), dtype="i8")
        if (min(w) < 1 or not np.array_equal(w @ transition, 12*w)
                or mass[-1]/sum(mass) != ranked.exposure(key)):
            raise ArithmeticError("stationary balance failed")
        if mass[-1]*256 <= sum(mass):
            approved.append(key)
    return {"programs": len(seq), "within_limit": len(approved),
            "transitions": 5*13*len(seq), "fixed": str(ranked.exposure(ranked.FIXED)),
            "sorted_sha256": sha256(b"".join(seq)).hexdigest(),
            "eligible_sha256": sha256(b"".join(approved)).hexdigest()}


def switch_bound(program, n=16):
    table = ranked.table(program)
    kernel = [[int(x) for x in np.bincount(row[1:], minlength=5)] for row in table]
    probs = [0, 0, 0, 0, 1]
    result = []
    for step in range(n+1):
        result.append(str(Fraction(probs[-1], 12**step)))
        probs = [sum(p*k[j] for p, k in zip(probs, kernel)) for j in range(5)]
    return result


if __name__ == "__main__":
    print(certificate())
