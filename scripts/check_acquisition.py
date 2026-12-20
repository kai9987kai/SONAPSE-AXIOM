"""Independent integer check of the four-position transposed correspondence calculation."""
from functools import lru_cache
from itertools import permutations, product
import json

import numpy as np

from axiom.router.acquisition import compile_scores, contract, optimal, certify, GUARD
from axiom.router.alignment import answers, combine, WORDS
from experiments.binding import world_table

CODES = tuple(product(range(4), repeat=4))
ROTATE = [tuple((i+k) % 4 for i in range(4)) for k in range(4)]
PERMUTE = tuple(permutations(range(4)))


def ordinary(x, u):
    v = int(x[0])
    for k, b in enumerate(x[1:]):
        b = int(b)
        v = ((v+b) % 8, v ^ b, min(v, b), max(v, b))[u[k % 4]]
    return v


def integer_scores(voice, x):
    """Direct integer sum over the identity, four rotations and 24 permutations.

    Rows of voice have sum 32. At a one-hot optical vertex the matching
    coordinate is 397/400 and each other coordinate is 1/400.
    """
    denomin = (32**4)*(400**4)*24
    base = np.zeros((256, 8), dtype=object)
    for i, u in enumerate(CODES):
        a = 1
        for j, value in enumerate(u):
            a *= int(voice[j][value])
        base[i, ordinary(x, u)] = a
    v = np.asarray(CODES)
    # Construct the direct unsmoothed likelihood for all input/latent pairs.
    equal = np.sum(v[:, None, :] == v[None, :, :], axis=2)
    values = np.array([397**n for n in range(5)], dtype=np.int64)[equal]
    indices = np.array([64, 16, 4, 1])
    weighted = 24*values
    for rotation in ROTATE:
        weighted += 6*values[:, v[:, rotation]@indices]
    for perm in PERMUTE:
        weighted += values[:, v[:, perm]@indices]
    # Arbitrary-precision sum independent of the NumPy float64 transform.
    z = 24*400**4 + 256*weighted
    out = np.zeros((256, 8), dtype=object)
    for k in range(256):
        y = ordinary(x, CODES[k])
        out[:, y] += z[:, k].astype(object)*base[k, y]
    assert int(out.sum()) == 1024*denomin
    return out, denomin


def exact_policy(values, denom):
    """Independent scalar recursion using integer costs and tuples of available rows."""
    weight = [sum(row) for row in values]
    labels = []
    for row in values:
        winner = max(range(8), key=lambda i: row[i])
        gap = row[winner]-max(row[:winner]+row[winner+1:])
        labels.append(winner if gap*100000000 > denom else -1)

    @lru_cache(maxsize=None)
    def recurse(ids, unseen):
        first = labels[ids[0]]
        if not unseen or (first >= 0 and all(labels[i] == first for i in ids)):
            return 0, -1
        cost = sum(weight[i] for i in ids)
        options = []
        for j in unseen:
            child = tuple(x for x in unseen if x != j)
            below = sum(recurse(tuple(i for i in ids if CODES[i][j] == letter), child)[0]
                        for letter in range(4))
            options.append((cost+below, j))
        return min(options)

    cost, slot = recurse(tuple(range(256)), (0,1,2,3))
    return cost/sum(weight), slot


def check():
    if GUARD != 1e-8:
        raise ValueError("expected matching guards")
    rng = np.random.default_rng(390051)
    x = rng.integers(8, size=(6,9))
    voice = rng.multinomial(28, [.25]*4, size=(6,4))+1
    voice[0] = np.full((4,4), 8)
    voice[1] = np.eye(4, dtype=int)*28+1
    p = voice/32
    t = world_table(x, [0,1,2,3]*2)
    scores = compile_scores(p, t)
    result = optimal(scores, controls=True)
    worst = 0.
    for i in range(len(p)):
        ref, scale = integer_scores(voice[i], x[i])
        y = scores[i].reshape(256, 8)
        error = float(np.abs(ref.astype("f8")/scale-y).max())
        if error > 1e-11:
            raise ArithmeticError("integer witness disagrees")
        table = np.repeat(t[i:i+1], 256, axis=0)
        before = np.repeat(p[i:i+1], 256, axis=0)
        optical = .99*np.eye(4)[WORDS]+.0025
        joined = combine(before, optical)[0]["mixture"]
        direct = answers(joined, table)
        deviation = float(np.abs(y/y.sum(-1, keepdims=True)-direct).max())
        expected, choice = exact_policy(ref.tolist(), scale)
        if (deviation > 1e-12 or abs(expected-result.expected[i]) > 1e-12
                or choice != result.next_slot[i]):
            raise ArithmeticError("forward or independent policy discrepancy")
        worst = max(worst, error)
    assert np.all(result.expected <= result.fixed+1e-12)
    assert np.all(result.expected <= result.information+1e-12)
    raw = rng.dirichlet([1]*4, size=(len(p),4))
    state = scores
    for k in range(4):
        state = contract(state, 0, raw[:, k])
    direct = answers(combine(p, .99*raw+.0025)[0]["mixture"], t)
    assert np.allclose(state/state.sum(1, keepdims=True), direct, rtol=0, atol=1e-12)
    assert np.array_equal(certify(state)[0], direct.argmax(1))
    return {"vertex_words": 256*len(voice), "answer_entries": 256*len(voice)*8,
            "trees": len(voice), "max_score_difference": worst,
            "exact_expected_costs": result.expected.tolist(), "decisions": result.next_slot.tolist()}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
