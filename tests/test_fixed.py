from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product
from math import prod

import numpy as np
import pytest

from axiom.quantisation import courier, fixed
from axiom.runtime import ROOT

P = tuple(permutations(range(4)))
X = tuple(product(range(4), repeat=4))
M = tuple(int(x) for x in fixed.MASKS)
ALL = tuple(tuple(i for i in range(24) if mask & (1 << i)) for mask in M)


def oracle(a, b, start):
    """Independent Cartesian enumeration. No bounded arithmetic or array indexing tables."""
    a, b = a.tolist(), b.tolist()
    support = ALL[start]
    w = [1 if len(support) == 24 or i not in support else 1+276//len(support) for i in range(24)]
    components, posterior = [], []
    for i, p in enumerate(P):
        rows = [[u*v for u, v in zip(a[j], b[p[j]])] for j in range(4)]
        components.append([w[i]*prod(rows[t][x[t]] for t in range(4)) for x in X])
        posterior.append(sum(components[-1]))
    joint = list(map(sum, zip(*components)))
    proposal = max(components, key=max)
    candidate = proposal.index(max(proposal))
    upper = sum(max(v for j, v in enumerate(c) if j != candidate) for c in components)
    def gain(s):
        return Fraction(2*sum(posterior[j] for j in s)-sum(posterior), len(s))

    return {"state": ALL.index(max(ALL, key=gain)), "word": joint.index(max(joint)),
            "candidate": candidate, "candidate_mass": joint[candidate], "upper": upper,
            "strict": joint[candidate] > upper}


def counts(n=24):
    rng = np.random.default_rng(8749)
    values = rng.multinomial(508, [.25]*4, size=(n, 2, 4))+1
    values[0] = 128
    values[1:4] = [509, 1, 1, 1]
    values[2, 1, 1] = [1, 509, 1, 1]
    values[3, 1, 0] = [1, 1, 1, 509]
    values[4] = [255, 255, 1, 1]
    for i, pair in zip(range(n), list(combinations(range(4), 2))*n):
        values[i, 0, list(pair)] = 1
    return values[:, 0], values[:, 1]


def test_big_integer_scores_and_projection():
    a, b = counts()
    before = [250, 0, 5, 24, 200, 220, 230, 249]*3
    after = fixed.memory(fixed.likelihood(a, b)[:, None], before)
    answers = fixed.decide(a, b, before)
    for i, start in enumerate(before):
        expected = oracle(a[i], b[i], start)
        assert int(after[i, 0]) == expected.pop("state")
        assert {k: v[i].item() for k, v in answers.items()} == expected
    assert answers["word"][0] == 0 and not answers["strict"][0]
    assert int(answers["candidate_mass"][1]) == 300*509**6 < 300*512**6 < 2**63
    assert answers["strict"][1]


def test_exhaustive_uniform_step_and_resume():
    assert len(ALL) == 251 and sorted(set(map(len, ALL))) == [1, 2, 4, 6, 12, 24]
    assert np.array_equal(fixed.PREDICT.sum(1), np.array([300]*250+[24]))
    start = np.arange(251)
    a = np.full((251, 4, 4), 128)
    b = a.copy()
    a[:, (0, 2)] = 1
    evidence = fixed.likelihood(a, b)
    assert (evidence == 512**4//16).all()
    assert np.array_equal(start, fixed.memory(evidence[:, None], start)[:, 0])
    decisions = fixed.decide(a, b, start)
    assert not decisions["strict"].any() and not decisions["word"].any()
    a, b = counts()
    observations = fixed.likelihood(a, b)[None]
    s = fixed.memory(observations)
    for i in range(1, 24):
        assert np.array_equal(s[:, i:], fixed.memory(observations[:, i:], s[:, i-1]))


def test_scale_and_square():
    z = np.random.default_rng(514).uniform(-15, 15, (2048, 4))
    z[:3] = [[0, 0, 0, 0], [0, 0, 0, -100], [100, 0, 0, 0]]
    y = fixed.probabilities(z)
    # Three tied large classes each leave .24, the remaining class .28.
    assert y[:3].tolist() == [[128]*4, [170, 170, 170, 2], [508, 2, 1, 1]]
    assert np.array_equal(fixed.probabilities(z[:3]), y[:3])
    for a in (np.zeros((4,)), [[1, 1, 1, float("nan")]], [[1, 1, 1, 1e30]]):
        with pytest.raises(ValueError):
            fixed.probabilities(a)


def test_reject():
    a, b = counts()
    for state in ([-1]*24, [True]*24, [251]*24, [2.]*24, [1], [255]*24):
        with pytest.raises(ValueError):
            fixed.decide(a, b, state)
    for wrong in (a+1, a*0, a.astype(float), b, a[:, :, 1:], a[:0]):
        with pytest.raises(ValueError):
            fixed.likelihood(wrong, b)
    with pytest.raises(ValueError):
        fixed.memory(np.full((1, 1, 24), 512**4+1))


@pytest.mark.parametrize("key", ["0123", "6789"])
def test_axf1(key, tmp_path):
    original = (ROOT/f"exports/AXIOM-COURIER-{key}/model.axw").read_bytes()
    raw = fixed.encode(*courier.sections(original))
    assert raw[:4] == b"AXF1" and raw[32:-32] == original[32:-32] and len(raw) == 4976
    model = fixed.decode(raw)
    x = np.zeros((2, 104), "f4")
    y = np.zeros((4, 64), "u1")
    for r in [3, 5, 6, 9, 10, 12]:
        assert model.predict(r, x, y)["state"] == 250
    for r, s in [(1, 0), (12, 251), (12, True), (17, 0)]:
        with pytest.raises(ValueError):
            model.predict(r, x, y, s)
    for bad in [original, b"", raw[:-1], raw+b"\x00", raw[:200]+bytes(20)+raw[220:]]:
        with pytest.raises(ValueError):
            fixed.decode(bad)
    for i in list(range(32))+[32, 37, 3688, 3694]:
        data = bytearray(raw[:-32])
        data[i] ^= 1
        with pytest.raises(ValueError):
            fixed.decode(bytes(data)+sha256(data).digest())
    (tmp_path/"model.axf").write_bytes(raw)
    assert fixed.inspect(tmp_path)["sha256"] == sha256(raw).hexdigest()
    (tmp_path/"extra").touch()
    with pytest.raises(ValueError):
        fixed.inspect(tmp_path)
