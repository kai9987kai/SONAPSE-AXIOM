from itertools import permutations, product
from math import prod

import numpy as np
import pytest

from axiom.quantisation import fixed
from axiom.router import exchange as ex
from axiom.runtime import ROOT
from experiments.exchange import filter_states, decide, METHODS
from experiments.exchange_checks import certificate, swap

P = list(permutations(range(4)))
X = list(product(range(4), repeat=4))


def fake(n=128):
    r = np.random.default_rng(193)
    logits = r.normal(0, 4, size=(n*8, 4))
    x = fixed.probabilities(logits).reshape(n, 8, 4)
    a, b = x[:, :4], x[:, 4:]
    a[np.argsort(r.random((n, 4)), axis=1) < 2] = 1
    return a, b


def oracle(a, b, code):
    """Slow formula from integer factor products and all 24 by 256 pairs."""
    a, b = a.tolist(), b.tolist()
    kept = []
    for mask in fixed.MASKS.tolist():
        members = [i for i in range(24) if mask & (1 << i)]
        if len(members) == 2:
            p, q = (P[k] for k in members)
            if sum(u != v for u, v in zip(p, q)) == 3:
                continue
        kept.append(members)
    assert len(kept) == 155
    old = code if code < 155 else (code-155) % 24
    streak = 0 if code < 155 else 1+(code-155)//24
    members = kept[old]
    weights = [1 if i not in members or len(members) == 24 else 1+276//len(members) for i in range(24)]
    masses = [[prod(a[j][x[j]]*b[p[j]][x[j]] for j in range(4)) for x in X] for p in P]
    frame_scores = list(map(sum, zip(*masses)))
    scores = [sum(u*v for u, v in zip(weights, col)) for col in zip(*masses)]
    L = list(map(sum, masses))
    weighted = [v*w for v, w in zip(L, weights)]
    def objective(s):
        return (2*sum(weighted[i] for i in s)-sum(weighted))*(24//len(s))
    posterior = kept.index(max(kept, key=objective))
    rank = sum(value >= L[old] for value in L) if old < 24 else 0
    after = 155+24*min(streak, 3)+old if 0 < rank <= 6 and old == posterior else posterior
    base = frame_scores.index(max(frame_scores))
    other = X.index(swap(X[base], tuple(i for i, row in enumerate(a) if row == [1]*4)))
    strict = other if scores[other] > scores[base] else base
    return base, other, strict, scores.index(max(scores)), after, rank


def test_integer_oracle():
    a, b = fake(10)
    codes = np.array([0, 23, 29, 154, 155, 184, 207, 231, 246, 250])
    parts = ex.components(a, b)
    out = ex.decisions(parts, ex.SUPPORT[codes])
    s, r = ex.stream(fixed.likelihood(a, b)[:, None], codes)
    for i, code in enumerate(codes):
        assert oracle(a[i], b[i], int(code)) == (parts[2][i], parts[3][i], out["strict"][i],
                                                out["free"][i], s[i, 0], r[i, 0])


def test_all_incoming_bytes_match_axf_projection_and_restart():
    a, b = fake(251)
    e = fixed.likelihood(a, b)
    ids = np.arange(251, dtype="u1")
    x = np.stack([e, e[::-1]], axis=1)
    states, ranks = ex.stream(x, ids)
    assert np.array_equal(states[:, 1:], ex.stream(x[:, 1:], states[:, 0])[0])
    assert np.array_equal(ranks[:, 1:], ex.stream(x[:, 1:], states[:, 0])[1])
    scores = (e*fixed.PREDICT[ex.SUPPORT]) @ fixed.OBJECTIVE
    keep = ex.SUPPORT[:155]
    expected = keep[scores[:, keep].argmax(1)]
    assert np.array_equal(ex.SUPPORT[states[:, 0]], expected)
    parts = ex.components(a, b)
    assert np.array_equal(ex.decisions(parts, ex.SUPPORT)["free"], fixed.decide(a, b, ex.SUPPORT)["word"])
    assert np.array_equal(ex.flip(parts[3], (a == 1).all(-1)), parts[2])


def test_streak_hits_and_ties():
    evidence = np.ones((1, 6, 24), dtype="i8")
    evidence[0, :5, :2] = 10000000
    post, rank = ex.stream(evidence, [0])
    assert post.tolist() == [[155, 179, 203, 227, 227, 0]]
    assert rank.tolist() == [[2, 2, 2, 2, 2, 24]]
    assert ex.stream(evidence, [0], use_rank=False)[0][0, -1] == 227
    for n in (6, 7):
        evidence = np.ones((1, 1, 24), dtype="i8")
        evidence[0, 0, :n] = 100
        post, rank = ex.stream(evidence, [0])
        assert rank[0, 0] == n and post[0, 0] == (155 if n == 6 else 0)


def test_deployment_contract():
    model = (ROOT/"exports/AXIOM-FACES-0123/model.axf").read_bytes()
    decoder = ex.decode(model)
    obs = np.zeros((2, 104), "f4")
    images = np.zeros((4, 64), "u1")
    for policy in ("rank", "free", "strict"):
        result = decoder.predict(3, obs, images, state=250, policy=policy)
        assert result["exception"] == (policy == "rank")
        assert result["word"] == result["strict" if policy == "strict" else "free"]
    with pytest.raises(ValueError):
        ex.decode(model[:-1]+bytes([model[-1] ^ 128]))
    for state in (-1, 251, 255, 256, 1.5, True):
        with pytest.raises(ValueError):
            decoder.predict(3, obs, images, state)
    for state in ([-1], [251], [1.0], [True]):
        with pytest.raises(ValueError):
            ex.stream(np.ones((1, 1, 24), "i8"), state)
    with pytest.raises(ValueError):
        decoder.predict(9, obs, images, policy="other")
    with pytest.raises(ValueError):
        ex.stream(np.ones((1, 513, 24), "i8"))
    with pytest.raises(ValueError):
        ex.stream(np.zeros((1, 1, 24), "i8"))


def test_counterfactuals_and_batch_boundaries():
    a, b = fake(640)
    for length in (7, 256, False, 1024):
        with pytest.raises(ValueError):
            decide(a, b, length)
    out = decide(a, b, 128)
    e = fixed.likelihood(a, b)
    states = filter_states(e, 128)
    frame = out["orders"][METHODS.index("frame")]
    alt = ex.flip(frame, (a == 1).all(2))
    for name in ("strict251", "strict155"):
        y = out["orders"][METHODS.index(name)]
        assert ((y == frame) | (y == alt)).all()
    assert (out["orders"][:, ::128] == frame[::128]).all()
    for k, array in states.items():
        assert np.array_equal(out[k], array.ravel())
    for s in range(0, len(e), 128):
        assert np.array_equal(out["orders"][:, s:s+128], decide(a[s:s+128], b[s:s+128], 128)["orders"])


def test_finite_exchange_certificate():
    cert = certificate()
    assert cert["matches"] == 6*256*256
    assert cert["hidden_swaps"] == 6*24*256
    assert cert["weak_order_patterns"] == 2048 and cert["counter_patterns"] == 80
    assert cert["pure_independent_bound"] == "1/256"
