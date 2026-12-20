from itertools import combinations, combinations_with_replacement

import numpy as np
import pytest

from axiom.memory.posterior import (LIMIT, OFFSET, MODES, SIZES, encode, decode, info, stream,
                                    rank, unrank)


def test_enumerative_roundtrip_and_reserved_codes():
    assert LIMIT == 16681266 < 2**24
    for n in range(1, 10):
        for k in range(n+1):
            for choice in combinations(range(n), k):
                assert unrank(rank(choice), k, n) == list(choice)
    for left, right in zip(OFFSET, OFFSET[1:]):
        for code in (left, right-1):
            value = decode(code.to_bytes(3, "little"))
            assert abs(value.sum()-1.) < 1e-12
    for bad in (b"", b"abc1", LIMIT.to_bytes(3, "little"), bytes([255]*3)):
        with pytest.raises(ValueError):
            decode(bad)
    with pytest.raises(ValueError):
        decode(bytes(3), "uniform_set")
    with pytest.raises(ValueError):
        encode(np.ones(24))


def test_closest_union_and_lattice_objective():
    rng = np.random.default_rng(782)
    candidates = []
    for d in range(1, 9):
        for values in combinations_with_replacement(range(4), d):
            candidates.append(np.bincount(values, minlength=24)/d)
    for p in rng.dirichlet(np.ones(4), size=20):
        row = np.pad(p, (0, 20))
        closest = np.min(np.sum((np.stack(candidates)-row)**2, axis=1))
        assert abs(np.sum((decode(encode(row))-row)**2)-closest) < 1e-12
    for size in SIZES:
        x = np.zeros(24)
        x[rng.choice(24, size=size, replace=False)] = 1/size
        raw = encode(x)
        assert info(raw)[0] == "subset"
        assert np.array_equal(decode(raw), x)


def test_actual_stream_and_resume():
    x = np.random.default_rng(9244).uniform(.1, 1, (64, 24))**3
    for name in MODES:
        priors, raw, diagnostics = stream(x, name)
        resumed = stream(x[16:], name, initial=raw[15].tobytes())
        for actual, expected in zip(resumed, (priors, raw, diagnostics), strict=True):
            assert np.array_equal(actual, expected[16:])
        for i, likelihood in enumerate(x):
            post = priors[i]*likelihood
            post /= post.sum()
            packed = raw[i].tobytes()
            assert len(packed) == 3 and encode(post, name) == packed
            assert abs(np.sum((post-decode(packed, name))**2)-diagnostics[i, 0]) < 1e-12
            if name == "union":
                old = decode(encode(post, "lattice"), "lattice")
                assert np.sum((post-old)**2)+1e-12 >= diagnostics[i, 0]
                assert diagnostics[i, 1] >= 0.
