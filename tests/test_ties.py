from itertools import combinations

import numpy as np
import pytest

from experiments.ties import likelihood, broken, trace


def test_masked_product_cancel_exact():
    rng = np.random.default_rng(849)
    a, b = rng.random((2, 120, 4, 4))
    a, b = a/a.sum(2, keepdims=True), b/b.sum(2, keepdims=True)
    erased = np.zeros((120, 4), dtype=bool)
    for j, pair in enumerate(combinations(range(4), 2)):
        erased[20*j:20*(j+1), pair] = True
    with pytest.raises(ValueError):
        likelihood(a, b, erased, True)
    a[erased] = .25
    original = likelihood(a, b, erased)
    fixed = likelihood(a, b, erased, True)
    assert not broken(fixed, erased).any()
    np.testing.assert_allclose(fixed, 16*original, rtol=1e-14)
    y = trace(a, b, erased, 8, True)
    assert not y["broken"].any() and y["byte"].shape == (120, 1)
