import numpy as np
import pytest

from axiom.connectome import wiring as w
from axiom.connectome.courier import prepare, predict, numerical, METHODS
from environments.courier import Courier
from scripts.check_courier import verify_paths, missing_limit
from scripts.check_wiring import graph_counts


def test_wiring_counts_and_reserved_codes():
    result = graph_counts()
    assert (result["distinct_rankings"], result["minimum_fixed_bits"]) == (899375, 20)
    for i in (0, 1, 30, 10000, 832722, 899374):
        v = i.to_bytes(3, "little")
        assert w.encode(w.decode(v)) == v
    for code in (b"", bytes(4), bytes([255]*3), (899375).to_bytes(3, "little")):
        with pytest.raises(ValueError):
            w.decode(code)
    for value in (bytes(7), bytes([255]*8)):
        with pytest.raises(ValueError):
            w.strengths(value)
    for a, b in (([-1]*4, [0]*4), ([0, 1, -1, -1], [0]*4)):
        with pytest.raises(ValueError):
            w.observation(a, b)
    with pytest.raises(ValueError):
        w.update(bytes(3), 0)


def test_posterior_and_wiring_predictions():
    n = 19
    rng = np.random.default_rng(24)
    labels = rng.integers(4, size=(n, 4))
    a = .99*np.eye(4)[labels]+.0025
    mask = np.argsort(rng.random((n, 4)), axis=1) < 2
    perm = np.array([2, 0, 3, 1])
    b = a[:, np.argsort(perm)]
    s = prepare(a, b, mask)
    result = predict(s, 7)
    assert np.allclose((s.speech[:, None]*s.images).sum(2), s.likelihood, rtol=0, atol=1e-12)
    assert all(m & (1 << w.ORDER.index(tuple(perm))) for m in result["masks"][:, 2])
    assert np.array_equal(result["words"][METHODS.index("mask")], result["words"][METHODS.index("ordinal")])
    assert not result["inconsistent"].any()
    erased = a.copy()
    erased[mask] = np.nan
    for k, values in predict(prepare(erased, b, mask), 7).items():
        assert np.array_equal(result[k], values)
    for hazard in (0., .08, 1.):
        prior, post = numerical(s.likelihood, 7, hazard)
        for i in range(n):
            expected = np.full(24, 1/24) if i % 7 == 0 else (1-hazard)*post[i-1]+hazard/24
            assert np.allclose(expected, prior[i])
    with pytest.raises(ValueError):
        prepare(a, b, ~np.zeros_like(mask))
    with pytest.raises(ValueError):
        numerical(np.zeros((4, 24)), 7)


def test_motion_and_erasure_ceiling():
    result = verify_paths()
    assert result["queue_comparisons"] == 1024
    assert missing_limit()["2"] == {"correct": 160, "of": 256}
    instance = Courier(253, 7)
    metrics, steps = instance.run((2, 2, 2, 2), trace=True)
    assert metrics[0] and metrics[1] >= metrics[3]+4
    assert sum(row["action"] == "collect" for row in steps) == 4
    assert steps[-1]["position"] == instance.describe()["depot"]
    for plan in ((), (0, 1, 2, 4), (-1, 0, 3, 2)):
        with pytest.raises(ValueError):
            instance.run(plan)
