import numpy as np
import pytest

from axiom.router.deferred import DeferredRouter, MAX_LENGTH, dense, common, MODES
from scripts.check_deferred import check


def test_vertex_comparisons_and_delayed_influence():
    result = check()
    assert result["hard_current_forecasts"] == 9216
    assert result["earlier_hard_forecasts"] == 9984
    assert result["counterexample"]["second_answer_full"] != result["counterexample"]["second_answer_drop"]
    assert common(np.eye(8))[0] == -1
    assert common(np.ones((1, 8)))[0] == -1
    assert common(np.eye(8)[[2]*5])[0] == 2


def test_causal_callback_honours_prefix_and_no_repeat():
    rng = np.random.default_rng(11)
    n = 64
    a = .99*rng.dirichlet(np.full(4, .01), size=(n, 4))+.0025
    b = rng.dirichlet(np.full(4, .01), size=(n, 4))
    labels = rng.integers(8, size=(n, 256))
    ref = dense(a, b, labels)[0].argmax(1)
    for mode in MODES:
        traces = []
        for length in (n, 19):
            recorder = np.full((length, 4), -1)
            router = DeferredRouter(length, mode)
            steps = []

            def read(j, k):
                assert 0 <= j <= t and k in range(4) and recorder[j, k] == -1
                recorder[j, k] = t
                return b[j, k]

            for t in range(length):
                result = router.step(a[t], labels[t], read)
                assert 0 <= result.earliest <= t
                assert result.margin > 1e-8 or result.fallback
                steps.append(result)
            assert np.array_equal(recorder, router.read_at)
            changed = np.count_nonzero([s.answer for s in steps] != ref[:length])
            if mode == "discard":
                assert not (recorder > np.arange(length)[:, None]).any()
                if length == n:
                    assert changed
            else:
                assert not changed
                if length == n:
                    assert (recorder > np.arange(length)[:, None]).any()
            if mode == "whole":
                assert set(router.count.tolist()) <= {0, 4}
            traces.append((steps, recorder))
        assert traces[0][0][:19] == traces[1][0]
        assert np.array_equal(np.where(traces[0][1][:19] < 19, traces[0][1][:19], -1), traces[1][1])


def test_bounds_and_near_tie_fallback():
    for size in (0, MAX_LENGTH+1, True):
        with pytest.raises(ValueError):
            DeferredRouter(size)
    r = DeferredRouter(2)
    speech = np.full((4, 4), .25)
    # Uniform speech and images. Every answer ties.
    labels = np.tile(np.arange(8), 32)
    for _ in range(2):
        row = r.step(speech, labels, lambda j, k: speech[k])
        assert row.fallback and row.answer == 0
    assert np.array_equal(r.count, [4, 4])
    with pytest.raises(ValueError):
        r.step(speech, labels, lambda *_: None)
    broken = DeferredRouter()
    with pytest.raises(ValueError):
        broken.step(speech, labels, lambda *_: [np.nan]*4)
    with pytest.raises(ValueError):
        broken.step(speech, labels, lambda j, k: speech[k])
