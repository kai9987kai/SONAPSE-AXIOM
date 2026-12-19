from itertools import product
import numpy as np
import pytest

from axiom.memory.contexts import SensorBank
from axiom.router.stream import forward
from axiom.router.switching import AdaptiveStream, path_penalty, switch
from axiom.runtime.switching import NativeSwitch, build
from datasets import CODE


def exhaustive(e, rates, share):
    # Direct path probabilities with no forward recursion.
    h, k = len(rates), e.shape[1]
    total = np.zeros((h, k))
    for chain in product(tuple(product(range(h), range(k))), repeat=len(e)):
        a, b = chain[0]
        prob = e[0, b] / (h*k)
        for i, (x, y) in enumerate(chain[1:], 1):
            prob *= (share/h + (a == x)*(1-share)) * (rates[x]/k + (b == y)*(1-rates[x]))
            prob *= e[i, y]
            a, b = x, y
        total[a, b] += prob
    return total


def test_joint_forward_matches_full_histories_and_fixed_control():
    e = np.array([[.25,.75], [.52,.48], [.11,.89], [.97,.03]])
    for reset in [0., .12, 1.]:
        for length in range(1,5):
            p = exhaustive(e[:length], [.05, .8], reset)
            run = switch(e[:length], [.05, .8], reset)
            np.testing.assert_allclose(p, run.posterior * np.exp(run.log_evidence.sum()), atol=1e-15)
            np.testing.assert_allclose(run.contexts[-1], run.posterior.sum(0))
    np.testing.assert_allclose(switch(e, [.05]).contexts, forward(e, .05))
    np.testing.assert_allclose(switch(e, [1.]).contexts, e)


def test_support_bound_and_continuation():
    rng = np.random.default_rng(99)
    e = rng.dirichlet(np.ones(4), size=64)
    output = switch(e)
    left = switch(e[:21])
    right = switch(e[21:], prior=left.posterior)
    assert np.array_equal(right.contexts, output.contexts[21:])
    for q in (.05, .3, 1.):
        regret = switch(e, [q]).log_evidence.sum() - output.log_evidence.sum()
        assert regret <= path_penalty(64, 0, 3, .01)
    p = None
    cost = 0
    for block, rate in zip(np.split(e, 4), (.05, .3, 1., .05)):
        part = switch(block, [rate], prior=p)
        p = part.posterior
        cost += part.log_evidence.sum()
    assert cost - output.log_evidence.sum() <= path_penalty(64, 3, 3, .01)
    for values in (np.full((1,3), 1), [[-1,2]], [[.5, float("nan")]], [[0,1]], []):
        with pytest.raises(ValueError):
            switch(values)


def test_stream_recovery_and_memory_budget():
    bank = SensorBank()
    bank.append(np.roll(bank.directions[0], 1, axis=1))
    stream = AdaptiveStream(bank)
    x, v = CODE[[[1,2],[3,0],[1,1]]], np.ones((3,3), dtype=int)
    full, _ = stream.run(x, v)
    stream.restore()
    first, _ = stream.run(x[:1], v[:1])
    snapshot = stream.snapshot()
    assert snapshot.nbytes == 3*2*8
    resumed = AdaptiveStream(bank)
    resumed.restore(snapshot)
    tail, _ = resumed.run(x[1:], v[1:])
    np.testing.assert_allclose(np.vstack([first, tail]), full)


def test_c99_parity_if_available(tmp_path):
    from shutil import which
    import sys
    cc = which("cc") or which("gcc")
    if not cc:
        pytest.skip("cc unavailable on PATH, native campaign also checks the kernel")
    native = NativeSwitch(build(cc, tmp_path / ("switch.dll" if sys.platform == "win32" else "switch.so")))
    rows = np.random.default_rng(221).dirichlet(np.ones(4), size=256)
    for share in (0, .01, 1.):
        ref, got = switch(rows, share=share), native(rows, share=share)
        for field in vars(ref):
            np.testing.assert_allclose(getattr(got, field), getattr(ref, field), atol=1e-13)
        assert np.array_equal(got.contexts.argmax(1), ref.contexts.argmax(1))
