from itertools import product

import numpy as np

from axiom.router import exchange as ex
from axiom.router import ranked
from axiom.quantisation import fixed
from experiments import evaluate_exchange as trial


def test_shared_orientation_variance_exact():
    real = np.array([[1, 0, -1], [1, 0, 1], [1, 1, -1]])
    flip = np.array([[-1, 1, 0], [-1, -1, 0], [-1, 0, 1]])
    stat = trial.conditional(real, flip)
    values = [np.where(bits, real, flip).mean() for bits in product((0, 1), repeat=3)]
    assert np.isclose(stat["conditional_mean"], np.mean(values))
    assert np.isclose(stat["orientation_sd"], np.std(values))


def test_metrics_fixture_uses_one_cell_per_stream_and_model():
    cfg = {"test_streams": 160, "length": 2, "schedule": ["drift", "independent"]}
    y = np.arange(320).astype("u1")
    m = np.tile([True, False, True, False], (len(y), 1))
    shape = (20, 2, len(y))
    ids = np.full(shape, 154, dtype="u1")
    orders = np.broadcast_to(y, (20, 2, len(trial.METHODS), len(y))).copy()
    alt = ex.flip(y, m)
    for k in ("rank", "repeat", "constrained", "budget_control", "strict155", "strict251"):
        orders[:, :, trial.METHODS.index(k)] = alt
    data = {"orders": orders, "truth": y, "mirror": alt, "returns": np.ones((2, len(y)), dtype=bool),
            "thin": ids, "repeat": ids, "constrained": ids, "budget_control": ids}
    metrics, counts = trial.summarize(data, cfg, 1)
    assert counts["independent_both_order"].shape == (20, len(trial.METHODS), 160)
    assert counts["independent_both_order"].dtype == "<u2"
    assert metrics["rates"]["order"]["constrained"]["paired_minus_frame"]["mean"] == 0.
    assert metrics["contrasts"]["delivery"]["constrained_minus_frame"]["mean"] < 0


def test_fixture_constant_gate_agrees_with_rank():
    rng = np.random.default_rng(1732)
    counts = fixed.probabilities(rng.normal(size=(256*8, 4))).reshape(256, 8, 4)
    counts[:, 2:4] = 1
    out = trial.trial(counts[:, :4], counts[:, 4:], 128, {k: ranked.FIXED for k in trial.KINDS})
    for name in trial.KINDS:
        assert np.array_equal(out[name], out["thin"])
        assert np.array_equal(out["orders"][trial.METHODS.index(name)], out["orders"][trial.METHODS.index("rank")])
