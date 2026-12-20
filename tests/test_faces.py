from collections import Counter

import numpy as np
import pytest

from axiom.memory import faces
from axiom.connectome import wiring


def test_supports_closed_and_counted():
    family = faces.family("byte")
    assert Counter(x.bit_count() for x in family.masks.tolist()) == {
        1: 24, 2: 168, 4: 18, 6: 16, 12: 24, 24: 1}
    supports = set(faces.family("graph").masks.tolist())
    assert len(supports) == 7443 and set(family.masks.tolist()) <= supports
    assert set(wiring.catalogue()) <= supports
    for kind in ("byte", "graph"):
        f = faces.family(kind)
        for start in range(0, len(f.masks), 256):
            p = f.weights[:, start:start+256].T
            state, fallback = faces.encode(p, kind)
            assert not fallback.any()
            np.testing.assert_array_equal(p, faces.decode(state, kind))


@pytest.mark.parametrize("method", list(faces.BYTES))
def test_states_resume_and_choices(method):
    rng = np.random.default_rng(9894)
    x = rng.random((12, 18, 24))**5
    a, b, c = faces.stream(x, method)
    t, u, v = faces.stream(x[:, 9:], method, initial=b[:, 8].copy())
    for left, right in ((a, t), (b, u), (c, v)):
        np.testing.assert_array_equal(left[:, 9:], right)
    real = x.reshape(-1, 24)
    p = real/real.sum(1, keepdims=True)
    code, _ = faces.encode(p, method)
    q = faces.decode(code, method)
    if method in ("byte", "graph"):
        f = faces.family(method)
        full = f.weights[:, f.exhaustive(p)].T
    elif method in ("confidence", "mode"):
        distribution = faces.decode(np.arange(24 if method == "mode" else 241, dtype="u1")[:, None], method)
        full = distribution[((p[:, None]-distribution)**2).sum(2).argmin(1)]
    else:
        from axiom.memory.posterior import encode
        assert bytes(code.ravel()) == b"".join(encode(row, "uniform_set") for row in p)
        return
    np.testing.assert_allclose(((p-full)**2).sum(1), ((p-q)**2).sum(1), atol=2e-12)


def test_bad_codes():
    for method, code in (("byte", [251]), ("graph", [1, 0]), ("set", [0, 0, 0]),
                         ("mode", [24]), ("confidence", [241]), ("byte", [0, 0])):
        with pytest.raises(ValueError):
            faces.decode(np.array([code], dtype="u1"), method)
    # Identity with an extra edge not belonging to a matching.
    with pytest.raises(ValueError):
        faces.decode(np.array([[0x23, 0x84]], dtype="u1"), "graph")
    with pytest.raises(ValueError):
        faces.encode(np.full((1, 24), np.nan), "byte")
    with pytest.raises(ValueError):
        faces.stream(np.ones((3, 4, 24)), "byte", initial=np.zeros((1, 1), dtype="u1"))


def test_two_independent_working_blocks():
    from experiments.faces import draw, one, read, CONFIG
    cfg = dict(read(CONFIG), seed=11, streams=5)
    labels = (np.arange(4),)*2
    sensors = (.99*np.eye(4)+.0025,)*2
    data = draw(cfg, labels, 0)
    y = one(data, sensors, "drift", 128, True)
    last = {k: v[..., 512:] if k in ("links", "lag") else v[512:] for k, v in data.items()}
    z = one(last, sensors, "drift", 128, False)
    assert np.array_equal(y["words"][:, 512:], z["words"])
