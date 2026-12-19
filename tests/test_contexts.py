import numpy as np
import pytest

from axiom.memory.contexts import SensorBank, labelled, from_answers
from datasets import CODE


def test_protected_source_and_snapshot():
    bank = SensorBank(3)
    original = bank.directions
    assert np.array_equal(SensorBank.restore(bank.snapshot()).directions, original)
    for i in (1, 2, 3):
        bank.append(np.roll(CODE, i, axis=1)/4)
    assert len(bank.directions) == 3
    assert np.array_equal(bank.directions[:1], original)
    assert np.array_equal(bank.directions[1], np.roll(CODE, 2, axis=1)/4)
    copy = SensorBank.restore(bank.snapshot())
    assert len(bank.snapshot()) == 134
    assert np.allclose(copy.directions, bank.directions)
    for raw in (bank.snapshot()[:-1], b"AXC1"+bytes([4, 1])+bytes(64), b"other", bank.snapshot()+b"x"):
        with pytest.raises(ValueError):
            SensorBank.restore(raw)


def test_exact_masks_and_known_context():
    labels = np.arange(4)
    mask = np.eye(16, dtype=bool)[[1, 11]].reshape(2, 4, 4)
    vectors = from_answers(CODE.reshape(2, 2, 16), mask)
    assert np.array_equal(vectors, labelled(CODE, labels))
    b = SensorBank()
    b.append(-vectors)
    a = b.infer(-CODE[None], [[3, 2, 1, 4, 7]], context=1)
    assert a.contexts[0, 1] == 1 and a.answers.item() == 7
    assert np.array_equal(a.symbols[0], labels)
    recovered = b.infer(-CODE[None], [[3, 2, 1, 4, 7]])
    assert recovered.contexts[0, 1] > 0.99
    assert np.allclose(recovered.probabilities.sum(1), 1)
    with pytest.raises(ValueError):
        b.append(CODE)
    with pytest.raises(ValueError):
        labelled(CODE, [1, 1, 1, 1])
    with pytest.raises(ValueError):
        b.infer(np.full((1, 2, 16), np.nan), [[0, 1, 2]])


def test_stream_is_causal_and_chunk_invariant():
    from axiom.router.stream import Stream, forward
    evidence = np.array([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]])
    assert np.allclose(forward(evidence, 1), evidence)
    assert np.allclose(forward(evidence)[:2], forward(evidence[:2]))
    bank = SensorBank()
    bank.append(-CODE/4)
    rng = np.random.default_rng(345)
    x = rng.normal(size=(10, 2, 16))
    values = rng.integers(8, size=(10, 3))
    combined = Stream(bank).run(x, values)
    stream = Stream(bank)
    bank.append(CODE/4)
    left = stream.run(x[:3], values[:3])
    right = stream.run(x[3:], values[3:])
    for field in range(2):
        assert np.allclose(np.concatenate([left[field], right[field]]), combined[field])
    stream.reset()
    assert np.allclose(stream.posterior, [.5, .5])
