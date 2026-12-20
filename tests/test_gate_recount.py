"""The stand-alone verifier must reject plausible changes to archived decisions."""
from fractions import Fraction
import numpy as np
import pytest

from scripts import check_gate_scores as check


def test_gate_recount_uses_incoming_level():
    rule = bytes.fromhex("23232727")
    assert check.limit(rule) == Fraction(16, 5201)
    thin = np.zeros(128, dtype="u1")
    rank = np.full_like(thin, 2)
    rank[0] = 0
    expected = np.full_like(rank, 227)
    expected[:4] = [0, 155, 179, 203]
    strict, free = np.zeros_like(rank), np.ones_like(rank)
    chosen = free.copy()
    chosen[:5] = 0
    def count():
        return check.check_level(rule, thin, rank, expected, chosen, strict, free)
    assert count() == 123
    chosen[4] = 1
    with pytest.raises(ValueError, match="readout"):
        count()
    chosen[4] = 0
    expected[5] = 203
    with pytest.raises(ValueError, match="recurrence"):
        count()
    rank[7] = 3
    with pytest.raises(ValueError, match="ranks"):
        count()


def test_gate_recount_paired_interval():
    x = np.zeros((20, 160), dtype="u2")
    y = np.full_like(x, 32)
    assert check.difference(x, y) == [-.25]*3
    x[:10, :80] = 128
    mean, lo, hi = check.difference(x, y)
    assert mean == 0 and lo < 0 < hi and lo == -hi
    assert hi == pytest.approx(2.0930240544083087*.25*(1/19+1/159)**.5)
