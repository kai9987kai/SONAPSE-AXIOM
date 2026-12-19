"""Causal across-program context filtering for a calibrated AXC1 bank."""
import numpy as np


def forward(evidence, hazard=0.05, prior=None):
    """Filter strictly in order, mixing each previous posterior with a uniform reset."""
    p = np.asarray(evidence, dtype=np.float64)
    if (p.ndim != 2 or not 1 <= len(p) <= 4096 or not 1 <= p.shape[1] <= 8 or not np.isfinite(p).all()
            or np.any(p < 0) or not np.allclose(p.sum(1), 1) or not 0 < hazard <= 1):
        raise ValueError("invalid emissions or hazard")
    k = p.shape[1]
    previous = np.full(k, 1/k) if prior is None else np.asarray(prior, dtype=np.float64)
    if previous.shape != (k,) or np.any(previous < 0) or not np.isclose(previous.sum(), 1):
        raise ValueError("invalid initial posterior")
    out = np.empty_like(p)
    for i, row in enumerate(p):
        weights = row * ((1-hazard)*previous + hazard/k)
        out[i] = previous = weights / weights.sum()
    return out


class Stream:
    """Retain only the context posterior. The memory bank is frozen for this stream."""
    def __init__(self, bank, hazard=0.05, source_decoder=None):
        self._bank = type(bank)(bank.capacity)
        for directions in bank.directions[1:]:
            self._bank.append(directions)
        self.hazard = hazard
        self.decoder = source_decoder
        self.reset()

    def reset(self):
        k = len(self._bank.directions)
        self.posterior = np.full(k, 1/k)

    def run(self, sensors, operands):
        result = self._bank.infer(sensors, operands, source_decoder=self.decoder)
        weights = forward(result.contexts, self.hazard, self.posterior)
        answers = np.zeros_like(result.probabilities)
        for i in range(weights.shape[1]):
            scores = self._bank.infer(sensors, operands, source_decoder=self.decoder, context=i)
            answers += weights[:, i, None] * scores.probabilities
        self.posterior = weights[-1].copy()
        return answers, weights
