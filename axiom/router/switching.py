"""Causal switching with a posterior over both context and persistence.

The bounded state is a probability table, never a buffer of past observations.
Rows index context-reset probabilities. Columns index AXC1 contexts.
"""
from dataclasses import dataclass
import numpy as np

DEFAULT_RATES = (.05, .3, 1.)


@dataclass(frozen=True)
class FilterResult:
    posterior: np.ndarray
    contexts: np.ndarray
    hazards: np.ndarray
    log_evidence: np.ndarray


def _checked(evidence, rates, share, prior):
    e = np.ascontiguousarray(evidence, dtype=np.float64)
    h = np.ascontiguousarray(rates, dtype=np.float64)
    if (e.ndim != 2 or not 1 <= len(e) <= 4096 or not 1 <= e.shape[1] <= 8
            or np.any(e <= 0) or not np.isfinite(e).all() or not np.allclose(e.sum(1), 1, atol=1e-8, rtol=0)
            or h.ndim != 1 or not 1 <= len(h) <= 8 or not np.isfinite(h).all()
            or np.any(h < 1e-8) or np.any(h > 1) or not np.isscalar(share) or not 0 <= share <= 1):
        raise ValueError("invalid emissions or persistence modes")
    shape = (len(h), e.shape[1])
    state = (np.full(shape, 1/np.prod(shape)) if prior is None
             else np.array(prior, dtype=np.float64, copy=True, order="C"))
    if (state.shape != shape or np.any(state < 0) or not np.isfinite(state).all()
            or abs(state.sum() - 1) > 1e-8):
        raise ValueError("invalid joint prior")
    return e, h, state


def switch(evidence, rates=DEFAULT_RATES, share=.01, prior=None):
    """Filter a positive context likelihood sequence (normalised per observation)."""
    rows, h, state = _checked(evidence, rates, share, prior)
    n, k = rows.shape
    contexts, hazards, logz = np.empty_like(rows), np.empty((n, len(h))), np.empty(n)
    for i, observation in enumerate(rows):
        transported = (1-share)*state + (share/len(h))*state.sum(axis=0)
        state = (1-h[:, None])*transported + (h[:, None]/k)*transported.sum(axis=1, keepdims=True)
        state *= observation
        z = state.sum()
        logz[i] = np.log(z)
        state /= z
        contexts[i], hazards[i] = state.sum(axis=0), state.sum(axis=1)
    return FilterResult(state, contexts, hazards, logz)


def path_penalty(length, changes, modes, share):
    """Extra nats sufficient to compete with a single supported mode sequence."""
    if (type(length) is not int or type(changes) is not int or type(modes) is not int
            or not 0 <= changes < length or not 1 <= modes <= 8 or not 0 <= share <= 1
            or (changes and (modes == 1 or not share))):
        raise ValueError("invalid or unsupported path")
    cost = np.log(modes) - (length-1-changes)*np.log(1-share+share/modes)
    return float(cost - changes*np.log(share/modes)) if changes else float(cost)


def conditionals(bank, sensors, operands, decoder=None):
    """Return context evidence and per-context program predictions, with no state updates.

    The existing bank remains the reference for both features and semantics. Explicit
    interventions avoid treating independent operations as independent context draws.
    """
    e = bank.infer(sensors, operands, source_decoder=decoder).contexts
    conditional = np.stack([bank.infer(sensors, operands, source_decoder=decoder, context=i).probabilities
                            for i in range(e.shape[1])], axis=1)
    return e, conditional


class AdaptiveStream:
    """Incremental AXC1 inference with an optional alternative kernel and snapshot recovery."""

    def __init__(self, bank, rates=DEFAULT_RATES, share=.01, decoder=None, kernel=switch):
        self.bank = type(bank).restore(bank.snapshot())
        self.decoder, self.kernel = decoder, kernel
        self.rates, self.share = tuple(rates), share
        self.restore()

    def restore(self, state=None):
        k = len(self.bank.directions)
        _, _, self._state = _checked(np.full((1, k), 1/k), self.rates, self.share, state)

    def snapshot(self):
        return self._state.copy()

    def run(self, sensors, operands):
        evidence, components = conditionals(self.bank, sensors, operands, self.decoder)
        step = self.kernel(evidence, self.rates, self.share, self._state)
        results = (step.contexts[:, :, None] * components).sum(axis=1)
        self._state = step.posterior.copy()
        return results, step
