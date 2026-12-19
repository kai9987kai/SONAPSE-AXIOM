"""Infer one shared hidden digit-to-operation permutation from terminal answers.

All 24 mappings are explicit. No observation API accepts a ground-truth mapping.
Each batch item is an independent episode. Scores assume conditionally independent
glyph identities given their images and one common mapping throughout the episode.
"""
from functools import lru_cache
from itertools import permutations
import numpy as np

from axiom.compiler.probes import catalogue

MAPS = np.asarray(list(permutations(range(4))), dtype=np.intp)
INVERSE = np.argsort(MAPS, axis=1)
INDICATORS = np.eye(4)[MAPS].reshape(24, 16)
for _item in (MAPS, INVERSE, INDICATORS):
    _item.flags.writeable = False


def _distribution(values, shape):
    a = np.asarray(values, dtype=np.float64)
    if (a.shape != shape or not np.isfinite(a).all() or np.any(a < 0)
            or not np.allclose(a.sum(axis=-1), 1, rtol=0, atol=1e-8)):
        raise ValueError("invalid probability distribution")
    return a


def _h(p):
    return -p * np.log2(np.maximum(p, 1e-300))


@lru_cache(maxsize=1)
def _partitions():
    # Share equal subsets of compatible programs across 512 probes and 8 outputs.
    mask = catalogue().answers[:, None, :] == np.arange(8)[None, :, None]
    cells, inverse = np.unique(mask.reshape(-1, 16), axis=0, return_inverse=True)
    return cells.astype(np.float64), inverse.reshape(512, 8)


def pair_mass(probabilities):
    a = np.asarray(probabilities)
    if a.ndim != 3 or not len(a):
        raise ValueError("expected a batch of visual distributions")
    a = _distribution(a, (len(a), 2, 4))
    # For each mapping, gather the digit probabilities into operation order.
    left = a[:, 0, INVERSE]
    right = a[:, 1, INVERSE]
    return (left[..., :, None] * right[..., None, :]).reshape(len(a), 24, 16)


class MappingMemory:
    """A bounded posterior bank. Each episode needs 24 float64 values."""

    def __init__(self, count=1, posterior=None):
        if type(count) is not int or not 1 <= count <= 256:
            raise ValueError("mapping batch outside 1–256")
        if posterior is None:
            self._weights = np.full((count, 24), 1/24)
        else:
            self._weights = _distribution(posterior, (count, 24)).copy()

    @property
    def weights(self):
        return self._weights.copy()

    def scores(self, pair, policy):
        """Score every three-bit operand triple before asking the external oracle."""
        mass = pair_mass(pair)
        if len(mass) != len(self._weights):
            raise ValueError("mismatched episode count")
        cells, partition = _partitions()
        prior = self._weights[:, None, :]
        if policy == "information":
            # Mutual information between the terminal response and the mapping.
            likelihood = cells @ mass.transpose(0, 2, 1)
            contribution = _h((prior * likelihood).sum(2)) - (prior * _h(likelihood)).sum(2)
        elif policy == "future":
            # Expected Bayes accuracy on the next uniformly drawn, known digit.
            joint = (prior * mass.transpose(0, 2, 1)) @ INDICATORS
            possible = (cells @ joint).reshape(len(mass), len(cells), 4, 4)
            contribution = possible.max(axis=3).mean(axis=2)
        else:
            raise ValueError("unknown adaptive policy")
        return contribution[:, partition].sum(axis=2)

    def select(self, pair, policy):
        # Round only for stable tie resolution of equal mathematical scores.
        return self.scores(pair, policy).round(12).argmax(axis=1)

    def observe(self, pair, indices, answers):
        """Bayes update using only the two visual distributions and public transcript."""
        ids = np.asarray(indices)
        y = np.asarray(answers)
        n = len(self._weights)
        if (ids.shape != (n,) or y.shape != (n,) or not np.issubdtype(ids.dtype, np.integer)
                or not np.issubdtype(y.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= 512)
                or np.any(y < 0) or np.any(y > 7)):
            raise ValueError("invalid calibration transcript")
        mass = pair_mass(pair)
        if len(mass) != n:
            raise ValueError("mismatched episode count")
        mask = catalogue().answers[ids] == y[:, None]
        likelihood = (mass * mask[:, None, :]).sum(axis=2)
        posterior = self._weights * likelihood
        evidence = posterior.sum(axis=1, keepdims=True)
        if np.any(evidence <= 0):
            raise ValueError("inconsistent mapping evidence")
        self._weights = posterior / evidence
        return evidence.ravel()

    def marginal_map(self):
        """One digit-to-operation matrix per episode, for the independence ablation."""
        return (self._weights @ INDICATORS).reshape(-1, 4, 4)


def deployment_posterior(probabilities, mix=0.01):
    a = np.asarray(probabilities)
    if not 0 <= mix <= 1 or a.ndim == 0 or a.shape[-1] != 4:
        raise ValueError("invalid glyph uncertainty")
    return (1-mix)*_distribution(a, a.shape) + mix/4
