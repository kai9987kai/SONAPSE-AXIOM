"""Exact-action optical deferral for a bounded, random-access sensor archive.

The 12-state HMM is fixed. The archive callback returns one unsmoothed optical
distribution for a previously announced (time, slot). No later frame enters
the decision at time t. See research/DEFERRED_PROTOCOL.md.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from axiom.router.acquisition import _groups
from axiom.router.alignment import mass, orbit_mean, combine, answers
from axiom.router.switching import DEFAULT_RATES, switch

SHARE = .01
GUARD = 1e-8
MODES = ("deferred", "whole", "discard")
MAX_LENGTH = 256


@lru_cache(maxsize=1)
def transition():
    """Positive row-stochastic matrix. States ordered by hazard, then regime."""
    hazard = (1-SHARE)*np.eye(3)+SHARE/3
    regime = np.array([(1-h)*np.eye(4)+h/4 for h in DEFAULT_RATES])
    matrix = np.einsum("ij,jrs->irjs", hazard, regime).reshape(12, 12)
    matrix.flags.writeable = False
    return matrix


@lru_cache(maxsize=1)
def extreme_priors():
    """The four extreme regime priors after one transition from arbitrary state."""
    h = (1-SHARE)*min(DEFAULT_RATES)+SHARE*np.mean(DEFAULT_RATES)
    p = (1-h)*np.eye(4)+h/4
    p.flags.writeable = False
    return p


def prepare(voice, table):
    """Speech-only maps for up to one episode. Each map depends only on its row."""
    a, labels = np.asarray(voice, dtype=np.float64), np.asarray(table)
    if (not 1 <= len(a) <= MAX_LENGTH or labels.shape != (len(a), 256)
            or not np.issubdtype(labels.dtype, np.integer)
            or labels.min() < 0 or labels.max() > 7):
        raise ValueError("invalid program maps")
    d = mass(a)[:, :, None]*np.eye(8)[labels]
    shaped = d.reshape(len(a), 4, 4, 4, 4, 8)
    # Symmetric smoothing commutes with every permutation of the four slots.
    for axis in range(1, 5):
        shaped = .99*shaped+.0025*shaped.sum(axis, keepdims=True)
    v = shaped.reshape(d.shape)
    scores = np.empty((len(a), 256, 4, 8))
    scores[:, :, 0] = 256*v
    for j, name in enumerate(("rotation", "permutation"), 1):
        scores[:, :, j] = 256*_groups(v, name)
    scores[:, :, 3] = d.sum(1)[:, None]
    return scores


def likelihood_vertices(voice):
    """Recover likelihoods for a past frame without its program or operand table."""
    p = mass(.99*np.asarray(voice)[None]+.0025)
    return np.column_stack((256*p[0], 256*orbit_mean(p, "rotation")[0],
                            256*orbit_mean(p, "permutation")[0], np.ones(256)))


def fold(vertices, observed):
    """Left-to-right contraction against a known soft optical report."""
    return np.tensordot(observed, vertices.reshape(4, -1, *vertices.shape[1:]), axes=1)


def common(corners):
    """Strict winner on every vertex, with a relative numerical guard."""
    v = corners.reshape(-1, 8)
    winner = int(v[0].argmax())
    lead = v[:, winner]
    rival = np.maximum(v[:, :winner].max(1, initial=0.), v[:, winner+1:].max(1, initial=0.))
    if (lead <= rival).any():
        return -1, 0.
    minimum = float(((lead-rival)/v.sum(1)).min())
    return (winner if minimum > GUARD else -1), minimum


def backward(message, *, initial=False):
    """Map possible regime likelihoods to one eight-vector per prefix vertex."""
    prior = transition()
    if initial:
        prior = prior.mean(0, keepdims=True)
    coefficients = np.einsum("ikr,kry->iry", prior.reshape(-1, 3, 4), message.reshape(3, 4, 8))
    return coefficients.transpose(1, 0, 2).reshape(4, -1)


def dense(voice, visual, table):
    """Independent forward reference. Unsmoothed optical, smoothed speech."""
    components, e = combine(voice, .99*visual+.0025)
    conditional = np.stack([answers(components[name], table) for name in
                            ("aligned", "rotation", "permutation", "voice")], axis=1)
    q = switch(e).contexts
    return (q[:, :, None]*conditional).sum(1), e, conditional


@dataclass(frozen=True)
class Step:
    answer: int
    earliest: int
    margin: float
    fallback: bool


class DeferredRouter:
    """One causal session. New sessions reset observations and state."""

    def __init__(self, capacity=MAX_LENGTH, policy="deferred"):
        if type(capacity) is not int or not 1 <= capacity <= MAX_LENGTH or policy not in MODES:
            raise ValueError("invalid episode length or read policy")
        self.policy = policy
        self.t = 0
        self.voice = np.empty((capacity, 4, 4))
        self.optical = np.zeros_like(self.voice)
        self.evidence = np.zeros((capacity, 4))
        self.count = np.zeros(capacity, dtype="u1")
        self.read_at = np.full((capacity, 4), -1, dtype="<i2")
        self.state = np.full(12, 1/12)
        self.failed = False

    @property
    def array_bytes(self):
        return sum(x.nbytes for x in vars(self).values() if isinstance(x, np.ndarray))

    def _reveal(self, read, j, vertices):
        """Exactly one callback per slot. The whole-frame control reads the rest."""
        pos = int(self.count[j])
        if not 0 <= j <= self.t or not 0 <= pos < 4:
            raise RuntimeError("unavailable observation")
        for k in range(pos, 4 if self.policy == "whole" else pos+1):
            row = np.array(read(j, k), dtype=np.float64, copy=True)
            if (row.shape != (4,) or not np.isfinite(row).all() or (row < 0).any()
                    or abs(row.sum()-1) > 1e-12):
                raise ValueError("invalid image distribution")
            self.optical[j, k] = row
            self.count[j] += 1
            self.read_at[j, k] = self.t
            vertices = fold(vertices, row)
        return vertices

    def step(self, voice, table, read):
        """One smoothed speech matrix, one integer program map and a callback."""
        a = np.asarray(voice, dtype=np.float64)
        labels = np.asarray(table)
        compiled = prepare(a[None], labels[None])[0]
        return self._step(a, labels, compiled, read)

    def _step(self, a, labels, scores, read):
        """The batch harness also uses this with row-independent precompilation."""
        if self.t >= len(self.count) or self.failed:
            raise ValueError("exhausted or interrupted episode")
        self.failed = True  # A callback failure cannot leave a resumable partial step.
        self.voice[self.t] = a
        result = self._decide(labels, scores, read)
        self.t += 1
        self.failed = False
        return result

    def _decide(self, labels, scores, read):
        t = self.t
        # Current unknown prefix is either a point (known or approximate),
        # or its full image in the four-dimensional regime simplex.
        discard = self.policy == "discard"
        if discard or t == 0:
            prediction = self.state @ transition()
            prior = prediction.reshape(3, 4).sum(0, keepdims=True)
        else:
            prior = extreme_priors()
        while True:
            result, margin = common(prior @ scores)
            if result >= 0 or self.count[t] == 4:
                break
            scores = self._reveal(read, t, scores)
        e = scores.sum(2).mean(0)
        self.evidence[t] = e
        if discard:
            # The control never goes back. Integrating unseen images is valid
            # for its observation history but changes full-history decisions.
            updated = prediction*np.tile(e, 3)
            self.state = updated/updated.sum()
            if result < 0:
                parts = combine(self.voice[t:t+1], .99*self.optical[t:t+1]+.0025, prior[0])[0]
                choice = answers(parts["mixture"], labels[None])[0]
                return Step(int(choice.argmax()), t, 0., True)
        if result >= 0:
            return Step(result, t, margin, False)
        # The current observations are complete. Carry the 8 answer columns
        # backwards through the known suffix. Their common scale is irrelevant.
        message = transition() @ np.tile(scores[0], (3, 1))
        for j in range(t-1, -1, -1):
            coeff = backward(message, initial=(j == 0))
            if self.count[j] == 4:
                vertices = self.evidence[j:j+1]
            else:
                vertices = likelihood_vertices(self.voice[j])
                for k in range(self.count[j]):
                    vertices = fold(vertices, self.optical[j, k])
            while True:
                potential = vertices @ coeff
                result, margin = common(potential)
                if self.count[j] == 4:
                    self.evidence[j] = vertices[0]
                if result >= 0:
                    return Step(result, j, margin, False)
                if self.count[j] == 4:
                    break
                vertices = self._reveal(read, j, vertices)
            message = potential.reshape(-1, 8)/potential.max()
        # Guard encountered even with exact initialisation. All frames are
        # known, so use the conventional forward arithmetic and first maximum.
        if (self.count[:t+1] != 4).any():
            raise ArithmeticError("unresolved history at fallback")
        _, e = combine(self.voice[:t+1], .99*self.optical[:t+1]+.0025)
        state = switch(e).contexts[-1]
        parts = combine(self.voice[t:t+1], .99*self.optical[t:t+1]+.0025)[0]
        conditional = np.stack([answers(parts[name], labels[None])[0] for name in
                               ("aligned", "rotation", "permutation", "voice")])
        return Step(int((state[:, None]*conditional).sum(0).argmax()), 0, 0., True)
