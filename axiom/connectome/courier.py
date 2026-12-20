"""Shared sensor inference and bounded state comparisons for the courier study."""
from dataclasses import dataclass

import numpy as np

from axiom.connectome import wiring
from axiom.router.alignment import mass, POWERS

PERMS = wiring.PERMUTATIONS
WORDS = wiring.WORDS
# For route word x, look up the corresponding word in camera order.
INDEX = np.stack([WORDS[:, np.argsort(p)] @ POWERS for p in PERMS])
INDEX.flags.writeable = False
SHIFTS = np.arange(24, dtype=np.uint32)
METHODS = ("speech", "paired", "count", "frame", "static", "bayes", "hard_bayes",
           "mask", "ordinal", "first")
HAZARD = .08
DECIMALS = 10


@dataclass(frozen=True)
class Inputs:
    speech: np.ndarray
    images: np.ndarray
    voice_top: np.ndarray
    visual_top: np.ndarray
    allowed: np.ndarray
    likelihood: np.ndarray
    possible: np.ndarray


def prepare(speech, visual, missing):
    a = np.asarray(speech, dtype="f8")
    b = np.asarray(visual, dtype="f8")
    erased = np.asarray(missing)
    if (not 1 <= len(a) <= 512 or a.shape != (len(a), 4, 4) or a.shape != b.shape
            or erased.dtype != np.bool_ or erased.shape != (len(a), 4) or not (erased.sum(1) == 2).all()):
        raise ValueError("expected four paired observations and two marked speech erasures")
    a = np.where(erased[:, :, None], .25, a)
    am, bm = mass(a), mass(b)
    if a.min() <= 0 or b.min() <= 0:
        raise ValueError("smoothed sensor input required")
    vtop = np.where(erased, -1, a.argmax(2))
    btop = b.argmax(2)
    allowed = erased[:, :, None] | (vtop[:, :, None] == btop[:, None, :])
    possible = allowed.reshape(len(a), 16)[:, wiring.EDGES].all(2)
    # Uniform prior on independent items. Common factors cancel across permutations.
    inner = a @ b.transpose(0, 2, 1)
    likelihood = inner.reshape(len(a), 16)[:, wiring.EDGES].prod(2)
    return Inputs(am, bm[:, INDEX], vtop, btop, allowed, likelihood, possible)


def word(probability):
    return (probability/probability.sum(-1, keepdims=True)).round(DECIMALS).argmax(-1)


def readout(signal, prior):
    w = np.asarray(prior, dtype="f8")
    if (w.shape != signal.likelihood.shape or (w < 0).any()
            or not np.isfinite(w).all() or (w.sum(1) <= 0).any()):
        raise ValueError("invalid wiring weights")
    return word(signal.speech*np.einsum("bp,bpx->bx", w, signal.images, optimize=False))


def numerical(likelihood, length, hazard=HAZARD):
    """Independent 24-state filter. Use logs on static sequences to avoid underflow."""
    likelihood = np.asarray(likelihood, dtype="f8")
    if (type(length) is not int or not 1 <= length <= 512 or not 0 <= hazard <= 1
            or likelihood.ndim != 2 or likelihood.shape[1] != 24 or not 1 <= len(likelihood) <= 512
            or not np.isfinite(likelihood).all() or likelihood.min() < 0 or (likelihood.max(1) <= 0).any()
            or (hazard == 0 and likelihood.min() <= 0)):
        raise ValueError("invalid sequence or reset rate")
    if hazard == 0:
        total = np.empty_like(likelihood)
        for t in range(0, len(total), length):
            z = np.zeros_like(likelihood[t:t+length])
            # Prior for sample t includes observations up to and excluding t.
            z[1:] = np.log(likelihood[t:t+len(z)-1])
            total[t:t+length] = z.cumsum(0)
        prior = np.exp(total-total.max(1, keepdims=True))
        prior /= prior.sum(1, keepdims=True)
        post = prior*likelihood
        return prior, post/post.sum(1, keepdims=True)
    priors = np.empty_like(likelihood, dtype="f8")
    posterior = np.empty_like(priors)
    for i, row in enumerate(likelihood):
        prior = (np.full(24, 1/24) if not i % length
                 else (1-hazard)*posterior[i-1]+hazard/24)
        updated = prior*row
        priors[i], posterior[i] = prior, updated/updated.sum()
    return priors, posterior


def recurrence(signal, length, *, verify=True):
    """No image order labels or mission feedback enter this loop."""
    if type(length) is not int or not 1 <= length <= 512:
        raise ValueError("invalid sequence length")
    n = len(signal.allowed)
    ids = np.zeros((n, 3), dtype="u1")
    edges = np.zeros((n, 8), dtype="u1")
    masks = np.empty((n, 3), dtype="<u4")
    event_ids = (signal.possible.astype("u4") << SHIFTS).sum(1).tolist()
    for i, flag in enumerate(event_ids):
        if not i % length:
            key = bytes(3)
            state = wiring.ZERO
            retained = wiring.FULL
        valid = flag or wiring.FULL
        retained = (retained & valid) or valid
        if flag:
            state = wiring.step(state, signal.allowed[i])
        ranks = wiring.ranking(state)
        if verify:
            key = wiring.update(key, valid)
            if wiring.decode(key) != ranks:
                raise ArithmeticError("identifier and ordinal strengths disagree")
            ids[i] = np.frombuffer(key, dtype="u1")
        edges[i] = np.frombuffer(state, dtype="u1")
        masks[i] = valid, retained, ranks[0]
    return masks, edges, ids


def count_control(signal, paired):
    """Remove known speech labels from the camera histogram. Order the remainder."""
    orders = signal.voice_top.copy()
    valid = signal.possible.any(1)
    for i in np.flatnonzero(valid):
        remaining = list(signal.visual_top[i])
        for value in orders[i]:
            if value >= 0:
                remaining.remove(value)
        orders[i, orders[i] == -1] = sorted(remaining)
    return np.where(valid, orders @ POWERS, paired)


def predict(signal, length, *, verify=True):
    masks, traces, codes = recurrence(signal, length, verify=verify)
    active, retained, best = [((row[:, None] >> SHIFTS) & 1).astype("f8") for row in masks.T]
    prepared, _ = numerical(signal.likelihood, length)
    static, _ = numerical(signal.likelihood, length, 0.)
    _, hard = numerical(active, length)
    paired = word(signal.speech*signal.images[:, 0])
    routes = (word(signal.speech), paired, count_control(signal, paired),
              readout(signal, np.ones_like(best)), readout(signal, static),
              readout(signal, prepared), readout(signal, hard), readout(signal, retained),
              readout(signal, best), readout(signal, np.eye(24)[best.argmax(1)]))
    return {"words": np.array(routes, dtype="u1"), "masks": masks, "edges": traces, "codes": codes,
            "inconsistent": ~signal.possible.any(1)}
