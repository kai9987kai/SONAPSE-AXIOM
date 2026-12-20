"""EX1. An exchangeability-constrained readout of AXF1, with a separate byte protocol.

No controller input contains outcomes, board features, schedule labels or hidden links.
Pass only the returned byte across steps. AXF1 state bytes have a different meaning.
"""
from dataclasses import dataclass

import numpy as np

from axiom.connectome.courier import INDEX, PERMS, WORDS
from axiom.quantisation import fixed
from axiom.router.alignment import POWERS

RESET = 154
N_SUPPORT = 155
RANK = 6
STREAK = 4
CODES = 251


def _keep(mask):
    members = np.flatnonzero(mask)
    if len(members) != 2:
        return True
    u, v = PERMS[members]
    return np.count_nonzero(u != v) == 2


# Maps a stored EX1 code to its AXF1 support ID. Only the first 155 are projection candidates.
SUPPORT = np.array([i for i, s in enumerate(fixed.ACTIVE) if _keep(s)]
                   + list(range(24))*STREAK, dtype="u1")
RUN = np.repeat(np.arange(STREAK+1, dtype="u1"), [N_SUPPORT]+[24]*STREAK)
OBJECTIVE = np.ascontiguousarray(fixed.OBJECTIVE[:, SUPPORT[:N_SUPPORT]])
for _table in (SUPPORT, RUN, OBJECTIVE):
    _table.flags.writeable = False
if (len(SUPPORT) != CODES or SUPPORT[RESET] != fixed.RESET or
        not np.array_equal(SUPPORT[:24], np.arange(24))):
    raise RuntimeError("inconsistent EX1 support catalogue")


def _codes(values, n):
    ids = np.asarray(values)
    if (ids.shape != (n,) or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0 or ids.max() >= CODES):
        raise ValueError("expected one EX1 byte in 0..250 per stream")
    return ids.astype("u1", copy=False)


def _likelihoods(x):
    if (not np.issubdtype(x.dtype, np.integer) or x.min() < 1 or x.max() > fixed.D**4):
        raise ValueError("invalid integer wiring likelihoods")
    return x.astype("i8", copy=False)


def _transition(x, state, use_rank):
    before = SUPPORT[state]
    projected = ((x*fixed.PREDICT[before]) @ OBJECTIVE).argmax(1)
    p = np.minimum(before, 23)
    rank = np.count_nonzero(x >= x[np.arange(len(p)), p, None], axis=1)
    rank = np.where(before < 24, rank, 0).astype("u1")
    hit = (rank > 0) & (before == projected)
    if use_rank:
        hit &= rank <= RANK
    extra = N_SUPPORT + 24*np.minimum(RUN[state], STREAK-1).astype("i8") + projected
    return np.where(hit, extra, projected).astype("u1"), rank


def stream(likelihood, initial=None, *, use_rank=True):
    """Return post-step bytes and pre-update permutation ranks, zero if not a singleton."""
    x = np.asarray(likelihood)
    if (x.ndim != 3 or x.shape[2] != 24 or not 1 <= len(x) <= 2048
            or not 1 <= x.shape[1] <= 512 or type(use_rank) is not bool):
        raise ValueError("expected bounded streams of 24 scores")
    x = _likelihoods(x)
    current = np.full(len(x), RESET, dtype="u1") if initial is None else _codes(initial, len(x))
    states = np.empty(x.shape[:2], dtype="u1")
    ranks = np.empty_like(states)
    for t in range(x.shape[1]):
        current, ranks[:, t] = _transition(x[:, t], current, use_rank)
        states[:, t] = current
    return states, ranks


def flip(words, missing):
    """Swap exactly the two positions with erased speech. The operation is an involution."""
    w = np.asarray(words)
    m = np.asarray(missing)
    if (w.ndim != 1 or not len(w) or not np.issubdtype(w.dtype, np.integer) or w.min() < 0
            or w.max() > 255 or m.dtype != np.bool_ or m.shape != (len(w), 4) or (m.sum(1) != 2).any()):
        raise ValueError("expected words and two erased positions")
    digits = WORDS[w].copy()
    digits[m] = digits[m].reshape(-1, 2)[:, ::-1].ravel()
    return (digits @ POWERS).astype("u1")


def components(a, b):
    """Compute integer products once for a block shared across the comparators."""
    a, b, missing = fixed._validate(a, b)
    if len(a) > 512:
        raise ValueError("decision scratch limit is 512 frames")
    speech = fixed._product(a)
    images = fixed._product(b)[:, INDEX]
    frame_scores = speech*images.sum(1)
    frame = frame_scores.argmax(1).astype("u1")
    mirror = flip(frame, missing)
    rows = np.arange(len(frame))
    if (np.any(frame > mirror) or
            not np.array_equal(frame_scores[rows, frame], frame_scores[rows, mirror])):
        raise ArithmeticError("uniform symmetry failed")
    return speech, images, frame, mirror


def decisions(block, supports):
    """Enumerate unconstrained and two-order optima using exactly the same weights."""
    speech, images, frame, mirror = block
    prior = fixed.PREDICT[fixed._states(supports, len(frame))]
    scores = speech*np.einsum("bp,bpx->bx", prior, images, optimize=False)
    if scores.min() <= 0 or scores.max() > 300*fixed.D**6:
        raise ArithmeticError("score outside AXF1 bounds")
    rows = np.arange(len(frame))
    left, right = scores[rows, frame], scores[rows, mirror]
    full = scores.argmax(1).astype("u1")
    return {"free": full, "strict": np.where(right > left, mirror, frame),
            "frame_score": left, "mirror_score": right, "free_score": scores[rows, full]}


@dataclass(frozen=True)
class Decoder:
    model: fixed.Decoder

    def predict(self, revealed, observations, images, state=RESET, *, policy="rank"):
        """Decode an ordinary AXF1 sensor packet with the explicitly selected EX1 rule."""
        if (type(revealed) is not int or revealed not in (3, 5, 6, 9, 10, 12)
                or type(state) is not int or not 0 <= state < CODES
                or np.shape(observations) != (2, 104) or np.shape(images) != (4, 64)
                or policy not in ("strict", "rank", "free")):
            raise ValueError("invalid EX1 packet, state or policy")
        visible = (revealed & (1 << np.arange(4))) != 0
        a = np.ones((1, 4, 4), dtype="<u2")
        a[0, visible] = fixed.classify(self.model.speech_model, observations)
        b = fixed.classify(self.model.visual_model, images)[None]
        block = components(a, b)
        choice = {k: int(v[0]) for k, v in decisions(block, [int(SUPPORT[state])]).items()}
        after, rank = stream(fixed.likelihood(a, b)[None], [state])
        exception = policy == "rank" and int(RUN[state]) == STREAK
        word = choice["free"] if policy == "free" or exception else choice["strict"]
        return {"protocol": "EX1", "policy": policy, "word": word, "state": int(after[0, 0]),
                "stations": WORDS[word].tolist(), "incoming": state, "streak": int(RUN[state]),
                "rank": int(rank[0, 0]), "exception": exception,
                "frame": int(block[2][0]), "mirror": int(block[3][0]), **choice}


def decode(raw):
    return Decoder(fixed.decode(raw))
