"""A bounded bank of domain-specific prototype directions with explicit retrieval."""
from dataclasses import dataclass
import struct
import numpy as np
from axiom.compiler.marginal import execute_distribution
from axiom.learning.glyph import softmax
from datasets import CODE


def _unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-9)


def _support(x):
    a = np.asarray(x, dtype=np.float64)
    if (a.ndim != 2 or a.shape[1] != 16 or not 4 <= len(a) <= 1024
            or not np.isfinite(a).all() or np.any(np.abs(a) > 64)):
        raise ValueError("invalid 16-channel support")
    return a


def labelled(sensors, labels):
    a = _support(sensors)
    y = np.asarray(labels)
    if y.shape != (len(a),) or not np.issubdtype(y.dtype, np.integer) or set(y) != set(range(4)):
        raise ValueError("need observations of every operator")
    return _unit(np.stack([a[y == k].mean(axis=0) for k in range(4)]))


def from_answers(pairs, allowed, iterations=6):
    """Spherical mixture EM constrained by terminal answers, with no latent labels.

    The exponential family has fixed concentration 12 and uniform class priors.
    Initialise responsibilities uniformly inside the compatible program masks.
    """
    a, mask = np.asarray(pairs), np.asarray(allowed)
    if (a.ndim != 3 or a.shape[1:] != (2, 16) or mask.shape != (len(a), 4, 4)
            or mask.dtype != bool or not mask.any(axis=(1, 2)).all()
            or type(iterations) is not int or not 0 <= iterations <= 20):
        raise ValueError("invalid answer calibration")
    x = _unit(_support(a.reshape(-1, 16))).reshape(a.shape)
    joint = mask.astype(np.float64)
    for i in range(iterations+1):
        joint /= joint.sum(axis=(1, 2), keepdims=True)
        p = np.stack((joint.sum(axis=2), joint.sum(axis=1)), axis=1)
        vectors = _unit(p.reshape(-1, 4).T @ x.reshape(-1, 16))
        if i < iterations:
            belief = softmax(12 * (x @ vectors.T))
            joint = mask * belief[:, 0, :, None] * belief[:, 1, None, :]
    if np.any(np.linalg.norm(vectors, axis=1) < 0.9):
        raise ValueError("unobserved symbol in inferred support")
    return vectors


@dataclass(frozen=True)
class Retrieval:
    answers: np.ndarray
    symbols: np.ndarray
    contexts: np.ndarray
    probabilities: np.ndarray


class SensorBank:
    """Keep the original sensor code and up to seven independent context snapshots."""
    def __init__(self, capacity=4):
        if type(capacity) is not int or not 2 <= capacity <= 8:
            raise ValueError("context capacity outside 2–8")
        self.capacity = capacity
        self._centres = [_unit(CODE.astype(np.float32))]

    @property
    def directions(self):
        return np.stack(self._centres)

    def append(self, vectors):
        x = np.asarray(vectors, dtype=np.float32)
        if (x.shape != (4, 16) or not np.isfinite(x).all()
                or not np.allclose(np.linalg.norm(x, axis=1), 1.0, rtol=0, atol=1e-5)):
            raise ValueError("expected four unit prototypes")
        if len(self._centres) == self.capacity:
            self._centres.pop(1)
        self._centres.append(x.copy())

    def snapshot(self):
        # Fixed-scale INT8 snapshot. Source directions are implicit in the registered codebook.
        quant = np.rint(127 * self.directions[1:]).astype("i1")
        return struct.pack("<4sBB", b"AXC1", self.capacity, len(quant)) + quant.tobytes()

    @classmethod
    def restore(cls, raw):
        if not 6 <= len(raw) <= 6+7*64:
            raise ValueError("invalid context snapshot size")
        magic, limit, count = struct.unpack_from("<4sBB", raw)
        if magic != b"AXC1" or count >= limit or len(raw) != 6+count*64:
            raise ValueError("invalid context snapshot")
        result = cls(limit)
        data = np.frombuffer(raw, "i1", offset=6).reshape(count, 4, 16)
        norms = np.linalg.norm(data.astype(float), axis=2)
        if np.any(data == -128) or np.any(np.abs(norms-127) > 2):
            raise ValueError("malformed context vector")
        for centres in data:
            result.append(_unit(centres.astype(np.float32)))
        return result

    def infer(self, sensors, values, *, source_decoder=None, context=None):
        """Marginalise one shared domain across the program. No test labels enter."""
        a = np.asarray(sensors, dtype=np.float64)
        x = np.asarray(values)
        if (a.ndim != 3 or a.shape[2] != 16 or not 1 <= a.shape[1] <= 8
                or not 1 <= len(a) <= 4096 or not np.isfinite(a).all() or np.any(np.abs(a)>64)
                or x.shape != (len(a), a.shape[1]+1)):
            raise ValueError("invalid sensor programs")
        directions = self.directions
        n, length, _ = a.shape
        # Fixed-concentration spherical class model for context selection.
        scores = 12 * (_unit(a) @ directions.reshape(-1, 16).T)
        scores = scores.reshape(n, length, len(directions), 4).transpose(0, 2, 1, 3)
        likelihood = np.log(np.exp(scores).mean(axis=3)).sum(axis=2)
        weights = np.exp(likelihood - likelihood.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        if context is not None:
            if type(context) is not int or not 0 <= context < len(directions):
                raise ValueError("unknown context")
            weights[:] = 0
            weights[:, context] = 1
        if source_decoder is not None:
            scores[:, 0] = source_decoder(a.astype(np.float32))
        conditional = softmax(scores)
        op = (weights[:, :, None, None] * conditional).sum(axis=1)
        post = execute_distribution(conditional.reshape(-1, length, 4),
                                    np.repeat(x, len(directions), axis=0)).reshape(n, len(directions), 8)
        answers = (weights[..., None] * post).sum(axis=1)
        return Retrieval(answers.argmax(1), op.argmax(axis=2), weights, answers)
