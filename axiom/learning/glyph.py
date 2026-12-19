"""NumPy handwriting decoder for final-answer training. Input consists of UCI block counts."""
from dataclasses import dataclass
import numpy as np

SHAPES = ((16, 64), (16,), (4, 16), (4,))


def validate_images(images):
    a = np.asarray(images)
    if (a.ndim < 1 or a.shape[-1] != 64 or a.size == 0
            or not np.issubdtype(a.dtype, np.integer) or np.any(a < 0) or np.any(a > 16)):
        raise ValueError("expected 64 UCI integer block counts in [0,16]")
    return a.astype(np.float32) / 16.0


def softmax(logits):
    v = np.asarray(logits, dtype=np.float64)
    if v.shape[-1] != 4 or not np.isfinite(v).all():
        raise ValueError("invalid operation logits")
    v = np.exp(v - v.max(axis=-1, keepdims=True))
    return v / v.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Glyph:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def __post_init__(self):
        for name, shape in zip(("w1", "b1", "w2", "b2"), SHAPES):
            a = np.array(getattr(self, name), dtype=np.float32, order="C", copy=True)
            if a.shape != shape or not np.isfinite(a).all() or np.abs(a).max() > 100:
                raise ValueError("invalid glyph tensor")
            a.flags.writeable = False
            object.__setattr__(self, name, a)

    def __call__(self, images):
        x = validate_images(images)
        return np.maximum(0, x @ self.w1.T + self.b1) @ self.w2.T + self.b2

    def probabilities(self, images):
        return softmax(self(images))

    @property
    def parameters(self):
        return sum(a.size for a in (self.w1, self.b1, self.w2, self.b2))


def centroids(examples):
    """Conventional control using uniform fractional counts for compatible programs."""
    joint = examples.allowed.astype(np.float64)
    joint /= joint.sum(axis=(1, 2), keepdims=True)
    marginal = np.stack([joint.sum(axis=2), joint.sum(axis=1)], axis=1).reshape(-1, 4)
    x = validate_images(examples.images).reshape(-1, 64)
    totals = marginal.sum(axis=0)[:, None]
    return (marginal.T @ x) / np.maximum(1e-12, totals)


def centroid_logits(centres, images):
    x = validate_images(images)
    return 2 * (x @ centres.T) - (centres**2).sum(axis=1)
