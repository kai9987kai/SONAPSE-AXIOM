"""Finite input alignment for AXG1. No network parameter update is needed."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np
from axiom.learning.glyph import softmax

WIDTHS = (14, 18, 20, 22, 26, 30, 32)
HEIGHTS = (28, 32)
SLANTS = (-6, 0, 6)
OFFSETS = (-2, 0, 2)
VIEWS = tuple(product(WIDTHS, HEIGHTS, SLANTS, OFFSETS))
SQUARE = VIEWS.index((32, 32, 0, 0))
CENTRE = VIEWS.index((20, 32, 0, 0))


@lru_cache(maxsize=126)
def _indices(code):
    w, h, s, shift = VIEWS[code]
    yy, xx = np.indices((32, 32))
    dy = 2*yy - 31
    dx = 2*xx - 31 - 2*shift
    x = ((dx*h - s*dy + w*h)*16)//(w*h)
    y = ((dy+h)*16)//h
    # Index 1024 is an explicit zero outside the raster. Rearrange each
    # disjoint four-by-four square contiguously for the block count.
    valid = (0 <= x) & (x < 32) & (0 <= y) & (y < 32)
    indices = np.where(valid, 32*y+x, 1024)
    return indices.reshape(8,4,8,4).transpose(0,2,1,3).reshape(64,16)


def validate_rasters(images):
    a = np.asarray(images)
    if (a.ndim != 3 or not 1 <= len(a) <= 4096 or a.shape[1:] != (32, 32)
            or not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() > 1):
        raise ValueError("expected 1..4096 binary 32x32 images")
    return a.astype(np.uint8, copy=False)


def _prepare(images):
    data = validate_rasters(images)
    return np.pad(data.reshape(len(data), 1024), ((0, 0), (0, 1)))


def _counts(data, code):
    return np.take(data, _indices(code), axis=1).sum(axis=2, dtype=np.uint8)


@dataclass(frozen=True)
class Adapter:
    code: int

    def __post_init__(self):
        if type(self.code) is not int or not 0 <= self.code < len(VIEWS):
            raise ValueError("invalid geometry index")

    def transform(self, images):
        return _counts(_prepare(images), self.code)

    def encode(self):
        return b"AXT1" + bytes([1, self.code])

    @classmethod
    def decode(cls, raw):
        if type(raw) is not bytes or len(raw) != 6 or raw[:5] != b"AXT1\x01":
            raise ValueError("invalid AXT1 geometry")
        return cls(raw[5])


def views(images):
    data = _prepare(images)
    return np.stack([_counts(data, code) for code in range(len(VIEWS))])


def _support(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.ndim != 3 or p.shape[0] != len(VIEWS) or not 1 <= p.shape[1] <= 256 or p.shape[2] != 4
            or not np.isfinite(p).all() or np.any(p <= 0) or not np.allclose(p.sum(2), 1)):
        raise ValueError("expected strictly positive support probabilities for each view")
    return p


def _select(scores):
    # The posterior is over geometries, not the four visual classes.
    mass = np.exp(scores - scores.max())
    return Adapter(int(mass.argmax())), mass / mass.sum()


def calibrate(probabilities, allowed):
    """A uniform geometry prior and a terminal-answer likelihood for each support pair."""
    p, m = _support(probabilities), np.asarray(allowed)
    if p.shape[1] != 2*len(m) or m.shape != (p.shape[1]//2,4,4) or m.dtype != bool or not m.any((1,2)).all():
        raise ValueError("expected matching nonempty pair constraints")
    joint = p[:, 0::2, :, None] * p[:, 1::2, None, :]
    return _select(np.log((joint*m).sum(axis=(2,3))).sum(axis=1))


def unlabeled(probabilities):
    p = _support(probabilities)
    mean = p.mean(axis=1)
    information = np.sum(p * np.log(p), axis=2).mean(axis=1) - np.sum(mean * np.log(mean), axis=1)
    return Adapter(int(information.argmax()))


def supervised(probabilities, labels):
    p, y = _support(probabilities), np.asarray(labels)
    if y.shape != (p.shape[1],) or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y > 3):
        raise ValueError("expected matching support labels")
    return _select(np.log(p[:, np.arange(len(y)), y]).sum(axis=1))[0]


def model_average(decoder, tensor, weights):
    """Marginalise one geometry for a single new glyph. Bound temporary arrays."""
    w = np.asarray(weights, dtype=np.float64)
    if (w.shape != (len(VIEWS),) or np.any(w < 0) or not np.isclose(w.sum(), 1)
            or tensor.ndim != 3 or tensor.shape[0] != len(w) or tensor.shape[2] != 64):
        raise ValueError("invalid geometry mixture")
    result = np.zeros((tensor.shape[1], 4))
    for start in range(0, len(w), 12):
        sl = slice(start, start+12)
        result += np.einsum("v,vni->ni", w[sl], softmax(decoder(tensor[sl])))
    return result
