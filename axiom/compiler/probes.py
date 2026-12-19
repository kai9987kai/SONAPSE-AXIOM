"""Design final-answer queries for unknown pairs of bounded AXIOM operations.

Program index 4*i+j means that operation i executes first and j second.
Queries never depend on a hidden program, a training target or a test sample.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from axiom.compiler import SYMBOLS, bits_of, compile_program, from_bits

PROGRAMS = tuple(product(SYMBOLS, repeat=2))
PAIR = ((2, 6, 1), (2, 3, 3))


def wide_pair(width):
    """The first probe hits the structural entropy bound. The second breaks its tie."""
    if type(width) is not int or not 4 <= width <= 16:
        raise ValueError("wide probe needs a 4–16 bit accumulator")
    modulus = 1 << width
    return ((4, modulus - 3, modulus - 1), (1, 3, 0))


def circuit_answers(values, width):
    """Execute all sixteen two-step circuits on one or more operand triples."""
    if type(width) is not int or not 1 <= width <= 16:
        raise ValueError("invalid probe width")
    values = np.asarray(values)
    if (values.ndim != 2 or values.shape[1] != 3 or not np.issubdtype(values.dtype, np.integer)
            or np.any(values < 0) or np.any(values >= 1 << width)):
        raise ValueError("expected unsigned operand triples")
    inputs = bits_of(values, width).reshape(len(values), 3 * width)
    return np.stack([from_bits(compile_program(ops, width)(inputs)) for ops in PROGRAMS], axis=-1)


def _entropy(count):
    p = count.astype(np.float64) / 16
    return -(p * np.log2(np.where(p > 0, p, 1.0))).sum(axis=-1)


@dataclass(frozen=True)
class Catalogue:
    width: int
    operands: np.ndarray
    answers: np.ndarray
    entropy: np.ndarray
    information: np.ndarray
    guaranteed: np.ndarray
    singletons: np.ndarray

    def indices(self, policy):
        """All maximisers, including every tie under the uniform 16-program prior."""
        if policy == "random":
            return np.arange(len(self.answers))
        if policy == "entropy":
            score = self.entropy
        elif policy in ("credit", "guaranteed"):
            score = self.information.sum(axis=1)
            if policy == "guaranteed":
                score = np.where(self.guaranteed >= 1, score, -np.inf)
        else:
            raise ValueError("unknown probe policy")
        if not np.isfinite(score).any():
            raise ValueError("no eligible probe")
        return np.flatnonzero(np.abs(score - score.max()) < 1e-12)

    def index(self, triple):
        values = np.asarray(triple)
        if (values.shape != (3,) or not np.issubdtype(values.dtype, np.integer)
                or np.any(values < 0) or np.any(values >= 1 << self.width)):
            raise ValueError("invalid operand triple")
        a, b, c = map(int, values)
        return (a << (2 * self.width)) + (b << self.width) + c

    def describe(self, triple):
        i = self.index(triple)
        return {"operands": self.operands[i].tolist(), "width": self.width,
                "table": self.answers[i].reshape(4, 4).tolist(), "entropy_bits": float(self.entropy[i]),
                "symbol_information_bits": self.information[i].tolist(),
                "guaranteed_symbols": int(self.guaranteed[i]), "singleton_programs": int(self.singletons[i])}


@lru_cache(maxsize=2)
def catalogue(width=3):
    if type(width) is not int or width not in (3, 4):
        raise ValueError("exhaustive search restricted to three or four bits")
    size = 1 << width
    inputs = np.array(list(product(range(size), repeat=3)), dtype=np.int16)
    y = circuit_answers(inputs, width).astype(np.uint8)
    cells = np.eye(size, dtype=np.int8)[y].reshape(len(y), 4, 4, size)
    counts = cells.sum(axis=(1, 2))
    entropy = _entropy(counts)
    # I(symbol;Y) = 2 + H(Y) - H(symbol,Y). A high H(Y) can hide joint ambiguity.
    info = []
    known = np.zeros_like(counts)
    for axis in (2, 1):
        joint = cells.sum(axis=axis)
        info.append(2.0 + entropy - _entropy(joint.reshape(len(y), -1)))
        known += (joint > 0).sum(axis=1) == 1
    data = Catalogue(width, inputs, y, entropy, np.stack(info, axis=1),
                     np.where(counts > 0, known, 2).min(axis=1), (counts == 1).sum(axis=1))
    for array in vars(data).values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    return data


def compatible(operands, answers, width=3):
    """Inverse execution. Intersect compatible pair sets over probes of the same images.

    Accept [examples, probes, 3] operands and [examples, probes] final outputs.
    This API deliberately has no symbol-label parameter.
    """
    cat = catalogue(width)
    x, y = np.asarray(operands), np.asarray(answers)
    if (x.ndim != 3 or x.shape[-1] != 3 or not 1 <= x.shape[1] <= 2 or not len(x)
            or x.shape[:2] != y.shape or not np.issubdtype(x.dtype, np.integer)
            or not np.issubdtype(y.dtype, np.integer) or np.any(x < 0) or np.any(x >= 1 << width)
            or np.any(y < 0) or np.any(y >= 1 << width)):
        raise ValueError("incompatible operands or answers")
    ids = x.astype(np.int64) @ np.array([1 << (2 * width), 1 << width, 1])
    mask = (cat.answers[ids] == y[..., None]).all(axis=1)
    if not mask.any(axis=1).all():
        raise ValueError("contradictory answers for the same hidden program")
    return mask.reshape(len(x), 4, 4)


def surviving_maps(table):
    """Count deterministic symbol maps that preserve every specified answer."""
    rows = np.asarray(table)
    if rows.ndim != 2 or rows.shape[1] != 16 or not len(rows):
        raise ValueError("expected a nonempty set of response tables")
    maps = np.array(list(product(range(4), repeat=4)))
    ids = (4 * maps[:, :, None] + maps[:, None, :]).reshape(len(maps), -1)
    keep = np.ones(len(maps), dtype=bool)
    for row in rows:
        keep &= (row[ids] == row).all(1)
        if keep.sum() == 1:
            break
    return maps[keep]
