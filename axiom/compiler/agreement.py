"""Integer agreement counts for two programs driven by identical random inputs."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from axiom.compiler.marginal import transitions
from axiom.compiler.probes import catalogue
from axiom.router.mapping import MAPS, INVERSE


@dataclass(frozen=True)
class Agreement:
    # Index the second permutation relative to the first. The 24 diagonal-sum
    # counts are sufficient to reconstruct every entry of the 24 x 24 matrix.
    counts: np.ndarray
    denominator: int

    def matrix(self):
        indices = {tuple(p): i for i, p in enumerate(MAPS)}
        relative = np.array([[indices[tuple(second[first])] for second in MAPS] for first in INVERSE])
        return self.counts[relative] / self.denominator


@lru_cache(maxsize=8)
def compile_agreement(length=4):
    """Uniform known glyphs and 3-bit operands. Exact numerator below 2**44."""
    if type(length) is not int or not 1 <= length <= 8:
        raise ValueError("expected 1 to 8 future operations")
    next_state = transitions().astype(np.int64)
    # The first mapping is the identity after renaming digits. Pair-state
    # index = 8 * first accumulator + second accumulator.
    right, left, digit = np.indices((8, 64, 4))
    a = next_state[right, left//8, digit]
    b = next_state[right, left%8, MAPS[:, digit]]
    address = 8*a + b + 64*np.arange(24)[:, None, None, None]
    paths = np.tile(np.eye(8, dtype=np.int64).reshape(1, 64), (24, 1))
    for _ in range(length):
        total = np.zeros(24*64, dtype=np.int64)
        np.add.at(total, address, paths[:, None, :, None])
        paths = total.reshape(24, 64)
    size = 8*32**length
    if not np.all(paths.sum(axis=1) == size):
        raise ArithmeticError("path loss in product automaton")
    counts = paths[:, ::9].sum(axis=1)
    counts.flags.writeable = False
    return Agreement(counts, size)


@dataclass(frozen=True)
class Partitions:
    words: np.ndarray
    cells: np.ndarray
    addresses: np.ndarray
    dominated_by: np.ndarray
    distinct: int


@lru_cache(maxsize=4)
def partitions(width, reduced=True):
    """Keep one representative per finest partition, with a refinement witness for every triple."""
    if type(width) is not int or width not in (3, 4) or type(reduced) is not bool:
        raise ValueError("unsupported feedback channel")
    answers = catalogue(width).answers
    i, j = np.triu_indices(16, 1)
    masks = np.packbits(answers[:, i] == answers[:, j], axis=1)
    signatures = [int.from_bytes(x.tobytes(), "big") for x in masks]
    unique = {}
    for q, pattern in enumerate(signatures):
        unique.setdefault(pattern, q)
    if reduced:
        keep = {}
        for pattern in sorted(unique, key=int.bit_count):
            if not any(finer & pattern == finer for finer in keep):
                keep[pattern] = unique[pattern]
        witness = {s: next(v for k, v in keep.items() if k & s == k) for s in unique}
        dominated = np.array([witness[s] for s in signatures])
        words = np.array(sorted(keep.values()))
    else:
        words = np.arange(len(answers))
        dominated = words
    selected = answers[words]
    membership = selected[:, None] == np.arange(1 << width)[None, :, None]
    cells, idx = np.unique(membership.reshape(-1, 16), axis=0, return_inverse=True)
    cells = cells.astype(np.float64)
    addresses = idx.reshape(len(selected), -1)
    for data in (words, cells, addresses, dominated):
        data.flags.writeable = False
    return Partitions(words, cells, addresses, dominated, len(unique))
