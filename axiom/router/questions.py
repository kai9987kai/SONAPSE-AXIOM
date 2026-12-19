"""Exact interactive calibration on correctly identified digits and truthful replies.

This API intentionally refuses uncertain observations. Use router.calibration
or compiler.width.update for posterior tracking with recognition uncertainty.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from axiom.compiler.active import PROBES, menu, rank
from axiom.compiler.width import CHOICES, choose, tables
from axiom.router.mapping import MAPS

FULL = (1 << 24) - 1
PROFILES = ("three", "wide", "one_extra")


@dataclass(frozen=True)
class Question:
    width: int
    operands: tuple[int, int, int]
    response_states: tuple[int, ...]

    def accept(self, response):
        if (type(response) is not int or not 0 <= response < len(self.response_states)
                or not self.response_states[response]):
            raise ValueError("impossible reply under exact calibration")
        return self.response_states[response]


def _valid(mask, left, right, profile):
    if (type(mask) is not int or not 0 < mask <= FULL or profile not in PROFILES
            or any(type(x) is not int or not 0 <= x <= 3 for x in (left, right))):
        raise ValueError("invalid candidate mask, digit pair or precision profile")


def ask(mask, left, right, profile="one_extra"):
    """Construct a question. The entire per-episode mutable state is one 24-bit mask."""
    _valid(mask, left, right, profile)
    return _ask(mask, left, right, profile)


@lru_cache(maxsize=512)
def _ask(mask, left, right, profile):
    ids = [i for i in range(24) if mask & (1 << i)]
    if profile == "wide":
        index = choose(ids, (left, right))
        width, operands, table = 4, CHOICES[index], tables()[index]
    elif profile == "one_extra" and mask == FULL and left != right:
        width, operands, table = 4, CHOICES[1], tables()[1]
    else:
        index = rank(ids, (left, right))
        width, operands, table = 3, PROBES[index], menu()[index]
    groups = [0] * (1 << width)
    for i, answer in zip(ids, table[4*MAPS[ids, left]+MAPS[ids, right]]):
        groups[int(answer)] |= 1 << i
    return Question(width, operands, tuple(groups))


def belief(mask):
    """Digit-to-operator marginals under the uniform prior on surviving mappings."""
    _valid(mask, 0, 0, "three")
    indices = [i for i in range(24) if mask & (1 << i)]
    return np.eye(4)[MAPS[indices]].mean(axis=0)
