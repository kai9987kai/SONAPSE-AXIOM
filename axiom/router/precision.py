"""Precision allocation for uncertain calibration.

The query layer uses only this step's perceptions, the previous posterior and
the visible number of paid replies. Answer generation lives in experiments.
"""
from dataclasses import dataclass
import numpy as np
from axiom.compiler.active import IDS, PROBES, menu, select_small
from axiom.compiler.probes import catalogue
from axiom.compiler.width import CHOICES, tables, information_choice, update
from axiom.router.mapping import MAPS, MappingMemory, pair_mass
from axiom.router.calibration import response_update

STRATEGIES = ("three", "one_extra", "second", "wide", "gain_three", "gain_wide", "random")


@dataclass(frozen=True)
class Plan:
    width: np.ndarray
    operands: np.ndarray
    indices: np.ndarray


def _wide_count(pair, w):
    left, right = pair.argmax(axis=2).T
    live = w >= 0.5*w.max(axis=1, keepdims=True)
    y = tables()[:, 4*MAPS[:, left].T + MAPS[:, right].T].transpose(1, 0, 2)
    groups = ((y[..., None] == np.arange(16)) & live[:, None, :, None]).any(axis=2).sum(axis=2)
    i, j = np.triu_indices(24, 1)
    agree = (MAPS[i] == MAPS[j]).sum(1)
    pairs = (y[:, :, i] == y[:, :, j]) & (live[:, i] & live[:, j])[:, None]
    return (groups * (276*4 + 1) - pairs @ (agree**2)).argmax(1)


def plan(memory, pair, step, strategy="one_extra", random=None):
    if strategy not in STRATEGIES or type(step) is not int or not 0 <= step < 8:
        raise ValueError("invalid policy or step")
    w = memory.weights
    p = np.asarray(pair)
    if len(pair_mass(p)) != len(w):
        raise ValueError("wrong calibration batch")
    if strategy == "random":
        ids = np.asarray(random)
        if (ids.shape != (len(w),) or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 0) or np.any(ids > 511)):
            raise ValueError("invalid random triples")
        return Plan(np.full(len(w), 3), catalogue().operands[ids].astype(int), ids)
    if strategy in ("wide", "gain_wide"):
        ids = _wide_count(p, w) if strategy == "wide" else information_choice(p, w)
        return Plan(np.full(len(w), 4), np.asarray(CHOICES)[ids], ids)
    ids = select_small(p, w, policy="information" if strategy == "gain_three" else "count")
    operands = np.asarray(PROBES)[(ids[:, None] == IDS).argmax(1)]
    widths = np.full(len(w), 3)
    if (strategy == "one_extra" and step == 0) or (strategy == "second" and step == 1):
        x, y = p.argmax(axis=2).T
        changed = x != y
        ids[changed] = 1
        operands[changed] = CHOICES[1]
        widths[changed] = 4
    return Plan(widths, operands, ids)


def observe(memory, pair, action, replies):
    w, y, p = memory.weights, np.asarray(replies), np.asarray(pair)
    if (not isinstance(action, Plan) or action.width.shape != (len(w),) or y.shape != action.width.shape
            or action.operands.shape != (len(w), 3) or action.indices.shape != y.shape
            or not np.issubdtype(action.indices.dtype, np.integer)
            or not np.issubdtype(action.operands.dtype, np.integer)
            or not np.isin(action.width, (3, 4)).all() or len(pair_mass(p)) != len(w)):
        raise ValueError("invalid answer batch")
    for bits in (3, 4):
        rows = action.width == bits
        if not rows.any():
            continue
        indices = action.indices[rows]
        if np.any(indices < 0) or np.any(indices >= (3 if bits == 4 else 512)):
            raise ValueError("invalid query identifier")
        before = MappingMemory(int(rows.sum()), w[rows])
        if bits == 4:
            values = np.asarray(CHOICES)[indices]
            after = update(before, p[rows], indices, y[rows])
        else:
            compact = indices[:, None] == IDS
            if compact.any(1).all():
                pos = compact.argmax(axis=1)
                queries, values = menu()[pos], np.asarray(PROBES)[pos]
            else:
                queries, values = catalogue().answers[indices], catalogue().operands[indices]
            after = response_update(before, p[rows], queries, y[rows])
        if not np.array_equal(values, action.operands[rows]):
            raise ValueError("query does not match recorded operands")
        w[rows] = after.weights
    return MappingMemory(len(w), w)
