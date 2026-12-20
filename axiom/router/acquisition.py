"""Conditional optical reads for a known speech program and an unknown alignment.

The evaluator takes a callback. No optical value can enter the calculation
until its row and position have been requested and appended to the trace.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from axiom.router.alignment import mass, partition, combine, answers

POLICIES = ("fixed", "reverse", "entropy", "information", "optimal_discrete")
GUARD = 1e-8


def _groups(d, name):
    _, index, counts = partition(name)
    ordered = np.argsort(index, kind="stable")
    offsets = np.cumsum(counts)-counts
    pooled = np.add.reduceat(d[:, ordered], offsets, axis=1)/counts[None, :, None]
    return pooled[:, index]


def compile_scores(voice, table):
    """Produce the unnormalised score at each of 256 optical simplex vertices.

    Voice rows already include the configured smoothing. Missing image
    coefficients will be the *unsmoothed* four-way decoder outputs.
    """
    v = np.asarray(voice, dtype=np.float64)
    t = np.asarray(table)
    if (v.ndim != 3 or v.shape[1:] != (4, 4) or not 1 <= len(v) <= 512
            or t.shape != (len(v), 256) or not np.issubdtype(t.dtype, np.integer)
            or t.min() < 0 or t.max() > 7 or not np.allclose(v.sum(2), 1, atol=1e-12, rtol=0)):
        raise ValueError("invalid speech batch or program table")
    d = mass(v)[:, :, None]*np.eye(8)[t]
    weighted = d + _groups(d, "rotation") + _groups(d, "permutation")
    shaped = weighted.reshape(len(v), 4, 4, 4, 4, 8)
    for axis in range(1, 5):
        shaped = .99*shaped + .0025*shaped.sum(axis, keepdims=True)
    return d.sum(1)[:, None, None, None, None, :] + 256*shaped


def contract(scores, slot, values):
    """Collapse one remaining optical axis, keeping others unobserved."""
    q = np.asarray(values, dtype=np.float64)
    if (q.shape != (len(scores), 4) or (q < 0).any() or not np.isfinite(q).all()
            or not np.allclose(q.sum(1), 1, atol=1e-12, rtol=0)):
        raise ValueError("invalid optical observations")
    s = np.moveaxis(scores, slot+1, 1)
    return np.einsum("ni,ni...->n...", q, s, optimize=False)


def certify(scores):
    """Candidate answer and minimum unnormalised lead over all completions."""
    a = scores.reshape(len(scores), -1, 8)
    # At the first vertex take the canonical answer, then check every rival.
    proposed = a[:, 0].argmax(1)
    leader = a[np.arange(len(a)), :, proposed]
    margin = np.inf*np.ones(len(a))
    for k in range(8):
        gap = (leader-a[:, :, k]).min(1)
        margin = np.minimum(margin, np.where(proposed == k, np.inf, gap))
    return proposed, margin


def _utility(scores):
    z = scores.sum(-1)
    return (scores*np.log(np.maximum(scores, 1e-300))).sum(-1)-z*np.log(z)


def _axes(mask, dimensions):
    # Each bit in mask is an as yet unread variable, integrated out of the array.
    return [(j, mask ^ (1 << j), 1+j-(mask & ((1 << j)-1)).bit_count())
            for j in range(dimensions) if mask & (1 << j)]


def information(scores):
    """Greedy conditional mutual information under categorical future reports."""
    dim = scores.ndim-2
    score = [_utility(scores.sum(tuple(a+1 for a in range(dim) if a != j))).sum(-1) for j in range(dim)]
    return np.stack(score, axis=-1).round(10).argmax(-1)


@dataclass(frozen=True)
class Tree:
    next_slot: np.ndarray
    expected: np.ndarray
    fixed: np.ndarray | None
    information: np.ndarray | None


def optimal(scores, *, controls=False):
    """Exact decision-tree recursion on a categorical channel with a margin guard.

    A node stores its unnormalised expected remaining cost. Its children
    partition the parent's probability. Real soft observations trigger replanning.
    """
    dim = scores.ndim-2
    if not 1 <= dim <= 4 or scores.shape[1:] != (4,)*dim+(8,):
        raise ValueError("invalid vertex table")
    full = (1 << dim)-1
    weight = {0: scores.sum(-1)}
    labels = scores.argmax(-1)
    ordered = np.partition(scores, 6, axis=-1)
    pure = {0: np.where(ordered[..., 7]-ordered[..., 6] > GUARD, labels, -1)}
    cost = {0: np.zeros_like(weight[0])}
    marginal = {0: scores}
    fixed, gain = dict(cost), dict(cost)
    for mask in range(1, full+1):
        children = _axes(mask, dim)
        _, child, axis = children[0]
        w = weight[mask] = weight[child].sum(axis)
        hi = pure[child].max(axis)
        homogeneous = (hi >= 0) & (pure[child].min(axis) == hi)
        pure[mask] = np.where(homogeneous, hi, -1)
        options = np.stack([cost[c].sum(a) for _, c, a in children], -1)
        choice = options.round(10).argmin(-1)
        best = np.take_along_axis(options, choice[..., None], axis=-1)[..., 0]
        cost[mask] = np.where(homogeneous, 0., w+best)
        if controls:
            marginal[mask] = marginal[child].sum(axis)
            fixed[mask] = np.where(homogeneous, 0., w+fixed[child].sum(axis))
            values = np.stack([_utility(marginal[c]).sum(a) for _, c, a in children], -1)
            greedy = values.round(10).argmax(-1)
            future = np.stack([gain[c].sum(a) for _, c, a in children], -1)
            gain[mask] = np.where(homogeneous, 0., w+np.take_along_axis(future, greedy[..., None], -1)[..., 0])
    return Tree(np.where(homogeneous, -1, choice), cost[full]/w,
                fixed[full]/w if controls else None, gain[full]/w if controls else None)


def hindsight(scores, observations):
    """Privileged comparison. Uses all the measurements when choosing a subset."""
    n = len(scores)
    lower = np.full(n, 4, dtype=np.uint8)
    for size in range(4):
        for indices in combinations(range(4), size):
            active = np.flatnonzero(lower > size)
            if not len(active):
                break
            part = scores[active]
            for i in reversed(indices):
                part = contract(part, i, observations[active, i])
            lower[active[certify(part)[1] > GUARD]] = size
    return lower


@dataclass(frozen=True)
class Decision:
    actions: np.ndarray
    route: np.ndarray
    minimum_gap: np.ndarray
    fallback: np.ndarray

    @property
    def reads(self):
        return (self.route >= 0).sum(axis=1)


def acquire(voice, table, read, policy="optimal_discrete", *, precompiled=None):
    """Read exactly one row per requested position. Callback read(indices, position)."""
    if policy not in POLICIES:
        raise ValueError("unregistered acquisition order")
    scores = compile_scores(voice, table) if precompiled is None else precompiled
    n = len(scores)
    if scores.shape != (len(voice), 4, 4, 4, 4, 8):
        raise ValueError("invalid precomputed vertex table")
    route = np.full((n, 4), -1, dtype=np.int8)
    y = np.empty(n, dtype="u1")
    gaps = np.empty(n)
    fallback = np.zeros(n, dtype=bool)
    observed = np.full((n, 4, 4), np.nan)
    entropy = -(voice*np.log(np.maximum(voice, 1e-300))).sum(-1) if policy == "entropy" else None

    def visit(ids, remaining, corners):
        proposed, margin = certify(corners)
        accepted = margin > GUARD
        y[ids] = proposed
        gaps[ids] = margin
        if accepted.all():
            return
        rows = ids[~accepted]
        if not remaining:
            # Every position was actually observed. Preserve the conventional
            # order of operations at a tie or close boundary.
            b = .99*observed[rows]+.0025
            w = combine(voice[rows], b)[0]["mixture"]
            y[rows] = answers(w, table[rows]).argmax(1)
            fallback[rows] = True
            return
        reduced = corners[~accepted]
        if len(remaining) == 1 or policy == "fixed":
            next_slot = np.zeros(len(rows), dtype=int)
        elif policy == "reverse":
            next_slot = np.full(len(rows), len(remaining)-1)
        elif policy == "entropy":
            next_slot = entropy[rows][:, remaining].round(12).argmax(1)
        elif policy == "information":
            next_slot = information(reduced)
        else:
            next_slot = optimal(reduced).next_slot
        if (next_slot < 0).any():
            raise ArithmeticError("inconsistent common-answer test")
        for j, position in enumerate(remaining):
            mask = next_slot == j
            if not mask.any():
                continue
            selected = rows[mask]
            route[selected, 4-len(remaining)] = position
            features = read(selected.copy(), position)
            contracted = contract(reduced[mask], j, features)
            observed[selected, position] = features
            visit(selected, remaining[:j]+remaining[j+1:], contracted)

    visit(np.arange(n), (0, 1, 2, 3), scores)
    return Decision(y, route, gaps, fallback)
