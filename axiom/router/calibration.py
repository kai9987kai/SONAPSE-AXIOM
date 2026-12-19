"""Standalone Bayesian calibration with an optional, explicit response noise model."""
import numpy as np

from axiom.compiler.active import IDS, PROBES, menu, select_small
from axiom.compiler.marginal import execute_distribution
from axiom.router.mapping import MappingMemory, INVERSE, pair_mass


def response_update(memory, digit_pair, response_tables, replies, error_rate=0.0, *, skip_impossible=False):
    """Use an [episodes,16] table for the actual queries, without a search catalogue.

    Returns a fresh mapping memory. With probability error_rate the reply is
    replaced by a uniformly selected *different* three-bit word.
    """
    weights = memory.weights
    tables, y = np.asarray(response_tables), np.asarray(replies)
    n = len(weights)
    if (tables.shape != (n, 16) or y.shape != (n,) or not np.issubdtype(tables.dtype, np.integer)
            or not np.issubdtype(y.dtype, np.integer) or np.any(tables < 0) or np.any(tables > 7)
            or np.any(y < 0) or np.any(y > 7) or not np.isfinite(error_rate) or not 0 <= error_rate <= 1):
        raise ValueError("invalid terminal feedback")
    joint = pair_mass(digit_pair)
    if len(joint) != n:
        raise ValueError("mismatched calibration batch")
    clean = (joint * (tables == y[:, None])[:, None, :]).sum(axis=2).clip(0, 1)
    likelihood = (1-error_rate)*clean + (error_rate/7)*(1-clean)
    if skip_impossible and not error_rate:
        # A response outside this probe's entire range cannot differentiate any two rules.
        likelihood[~(tables == y[:, None]).any(axis=1)] = 1.0
    updated = weights * likelihood
    normalizer = updated.sum(axis=1, keepdims=True)
    if np.any(normalizer <= 0):
        raise ValueError("impossible calibration answer under declared noise model")
    return MappingMemory(n, updated / normalizer)


def next_probe(memory, digit_pair, policy="information"):
    """Return one three-bit operand triple per episode. Uses only four choices."""
    selected = select_small(digit_pair, memory.weights, policy=policy)
    lookup = {int(k): p for k, p in zip(IDS, PROBES)}
    return [lookup[int(i)] for i in selected]


def learn(memory, digit_pair, operands, replies, error_rate=0.0):
    ids = [PROBES.index(tuple(p)) for p in operands]
    return response_update(memory, digit_pair, menu()[ids], replies, error_rate)


def predict(memory, digits, operands):
    """One program per episode. Reuse the same mapping for every step."""
    p = np.asarray(digits, dtype=np.float64)
    values = np.asarray(operands)
    weights = memory.weights
    if (p.ndim != 3 or p.shape[0] != len(weights) or p.shape[2] != 4 or not 1 <= p.shape[1] <= 8
            or values.shape != (len(weights), p.shape[1]+1)):
        raise ValueError("invalid batched programs")
    by_world = p[..., INVERSE].transpose(0, 2, 1, 3).reshape(-1, p.shape[1], 4)
    results = execute_distribution(by_world, np.repeat(values, 24, axis=0)).reshape(len(p), 24, 8)
    return (weights[..., None] * results).sum(axis=1)
