"""Exact finite-state sum-product execution under independent categorical symbols."""
from functools import lru_cache
from itertools import product
import numpy as np

from axiom.compiler import SYMBOLS, bits_of, compile_program, from_bits, reference


@lru_cache(maxsize=2)
def transitions(backend="circuit"):
    """Return [right operand, previous state, operation] -> next state."""
    if backend not in ("circuit", "software"):
        raise ValueError("unknown transition source")
    inputs = np.asarray(list(product(range(8), repeat=2)))
    bits = bits_of(inputs, 3).reshape(64, 6)
    if backend == "circuit":
        data = np.stack([from_bits(compile_program((op,))(bits)) for op in SYMBOLS], axis=1)
    else:
        data = np.array([[reference((op,), pair) for op in SYMBOLS] for pair in inputs])
    table = data.reshape(8, 8, 4).transpose(1, 0, 2).astype(np.uint8)
    table.flags.writeable = False
    return table


def execute_distribution(probabilities, operands, *, backend="circuit", trace=False):
    """Run a batch of 1–8 operations in O(batch * length * 8 * 4) work.

    Returns [batch, 8] final probabilities, or [batch, length+1, 8] with trace.
    The most probable answer need not be the answer of the most probable program.
    """
    p, x = np.asarray(probabilities, dtype=np.float64), np.asarray(operands)
    if (p.ndim != 3 or not len(p) or p.shape[2] != 4 or not 1 <= p.shape[1] <= 8
            or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=2), 1, atol=1e-6, rtol=0)):
        raise ValueError("expected categorical probabilities [batch,1..8,4]")
    if (x.shape != (len(p), p.shape[1] + 1) or not np.issubdtype(x.dtype, np.integer)
            or np.any(x < 0) or np.any(x > 7)):
        raise ValueError("expected matching three-bit operands")
    table = transitions(backend)
    state = np.eye(8)[x[:, 0]]
    history = [state]
    offsets = (8 * np.arange(len(p)))[:, None, None]
    for step in range(p.shape[1]):
        edges = offsets + table[x[:, step + 1]]
        weights = state[:, :, None] * p[:, None, step, :]
        state = np.bincount(edges.ravel(), weights.ravel(), minlength=len(p)*8).reshape(-1, 8)
        if trace:
            history.append(state)
    return np.stack(history, axis=1) if trace else state


def execute_top1(symbols, operands):
    """Vectorised ordinary interpreter with no graph or marginalisation."""
    s, x = np.asarray(symbols), np.asarray(operands)
    if (s.ndim != 2 or not 1 <= s.shape[1] <= 8 or not np.issubdtype(s.dtype, np.integer)
            or np.any(s < 0) or np.any(s > 3) or x.shape != (len(s), s.shape[1] + 1)
            or not np.issubdtype(x.dtype, np.integer) or np.any(x < 0) or np.any(x > 7)):
        raise ValueError("invalid program batch")
    state = x[:, 0]
    for i, right in enumerate(x[:, 1:].T):
        state = np.choose(s[:, i].astype(np.intp), [(state + right) % 8, state ^ right,
                                                    np.minimum(state, right), np.maximum(state, right)])
    return state
