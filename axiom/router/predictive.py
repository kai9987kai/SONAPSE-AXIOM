"""Design truthful experiments by one-step expected posterior utility.

The mapping prior and the two observed glyph distributions are the only
data arguments. The compiled future population is entirely synthetic.
"""
import numpy as np
from axiom.compiler.agreement import compile_agreement, partitions
from axiom.compiler.probes import catalogue
from axiom.router.mapping import MappingMemory, pair_mass


def _negative_entropy(p):
    return np.sum(p * np.log2(np.maximum(p, 1e-300)), axis=-1)


def utility(memory, pair, width, objective="predictive", length=4, *, reduced=True):
    """Return candidate ids and expected score increases. Zero-probability replies contribute zero."""
    weights = memory.weights
    mass = pair_mass(pair)
    if len(mass) != len(weights) or objective not in ("predictive", "identity", "information"):
        raise ValueError("invalid acquisition arguments")
    design = partitions(width, reduced)
    kernel = compile_agreement(length).matrix() if objective == "predictive" else None
    result = np.empty((len(weights), len(design.words)))
    # Bounded work buffers. Coalesce repeated reply cells across questions.
    for start in range(0, len(weights), 32):
        sel = slice(start, start+32)
        w = weights[sel]
        z = (design.cells @ mass[sel].transpose(0, 2, 1)) * w[:, None, :]
        total = z.sum(axis=-1)
        if objective == "information":
            scores = _negative_entropy(z) - total*np.log2(np.maximum(total, 1e-300))
            prior = _negative_entropy(w)
        else:
            multiplier = z if kernel is None else z @ kernel
            scores = np.divide((z * multiplier).sum(axis=-1), total,
                               out=np.zeros_like(total), where=total > 0)
            prior = (w * (w if kernel is None else w @ kernel)).sum(axis=1)
        result[sel] = scores[:, design.addresses].sum(axis=-1) - prior[:, None]
    return design.words, result


def select(memory, pair, width, objective="predictive", length=4):
    ids, gains = utility(memory, pair, width, objective, length)
    return ids[np.round(gains, 12).argmax(axis=1)]


def update(memory, pair, width, indices, replies):
    """Use a truthful three- or four-bit reply for each independently selected question."""
    w, q, y = memory.weights, np.asarray(indices), np.asarray(replies)
    if (type(width) is not int or width not in (3, 4) or q.shape != (len(w),) or y.shape != q.shape
            or not np.issubdtype(q.dtype, np.integer) or np.any(q < 0) or np.any(q >= 1 << (3 * width))
            or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y >= (1 << width))):
        raise ValueError("invalid response or question")
    mass = pair_mass(pair)
    if len(mass) != len(w):
        raise ValueError("wrong calibration batch")
    accepted = catalogue(width).answers[q] == y[:, None]
    posterior = w * (mass * accepted[:, None, :]).sum(2)
    z = posterior.sum(1, keepdims=True)
    if np.any(z <= 0):
        raise ValueError("impossible calibration reply")
    return MappingMemory(len(w), posterior / z)
