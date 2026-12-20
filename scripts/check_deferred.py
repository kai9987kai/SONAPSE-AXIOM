"""Independent finite checks for the causal read certificate, using no corpora."""
from fractions import Fraction as Q
from itertools import product
import json

import numpy as np

from axiom.router.alignment import combine, answers
from axiom.router.deferred import (transition, prepare, likelihood_vertices, backward,
                                   extreme_priors, common, fold)


def counterexample():
    """An exact two-step example, with a constant first answer and useful evidence."""
    # Four regimes, three reset probabilities. At t=0 either answer is
    # independent of regime (always zero) but the likelihood ratio is 16:1:1:1.
    h = sum((Q(1, 20), Q(3, 10), Q(1)))/3
    def p_zero(previous):
        q = (1-h)*previous+h/4
        return q*Q(9, 10)+(1-q)*Q(1, 10)
    full = p_zero(Q(16, 19))
    discard = p_zero(Q(1, 4))
    if not discard < Q(1, 2) < full:
        raise ArithmeticError("wrong toy witness")
    return {"first_answer": 0, "first_evidence": [16, 1, 1, 1],
            "second_p0_full": str(full), "second_p0_drop": str(discard),
            "second_answer_full": 0, "second_answer_drop": 1}


def check():
    # Build the transition by scalar multiplication of exact reset fractions.
    rates = [Q(1, 20), Q(3, 10), Q(1)]
    def entry(u, v):
        i, r = divmod(u, 4)
        j, s = divmod(v, 4)
        return (Q(99, 100)*(i == j)+Q(1, 300))*((1-rates[j])*(r == s)+rates[j]/4)
    T = np.array([[float(entry(i, j)) for j in range(12)] for i in range(12)])
    if not np.allclose(T, transition(), rtol=0, atol=1e-15):
        raise ArithmeticError("incorrect transition")
    projected = T.reshape(12, 3, 4).sum(1)
    weights = projected @ np.linalg.inv(extreme_priors())
    if (weights.min() < -1e-12 or not np.allclose(weights.sum(1), 1.)
            or not np.allclose(weights[:4], np.eye(4))):
        raise ArithmeticError("incorrect extreme forecast priors")

    rng = np.random.default_rng(78372)
    hard = np.eye(4)[list(product(range(4), repeat=4))]
    comparisons = 0
    for alpha in (.01, .3, 100.):
        a = .99*rng.dirichlet(np.full(4, alpha), size=(1, 4))+.0025
        labels = rng.integers(8, size=(1, 256))
        scores = prepare(a, labels)[0]
        if not np.allclose(scores.sum(-1), likelihood_vertices(a[0]), atol=1e-11, rtol=0):
            raise ArithmeticError("program-dependent regime likelihood")
        # Verify all hard optical reports against the conventional implementation
        # with all 12 distinct possible initial states, including dominated priors.
        speech = np.repeat(a, len(hard), axis=0)
        table = np.repeat(labels, len(hard), axis=0)
        for prior in projected:
            direct = combine(speech, .99*hard+.0025, prior)[0]["mixture"]
            ref = answers(direct, table)
            v = prior @ scores
            if not np.allclose(ref, v/v.sum(1, keepdims=True), atol=1e-11, rtol=0):
                raise ArithmeticError("incorrect transposed score")
            comparisons += len(hard)
        soft = rng.dirichlet(np.ones(4), 4)
        collapsed = scores
        for row in soft:
            collapsed = fold(collapsed, row)
        marginal = common(projected @ collapsed)
        reduced = common(extreme_priors() @ collapsed)
        if marginal[0] != reduced[0]:
            raise ArithmeticError("projection changed the decision")
        M = rng.uniform(.1, 1., size=(12, 8))
        likelihoods = scores.sum(2)
        for initial in (False, True):
            raw = (likelihoods @ backward(M, initial=initial)).reshape(256, -1, 8)
            left = T.mean(0, keepdims=True) if initial else T
            for i, likelihood in enumerate(likelihoods):
                direct = left @ np.diag(np.tile(likelihood, 3)) @ M
                if not np.allclose(raw[i], direct, rtol=1e-12, atol=1e-12):
                    raise ArithmeticError("backward likelihood product mismatch")
    return {"hard_current_forecasts": comparisons, "earlier_hard_forecasts": 3*256*13,
            "regime_prior_extremes": 4, "counterexample": counterexample()}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
