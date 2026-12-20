from itertools import product
import numpy as np
import pytest
from axiom.compiler.agreement import compile_agreement, partitions
from axiom.compiler.marginal import execute_top1
from axiom.compiler.probes import catalogue
from axiom.router.mapping import MAPS, MappingMemory
from axiom.router.predictive import utility


def test_exact_agreement_by_brute_force():
    for n in (1, 2):
        x = np.array(list(product(range(8), repeat=n+1)))
        op = np.array(list(product(range(4), repeat=n)))
        operands = np.tile(x, (len(op), 1))
        digits = np.repeat(op, len(x), axis=0)
        predicted = np.stack([execute_top1(m[digits], operands) for m in MAPS])
        expected = np.array([np.sum(predicted == row, axis=1) for row in predicted])
        kernel = compile_agreement(n)
        assert len(digits) == kernel.denominator
        np.testing.assert_array_equal(kernel.matrix()*len(digits), expected)
    with pytest.raises(ValueError):
        compile_agreement(9)


def test_dense_product_matrix_and_kernel():
    # Form a dense 64x64 transition matrix with ordinary Python arithmetic.
    k = compile_agreement(4)
    for i, mapping in enumerate(MAPS):
        transition = np.zeros((64,64), dtype=np.int64)
        for s, r in product(range(64), range(8)):
            def results(a):
                return [(a+r)%8, a^r, min(a,r), max(a,r)]
            left, right = results(s//8), results(s%8)
            for op in range(4):
                transition[s, 8*left[op]+right[mapping[op]]] += 1
        assert np.linalg.matrix_power(transition, 4)[::9, ::9].sum() == k.counts[i]
    assert k.denominator == 8388608
    assert np.linalg.eigvalsh(k.matrix()).min() > -1e-12
    np.testing.assert_array_equal(k.matrix().diagonal(), np.ones(24))


def test_refinement_certificates_and_expected_score():
    rng = np.random.default_rng(890)
    p = rng.dirichlet(np.ones(4), (8,2))
    p[0] = np.eye(4)[:2]
    prior = rng.dirichlet(np.ones(24), 8)
    prior[1] = np.eye(24)[0]
    memory = MappingMemory(8, prior)
    for width, expected in [(3, 107), (4, 62)]:
        design = partitions(width)
        t = catalogue(width).answers
        assert len(design.words) == expected
        assert set(design.words) == set(design.dominated_by)
        a, b = np.triu_indices(16, 1)
        finer = t[design.dominated_by]
        assert np.all((finer[:, a] != finer[:, b]) | (t[:, a] == t[:, b]))
        for method in ("identity", "information", "predictive"):
            ids, reduced = utility(memory, p, width, method)
            _, full = utility(memory, p, width, method, reduced=False)
            assert reduced.min() >= -1e-12
            np.testing.assert_allclose(reduced, full[:,ids], atol=1e-12)
            np.testing.assert_allclose(full.max(1), reduced.max(1), atol=1e-12)
            np.testing.assert_allclose(reduced[1], 0, atol=1e-12)
            assert np.all(full[:, design.dominated_by]+1e-12 >= full)
        _, entropy = utility(memory, p, width, "information", reduced=False)
        if width == 3:
            np.testing.assert_allclose(entropy, memory.scores(p, "information"), atol=1e-12)
