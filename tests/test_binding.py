from itertools import product
import numpy as np
import pytest

from axiom.compiler import SYMBOLS, reference
from axiom.compiler.binding import compile_binding,execute_shared,fuse
from axiom.compiler.marginal import execute_distribution


def test_consistent_worlds():
    rng = np.random.default_rng(864)
    for layout in ([0],[0,0],[1,0,1],[0,2,1,2,2],[0,1,2,3]*2,[0,1,2,3,3,2,1,0]):
        p = rng.dirichlet(np.ones(4),size=(2,max(layout)+1))
        x = rng.integers(8,size=(2,len(layout)+1))
        actual = execute_shared(p,x,layout,trace=True)
        expected = np.zeros_like(actual)
        for i in range(len(x)):
            for labels in product(range(4),repeat=p.shape[1]):
                weight = np.prod([p[i,j,k] for j,k in enumerate(labels)])
                sequence = tuple(SYMBOLS[labels[k]] for k in layout)
                for j in range(len(layout)+1):
                    y = reference(sequence[:j],x[i,:j+1])
                    expected[i,j,y] += weight
        assert np.allclose(actual,expected,atol=1e-12,rtol=0)
        assert np.allclose(actual[:,-1],execute_shared(p,x,layout))


def test_independence_and_reuse_have_different_semantics():
    p = np.full((1,2,4),.25)
    x = np.array([[1,2,3]])
    a = execute_distribution(p,x)
    assert np.allclose(execute_shared(p,x,[0,1]),a)
    b = execute_shared(p[:,:1],x,[0,0])
    assert not np.allclose(a,b)
    assert b[0,4]==0 and b[0,5]==0
    assert compile_binding([0,0,1,1]).work["peak_live_variables"]==1
    assert compile_binding([0,1,2,3]*2).work["peak_state_values"]==2048


def test_fusion_and_validation():
    a = np.array([[.1,.4,.4,.1]])
    assert np.allclose(fuse(a,a),np.array([[1,16,16,1]])/34)
    for layout in ([],[1],[0]*9,[0,True],[0,-1],[0,2]):
        with pytest.raises(ValueError):
            compile_binding(layout)
    with pytest.raises(ValueError):
        execute_shared(a,[[1,2]],[0])
    with pytest.raises(ValueError):
        fuse([[1,0,0,0]],[[0,1,0,0]])
