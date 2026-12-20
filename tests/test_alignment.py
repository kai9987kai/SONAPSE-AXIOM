import numpy as np
import pytest

from axiom.router.alignment import combine,mass,orbit_mean,partition,marginals,answers
from axiom.compiler.binding import execute_shared,fuse


@pytest.mark.parametrize("name,n",[("rotation",70),("permutation",35)])
def test_group_average(name,n):
    r = np.random.default_rng(35)
    a = r.random((4,256))
    idx,group,count = partition(name)
    assert len(count)==n and count.sum()==256
    assert np.all(group[idx]==group)
    b = orbit_mean(a,name)
    assert np.allclose(b,orbit_mean(a,name,explicit=True))
    assert np.allclose(b,orbit_mean(a[:,idx[-1]],name))
    assert np.allclose(b.sum(1),a.sum(1))


def test_fusion_controls():
    rng = np.random.default_rng(345)
    a,b = (rng.dirichlet(np.ones(4),size=(5,4)) for _ in range(2))
    assert np.allclose(marginals(mass(a)),a)
    d,w = combine(a,b)
    assert np.allclose(d["aligned"],mass(fuse(a,b)))
    assert np.allclose(sum(w[:,i,None]*d[k] for i,k in enumerate(
        ("aligned","rotation","permutation","voice"))),d["mixture"])
    u,_ = combine(a,np.full_like(a,.25))
    assert np.allclose(u["voice"],u["mixture"])
    table = np.zeros((5,256),dtype=int)
    assert np.allclose(answers(d["mixture"],table),execute_shared(a,np.zeros((5,9),int),[0,1,2,3]*2))
    with pytest.raises(ValueError):
        combine(a,b,[0,0,0,0])
    with pytest.raises(ValueError):
        partition("unknown")
