import shutil
import numpy as np
import pytest

from axiom.compiler.binding import execute_shared
from axiom.runtime.parallel import build,Parallel,POLICIES


def test_all_backends(tmp_path):
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("C compiler unavailable")
    runtime = Parallel(build(cc,tmp_path))
    assert runtime.premises==65536
    rng = np.random.default_rng(9123)
    p = rng.dirichlet(np.full(4,.3),size=(512,4))
    p[:32] = .25
    p[32:64] = np.eye(4)
    x = rng.integers(8,size=(512,9),dtype="u1")
    routes = set()
    for layout in [[0,1,2,3]*2,[0]*5+[2,1,3],[3,3,0,1,0,1,2,1],[0,1,2,3,3,2,1,0]]:
        expected = execute_shared(p,x,layout)
        for m in POLICIES:
            actual,bounds = runtime(p,layout,x,m)
            routes.update(actual[:,1])
            assert np.array_equal(expected.argmax(1),actual[:,0])
            ordered = np.sort(expected,axis=1)
            assert np.all(bounds[:,0]<=ordered[:,-1]+1e-12)
            assert np.all(bounds[:,1]>=ordered[:,-2]-1e-12)
    assert routes=={0,1,2}
    for invalid in (np.zeros_like(p),np.full_like(p,np.nan),p*1.1):
        with pytest.raises(ValueError):
            runtime(invalid,layout,x,"parallel")
    with pytest.raises(ValueError):
        runtime(p,layout,x+8,"scalar")
