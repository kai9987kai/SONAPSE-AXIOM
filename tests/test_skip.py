import shutil
import numpy as np
import pytest

from axiom.runtime.skip import NativeAcquisition, build
from axiom.runtime.sensors import pair
from experiments.skip import check_batch
from scripts.check_skip import witnesses


def test_fast_and_refined_majority(tmp_path):
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("C compiler unavailable")
    lib = NativeAcquisition(build(cc,tmp_path))
    x,target = witnesses()
    value = lib.margins(x)
    assert np.allclose(target,value,atol=1e-10,rtol=0)
    assert (target[:,0] <= target[:,1]+1e-12).all()
    for v in (x*1.1, x[:,:3], np.full_like(x,np.nan)):
        with pytest.raises(ValueError):
            lib.margins(v)
    rng = np.random.default_rng(847)
    images = rng.integers(17,size=(len(x),4,64), dtype="u1")
    values = rng.integers(8,size=(len(x),9), dtype="u1")
    for key in ("0123","6789"):
        runner = lib.configure(*pair(key),[0,1,2,3]*2)
        out = check_batch(runner,values,images,{"voice":x})
        assert set(out[2,:,1])=={0,1,2}
        assert (out[1,:,1]!=0).sum()==13
        assert (out[2,:,1]!=0).sum()==16
        for args in ({}, {"voice":x[:3]}, {"features":x}, {"voice":x,"features":x}):
            with pytest.raises(ValueError):
                runner("five",values,images,**args)
        with pytest.raises(ValueError):
            runner("full",values,images+30,voice=x)
