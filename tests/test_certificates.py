from dataclasses import replace
import shutil
import numpy as np
import pytest

from axiom.router.certified import integer_rows, certify, verify, TOTAL
from axiom.runtime.certified import NativeCertificates, build, MODES
from axiom.compiler.binding import execute_shared


def samples():
    rng = np.random.default_rng(19319)
    p = rng.dirichlet(np.ones(4),size=(35,4))
    p[:3] = (np.eye(4),np.full((4,4),.25),np.eye(4)*.9+.025)
    x = rng.integers(8,size=(len(p),9),dtype="u1")
    return integer_rows(p),[0,1,2,3,0,1,2,3],x


def test_certificate_is_tied_to_the_input():
    weights,layout,x = samples()
    assert 0<TOTAL<2**64
    assert (weights.sum(2)==65535).all()
    dist = execute_shared(weights/65535,x,layout)
    for i,(w,v) in enumerate(zip(weights,x)):
        full = certify(w,layout,v,"exhaustive")
        for m in MODES:
            receipt = certify(w,layout,v,m)
            assert receipt.verified and receipt.answer==full.answer
            assert receipt.upper_rival<=receipt.lower[receipt.answer]
            assert abs(max(full.lower)/TOTAL-dist[i].max())<1e-12
    proof = certify(weights[0],layout,x[0])
    assert proof.bits==4 and proof.visited==1 and verify(proof,weights[0],layout,x[0])
    assert not verify(replace(proof,visited=2),weights[0],layout,x[0])
    with pytest.raises(ValueError):
        integer_rows(np.eye(4)*2)
    with pytest.raises(ValueError):
        certify(np.zeros((4,4),int),layout,x[0])


def test_native_certificates(tmp_path):
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("C compiler unavailable")
    kernel = NativeCertificates(build(cc,tmp_path))
    w,s,x = samples()
    for mode in MODES:
        a,b = kernel(w,s,x,mode)
        for i in range(len(x)):
            proof = certify(w[i],s,x[i],mode)
            assert a[i].tolist()==[proof.answer,proof.bits,proof.radius,proof.visited]
            assert b[i].tolist()==[proof.lower[proof.answer],proof.upper_rival,proof.residual]
    for weights,layout,values in [(w.astype("i4"),s,x),(w,[256]*8,x),(w,s,x+8),(w*0,s,x)]:
        with pytest.raises(ValueError):
            kernel(weights,layout,values)
