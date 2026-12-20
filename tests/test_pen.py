import numpy as np
import pytest

from axiom.learning.pen import kernel,fit
from axiom.quantisation.pen import encode,decode,export,inspect
from datasets.pen import shuffled,split,simulator,ALPHABETS
from experiments.annotation import acquire, EXACT, WEAK


def test_disjoint_trajectory_support():
    for abc in ALPHABETS:
        (x,y,ids),(test,truth,_),meta = split(abc)
        assert len(x)==len(y)==len(ids) and len(test)==len(truth)
        assert not set(map(bytes,x)) & set(map(bytes,test))
        assert meta["raw_overlap_all_digits"]==0
        assert set(shuffled(abc,211,370921)[2])==set(ids)


def test_terminal_targets():
    truth = np.random.default_rng(123).integers(4,size=60)
    for strategy in (*EXACT,*WEAK):
        ids,y,trace = acquire(strategy,30,simulator(truth))
        assert trace.shape==(30,6)
        assert np.allclose(y.sum(1),1)
        assert (y[np.arange(len(y)),truth[ids]]>0).all()
        if strategy in EXACT:
            assert np.array_equal(y.argmax(1),truth[ids]) and (y.max(1)==1).all()
        if strategy=="blind":
            assert (y==.25).all()


def test_kernel_contract(tmp_path):
    x = np.random.default_rng(211).integers(101,size=(18,16),dtype="u1")
    y = np.eye(4)[np.arange(len(x))%4]
    direct = np.exp(-.5*((x[:,None]/100-x/100)**2).sum(2))
    assert np.allclose(kernel(x,x),direct)
    model = fit(x,y,6)
    assert np.allclose((direct+.1*np.eye(len(x)))@model.weights,y)
    raw = encode(model)
    assert len(raw)==24+len(x)*20
    quant = decode(raw)
    assert np.array_equal(quant.predict(x),model.predict(x))
    assert quant.first==6
    p = tmp_path/"pen"
    assert export(p,raw)==inspect(p)
    with pytest.raises(FileExistsError):
        export(p,raw)
    (p/"pen.axk").write_bytes(raw[:-1]+bytes([raw[-1]^1]))
    with pytest.raises(ValueError):
        inspect(p)
    for invalid in [b"",raw[:5],raw+b"!",b"AXB1"+raw[4:],raw[:5]+b"7"+raw[6:],
                    raw[:8]+b"x"+raw[9:],raw[:-1]+b"\x80",raw[:8+16*len(x)]+bytes(16)+raw[24+16*len(x):]]:
        with pytest.raises(ValueError):
            decode(invalid)
    for invalid in [x+101,x.astype(float),x[:,:15],x[:0]]:
        with pytest.raises(ValueError):
            fit(invalid,y)
    with pytest.raises(ValueError):
        fit(x,2*y)
