from pathlib import Path
import numpy as np
import pytest

from axiom.learning.speech import SHAPES, Voice, train, transform
from axiom.quantisation.speech import encode,decode,export,inspect
from axiom.router.selection import order,gaussian
from datasets.utterances import corpus, summary
from scripts.prepare_speech import pool


def test_pooled_frames_and_speaker_split():
    rng = np.random.default_rng(55)
    for length in (4,7,8,9,93):
        x = rng.standard_normal((length,13))
        expanded = np.repeat(x,8,axis=0).reshape(8,length,13)
        assert np.allclose(pool(x),expanded.mean(1),atol=1e-7)
    for first,n in ((0,869),(6,866)):
        assert summary(first)["test"]["count"]==n
        a,b = [set(map(bytes,corpus(first,t)[0])) for t in (True,False)]
        assert len(a)==len(corpus(first,True)[0]) and not a&b


def test_rank_one_update_matches_dense_inverse():
    rng = np.random.default_rng(237)
    x = rng.standard_normal((25,9))
    k = gaussian(x,x)
    selected = []
    for _ in range(9):
        def trace(i):
            indices = selected+[i]
            v = k[:,indices]
            return np.trace(k-v@np.linalg.solve(k[np.ix_(indices,indices)]+.1*np.eye(len(indices)),v.T))

        selected.append(min((j for j in range(len(x)) if j not in selected),key=trace))
    assert np.array_equal(selected,order(k,len(selected),"variance"))
    assert np.array_equal(order(k,7,"random"),np.arange(7))
    assert order(k,7,"farthest")[1]==np.argmax(((x[0]-x)**2).sum(1))
    with pytest.raises(ValueError):
        order(k,4,"cheat")


def test_packed_speech_and_bad_rows(tmp_path: Path):
    rng = np.random.default_rng(33)
    params = [rng.normal(0,.1,size=s).astype("f4") for s in SHAPES]
    params[1] = np.ones(104,dtype="f4")
    m = Voice(6,*params)
    assert np.array_equal(Voice.restore(6,m.flatten()).flatten(),m.flatten())
    raw = encode(m)
    assert len(raw)==3656 and decode(raw).first==6
    out = tmp_path/"voice"
    assert export(out,raw)["asset_bytes"]<5000
    (out/"contract.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        inspect(out)
    for x in (raw[:-1],raw+b".",b"AXG1"+raw[4:],raw[:5]+b"1"+raw[6:],
              raw[:424]+bytes(4)+raw[428:],raw[:-1]+b"\x80",raw[:8]+np.float32(np.inf).tobytes()+raw[12:]):
        with pytest.raises(ValueError):
            decode(x)


def test_tiny_fit_synthetic_only():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    x = np.random.default_rng(19).normal(size=(20,104)).astype("f4")
    net,history,err = train(0,x,np.arange(20)%4,*transform(x),211,
                           {"steps":3,"width":24,"rate":.01,"decay":.01})
    assert len(history)==4 and history[-1]<history[0] and err<1e-4
    assert np.allclose(net.probabilities(x).sum(1),1)
