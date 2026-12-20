from itertools import product
from fractions import Fraction
import pytest

from axiom.compiler import reference,SYMBOLS
from axiom.compiler.replies import collect,encode,decode,expected_replies
from experiments.channels import trial
from scripts.check_channels import check


def test_independent_cases():
    assert check()["status"]=="verified"
    for w in (2,3,4,8,16):
        assert trial(w,4,None)["worlds"]==256
    assert trial(4,4,2)["labels"]=="7/2"
    assert trial(3,4,2)["labels"]=="11/4"
    assert expected_replies(2,3)==Fraction(15,8)


@pytest.mark.parametrize("w",[2,3,4,5,16])
def test_terminal_stream(w):
    for truth in product(range(4),repeat=3):
        def oracle(i,j,q,width):
            return reference((SYMBOLS[truth[i]],SYMBOLS[truth[j]]),q,width)
        packet,trace = encode(3,w,oracle)
        assert trace==decode(packet)==collect(3,w,oracle)
        assert trace.transcript.labels==truth
        assert trace.coded_bits==6 and len(packet)==9


def test_unframed_and_inconsistent_data():
    raw,_ = encode(3,2,lambda *args:1)
    for item in (raw[:-1],raw+b"0",b"AXR2"+raw[4:],raw[:5]+b"\x01"+raw[6:],
                 raw[:-1]+bytes([raw[-1]|1]),raw[:6]+b"\x00\x00"+raw[8:]):
        with pytest.raises(ValueError):
            decode(item)
    with pytest.raises(ValueError):
        encode(4,2,lambda *args:True)
    with pytest.raises(ValueError):
        collect(4,2,lambda *args:77)
    for b in (True, -1, 4097):
        with pytest.raises(ValueError):
            collect(4,3,None,budget=b)
    for width in (True,1,17):
        with pytest.raises(ValueError):
            encode(2,width,None)
