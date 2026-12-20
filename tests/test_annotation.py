from fractions import Fraction
from itertools import product
import pytest

from axiom.compiler import SYMBOLS, reference
from axiom.compiler.annotation import START, FINISH, annotate, expected_cost, expected_labels
from experiments.rate import exhaustive
from scripts.check_rate import check


def test_certificate():
    proof = check()
    assert proof["rate"] == "19/13"
    assert len(proof["high_entropy_questions"]) == 16
    assert exhaustive(6)["mean"] == str(expected_cost(6))
    assert exhaustive(6,3)["mean"] == str(expected_labels(3))
    assert expected_labels(2) == Fraction(11,4)
    assert expected_cost(3) == Fraction(35,16)


@pytest.mark.parametrize("strategy", ["adaptive","one_per_answer","paired","skip"])
def test_every_prefix(strategy):
    for labels in product(range(4), repeat=4):
        def reply(i,j,q):
            return reference((SYMBOLS[labels[i]],SYMBOLS[labels[j]]),q)
        for b in range(6):
            t = annotate(len(labels), reply, budget=b, strategy=strategy)
            assert b <= t.recovered <= len(labels) or t.recovered==len(labels)
            assert len(t.questions) <= min(b, len(labels))
            for i,j,a,c,d,y in t.questions:
                assert (a,c,d) in (START, FINISH)
                assert y == reply(i,j,(a,c,d))
            assert all(x in (-1,y) for x,y in zip(t.labels, labels))
            if b>=len(labels):
                assert t.labels == labels


def test_ambiguous_reply_retains_opaque_item():
    t = annotate(6,lambda i,j,q: (7 if i!=j else 0),budget=3)
    assert t.labels == (0,3,3,-1,-1,-1)
    assert [q[:2] for q in t.questions] == [(0,1),(0,2),(0,0)]


def test_wrong_inputs_fail_closed():
    for x in (True,-1,65537,1.0,"0"):
        for fn in (expected_cost,expected_labels):
            with pytest.raises(ValueError):
                fn(x)
        with pytest.raises(ValueError):
            annotate(x,None)
        with pytest.raises(ValueError):
            annotate(1,None,budget=x)
    with pytest.raises(ValueError):
        annotate(2,None,strategy="guess")
    for y in (True,-1,8,1.0,"0",1):
        with pytest.raises(ValueError):
            annotate(1,lambda *args:y)
    with pytest.raises(ValueError):
        annotate(2,lambda *args:0,strategy="paired")
