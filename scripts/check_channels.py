"""Standalone finite premises for the arithmetic reply channel. Uses no AXIOM code."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json


def table(width,q):
    def operations(u,v):
        return ((u+v)%(1<<width),u^v,min(u,v),max(u,v))
    a,b,c = q
    return tuple(operations(t,c) for t in operations(a,b))


def ensure(ok):
    if not ok:
        raise ArithmeticError("channel certificate failed")


def check():
    # Every non-bijective projection has a pair of equal outputs. A genie can
    # hide which one was selected while revealing all other information.
    maps = list(product(range(4),repeat=4))
    equalities = []
    for g in maps:
        if len(set(g))<4:
            equalities.append(next((a,b) for a in range(4) for b in range(a) if g[a]==g[b]))
    ensure(len(equalities)==232)
    # All tie-broken choices of an outer min/max that returns the operand c.
    for g in product((2,3),repeat=4):
        ensure(len({(i,g[i]) for i in range(4)})==4)
    ensure(13**4 < 2**15)
    # One bit never separates add and XOR.
    for q in product(range(2),repeat=3):
        t = table(1,q)
        ensure(t[0]==t[1] and all(row[0]==row[1] for row in t))
    shapes = {}
    for w in range(2,17):
        m = 1<<w
        diagonal = table(w,(1,2,3))
        ensure(len({diagonal[k][k] for k in range(4)})==4)
        if w==2:
            continue
        q = (3,6,7) if w==3 else (4,m-3,m-1)
        y = table(w,q)
        hist = Counter(r for row in y for r in row)
        ensure(sorted(hist.values())==([1,1,2,2,2,2,2,4] if w==3 else [1]*12+[4]))
        ensure(all(row[3]==m-1 for row in y))
        if w>3:
            ensure(set(hist)=={0,1,2,3,4,6,m-8,m-7,m-5,m-4,m-3,m-2,m-1})
        lengths = [4-(v.bit_length()-1) for v in hist.values()]
        ensure(sum(Fraction(1,1<<n) for n in lengths)==1)
        shapes[str(w)] = {"q":q,"code_lengths":sorted(lengths)}
    expected = [Fraction(0),Fraction(1)]
    for n in range(2,257):
        cost = 1+(expected[-1]+3*expected[-2])/4
        ensure(cost==Fraction(4*n,7)+Fraction(12,49)*(1-Fraction(-3,4)**n))
        expected.append(cost)
    return {"status":"verified","maps":len(maps),"projections_with_collisions":len(equalities),
            "binary_functions":16,"wide_recurrence_through":256,"shapes":shapes}


if __name__=="__main__":
    print(json.dumps(check(),sort_keys=True))
