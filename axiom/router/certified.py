"""Exact first-maximum certificates for four shared categorical symbols.

The declaration being certified uses integer weights. Float conversion and
agreement with physical observations are separate empirical questions.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np

from axiom.compiler import SYMBOLS, reference

MAX = 65535
TOTAL = MAX**4
WORLDS = tuple(product(range(4),repeat=4))


def integer_rows(p, bits=16):
    """Normalise by largest remainders, with the first index breaking ties."""
    x = np.asarray(p,dtype=np.float64)
    if (type(bits) is not int or bits not in (4,8,16) or x.ndim not in (2,3)
            or x.shape[-2:]!=(4,4) or not np.isfinite(x).all() or (x<0).any()
            or not np.allclose(x.sum(-1),1,rtol=0,atol=1e-8)):
        raise ValueError("invalid four-way probabilities")
    scale = (1<<bits)-1
    y = x*(scale/x.sum(-1,keepdims=True))
    q = np.floor(y).astype(np.int64)
    ranks = np.argsort(np.argsort(q-y,axis=-1,kind="stable"),axis=-1,kind="stable")
    q += ranks < (scale-q.sum(-1,keepdims=True))
    if (q<0).any() or not (q.sum(-1)==scale).all():
        raise ArithmeticError("apportionment failed")
    return q.astype(np.uint16)


def checked(weights,layout,operands):
    w,x,s = np.asarray(weights),np.asarray(operands),np.asarray(layout)
    if (w.shape!=(4,4) or x.shape!=(9,) or s.shape!=(8,)
            or any(not np.issubdtype(a.dtype,np.integer) for a in (w,x,s))
            or w.min()<0 or w.max()>MAX or not (w.sum(1)==MAX).all()
            or x.min()<0 or x.max()>7 or s.min()<0 or s.max()>3):
        raise ValueError("malformed integer program")
    return w.tolist(),s.tolist(),x.tolist()


@dataclass(frozen=True)
class Certificate:
    answer: int
    bits: int
    radius: int
    visited: int
    lower: tuple[int,...]
    residual: int

    @property
    def upper_rival(self):
        return self.residual+max(v for i,v in enumerate(self.lower) if i!=self.answer)

    @property
    def verified(self):
        a = self.answer
        return (0<=a<8 and len(self.lower)==8 and self.residual>=0 and min(self.lower)>=0
            and sum(self.lower)+self.residual==TOTAL and all(
                self.lower[a]>=v+self.residual+(i<a) for i,v in enumerate(self.lower) if i!=a))


def schedule(mode):
    if mode=="exhaustive":
        return ((16,4),)
    if mode=="exact":
        return ((16,4),)
    if mode=="adaptive":
        return ((4,0),(8,1),(16,4))
    raise ValueError("invalid routing policy")


def certify(weights,layout,operands,mode="adaptive"):
    """Re-evaluable, transparent reference. Inputs are 4x4 integer masses."""
    w,s,x = checked(weights,layout,operands)
    work = 0
    for bits,limit in schedule(mode):
        shift = 16-bits
        q = [[(c>>shift)<<shift for c in row] for row in w]
        top = tuple(max(range(4),key=row.__getitem__) for row in q)
        lower = [0]*8
        for radius in range(limit+1):
            for a in WORLDS:
                if sum(j!=k for j,k in zip(top,a))!=radius:
                    continue
                y = reference(tuple(SYMBOLS[a[k]] for k in s),x)
                lower[y] += q[0][a[0]]*q[1][a[1]]*q[2][a[2]]*q[3][a[3]]
                work += 1
            best = max(range(8),key=lower.__getitem__)
            proof = Certificate(best,bits,radius,work,tuple(lower),TOTAL-sum(lower))
            if proof.verified and (mode!="exhaustive" or radius==4):
                return proof
    raise ArithmeticError("unresolved full-precision result")


def verify(proof,weights,layout,operands,mode="adaptive"):
    """An inequality alone does not bind the lower bounds to the actual inputs."""
    return (isinstance(proof,Certificate) and proof.verified
            and proof==certify(weights,layout,operands,mode))
