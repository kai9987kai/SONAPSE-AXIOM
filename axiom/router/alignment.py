"""Uncertain pairing of two four-item observations by exact finite orbit sums."""
from functools import lru_cache
from itertools import permutations,product
import numpy as np

WORDS = np.asarray(list(product(range(4),repeat=4)),dtype=np.intp)
POWERS = np.array([64,16,4,1])
GROUPS = ("rotation","permutation")
WORDS.flags.writeable = POWERS.flags.writeable = False


@lru_cache(maxsize=2)
def partition(group):
    """Build the action on words and its orbit index once."""
    if group=="rotation":
        perm = [np.roll(np.arange(4),k) for k in range(4)]
    elif group=="permutation":
        perm = list(permutations(range(4)))
    else:
        raise ValueError("unregistered group")
    table = np.stack([WORDS[:,p]@POWERS for p in perm])
    _,orbit,count = np.unique(table.min(0),return_inverse=True,return_counts=True)
    orbit = orbit.ravel()
    if len(count)!=(70 if group=="rotation" else 35):
        raise ArithmeticError("incorrect orbit partition")
    for a in (table,orbit,count):
        a.flags.writeable = False
    return table,orbit,count


def mass(p):
    p = np.asarray(p,dtype=np.float64)
    if (p.ndim!=3 or not 1<=len(p)<=4096 or p.shape[1:]!=(4,4) or not np.isfinite(p).all()
            or (p<0).any() or not np.allclose(p.sum(2),1,atol=1e-8,rtol=0)):
        raise ValueError("expected a batch of four categorical distributions")
    result = p[:,0]
    for i in range(1,4):
        result = (result[:,:,None]*p[:,None,i,:]).reshape(len(p),-1)
    return result


def orbit_mean(weights,group,*,explicit=False):
    """Average over each orbit. The reference loops over every group element."""
    w = np.asarray(weights,dtype=np.float64)
    if (w.ndim!=2 or not 1<=len(w)<=4096 or w.shape[1]!=256 or not np.isfinite(w).all() or (w<0).any()):
        raise ValueError("expected nonnegative weight rows of length 256")
    table,idx,count = partition(group)
    if explicit:
        y = np.zeros_like(w)
        for indices in table:
            y += w[:,indices]
        return y/len(table)
    positions = idx[None,:]+len(count)*np.arange(len(w))[:,None]
    totals = np.bincount(positions.ravel(),weights=w.ravel(),minlength=len(w)*len(count))
    quotient = totals.reshape(len(w),-1)/count
    return quotient[:,idx]


def normalise(w):
    total = w.sum(1,keepdims=True)
    if not np.isfinite(total).all() or (total<=0).any():
        raise ValueError("zero evidence for the declared model")
    return w/total


def combine(voice,visual,prior=(.25,)*4):
    """Return joint distributions and regime probabilities without any link labels.

    Prior order is aligned, rotation, permutation, unrelated. The two input
    modalities are approximated as independent views given the symbol.
    """
    p = np.asarray(prior,dtype=np.float64)
    if p.shape!=(4,) or (p<0).any() or not np.isclose(p.sum(),1,atol=1e-9,rtol=0):
        raise ValueError("invalid alignment prior")
    a,b = mass(voice),mass(visual)
    if a.shape!=b.shape:
        raise ValueError("unmatched modality batches")
    mixed = np.zeros_like(a)
    evidence = []
    result = {"voice":a}
    for k,name in enumerate(("aligned",*GROUPS)):
        raw = a*256*(b if k==0 else orbit_mean(b,name))
        evidence.append(raw.sum(1)*p[k])
        mixed += raw*p[k]
        result[name] = normalise(raw)
    evidence.append(a.sum(1)*p[3])
    result["mixture"] = normalise(mixed+p[3]*a)
    return result,normalise(np.stack(evidence,axis=1))


def marginals(w):
    x = np.asarray(w,dtype=np.float64)
    if (x.ndim!=2 or x.shape[1]!=256 or (x<0).any() or not np.allclose(x.sum(1),1)):
        raise ValueError("invalid world distribution")
    return (x@np.eye(4)[WORDS].reshape(256,16)).reshape(-1,4,4)


def answers(w,table):
    if (w.shape!=np.shape(table) or not np.issubdtype(table.dtype,np.integer)
            or np.min(table)<0 or np.max(table)>7):
        raise ValueError("expected matching answer maps")
    index = table+8*np.arange(len(table))[:,None]
    return np.bincount(index.ravel(),weights=w.ravel(),minlength=8*len(w)).reshape(-1,8)
