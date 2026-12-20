"""Hashed, deduplicated UCI speech features. No label hints in model inputs."""
from functools import lru_cache
from pathlib import Path
import numpy as np

from axiom.auditing import hash_file
from axiom.compiler import SYMBOLS, reference
from datasets.handwriting import digest

DATA = Path(__file__).parent/"speech/speech-8.npz"
SHA256 = "d0aa05e8bd71a9f3f194d84ade024caebb4f76e09a72872240d4f0a1fd092cd9"


@lru_cache(maxsize=1)
def original():
    if hash_file(DATA)!=SHA256:
        raise ValueError("unregistered speech archive")
    parts = []
    with np.load(DATA,allow_pickle=False) as data:
        for name,n,unique in (("Train",6600,6518),("Test",2200,2175)):
            x = data[name]
            if (x.shape!=(n,8,13) or x.dtype!=np.dtype("<f4") or not np.isfinite(x).all()
                    or np.abs(x).max()>32):
                raise ValueError("invalid speech features")
            y = np.arange(n)//(n//10)
            _,ids,reverse = np.unique(x,axis=0,return_index=True,return_inverse=True)
            if len(ids)!=unique or not np.array_equal(y[ids][reverse.ravel()],y):
                raise ValueError("invalid speech deduplication")
            ids.sort()
            rows = x[ids].reshape(-1,104)
            labels = y[ids]
            rows.flags.writeable = labels.flags.writeable = ids.flags.writeable = False
            parts.append((rows,labels,ids))
    if set(map(bytes,parts[0][0])) & set(map(bytes,parts[1][0])):
        raise ValueError("speech split overlap")
    return tuple(parts)


@lru_cache(maxsize=4)
def corpus(first,train):
    if type(first) is not int or first not in (0,6) or type(train) is not bool:
        raise ValueError("invalid speech split")
    x,y,ids = original()[0 if train else 1]
    keep = (y>=first)&(y<first+4)
    selected = (x[keep],y[keep]-first,ids[keep])
    for a in selected:
        a.flags.writeable = False
    return selected


def summary(first):
    info = {"archive_sha256":SHA256}
    for name in ("train","test"):
        x,y,ids = corpus(first,name=="train")
        info[name] = {"count":len(x),"by_label":np.bincount(y,minlength=4).tolist(),
                      "sha256":digest(x,y.astype("u1"),ids.astype("<i4"))}
    return info


def pool(first,seed,config):
    x,y,ids = corpus(first,True)
    rng = np.random.default_rng([config["support_offset"],seed,*range(first,first+4)])
    order = rng.permutation(len(x))[:config["pool"]]
    return x[order],y[order],ids[order]


def oracle(labels):
    truth = np.array(labels,copy=True)
    if (truth.ndim!=1 or not len(truth) or not np.issubdtype(truth.dtype,np.integer)
            or truth.min()<0 or truth.max()>3):
        raise ValueError("invalid operator collection")

    def answer(i,j,q,width):
        if not 0<=i<len(truth) or not 0<=j<len(truth):
            raise ValueError("operator outside support")
        return reference((SYMBOLS[truth[i]],SYMBOLS[truth[j]]),q,width)
    return answer
