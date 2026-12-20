"""Pinned, reversed PenDigits split for the terminal annotation experiment."""
from functools import lru_cache
import gzip
from hashlib import sha256
import io
import numpy as np

from axiom.compiler import SYMBOLS, reference
from datasets.external import BASE, SOURCES
from datasets.handwriting import digest

SUPPORT = SOURCES["pendigits"]
SCORING = ("pendigits.tra.gz", 502098, "e2b9eb9f0d0467e2b64a4816a3420edf2b8043447576f4b84337aba44a9f97d3")
ALPHABETS = ((0,1,2,3),(6,7,8,9))


@lru_cache(maxsize=2)
def read_rows(scoring):
    (file, size, expected), count = (SCORING,7494) if scoring else (SUPPORT,3498)
    with gzip.open(BASE/file,"rb") as inp:
        raw = inp.read(size+1)
    if len(raw) != size or sha256(raw).hexdigest() != expected:
        raise ValueError("unregistered coordinate data")
    rows = np.loadtxt(io.BytesIO(raw),delimiter=",",dtype=np.int32)
    if (rows.shape != (count,17) or rows.min()<0 or rows.max()>100
            or set(rows[:,-1]) != set(range(10))):
        raise ValueError("invalid trajectory rows")
    rows = rows.astype("u1")
    rows.flags.writeable = False
    return rows


@lru_cache(maxsize=2)
def split(alphabet):
    if alphabet not in ALPHABETS:
        raise ValueError("use a registered PenDigits alphabet")
    pool, test = read_rows(False), read_rows(True)
    test_keys = set(map(bytes,test[:,:16]))
    summary = {"support_source":SUPPORT[2],"evaluation_source":SCORING[2],
               "raw_overlap_all_digits":len(test_keys & set(map(bytes,pool[:,:16])))}
    portions = []
    for name,data in (("support",pool),("evaluation",test)):
        rows = np.flatnonzero(np.isin(data[:,16],alphabet))
        _,first = np.unique(data[rows,:16],axis=0,return_index=True)
        ids = rows[np.sort(first)]
        if name == "support":
            ids = ids[[bytes(data[r,:16]) not in test_keys for r in ids]]
        x = data[ids,:16]
        labels = data[ids,16]-alphabet[0]
        for a in (x,labels,ids):
            a.flags.writeable = False
        summary[name] = {"n":len(ids),"duplicates_removed":len(rows)-len(first),
                         "cross_removed":len(first)-len(ids),"counts":np.bincount(labels,minlength=4).tolist(),
                         "sha256":digest(x,labels,ids.astype("<i4"))}
        portions.append((x,labels,ids))
    if len(portions[0][0])<256 or not len(portions[1][0]):
        raise ValueError("insufficient observations after filtering")
    return (*portions,summary)


def shuffled(alphabet, seed, offset):
    abc = tuple(alphabet)
    (coords,labels,ids),_,_ = split(abc)
    order = np.random.default_rng([offset,seed,*abc]).permutation(len(ids))
    return coords[order],labels[order],ids[order]


def simulator(labels):
    """Expose only the terminal answer. The learner never receives this array."""
    truth = np.asarray(labels)
    if (truth.ndim != 1 or not np.issubdtype(truth.dtype,np.integer)
            or not len(truth) or truth.min() < 0 or truth.max()>3):
        raise ValueError("invalid support labels")

    def answer(i,j,q):
        if not (0 <= i < len(truth) and 0 <= j < len(truth)):
            raise IndexError("item outside the support set")
        return reference((SYMBOLS[truth[i]],SYMBOLS[truth[j]]),q)
    return answer
