"""Convert a local unmodified UCI Spoken Arabic Digit ZIP to eight temporal bins."""
import argparse
import hashlib
from pathlib import Path
import zipfile
import numpy as np

from axiom.auditing import hash_file
from experiments.evidence import write

DIGEST = "3c8c83404289c49631605421830872be337d92d887e61798385aacbe9423010d"
SOURCES = {"Train":(28343795,"cecd3ee9951658e5391f0342e9b6467ba7c0e7ecff5c9012b9c1ed9f81b97bc6",6600),
           "Test":(9371474,"de40eac66ce18fca8924bad592002ee7ef646fc84d48b065ce21ac9f88946922",2200)}


def pool(x):
    """Piecewise-constant temporal area pooling with integer overlap weights."""
    n = len(x)
    if not 1<=n<=128 or x.shape!=(n,13) or not np.isfinite(x).all():
        raise ValueError("invalid utterance")
    left = 8*np.arange(n)
    start = n*np.arange(8)[:,None]
    w = np.maximum(0,np.minimum(start+n,left+8)-np.maximum(start,left))
    return (np.einsum("ij,jk->ik",w,x,optimize=False)/n).astype("<f4")


def convert(raw,n):
    # Blank rows precede each utterance, including the first. Do not discard
    # the last block just because the source ends without a blank separator.
    rows,lengths = [],[]
    live = 0
    for line in raw.splitlines():
        if line.strip():
            if len(line.split())!=13:
                raise ValueError("bad feature width")
            rows.append(line)
            live += 1
        elif live:
            lengths.append(live)
            live = 0
    if live:
        lengths.append(live)
    if len(lengths)!=n:
        raise ValueError("unexpected utterance count")
    x = np.fromstring(b" ".join(rows).decode("ascii"),dtype=np.float64,sep=" ").reshape(len(rows),13)
    offsets = np.cumsum([0,*lengths])
    out = np.stack([pool(x[i:j]) for i,j in zip(offsets[:-1],offsets[1:])])
    return out,np.asarray(lengths,dtype="u1")


def prepare(source,output,check=False):
    if source.stat().st_size!=14646679 or hash_file(source)!=DIGEST:
        raise ValueError("unexpected UCI source archive")
    meta = {"archive_sha256":DIGEST,"schema":"axiom-speech-8-v1","parts":{}}
    data = {}
    with zipfile.ZipFile(source) as z:
        for key,(size,h,n) in SOURCES.items():
            with z.open(key+"_Arabic_Digit.txt") as stream:
                raw = stream.read(size+1)
            if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=h:
                raise ValueError("wrong UCI member")
            x,t = convert(raw,n)
            data[key],data[key+"_lengths"] = x,t
            meta["parts"][key] = {"sha256":h,"utterances":n,"frames":int(t.sum()),
                   "min_length":int(t.min()),"max_length":int(t.max()),
                   "pooled_sha256":hashlib.sha256(x.tobytes()).hexdigest(),
                   "unique_pooled":len(set(map(bytes,x)))}
    overlap = set(map(bytes,data["Train"])) & set(map(bytes,data["Test"]))
    if overlap:
        raise ValueError("overlapping pooled records")
    meta["exact_cross_split_matches"] = len(overlap)
    archive = output/"speech-8.npz"
    if check:
        with np.load(archive,allow_pickle=False) as saved:
            if set(saved.files)!=set(data) or any(not np.array_equal(v,saved[k]) for k,v in data.items()):
                raise ValueError("speech transformation mismatch")
    else:
        output.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(archive,**data)
    meta["data_sha256"] = hash_file(archive)
    meta["bytes"] = archive.stat().st_size
    if check:
        import json
        if json.loads((output/"provenance.json").read_bytes())!=meta:
            raise ValueError("metadata mismatch")
    else:
        write(output/"provenance.json",meta)
    print(meta)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    prepare(a.source,a.output,a.check)
