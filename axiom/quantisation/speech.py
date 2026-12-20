"""AXS1. One local eight-bin speech recogniser with all input statistics included."""
from pathlib import Path
import json
import struct
import numpy as np
from axiom.auditing import hash_file
from axiom.learning.speech import Voice
from axiom.quantisation import pack

HEADER = struct.Struct("<4sBBBB")
SIZE = 3656
FILES = ("voice.axs","contract.json","manifest.json")


def encode(model):
    parts = [HEADER.pack(b"AXS1",1,model.first,24,8),
             model.mean.astype("<f4").tobytes(), model.std.astype("<f4").tobytes()]
    for w,b in ((model.w1,model.b1),(model.w2,model.b2)):
        scale,q = pack(w,8,"row")
        parts.extend((scale.tobytes(),b.astype("<f4").tobytes(),q.tobytes()))
    return b"".join(parts)


def decode(raw):
    if len(raw)!=SIZE:
        raise ValueError("wrong AXS1 length")
    magic,version,first,hidden,bits = HEADER.unpack_from(raw)
    if (magic,version,hidden,bits)!=(b"AXS1",1,24,8):
        raise ValueError("unsupported speech architecture")
    params = list(np.frombuffer(raw,"<f4",208,8).reshape(2,104))
    offset = 840
    for rows,cols in ((24,104),(4,24)):
        scales,bias = np.frombuffer(raw,"<f4",2*rows,offset).reshape(2,rows)
        q = np.frombuffer(raw,"i1",rows*cols,offset+8*rows).reshape(rows,cols)
        if (np.any(scales<=0) or np.any(scales>100) or not np.isfinite(scales).all() or np.any(q==-128)):
            raise ValueError("invalid AXS1 row")
        params.extend((q*scales[:,None],bias))
        offset += rows*(8+cols)
    return Voice(first,*params)


def contract(first):
    return {"format":"AXS1","digits":list(range(first,first+4)),
            "input":"8 equal-duration temporal means x 13 UCI MFCCs, time-major",
            "normalisation":"per-coordinate FP32 mean and std",
            "operator_order":["add","xor","min","max"],"layers":[104,24,4],
            "parameters":"INT8 with row scales and FP32 biases","nonlinearity":"ReLU, softmax",
            "source":"UCI Spoken Arabic Digit, Bedda and Hammami 2008, doi:10.24432/C52C9Q, CC BY 4.0"}


def manifest(folder):
    return {"schema":"axiom-speech-v1","assets":{n:{"sha256":hash_file(folder/n),
        "bytes":(folder/n).stat().st_size} for n in FILES[:2]}}


def serialized(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"))+"\n").encode()


def export(folder,raw):
    folder = Path(folder)
    model = decode(raw)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"voice.axs").write_bytes(raw)
    (folder/"contract.json").write_bytes(serialized(contract(model.first)))
    (folder/"manifest.json").write_bytes(serialized(manifest(folder)))
    return inspect(folder)


def inspect(folder):
    folder = Path(folder)
    names = {x.name for x in folder.iterdir()}
    if not set(FILES)<=names or names-set(FILES)-{"README.md"}:
        raise ValueError("unexpected speech package contents")
    for name in names:
        p = folder/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size>16384:
            raise ValueError("invalid speech package file")
    model = decode((folder/"voice.axs").read_bytes())
    if ((folder/"contract.json").read_bytes()!=serialized(contract(model.first))
            or (folder/"manifest.json").read_bytes()!=serialized(manifest(folder))):
        raise ValueError("speech package integrity mismatch")
    return {"ok":True,"asset_bytes":sum((folder/n).stat().st_size for n in FILES),
            "trainable_parameters":2620,"normalisation_values":208,"contract":contract(model.first),
            "manifest":manifest(folder)}
