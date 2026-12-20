"""AXK1 packed kernel machines. Each file contains the complete support vectors."""
from hashlib import sha256
from pathlib import Path
import struct
import json
import numpy as np

from axiom.learning.pen import Pen, MAX_SUPPORT

HEADER = struct.Struct("<4sBBH")


def encode(model):
    scale = np.abs(model.weights).max(0)/127
    scale = np.where(scale==0,1.,scale).astype("<f4")
    if (scale<1e-20).any() or (scale>2).any():
        raise ValueError("out-of-range coefficient scale")
    coeff = np.rint(model.weights/scale).clip(-127,127).astype("i1")
    return (HEADER.pack(b"AXK1",1,model.first,len(model.centers))+model.centers.tobytes()
            +scale.tobytes()+coeff.tobytes())


def decode(raw):
    if len(raw)<HEADER.size:
        raise ValueError("incomplete header")
    magic,version,first,n = HEADER.unpack_from(raw)
    if (magic!=b"AXK1" or version!=1 or first not in (0,6) or not 1<=n<=MAX_SUPPORT
            or len(raw)!=24+n*20):
        raise ValueError("invalid AXK1 header or length")
    centers = np.frombuffer(raw,"u1",n*16,8).copy().reshape(n,16)
    scales = np.frombuffer(raw,"<f4",4,8+n*16).astype(np.float64)
    coeff = np.frombuffer(raw,"i1",n*4,24+n*16).reshape(n,4)
    if (not np.isfinite(scales).all() or np.any(scales<1e-20) or np.any(scales>2)
            or np.any(coeff==-128)):
        raise ValueError("invalid AXK1 weights")
    return Pen(centers,coeff*scales,first)


def serialized(data):
    return (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()


def assets(raw):
    model = decode(raw)
    contract = {"format":"AXK1","digits":list(range(model.first,model.first+4)),
                "input":"8 successive integer (x,y) in 0..100, y increases upwards",
                "kernel":"exp(-sum((x-support)^2)/20000)", "support":len(model.centers),
                "coefficients":"INT8 with four FP32 column scales",
                "output":"argmax of four scores, first index breaks ties, add first digit",
                "source":"PenDigits, Alpaydin & Alimoglu (1996), doi:10.24432/C5MG6K, CC BY 4.0, selected rows"}
    parts = {"pen.axk":raw, "contract.json":serialized(contract)}
    parts["manifest.json"] = serialized({"schema":"axiom-pen-v1","assets":{
        name:{"bytes":len(b),"sha256":sha256(b).hexdigest()} for name,b in parts.items()}})
    return parts


def inspect(folder):
    folder = Path(folder)
    actual = {p.name for p in folder.iterdir()}
    required = {"pen.axk","contract.json","manifest.json"}
    if not required<=actual or actual-required-{"README.md"}:
        raise ValueError("unexpected kernel package contents")
    for name in actual:
        p = folder/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size>16384:
            raise ValueError("invalid kernel package file")
    parts = assets((folder/"pen.axk").read_bytes())
    if any((folder/k).read_bytes()!=data for k,data in parts.items()):
        raise ValueError("kernel package integrity mismatch")
    return {"ok":True,"asset_bytes":sum(map(len,parts.values())),
            "manifest":json.loads(parts["manifest.json"]),"contract":json.loads(parts["contract.json"])}


def export(folder, raw):
    parts = assets(raw)
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    for k,data in parts.items():
        (folder/k).write_bytes(data)
    return inspect(folder)
