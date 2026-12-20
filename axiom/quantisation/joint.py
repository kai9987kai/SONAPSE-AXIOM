"""AXJ1. A complete paired speech and optical model in a single versioned file."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import struct

import numpy as np

from axiom.compiler import SYMBOLS, reference
from axiom.learning.glyph import Glyph
from axiom.learning.speech import Voice
from axiom.quantisation import glyph, speech
from axiom.router.alignment import answers, combine, WORDS

HEADER = struct.Struct("<4sBBBBHH36B")
DIGEST = 32
LAYOUT = (0,1,2,3)*2
SIZE = 4992
GUARD = 1e-8


def header(first, bits):
    if first not in (0,6) or bits not in (2,4,8):
        raise ValueError("unrecognised AXJ1 profile")
    return HEADER.pack(b"AXJ1",1,1,1,first,speech.SIZE,glyph.size(bits),
        *range(first,first+4),0,1,2,3,*LAYOUT,1,1,1,1,1,100,3,8,13,24,
        8,8,16,16,8,bits,4,4,1,8)


def encode(voice, visual):
    """Caller must match the visual digit contract. AXG1 itself encodes only operation indices."""
    first = speech.decode(voice).first
    glyph.decode(visual)
    body = header(first,visual[6])+voice+visual
    return body+sha256(body).digest()


def sections(raw):
    if type(raw) is not bytes or not 48 <= len(raw) <= SIZE:
        raise ValueError("unsupported AXJ1 file")
    h = HEADER.unpack_from(raw)
    if raw[:48]!=header(h[4], raw[43]):
        raise ValueError("unknown AXJ1 metadata")
    if len(raw)!=48+h[5]+h[6]+DIGEST or sha256(raw[:-DIGEST]).digest()!=raw[-DIGEST:]:
        raise ValueError("AXJ1 checksum or length mismatch")
    a = raw[48:48+h[5]]
    b = raw[48+h[5]:-DIGEST]
    model = speech.decode(a)
    glyph.decode(b)
    if model.first != h[4] or b[6] != raw[43]:
        raise ValueError("section contracts disagree with AXJ1")
    return a, b


def inspect(path):
    p = Path(path)
    if p.is_dir():
        names = {f.name for f in p.iterdir()}
        if "model.axj" not in names or names-{"model.axj","README.md"}:
            raise ValueError("unregistered joint package asset")
        p = p/"model.axj"
    if p.is_symlink() or not p.is_file() or p.stat().st_size>SIZE:
        raise ValueError("invalid joint model file")
    raw = p.read_bytes()
    a, b = sections(raw)
    return {"ok":True,"format":"AXJ1","asset_bytes":len(raw),"parameters":3728,"statistics":208,
            "digits":list(range(a[5],a[5]+4)), "operations":list(SYMBOLS),"layout":list(LAYOUT),
            "precision":[8,b[6]],"sha256":sha256(raw).hexdigest(),"section_sha256":{
                "voice":sha256(a).hexdigest(),"visual":sha256(b).hexdigest()},
            "cost":{"contract":HEADER.size,"voice":len(a),"visual":len(b),"digest":DIGEST}}


def program_table(operands):
    x = np.asarray(operands)
    if (x.ndim!=2 or x.shape[1]!=9 or not 1<=len(x)<=4096 or not np.issubdtype(x.dtype,np.integer)
            or x.min()<0 or x.max()>7):
        raise ValueError("expected batches of nine three-bit integers")
    state = np.broadcast_to(x[:,:1],(len(x),256))
    for k, v in enumerate(LAYOUT):
        right = x[:,k+1,None]
        state = np.choose(WORDS[:,v], ((state+right)%8, state^right,
                          np.minimum(state,right),np.maximum(state,right)))
    return state.astype("u1")


def speech_bound(voice):
    a = np.asarray(voice,dtype=np.float64)
    if (a.shape!=(4,4) or (a<0).any() or not np.isfinite(a).all()
            or not np.allclose(a.sum(1),1,rtol=0,atol=1e-12)):
        raise ValueError("invalid speech scores")
    ordered = np.sort(a,axis=1)
    p = np.prod(ordered[:,3])
    smoothed = .99*ordered+.0025
    ratios = np.sort(smoothed[:,2]/smoothed[:,3])[::-1]
    maxima = np.prod(smoothed[:,3])*np.cumprod(np.r_[1.,ratios])
    d = np.arange(5)
    differences = 2*p*(.9925**(4-d))*(.0025**d)-maxima
    return float(2*p-1+768*differences.min())


@dataclass(frozen=True)
class Joint:
    speech_model: Voice
    visual_model: Glyph

    def predict(self, operands, features, images):
        """images() is only invoked on the expensive branch. Returns a decision and its trace."""
        x, v = np.asarray(operands), np.asarray(features)
        if (x.shape!=(9,) or not np.issubdtype(x.dtype,np.integer) or x.min()<0 or x.max()>7
                or v.shape!=(4,104)):
            raise ValueError("expected nine operands and four 104-value speech features")
        a = .99*self.speech_model.probabilities(v)+.0025
        margin = speech_bound(a)
        if margin>GUARD:
            word = a.argmax(1)
            y = reference(tuple(SYMBOLS[word[j]] for j in LAYOUT),x.tolist())
            return {"answer":y,"images":0,"route":"five","bound":margin,"word":word.tolist()}
        pixels = np.asarray(images())
        if pixels.shape!=(4,64):
            raise ValueError("expected four 64-value images")
        b = .99*self.visual_model.probabilities(pixels)+.0025
        joint,regime = combine(a[None],b[None])
        scores = answers(joint["mixture"],program_table(x[None]))[0]
        return {"answer":int(scores.argmax()),"images":4,"route":"full","bound":margin,
                "regimes":regime[0].tolist(),"probabilities":scores.tolist()}


def decode(raw):
    a, b = sections(raw)
    return Joint(speech.decode(a), glyph.decode(b))
