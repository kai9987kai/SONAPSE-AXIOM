"""Speech-first native execution with an auditable record of optical reads."""
import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np

from axiom.runtime import ROOT
from axiom.quantisation import speech, glyph

MODES = ("full", "five", "refined")
NATIVE = ["native/c99/"+name+".c" for name in ("skip", "orbits", "voice", "glyph")]


def build(cc, output):
    lib = Path(output).resolve()/("acquire.dll" if os.name == "nt" else "acquire.so")
    env = os.environ.copy()
    if Path(cc).is_file():
        cc = str(Path(cc).resolve())
        env["PATH"] = str(Path(cc).parent)+os.pathsep+env.get("PATH", "")
    if lib.exists():
        raise FileExistsError("use a new build directory")
    flags = ["-O3","-std=c99","-ffp-contract=off","-Wall","-Wextra","-Werror","-fPIC","-shared"]
    if os.name == "nt":
        flags.append("-Wl,--no-insert-timestamp")
    subprocess.run([cc,*flags,*(str(ROOT/p) for p in NATIVE),"-o",str(lib),"-lm"],
                   env=env,check=True,timeout=150)
    return lib


def _batch(voice):
    v = np.require(voice,dtype=np.float64,requirements=["C","ALIGNED"])
    if v.ndim != 3 or not 1 <= len(v) <= 8192 or v.shape[1:] != (4,4):
        raise ValueError("expected four speech probabilities per position")
    return v


class NativeAcquisition:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path))
        p, i, z = ct.c_void_p, ct.c_int, ct.c_size_t
        self.run = self.lib.axiom_acquire
        self.run.argtypes = [i, i, p, p, p, p, z, p, p, z, p, p]
        self.run.restype = i
        self.test = self.lib.axiom_margins
        self.test.argtypes = [i, p, p]
        self.test.restype = i

    def margins(self, voice):
        p = _batch(voice)
        out = np.empty((len(p),2))
        if self.test(len(p), p.ctypes.data, out.ctypes.data):
            raise ValueError("invalid speech probabilities")
        return out

    def configure(self, voice_model, optical_model, layout):
        return Runner(self, voice_model, optical_model, layout)


class Runner:
    def __init__(self, lib, voice_model, optical_model, layout):
        self.lib = lib
        self.a = bytes(voice_model)
        self.b = bytes(optical_model)
        speech.decode(self.a)
        glyph.decode(self.b)
        mapping = np.asarray(layout)
        if (self.b[6] != 8 or mapping.shape != (8,) or not np.issubdtype(mapping.dtype,np.integer)
                or mapping.min()<0 or mapping.max()>3):
            raise ValueError("invalid model or expression layout")
        self.layout = np.ascontiguousarray(mapping,dtype="u1")

    def __call__(self, mode, x, images, *, voice=None, features=None):
        n = len(x)
        operands = np.ascontiguousarray(x)
        image = np.ascontiguousarray(images)
        if (mode not in MODES or (features is None)==(voice is None) or not 1 <= n <= 8192
                or operands.shape != (n,9) or operands.dtype != np.uint8
                or image.shape != (n,4,64) or image.dtype != np.uint8):
            raise ValueError("invalid sensor batch")
        inputs = None
        if features is None:
            v = _batch(voice)
            if len(v)!=n:
                raise ValueError("inconsistent batch")
            inputs = (v.ctypes.data,None,0,None)
        else:
            f = np.require(features,dtype=np.float32,requirements=["C","ALIGNED"])
            if f.shape != (n,4,104):
                raise ValueError("expected four utterances per computation")
            inputs = (None,self.a,len(self.a),f.ctypes.data)
        out = np.empty((n,2),dtype="u1")
        if self.lib.run(n,MODES.index(mode),self.layout.ctypes.data,operands.ctypes.data,
                        *inputs,self.b,len(self.b),image.ctypes.data,out.ctypes.data):
            raise ValueError("native validation failure")
        return out
