"""Build and invoke the bounded C99 decision kernel on contiguous arrays."""
import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np
from axiom.runtime import ROOT

MODES = ("adaptive","exact","exhaustive")


def build(cc,folder):
    env = os.environ.copy()
    if Path(cc).is_file():
        env["PATH"] = str(Path(cc).resolve().parent)+os.pathsep+env.get("PATH","")
    target = Path(folder).resolve()/("certified.dll" if os.name=="nt" else "certified.so")
    if target.exists():
        raise FileExistsError("use a new native build directory")
    subprocess.run([cc,"-std=c99","-O3","-ffp-contract=off","-Wall","-Wextra","-Werror",
        "-fPIC","-shared",str(ROOT/"native/c99/certified.c"),"-o",str(target)],check=True,timeout=120,env=env)
    return target


class NativeCertificates:
    def __init__(self,path):
        self.library = ct.CDLL(str(Path(path).resolve()))
        self.run = self.library.axiom_certify
        self.run.argtypes = [ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.run.restype = ct.c_int

    def __call__(self,weights,layout,operands,mode="adaptive"):
        weights,x,s = map(np.asarray,(weights,operands,layout))
        if (mode not in MODES or weights.ndim!=3 or weights.dtype!=np.uint16
                or not 1<=len(weights)<=8192 or weights.shape[1:]!=(4,4)
                or x.shape!=(len(weights),9) or x.dtype!=np.uint8 or s.shape!=(8,)
                or not np.issubdtype(s.dtype,np.integer) or s.min()<0 or s.max()>3):
            raise ValueError("invalid native program contract")
        w = np.require(weights,dtype=np.uint16,requirements=["C","ALIGNED"])
        x = np.ascontiguousarray(x)
        s = np.ascontiguousarray(s,dtype="u1")
        out = np.empty((len(x),4),dtype="u2")
        bounds = np.empty((len(x),3),dtype="u8")
        if self.run(len(w),w.ctypes.data,s.ctypes.data,x.ctypes.data,MODES.index(mode),
                    out.ctypes.data,bounds.ctypes.data):
            raise ValueError("rejected native program inputs")
        return out,bounds
