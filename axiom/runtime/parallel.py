"""Full precision C99 shared-operator inference, with optional majority shortcut."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import numpy as np
from axiom.runtime import ROOT

POLICIES = ("scalar","lookup","parallel","fast_lookup","fast_parallel")


def build(cc,folder):
    env = os.environ.copy()
    if Path(cc).is_file():
        env["PATH"] = str(Path(cc).resolve().parent)+os.pathsep+env.get("PATH","")
    lib = Path(folder).resolve()/("parallel.dll" if os.name=="nt" else "parallel.so")
    if lib.exists():
        raise FileExistsError("use a fresh build directory")
    subprocess.run([cc,"-O3","-std=c99","-ffp-contract=off","-Wall","-Wextra","-Werror",
                    "-fPIC","-shared",str(ROOT/"native/c99/parallel.c"),"-o",str(lib)],
                   env=env,check=True,timeout=120)
    return lib


class Parallel:
    def __init__(self,path):
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.run = self.lib.axiom_parallel
        self.run.argtypes = [ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.run.restype = ct.c_int
        self.premises = self.lib.axiom_step_check()
        if self.premises!=65536:
            raise ArithmeticError("C99 bit-plane operations disagree")

    def __call__(self,probabilities,layout,operands,mode):
        p = np.require(probabilities,dtype=np.float64,requirements=["C","ALIGNED"])
        x,s = np.asarray(operands),np.asarray(layout)
        if (mode not in POLICIES or p.ndim!=3 or p.shape[1:]!=(4,4) or not 1<=len(p)<=8192
                or s.shape!=(8,) or not np.issubdtype(s.dtype,np.integer) or s.min()<0 or s.max()>3
                or x.shape!=(len(p),9) or x.dtype!=np.uint8):
            raise ValueError("invalid parallel inference inputs")
        shape = (len(x),2)
        x,s = np.ascontiguousarray(x),np.ascontiguousarray(s,dtype="u1")
        actions,bounds = np.empty(shape,"u1"),np.empty(shape,"f8")
        if self.run(len(x),p.ctypes.data,s.ctypes.data,x.ctypes.data,POLICIES.index(mode),
                    actions.ctypes.data,bounds.ctypes.data):
            raise ValueError("native input validation failed")
        return actions,bounds
