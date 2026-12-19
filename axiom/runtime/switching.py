"""Optional C99 backend for the same finite persistence filter."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import numpy as np
from axiom.router.switching import _checked, FilterResult, DEFAULT_RATES
from axiom.runtime import ROOT


def build(cc, destination):
    target = Path(destination).resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    env = os.environ.copy()
    if Path(cc).is_file():
        env["PATH"] = str(Path(cc).resolve().parent) + os.pathsep + env.get("PATH", "")
    subprocess.run([str(cc), "-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", str(ROOT/"native/c99/switch.c"), "-o", str(target), "-lm"],
                   check=True, env=env, timeout=60)
    return target


class NativeSwitch:
    def __init__(self, path):
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.lib.axiom_switch.argtypes = [ct.c_int]*3 + [ct.c_double] + [ct.c_void_p]*6
        self.lib.axiom_switch.restype = ct.c_int

    def __call__(self, evidence, rates=DEFAULT_RATES, share=.01, prior=None):
        e, h, state = _checked(evidence, rates, share, prior)
        n, k = e.shape
        weights, modes, logz = np.empty_like(e), np.empty((n, len(h))), np.empty(n)
        pointers = [arr.ctypes.data for arr in (h, e, state, weights, modes, logz)]
        result = self.lib.axiom_switch(n, len(h), k, share, *pointers)
        if result:
            raise ValueError(f"invalid switch kernel input ({result})")
        return FilterResult(state, weights, modes, logz)
