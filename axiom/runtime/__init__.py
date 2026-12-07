"""Reference package export and packed C99 decoder interoperation."""
from pathlib import Path
import ctypes
import json
import os
import subprocess
import sys
import numpy as np
from axiom.auditing import contract, write_manifest
from axiom.quantisation import encode

ROOT = Path(__file__).resolve().parents[2]


def export(folder, decoder, bits=4, scale="row"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "decoder.axm").write_bytes(encode(decoder, bits, scale))
    (folder / "contract.json").write_text(json.dumps(contract(), separators=(",", ":")) + "\n",
                                         encoding="utf-8", newline="\r\n")
    return write_manifest(folder)


def build_native(cc, output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / "native" / "c99" / "axiom.c"
    env = os.environ.copy()
    if Path(cc).is_file():
        env["PATH"] = str(Path(cc).resolve().parent) + os.pathsep + env.get("PATH", "")
    subprocess.run([str(cc), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared",
                    str(source), "-o", str(output)], check=True, env=env)
    return output


def native_name():
    return "axiom.dll" if sys.platform == "win32" else "libaxiom.so"


class Native:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(Path(path).resolve()))
        self.lib.axiom_reference.argtypes = [ctypes.c_int] * 3
        self.lib.axiom_reference.restype = ctypes.c_int
        self.lib.axiom_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.axiom_decode.restype = ctypes.c_int

    def scores(self, package, sensors):
        raw = np.frombuffer(package, dtype=np.uint8)
        outputs = np.empty((len(sensors), 4), dtype=np.float32)
        for x, y in zip(np.asarray(sensors, dtype=np.float32, order="C"), outputs):
            if x.shape != (16,):
                raise ValueError("native sensor width mismatch")
            if self.lib.axiom_decode(raw.ctypes.data, raw.nbytes, x.ctypes.data, y.ctypes.data):
                raise ValueError("C99 rejected AXM package or observation")
        return outputs
