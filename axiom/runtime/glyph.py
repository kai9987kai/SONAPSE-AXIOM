"""Small, checked C99 interop surface. Build the current local source explicitly."""
from pathlib import Path
import ctypes as ct
import os
import subprocess
import numpy as np
from axiom.runtime import ROOT
from axiom.learning.glyph import validate_images


def compile_native(cc, output, *, cli=False):
    path = Path(output).resolve()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / "native" / "c99"
    env = os.environ.copy()
    if Path(cc).is_file():
        env["PATH"] = str(Path(cc).resolve().parent) + os.pathsep + env.get("PATH", "")
    flags = ["-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
    sources = [str(source / "glyph.c")]
    if cli:
        sources.append(str(source / "glyph_cli.c"))
    else:
        flags += ["-shared", "-fPIC"]
    subprocess.run([str(cc), *flags, *sources, "-o", str(path), "-lm"], check=True, env=env, timeout=90)
    return path


class NativeGlyph:
    def __init__(self, path):
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.lib.axg_decode.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p]
        self.lib.axg_decode.restype = ct.c_int
        self.lib.axg_run.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_int,
                                     ct.c_int, ct.c_int, ct.c_void_p]
        self.lib.axg_run.restype = ct.c_int

    def logits(self, raw, images):
        validate_images(images)
        if np.ndim(images) != 2:
            raise ValueError("expected a batch of glyphs")
        images = np.ascontiguousarray(images, dtype=np.uint8)
        package = np.frombuffer(raw, dtype=np.uint8)
        y = np.empty((len(images), 4), dtype=np.float32)
        for x, out in zip(images, y):
            if self.lib.axg_decode(package.ctypes.data, package.size, x.ctypes.data, out.ctypes.data):
                raise ValueError("C99 rejected AXG1 input")
        return y

    def run(self, raw, images, operands, *, hard=False):
        validate_images(images)
        x = np.asarray(operands)
        if (np.ndim(images) != 3 or not 1 <= len(images) <= 65536 or not 1 <= np.shape(images)[1] <= 8
                or x.shape != (len(images), np.shape(images)[1]+1) or not np.issubdtype(x.dtype, np.integer)
                or np.any(x<0) or np.any(x>7) or type(hard) is not bool):
            raise ValueError("invalid AXG1 program inputs")
        images = np.ascontiguousarray(images, dtype=np.uint8)
        operands = np.ascontiguousarray(x, dtype=np.uint8)
        package = np.frombuffer(raw, dtype=np.uint8)
        y = np.empty((len(images), 8), dtype=np.float64)
        if self.lib.axg_run(package.ctypes.data, package.size, images.ctypes.data, operands.ctypes.data,
                            images.shape[1], len(images), int(hard), y.ctypes.data):
            raise ValueError("C99 rejected AXG1 program")
        return y
