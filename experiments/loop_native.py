"""Build and compare the optional C99 reference without loading saved executables."""
import ctypes as ct
from hashlib import sha256
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import sleep

from axiom.runtime import ROOT
from environments.loop import ARMS

U8, U16, U = ct.c_uint8, ct.c_uint16, ct.c_uint
P8, P16 = ct.POINTER(U8), ct.POINTER(U16)


class Native:
    def __init__(self, file, build):
        self.build = build
        self.module = ct.CDLL(str(file))
        self.update = self.module.ax_loop_update
        self.update.argtypes, self.update.restype = [U], U
        self.batch = self.module.ax_loop_batch
        self.batch.argtypes, self.batch.restype = [P16, U, U], ct.c_uint64
        self.run = self.module.ax_loop_run
        self.run.argtypes = [U, U, U, P8, P16, U, P16, P8, P16]
        self.run.restype = ct.c_int

    @staticmethod
    def setup(env, word):
        def index(bit):
            return bit.bit_length()-1

        points = (env.start, *(env.stations[int(k)] for k in word), env.depot)
        if len(points) != 6 or not 5 <= env.side <= 20 or not 1 <= env.limit <= env.side*50:
            raise ValueError("unsupported layout")
        length = len(env.track)
        walls = (U8 * (env.side**2))()
        remaining = env.walls
        while remaining:
            item = remaining & -remaining
            walls[index(item)] = 1
            remaining ^= item
        return (env.side, env.limit, walls, (U16 * 6)(*map(index, points)), length,
                (U16 * length)(*map(index, env.track)))

    def episode(self, args, arm):
        n, limit, walls, stops, period, track = args
        tape, result = (U8 * limit)(), (U16 * 6)()
        rc = self.run(n, limit, ARMS.index(arm), walls, stops, period, track, tape, result)
        if rc != 0:
            raise ArithmeticError("native run failed", rc)
        return tuple(result), bytes(tape[:result[1]])


def _invoke(worker, args, path, build):
    worker(*args, lib=Native(path, build))


def run_native(worker, args=(), *, cc="gcc", timeout=7200):
    """Load our fresh build only in a child, then clean up after the OS releases it."""
    compiler = Path(shutil.which(cc) or cc).resolve(strict=True)
    env = dict(os.environ)
    env["PATH"] = str(compiler.parent) + os.pathsep + env.get("PATH", "")
    code = ROOT/"native/c99/loop.c"
    flags = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared"]
    flags.extend(["-Wl,--no-insert-timestamp", "-s"] if os.name == "nt" else ["-fPIC"])
    version = subprocess.check_output([compiler, "--version"], text=True, env=env, timeout=30).splitlines()[0]
    with TemporaryDirectory(prefix="axiom-loop-") as scratch:
        target = Path(scratch)/("loop.dll" if os.name == "nt" else "loop.so")
        subprocess.run([compiler, *flags, code, "-o", target], check=True, cwd=scratch, env=env, timeout=120)
        build = {"compiler": version, "flags": flags, "bytes": target.stat().st_size,
                 "sha256": sha256(target.read_bytes()).hexdigest()}
        child = get_context("spawn").Process(target=_invoke, args=(worker, args, target, build))
        child.start()
        try:
            child.join(timeout)
            if child.exitcode is None:
                raise TimeoutError("native planner worker exceeded time budget")
            if child.exitcode:
                raise RuntimeError(f"native worker exited with {child.exitcode}")
        finally:
            if child.is_alive():
                child.terminate()
                child.join()
            child.close()
            for attempt in range(12):
                try:
                    target.unlink()
                    break
                except PermissionError:
                    if attempt == 11:
                        raise
                    # Windows can hold the mapped image briefly after child exit.
                    sleep(.1*(attempt+1))
