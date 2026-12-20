"""C99 checker for all contact rules with a host-only build in an isolated process."""
from ctypes import c_int
from hashlib import sha256
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import sleep

from axiom.runtime import ROOT
from environments.contact import ARMS
from experiments.loop_native import Native, U8, U16, P8, U


class Host(Native):
    def __init__(self, file, build):
        super().__init__(file, build)
        self.contact = self.module.ax_contact_update
        self.contact.argtypes = [U, U, P8, U, U, U]
        self.contact.restype = c_int
        self.simulate = self.module.ax_contact_run
        self.simulate.argtypes = self.run.argtypes
        self.simulate.restype = c_int

    def mission(self, args, arm):
        side, limit, walls, stops, period, track = args
        tape, info = (U8*limit)(), (U16*8)()
        rc = self.simulate(side, limit, ARMS.index(arm), walls, stops, period, track, tape, info)
        if rc:
            raise ArithmeticError("C99 contact simulation failure", rc)
        return tuple(info), bytes(tape[:info[1]])

    def update_bytes(self, arm, side, state, symbol, reset):
        data = (U8*len(state))(*state)
        rc = self.contact(ARMS.index(arm), side, data, len(state), 255 if symbol is None else symbol, reset)
        if rc < 0:
            raise ValueError("invalid C99 contact transition")
        if bool(rc) != (data[0] == 255):
            raise ArithmeticError("inconsistent contact signal")
        return bytes(data)


def invoke(worker, args, file, metadata):
    worker(*args, host=Host(file, metadata))


def native(worker, args=(), cc="gcc", timeout=7200):
    """Compile only the checked-in source. Never load executables from saved results."""
    cc = Path(shutil.which(cc) or cc).resolve(strict=True)
    env = {**os.environ, "PATH": str(cc.parent)+os.pathsep+os.environ.get("PATH", "")}
    code = ROOT/"native/c99/contact.c"
    flags = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-O2", "-shared"]
    if os.name == "nt":
        flags += ["-s", "-Wl,--no-insert-timestamp", "-Wl,--image-base,0x189000000"]
    else:
        flags += ["-fPIC"]
    version = subprocess.check_output([cc, "--version"], text=True, env=env, timeout=20).splitlines()[0]
    with TemporaryDirectory(prefix="ax-contact-") as work:
        path = Path(work)/("contact.dll" if os.name == "nt" else "contact.so")
        subprocess.run([cc, *flags, code, "-o", path], cwd=work, env=env, check=True, timeout=120)
        record = {"cc": version, "flags": flags, "bytes": path.stat().st_size,
                  "sha256": sha256(path.read_bytes()).hexdigest()}
        task = get_context("spawn").Process(target=invoke, args=(worker, args, path, record))
        task.start()
        try:
            task.join(timeout)
            if task.exitcode is None:
                raise TimeoutError("study exceeded wall budget")
            if task.exitcode:
                raise RuntimeError("contact worker failed", task.exitcode)
        finally:
            if task.is_alive():
                task.terminate()
                task.join()
            task.close()
            for attempt in range(12):
                try:
                    path.unlink()
                    break
                except PermissionError:
                    if attempt == 11:
                        raise
                    sleep(.1*(attempt+1))
