"""Packed C99 traversal of a registered compiler DAG."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from axiom.runtime import ROOT


def graph_library_name():
    return "axiom_graph.dll" if sys.platform == "win32" else "libaxiom_graph.so"


def build_graph(cc, destination):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if Path(cc).is_file():
        env["PATH"] = str(Path(cc).resolve().parent) + os.pathsep + env.get("PATH", "")
    flags = ["-fPIC"] if sys.platform != "win32" else []
    subprocess.run([str(cc), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", *flags,
                    str(ROOT / "native/c99/graph.c"), "-o", str(destination)], env=env, check=True)
    return destination


class GraphRuntime:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.execute = self.library.axiom_execute_graph
        self.execute.argtypes = [ctypes.c_size_t] * 4 + [ctypes.c_void_p] * 5
        self.execute.restype = ctypes.c_int

    def compile(self, circuit):
        packed = np.empty((len(circuit.nodes), 5), dtype=np.int32)
        for i, node in enumerate(circuit.nodes):
            sources = (*node.inputs, -1, -1)[:2]
            weights = (*node.weights, 0, 0)[:2]
            packed[i] = (*sources, *weights, node.bias)
        outputs = np.asarray(circuit.output, dtype=np.int32)

        def evaluate(batch):
            x = np.asarray(batch)
            if x.ndim != 2 or x.shape[1] != circuit.inputs or not np.all((x == 0) | (x == 1)):
                raise ValueError("expected a batch of matching binary circuit inputs")
            x = np.asarray(x, dtype=np.uint8, order="C")
            y = np.empty((len(x), len(outputs)), dtype=np.uint8)
            workspace = np.empty(circuit.inputs + len(packed), dtype=np.uint8)
            status = self.execute(circuit.inputs, len(packed), len(outputs), len(x),
                                  packed.ctypes.data, outputs.ctypes.data, x.ctypes.data,
                                  y.ctypes.data, workspace.ctypes.data)
            if status:
                raise ValueError("C99 graph rejected the bound or circuit inputs")
            return y

        return evaluate
