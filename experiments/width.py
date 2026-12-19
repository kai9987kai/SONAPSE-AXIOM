"""Build the all-width certificate and exhaustively replay every reachable policy edge."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from axiom.auditing import hash_file
from axiom.auditing.width import certify
from axiom.compiler.width import optimum
from axiom.router.questions import PROFILES, FULL, ask
from axiom.runtime import ROOT
from experiments.evidence import read, write, provenance


def build(cc, destination):
    path = destination.resolve()
    env = os.environ.copy()
    if Path(cc).is_file():
        env["PATH"] = str(Path(cc).resolve().parent)+os.pathsep+env.get("PATH","")
    subprocess.run([str(cc), "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                    str(ROOT / "native/c99/questions.c"), "-o", str(path)], env=env, timeout=60, check=True)
    fn = ct.CDLL(str(path)).axiom_question
    fn.argtypes = [ct.c_uint32, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def check_edges(name, native):
    mode = PROFILES.index(name)
    pending, graph = {FULL}, {}
    edges, tests = 0, 0
    info, group = (ct.c_uint8*4)(), (ct.c_uint32*16)()
    while pending:
        state = pending.pop()
        children = []
        for j in range(16):
            x, y = divmod(j, 4)
            q = ask(state, x, y, name)
            branches = q.response_states
            if (sum(branches) != state or sum(t.bit_count() for t in branches) != state.bit_count()
                    or any(t & ~state for t in branches)):
                raise ArithmeticError("invalid partition")
            if name == "one_extra" and q.width != 3 + int(state == FULL and x != y):
                raise ValueError("precision allocation changed")
            if native is not None:
                rc = native(state, x, y, mode, info, group)
                if rc or list(info) != [q.width, *q.operands] or tuple(group) != branches + (0,)*(16-len(branches)):
                    raise ArithmeticError("native question mismatch")
            children.extend(t for t in branches if t)
            tests += 1
        edges += len(children)
        graph[state] = children
        pending.update(t for t in children if t not in graph)
    errors = [{s: s.bit_count()-1 for s in graph}]
    for h in range(1, 7):
        prior = errors[-1]
        errors.append({s: sum(prior[t] for t in row) for s, row in graph.items()})
        num, den = optimum(h, 3 if name == "three" else 4)
        if errors[-1][FULL] != den-num:
            raise ArithmeticError("policy missed a base case")
    for s in graph:
        if errors[6][s]-6*errors[5][s]+9*errors[4][s]-4*errors[3][s]:
            raise ArithmeticError("deployed transition operator identity failed")
    return {"states": len(graph), "questions": tests, "nonempty_edges": edges,
            "errors": [values[FULL] for values in errors]}


def run(output, check=False, cc=None):
    start = perf_counter()
    native = None
    if not check:
        output.mkdir(parents=True, exist_ok=False)
    if cc:
        if check:
            raise ValueError("use a fresh output to rebuild C99")
        lib = output/("questions.dll" if sys.platform == "win32" else "questions.so")
        native = build(cc, lib)
    result = certify()
    independently = json.loads(subprocess.check_output(
        [sys.executable, "-I", "-S", str(ROOT / "scripts/check_width.py")], timeout=180))
    lower = [p["errors"][2]-5036 for p in result["two_choice_checks"]]
    if lower != independently["two_test_shortfalls_at_three"]:
        raise ArithmeticError("minimum menu analyses disagree")
    deployed = {s: check_edges(s, native) for s in PROFILES}
    for s, data in deployed.items():
        other = independently["policies"][s]
        if other["states"] != data["states"] or other["errors"] != data["errors"]:
            raise ArithmeticError("independent implementations disagree")
    evidence = {"relaxation": result, "projection": independently, "deployed": deployed}
    if check:
        if read(output/"certificate.json") != json.loads(json.dumps(evidence)):
            raise ValueError("width certificate mismatch")
        runtime = read(output/"runtime.json")
        if runtime["native"] and runtime["native"]["sha256"] != hash_file(output/runtime["native"]["file"]):
            raise ValueError("saved native library changed")
    else:
        runtime = {"seconds": perf_counter()-start, "native": None,
                   "source": provenance(["axiom/compiler/width.py", "axiom/compiler/active.py",
                   "axiom/auditing/width.py", "axiom/auditing/active.py", "axiom/router/questions.py",
                   "scripts/check_width.py", "native/c99/questions.c", "experiments/width.py"])}
        if native:
            runtime["native"] = {"file": lib.name, "bytes": lib.stat().st_size, "sha256": hash_file(lib),
                                 "questions": sum(v["questions"] for v in deployed.values()),
                                 "mismatches": 0}
        write(output/"certificate.json", evidence)
        write(output/"runtime.json", runtime)
    print(json.dumps(deployed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.output, args.check, args.cc)
