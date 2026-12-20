"""Full-precision replay of the integer router's original floating point targets."""
import argparse
import os
from pathlib import Path
from time import perf_counter,perf_counter_ns
import subprocess
import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.binding import execute_shared
from axiom.runtime import ROOT
from axiom.runtime.parallel import Parallel,build,POLICIES
from experiments.binding import CONFIG,inputs,posterior_inputs,METHODS
from experiments.certification import BINDING,SENSORS
from experiments.evidence import read,write,space,provenance

OLD = ROOT/"reports/certification-v1"
SOURCES = ["research/PARALLEL_PROTOCOL.md","native/c99/parallel.c","axiom/runtime/parallel.py",
           "axiom/compiler/binding.py","experiments/parallel.py","experiments/binding.py",
           "experiments/evidence.py","experiments/certification.py"]


def latency(kernel,p,layout,x):
    result = {m:[] for m in POLICIES}
    for m in POLICIES:
        kernel(p,layout,x,m)
    for i in range(9):
        for j in range(len(POLICIES)):
            m = POLICIES[(i+j)%len(POLICIES)]
            t = perf_counter_ns()
            kernel(p,layout,x,m)
            result[m].append((perf_counter_ns()-t)/1e3/len(p))
    return {k:{"median_us":float(np.median(v)),"samples":v} for k,v in result.items()}


def compare(kernel,p,layout,x,actions):
    full,route = None,None
    for m in POLICIES:
        out,bounds = kernel(p,layout,x,m)
        if not np.array_equal(actions,out[:,0]) or not np.isfinite(bounds).all():
            raise ArithmeticError(f"float action discrepancy in {m}")
        if full is None:
            full = bounds
        if m.startswith("fast"):
            if route is not None and not np.array_equal(route,out[:,1]):
                raise ArithmeticError("different stopping decisions")
            route = out[:,1]
            if ((bounds[:,0]>full[:,0]+1e-12).any() or (bounds[:,1]<full[:,1]-1e-12).any()
                    or (bounds[:,0]<bounds[:,1]).any()):
                raise ArithmeticError("invalid partial bounds")
        elif not np.array_equal(full,bounds):
            raise ArithmeticError("exhaustive implementations disagree")
    return route


def stress(kernel,check):
    rng = np.random.default_rng(204893)
    layout = [0,1,2,3,0,1,2,3]
    x = rng.integers(8,size=(2048,9),dtype="u1")
    results,timing = {},{}
    for key,p in (("uniform",np.full((len(x),4,4),.25)),("broad",rng.dirichlet(np.ones(4),size=(len(x),4))),
                  ("sharp",rng.dirichlet([.05]*4,size=(len(x),4)))):
        target = execute_shared(p,x,layout).argmax(1)
        routes = compare(kernel,p,layout,x,target)
        results[key] = np.bincount(routes,minlength=3).tolist()
        if not check:
            timing[key] = latency(kernel,p,layout,x)
    return results,timing


def run(output,cc,check):
    t = perf_counter()
    if check:
        lib = output/("parallel.dll" if os.name=="nt" else "parallel.so")
        if lib.is_symlink() or hash_file(lib)!=read(output/"runtime.json")["library_sha256"]:
            raise ValueError("library changed or unsupported, build in a new directory")
    else:
        space(ROOT)
        output.mkdir(parents=True,exist_ok=False)
        lib = build(cc,output)
    kernel = Parallel(lib)
    control,stress_times = stress(kernel,check)
    cfg = read(CONFIG)
    binding = read(BINDING/"receipt.json")
    cert = read(OLD/"receipt.json")
    if hash_file(OLD/"decisions.npz")!=cert["archive_sha256"]:
        raise ValueError("unverified integer data")
    report = {"premises":kernel.premises,"modes":list(POLICIES),"stress":control,"groups":{},
              "protocol":"axiom-parallel-v1","route_names":["all","majority","reference_order"],
              "cases":0,"integer_changes_restored":0,"floating_mismatches":0}
    timings,arrays = {},{}
    with np.load(OLD/"decisions.npz",allow_pickle=False) as integer:
        for first in (0,6):
            digits = "".join(map(str,range(first,first+4)))
            _,bank,meta = inputs(cfg,first)
            if binding["groups"][digits]["population"]!=meta:
                raise ValueError("input population changed")
            for name,layout in cfg["layouts"].items():
                key = digits+"-"+name
                prior = integer[key]
                f = BINDING/(key+".npz")
                if hash_file(f)!=binding["archive_sha256"][f.name]:
                    raise ValueError("invalid reference")
                with np.load(f,allow_pickle=False) as data:
                    cases = {k:data[k] for k in data.files}
                x = cases["x"]
                rows = []
                for j,obs in enumerate(bank):
                    row = []
                    for i,(sensor,p) in enumerate(zip(SENSORS,posterior_inputs(cases,obs))):
                        y = cases["predictions"][j,METHODS.index("shared_"+sensor)]
                        if not np.array_equal(prior[j,i,:,5],y):
                            raise ValueError("inconsistent reference")
                        report["cases"] += len(y)
                        report["integer_changes_restored"] += int((prior[j,i,:,0]!=y).sum())
                        row.append(compare(kernel,p,layout,x,y))
                        if j==0 and not check:
                            timings[key+"-"+sensor] = latency(kernel,p,layout,x)
                    rows.append(np.stack(row))
                arrays[key] = np.stack(rows)
                report["groups"][key] = {name:np.bincount(arrays[key][:,i].ravel(),minlength=3).tolist()
                                          for i,name in enumerate(SENSORS)}
                print(key,report["groups"][key],flush=True)
    if report["integer_changes_restored"]!=cert["cases"]["differences_vs_integer_reference"]["float"]:
        raise ArithmeticError("incomplete set of changed decisions")
    path = output/"routes.npz"
    if check:
        with np.load(path,allow_pickle=False) as ref:
            if set(ref.files)!=set(arrays) or any(not np.array_equal(ref[k],v) for k,v in arrays.items()):
                raise ArithmeticError("route mismatch")
    else:
        np.savez_compressed(path,**arrays)
    report["archive_sha256"] = hash_file(path)
    if check:
        if read(output/"receipt.json")!=report:
            raise ValueError("parallel report mismatch")
    else:
        write(output/"receipt.json",report)
        write(output/"runtime.json",{"source":provenance(SOURCES),"seconds":perf_counter()-t,
            "library_sha256":hash_file(lib),"library_bytes":lib.stat().st_size,
            "compiler":subprocess.check_output([cc,"--version"],text=True).splitlines()[0],
            "timing_boundary":"9 rotating warm batched Python/C calls per mode, seed 211. "
              "Includes input validation, tables and reference-order tie fallback. "
              "Excludes loading, perception and fusion.",
            "timings":timings,"stress_timings":stress_times})
    print(report["cases"],"real cases, all modes match, restored",report["integer_changes_restored"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cc",default="gcc")
    p.add_argument("--check",action="store_true")
    run(**vars(p.parse_args()))
