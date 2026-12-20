"""Audit integer decisions against all 256 worlds on every shared-input case."""
import argparse
from pathlib import Path
import os
import subprocess
from time import perf_counter,perf_counter_ns

import numpy as np

from axiom.auditing import hash_file
from axiom.router.certified import TOTAL, certify, integer_rows
from axiom.runtime.certified import MODES, NativeCertificates, build
from axiom.runtime import ROOT
from experiments.binding import CONFIG, inputs, world_table, posterior_inputs, METHODS
from experiments.evidence import read, write, space, provenance, stats

BINDING = ROOT/"reports/binding-v1"
SENSORS = ("voice","visual","fused")
FIELDS = ("answer","bits","radius","visited","exact_visited","float","hard","coarse4","coarse8")
SOURCES = ["research/CERTIFICATION_PROTOCOL.md","native/c99/certified.c","axiom/router/certified.py",
           "axiom/runtime/certified.py","experiments/binding.py","experiments/certification.py",
           "experiments/evidence.py"]


def histogram(w,table):
    """Independent NumPy enumeration and integer summation, no search or floating weights."""
    mass = w[:,0].astype("u8")
    for j in range(1,4):
        mass = (mass[:,:,None]*w[:,None,j,:]).reshape(len(w),-1)
    bins = np.zeros((len(table),8),dtype="u8")
    np.add.at(bins,(np.arange(len(table))[:,None],table),mass)
    return bins


def test(kernel,p,x,layout,table,floating,hard,inspect_rows=1):
    w = integer_rows(p)
    actual = histogram(w,table)
    truth = actual.argmax(1)
    if not np.all(actual.sum(1,dtype="u8")==np.uint64(TOTAL)):
        raise ArithmeticError("integer mass was not conserved")
    pair = np.sort(actual,axis=1)[:,-2:]
    outputs = []
    for mode in MODES:
        out,bounds = kernel(w,layout,x,mode)
        if (not np.array_equal(out[:,0],truth) or (bounds[:,0]>pair[:,1]).any()
                or (bounds[:,1]<pair[:,0]).any() or (bounds[:,0]<bounds[:,1]).any()
                or (bounds[:,1]<bounds[:,2]).any() or (pair[:,1]-bounds[:,0]>bounds[:,2]).any()):
            raise ArithmeticError("unsafe certificate")
        for j in range(inspect_rows):
            cert = certify(w[j],layout,x[j],mode)
            if (not cert.verified or out[j].tolist()!=[cert.answer,cert.bits,cert.radius,cert.visited]
                    or bounds[j].tolist()!=[cert.lower[cert.answer],cert.upper_rival,cert.residual]):
                raise ArithmeticError("scalar proof mismatch")
        outputs.append(out)
    fast,exact,full = outputs
    if not (full[:,3]==256).all():
        raise ArithmeticError("bad reference count")
    alternatives = [histogram(integer_rows(p,b),table).argmax(1) for b in (4,8)]
    return np.column_stack((fast,exact[:,3],floating,hard,*alternatives)).astype("<u2")


def describe(a):
    flat = a.reshape(-1,len(FIELDS))
    t = dict(zip(FIELDS,flat.T))
    different = {k:int((t[k]!=t["answer"]).sum()) for k in ("float","hard","coarse4","coarse8")}
    return {"n":len(flat),"adaptive_and_exact_mismatches":0,
            "differences_vs_integer_reference":different,
            "bits":{str(b):int((t["bits"]==b).sum()) for b in (4,8,16)},
            "radii":np.bincount(t["radius"],minlength=5).tolist(),
            "mean_worlds":float(t["visited"].mean()),"mean_worlds_exact":float(t["exact_visited"].mean()),
            "maximum_worlds":int(t["visited"].max()),"maximum_worlds_exact":int(t["exact_visited"].max()),
            "mean_logical_prefix_bytes":float(t["bits"].mean()*2),
            "full_input_weight_bytes":32}


def speed(kernel,weights,layout,x):
    times = {key:[] for key in MODES}
    for key in MODES:
        kernel(weights,layout,x,key)
    for i in range(9):
        for k in range(3):
            key = MODES[(k+i)%3]
            start = perf_counter_ns()
            kernel(weights,layout,x,key)
            times[key].append((perf_counter_ns()-start)/(1000*len(x)))
    return {k:{"median_us":float(np.median(v)),"samples_us":v} for k,v in times.items()}


def stress(kernel,check):
    rng = np.random.default_rng(204893)
    layout = [0,1,2,3,0,1,2,3]
    x = rng.integers(8,size=(2048,9),dtype="u1")
    table = world_table(x,layout)
    report,timing = {},{}
    for key,p in (("uniform",np.full((len(x),4,4),.25)),("broad",rng.dirichlet(np.ones(4),size=(len(x),4))),
                  ("sharp",rng.dirichlet([.05]*4,size=(len(x),4)))):
        mass = np.ones_like(table,dtype="f8")
        for j in range(4):
            col = (np.arange(256)>>(6-2*j))&3
            mass *= p[:,j,col]
        idx = 8*np.arange(len(x))[:,None]+table
        fp = np.bincount(idx.ravel(),weights=mass.ravel(),minlength=len(x)*8).reshape(-1,8)
        greedy = table[np.arange(len(x)),p.argmax(2)@np.array([64,16,4,1])]
        data = test(kernel,p,x,layout,table,fp.argmax(1),greedy,inspect_rows=8)
        report[key] = describe(data)
        if not check:
            timing[key] = speed(kernel,integer_rows(p),layout,x)
    return report,timing


def realistic(cfg,kernel,check):
    src = read(BINDING/"receipt.json")
    arrays,groups,times = {},{},{}
    if src["config"]!=cfg or src["methods"]!=list(METHODS):
        raise ValueError("binding plan changed")
    for first in (0,6):
        digits = "".join(map(str,range(first,first+4)))
        _,bank,meta = inputs(cfg,first)
        if meta!=src["groups"][digits]["population"]:
            raise ValueError("different model bank")
        for name,layout in cfg["layouts"].items():
            key = digits+"-"+name
            file = BINDING/(key+".npz")
            if hash_file(file)!=src["archive_sha256"][file.name]:
                raise ValueError("modified binding evidence")
            with np.load(file,allow_pickle=False) as archive:
                cases = {k:archive[k] for k in archive.files}
            x = cases["x"]
            table = world_table(x,layout)
            rows = []
            for j,observation in enumerate(bank):
                row = []
                for sensor,p in zip(SENSORS,posterior_inputs(cases,observation)):
                    actual = cases["predictions"][j]
                    fp = actual[METHODS.index("shared_"+sensor)]
                    hard = actual[METHODS.index("hard_"+sensor)]
                    row.append(test(kernel,p,x,layout,table,fp,hard))
                    if not check and j==0:
                        times[key+"-"+sensor] = speed(kernel,integer_rows(p),layout,x)
                rows.append(np.stack(row))
            block = np.stack(rows)
            groups[key] = {}
            for i,sensor in enumerate(SENSORS):
                v = block[:,i]
                groups[key][sensor] = {**describe(v),
                   "mean_worlds_by_seed":stats(v[:,:,3].mean(1)),
                   "seed_accuracy":stats((v[:,:,0]==cases["truth"]).mean(1))}
            arrays[key] = block
            print(key,{s:round(g["mean_worlds"],3) for s,g in groups[key].items()},flush=True)
    return arrays,groups,times


def run(output,cc,check):
    start = perf_counter()
    if check:
        record = read(output/"runtime.json")
        lib = output/("certified.dll" if os.name=="nt" else "certified.so")
        if lib.is_symlink() or hash_file(lib)!=record["library_sha256"]:
            raise ValueError("changed or incompatible library, build in a fresh output directory")
    else:
        space(ROOT)
        output.mkdir(parents=True,exist_ok=False)
        lib = build(cc,output)
    kernel = NativeCertificates(lib)
    cfg = read(CONFIG)
    stress_results,stress_times = stress(kernel,check)
    arrays,rows,timing = realistic(cfg,kernel,check)
    path = output/"decisions.npz"
    if check:
        with np.load(path,allow_pickle=False) as archive:
            if set(archive.files)!=set(arrays) or any(not np.array_equal(archive[k],v) for k,v in arrays.items()):
                raise ValueError("decision archive mismatch")
    else:
        np.savez_compressed(path,**arrays)
    all_cases = np.concatenate(list(arrays.values()),axis=2)
    report = {"protocol":"axiom-binding-certification-v1","cases":describe(all_cases),
        "sensor_order":list(SENSORS),"fields":list(FIELDS),"groups":rows,"stress":stress_results,
        "sensors":{s:describe(all_cases[:,i]) for i,s in enumerate(SENSORS)},
        "binding_sha256":hash_file(BINDING/"receipt.json"),"archive_sha256":hash_file(path)}
    if check:
        if read(output/"receipt.json")!=report:
            raise ArithmeticError("certificate summary changed")
    else:
        write(output/"receipt.json",report)
        write(output/"runtime.json",{"source":provenance(SOURCES),"seconds":perf_counter()-start,
            "library_sha256":hash_file(lib),"library_bytes":lib.stat().st_size,
            "compiler":subprocess.check_output([cc,"--version"],text=True).splitlines()[0],
            "timing_boundary":"median of 9 rotating warm batched Python/C calls per mode, "
              "seed 211 only on sensor workloads. Includes validation and full input arrays, "
              "excludes recognisers, fusion, probability quantisation, loading and compilation.",
            "timings":timing,"stress_timings":stress_times})
    print(report["cases"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cc",default="gcc")
    p.add_argument("--check",action="store_true")
    run(**vars(p.parse_args()))
