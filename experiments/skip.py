"""Evaluate the sufficient word-majority tests alongside complete Windows C99 inference."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from time import perf_counter, perf_counter_ns

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import glyph
from axiom.runtime import ROOT
from axiom.runtime.skip import MODES, NativeAcquisition, build, NATIVE
from datasets.handwriting import population
from datasets.utterances import corpus
from experiments.binding import CONFIG, OPTICAL, SPEECH, inputs, save
from experiments.glyph_native import archived_model
from experiments.speech import trial_file, chosen
from experiments.evidence import read, write, space, provenance, stats
from scripts.check_skip import witnesses

INPUT = ROOT/"reports/acquisition-v1a"
SOURCES = NATIVE+["native/c99/orbits.h","research/OPTICAL_SKIP_PROTOCOL.md","axiom/runtime/skip.py",
    "experiments/skip.py","scripts/check_skip.py","experiments/acquisition.py","experiments/binding.py",
    "experiments/evidence.py","reports/acquisition-v1a/receipt.json"]
PATHS = ("prepared", "end_to_end")


def benchmark(runner, x, images, kwargs):
    timing = {k:[] for k in MODES}
    for k in MODES:
        runner(k,x,images,**kwargs)
    for i in range(9):
        for j in range(len(MODES)):
            k = MODES[(i+j)%len(MODES)]
            t = perf_counter_ns()
            runner(k,x,images,**kwargs)
            timing[k].append((perf_counter_ns()-t)/1000/len(x))
    return {k: {"median_us": float(np.median(v)), "samples_us": v} for k,v in timing.items()}


def check_batch(runner, x, images, kwargs):
    outputs = np.stack([runner(k,x,images,**kwargs) for k in MODES])
    if (not np.array_equal(outputs[0,:,0],outputs[1,:,0])
            or not np.array_equal(outputs[0,:,0],outputs[2,:,0])
            or outputs[0,:,1].any() or (outputs[1,:,1]>1).any() or (outputs[2,:,1]>2).any()):
        raise ArithmeticError("native skip changed action")
    for j in (1,2):
        mask = outputs[j,:,1]!=0
        if mask.any():
            # Impossible block counts would cause the full decoder to reject a row.
            # If either branch touched one of these inputs, this call would fail.
            sentinel = images.copy()
            sentinel[mask] = 255
            if not np.array_equal(outputs[j],runner(MODES[j],x,sentinel,**kwargs)):
                raise ArithmeticError("unused observations leaked")
    return outputs


def stress(runner, timed):
    rng = np.random.default_rng(283124)
    x = rng.integers(8,size=(512,9),dtype="u1")
    images = rng.integers(17,size=(512,4,64),dtype="u1")
    q = .99*rng.dirichlet(np.ones(4),size=(512,4))+.0025
    options = {"voice":q}
    out = check_batch(runner,x,images,options)
    return {"cases":len(x),"routes":out[:,:,1].sum(1).tolist(),
            "answer_sha256":sha256(out[0,:,0].tobytes()).hexdigest()},(
                benchmark(runner,x,images,options) if timed else None)


def compare(runtime, data, voice, a_raw, g_raw, layout, samples, images, regimes, timed):
    runner = runtime.configure(a_raw,g_raw,layout)
    x = data["x"]
    a = voice[data["voice_ids"]]
    features = samples[data["voice_ids"]]
    margins = runtime.margins(a)
    if (margins[:,1]+1e-10 < margins[:,0]).any():
        raise ArithmeticError("bad margin bounds")
    expected = np.where(margins[:,0]>1e-8,1,np.where(margins[:,1]>1e-8,2,0))
    results = []
    clocks = {}
    for i,name in enumerate(regimes):
        counts = images[data[name if i else "visual_ids"]]
        row = []
        for label,opts in zip(PATHS,({"voice":a},{"features":features})):
            values = check_batch(runner,x,counts,opts)
            if label=="prepared" and not np.array_equal(expected,values[2,:,1]):
                raise ArithmeticError("incorrect native branch")
            row.append(values)
            if timed:
                clocks[name+"-"+label] = benchmark(runner,x,counts,opts)
        results.append(np.stack(row))
    return np.stack(results),margins,clocks,runner


def summary(ref, rows, truth):
    # Shape is seed, regime, input boundary, implementation, problem, field.
    by_boundary = {}
    for i, name in enumerate(PATHS):
        v = rows[:,:,i]
        by_boundary[name] = {
            "baseline_vs_python":int((v[:,:,0,:,0]!=ref).sum()),
            "correct": int((v[:,:,0,:,0]==truth[None,None,:]).sum()),
            "differences_vs_prepared":int((v[:,:,0,:,0]!=rows[:,:,0,0,:,0]).sum()),
            "routes": {k: np.bincount(v[:,:,j,:,1].reshape(-1),minlength=3).tolist()
                       for j,k in enumerate(MODES)},
            "mean_skipped":{k:stats((v[:,:,j,:,1]!=0).mean((1,2))) for j,k in enumerate(MODES)},
            "differences_from_full":{k:int((v[:,:,j,:,0]!=v[:,:,0,:,0]).sum()) for j,k in enumerate(MODES)}}
    return by_boundary


def run(output,cc,check):
    t = perf_counter()
    if check:
        lib = output/("acquire.dll" if os.name=="nt" else "acquire.so")
        if lib.is_symlink() or hash_file(lib)!=read(output/"runtime.json")["sha256"]:
            raise ValueError("library changed or unsupported, use a fresh output")
    else:
        space(ROOT)
        output.mkdir(parents=True,exist_ok=False)
        lib = build(cc,output)
    runtime = NativeAcquisition(lib)
    cases, exact = witnesses()
    delta = abs(exact-runtime.margins(cases)).max()
    if delta > 1e-10:
        raise ArithmeticError("exact and native margins disagree")
    cfg = read(CONFIG)
    base = read(INPUT/"receipt.json")
    scfg = read(SPEECH/"receipt.json")["config"]
    regimes,layout = base["config"]["regimes"],base["config"]["layout"]
    report = {"protocol":"axiom-optical-skip-v1","regimes":regimes,"modes":list(MODES),"paths":list(PATHS),
              "groups":{},"integer_checks":{"max_abs_error":float(delta),"words":len(cases)*256,
              "generalised_cases":100},"cases":0}
    clocks = {}
    for first in (0,6):
        abc = list(range(first,first+4))
        key = "".join(map(str,abc))
        path = INPUT/(key+".npz")
        _,bank,meta = inputs(cfg,first)
        group = base["groups"][key]
        if hash_file(path)!=group["archive_sha256"] or meta!=group["population"]:
            raise ValueError("changed acquisition inputs")
        with np.load(path,allow_pickle=False) as archive:
            data = dict(archive)
        x = corpus(first,False)[0]
        images = population(abc,train=False)[0]
        results, margins = [],[]
        for i,(voice,_) in enumerate(bank):
            seed = meta["seeds"][i]
            with np.load(trial_file(SPEECH,first,seed),allow_pickle=False) as archive:
                a,_ = chosen(archive,scfg)
            g = glyph.encode(archived_model(OPTICAL/f"seed-{seed}",{"alphabet":abc,**cfg["optical"]}),8)
            if {"seed":seed,"voice":sha256(a).hexdigest(),"visual":sha256(g).hexdigest()}!=meta["models"][i]:
                raise ArithmeticError("model mismatch")
            samples,bounds,timings,runner = compare(runtime,data,voice,a,g,layout,x,images,regimes,not check and i==0)
            results.append(samples)
            margins.append(bounds)
            if not i:
                stress_row,stress_timing = stress(runner,not check)
                clocks[key] = {**timings,"diffuse":stress_timing}
        rows = np.stack(results)
        info = summary(data["actions"][:,:,0],rows,data["truth"])
        report["cases"] += int(data["actions"][:,:,0].size)
        report["groups"][key] = {"paths":info,"stress":stress_row,"acquisition_sha256":hash_file(path),
            "archive_sha256":save(output/(key+".npz"),{"rows":rows,"margins":np.stack(margins)},check)}
        print(key,info,flush=True)
    if check:
        if report!=read(output/"receipt.json"):
            raise ArithmeticError("skip replay mismatch")
    else:
        write(output/"receipt.json",report)
        write(output/"runtime.json",{"source":provenance(SOURCES),"seconds":perf_counter()-t,
            "sha256":hash_file(lib),"library_bytes":lib.stat().st_size,"timings":clocks,
            "compiler":subprocess.check_output([cc,"--version"],text=True,timeout=20).splitlines()[0],
            "boundary":"Seed 211. Batch 256, in-memory inputs, validated headers and Python call included. "
            "Prepared starts with speech scores. End to end starts with 4x104 pooled coefficients. "
            "Diffuse control uses 512 simulated speech score arrays per alphabet."})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cc",default="gcc")
    parser.add_argument("--check",action="store_true")
    run(**vars(parser.parse_args()))
