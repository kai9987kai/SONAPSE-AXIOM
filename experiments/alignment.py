"""Evaluate fusion with an unknown or incorrect correspondence on fresh draws."""
from itertools import permutations
import argparse
from pathlib import Path
from time import perf_counter,perf_counter_ns

import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.marginal import execute_top1
from axiom.router.alignment import combine, answers, mass, marginals, orbit_mean
from axiom.runtime import ROOT
from experiments.binding import (CONFIG as BINDING, inputs, make_cases, world_table, score, summarize,
                                 save, METRICS)
from experiments.evidence import read, write, provenance, space

CONFIG = ROOT/"configs/alignment.json"
METHODS = ("voice_hard","voice","paired_hard","paired","fallback","rotation","permutation",
           "mixture","marginals","oracle")
PAIRS = [("mixture",k) for k in METHODS if k!="mixture"]
SOURCES = ["research/ALIGNMENT_PROTOCOL.md","configs/alignment.json","axiom/router/alignment.py",
           "axiom/compiler/marginal.py","experiments/alignment.py","experiments/binding.py",
           "experiments/evidence.py"]


def fixture(cfg,labels,first):
    n = cfg["cases"]
    cases = make_cases([cfg["seed"],first,0],n,labels,cfg["layout"])
    rng = np.random.default_rng([cfg["seed"],first,1])
    ids = cases["visual_ids"]
    rotations = (np.arange(4)[None,:]+rng.integers(4,size=(n,1)))%4
    shuffle = np.asarray(list(permutations(range(4))))[rng.integers(24,size=n)]
    unrelated = rng.integers(4,size=ids.shape)
    other = np.empty_like(ids)
    for i in range(4):
        use = unrelated==i
        other[use] = rng.choice(np.flatnonzero(labels[1]==i),size=int(use.sum()))
    cases.update(rotation=np.take_along_axis(ids,rotations,axis=1),
        permutation=np.take_along_axis(ids,shuffle,axis=1),unrelated=other)
    return cases


def benchmark(w):
    result = {}
    for group in ("rotation","permutation"):
        ref = orbit_mean(w,group,explicit=True)
        output = orbit_mean(w,group)
        error = float(np.max(np.abs(ref-output)))
        if error>1e-12:
            raise ArithmeticError("orbit mean differs from explicit average")
        times = {"orbits":[],"explicit":[]}
        for j in range(7):
            for i in range(2):
                full = bool((i+j)%2)
                t = perf_counter_ns()
                orbit_mean(w,group,explicit=full)
                times["explicit" if full else "orbits"].append((perf_counter_ns()-t)/1000/len(w))
        result[group] = {"max_abs_error":error,"samples_us_per_case":times,
                         "median_us_per_case":{k:float(np.median(x)) for k,x in times.items()}}
    return result


def trial(cfg,cases,voice,visual,table):
    x,layout = cases["x"],cfg["layout"]
    a = voice[cases["voice_ids"]]
    def hard(p):
        return np.eye(8)[execute_top1(p.argmax(2)[:,layout],x)]

    voice_top = hard(a)
    scores,outputs,hypotheses = [],[],[]
    oracle = None
    for name in cfg["regimes"]:
        b = visual[cases["visual_ids" if name=="aligned" else name]]
        d,belief = combine(a,b,cfg["prior"])
        if name=="aligned":
            oracle = answers(d["aligned"],table)
        assumed = hard(a*b)
        single = answers(d["voice"],table)
        trusted = answers(d["aligned"],table)
        disagreement = (a.argmax(2)!=b.argmax(2)).any(1)
        fallback = np.where(disagreement[:,None],single,trusted)
        predictions = [voice_top,single,assumed,trusted,fallback,
                       answers(d["rotation"],table),answers(d["permutation"],table),
                       answers(d["mixture"],table),answers(mass(marginals(d["mixture"])),table),
                       single if name=="unrelated" else oracle]
        measures,y = score(predictions,cases["truth"])
        scores.append(measures)
        outputs.append(y)
        hypotheses.append(belief.astype("<f4"))
    return np.stack(scores),np.stack(outputs),np.stack(hypotheses)


def run(output,check=False):
    start = perf_counter()
    cfg,base = read(CONFIG),read(BINDING)
    if cfg["regimes"]!=["aligned","rotation","permutation","unrelated"]:
        raise ValueError("invalid regimes")
    if not check:
        space(ROOT)
        output.mkdir(parents=True,exist_ok=False)
    report = {"config":cfg,"model_config_sha256":hash_file(BINDING),"methods":list(METHODS),
              "metrics":list(METRICS),"log_loss_floor":1e-15,"groups":{}}
    timing = {}
    for first in (0,6):
        key = "".join(map(str,range(first,first+4)))
        labels,bank,meta = inputs(base,first)
        cases = fixture(cfg,labels,first)
        table = world_table(cases["x"],cfg["layout"])
        timing[key] = benchmark(mass(bank[0][1][cases["visual_ids"]]))
        metrics,outputs,hypotheses = [np.stack(row) for row in
                    zip(*(trial(cfg,cases,a,b,table) for a,b in bank))]
        arrays = {**cases,"metrics":metrics,"predictions":outputs,"beliefs":hypotheses}
        group = {"population":meta,"regimes":{},"archive_sha256":save(output/(key+".npz"),arrays,check)}
        for i,name in enumerate([*cfg["regimes"],"average"]):
            values = metrics[:,i] if i<4 else metrics.mean(1)
            data = summarize(METHODS,values,PAIRS)
            if i<4:
                data["mean_regime_posterior"] = hypotheses[:,i].mean((0,1),dtype=np.float64).tolist()
            group["regimes"][name] = data
            print(key,name,{k:round(v["accuracy"]["mean"],5) for k,v in data["summary"].items()},flush=True)
        avg = group["regimes"]["average"]["paired_improvement"]
        group["gate"] = all(avg["mixture vs "+k]["accuracy"]["ci95"][0]>0 for k in METHODS[:4])
        report["groups"][key] = group
    report["primary_gate"] = all(g["gate"] for g in report["groups"].values())
    if check:
        if read(output/"receipt.json")!=report:
            raise ValueError("alignment receipt mismatch")
    else:
        write(output/"receipt.json",report,compact=True)
        write(output/"runtime.json",{"source":provenance(SOURCES),"seconds":perf_counter()-start,
                                     "mean_timings":timing})
    print("primary gate",report["primary_gate"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    run(**vars(p.parse_args()))
