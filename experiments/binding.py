"""Shared-variable reasoning from separate speech and handwriting checkpoints."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.binding import compile_binding, execute_shared, fuse
from axiom.compiler.marginal import execute_distribution, execute_top1
from axiom.quantisation import glyph, speech
from axiom.runtime import ROOT
from datasets.handwriting import digest, population
from datasets.utterances import corpus
from experiments.evidence import read, write, space, stats, contrast, provenance
from experiments.glyph_native import archived_model
from experiments.speech import trial_file, chosen

CONFIG = ROOT/"configs/binding.json"
OPTICAL = ROOT/"reports/outcomes-v1"
SPEECH = ROOT/"reports/speech-v1"
SOURCES = ["configs/binding.json","research/BINDING_PROTOCOL.md","axiom/compiler/binding.py",
           "axiom/compiler/marginal.py","axiom/learning/speech.py","axiom/learning/glyph.py",
           "axiom/quantisation/glyph.py","axiom/quantisation/speech.py","datasets/handwriting.py",
           "datasets/utterances.py","experiments/speech.py","experiments/glyph_native.py",
           "experiments/binding.py","experiments/evidence.py"]
MODES = ("voice","visual","fused")
METHODS = tuple(m+"_"+a for a in MODES for m in ("hard","independent","shared"))+(
    "mixed","wrong_link","uniform","software")
SINGLE = tuple(method+"_"+sensor for sensor in ("voice","visual","alternating")
               for method in ("hard","independent"))
METRICS = ("accuracy","brier","log_loss")
PAIRS = (("shared_voice","independent_voice"), ("shared_visual","independent_visual"),
    ("shared_fused","independent_fused"), ("shared_fused","shared_voice"),
    ("shared_fused","shared_visual"), ("shared_fused","mixed"), ("shared_fused","wrong_link"),
    ("shared_fused","hard_fused"), ("shared_voice","hard_voice"), ("shared_visual","hard_visual"))
WORLDS = np.array(list(product(range(4),repeat=4)),dtype="u1")


def inputs(cfg,first):
    optical = read(OPTICAL/"receipt.json")
    voice = read(SPEECH/"receipt.json")
    scfg = voice["config"]
    plan = read(OPTICAL/"plan.json")["config"]
    if (plan["seeds"]!=voice["seeds"] or voice["smoke"]
            or any(scfg["deployment"][k]!=v for k,v in cfg["speech"].items())):
        raise ValueError("unexpected model bank")
    abc = list(range(first,first+4))
    x1,y1,ids1 = corpus(first,False)
    x2,y2,ids2 = population(abc,train=False)
    obs,models = [],[]
    mix = cfg["smoothing"]
    for seed in voice["seeds"]:
        path = trial_file(SPEECH,first,seed)
        opt_folder = OPTICAL/f"seed-{seed}"
        if (hash_file(path)!=voice["archive_sha256"][path.name]
                or hash_file(opt_folder/"runs.json")!=optical["files_sha256"][opt_folder.name+"/runs.json"]):
            raise ValueError("unexpected checkpoint")
        with np.load(path,allow_pickle=False) as data:
            raw1,_ = chosen(data,scfg)
        raw2 = glyph.encode(archived_model(opt_folder,{"alphabet":abc,**cfg["optical"]}),cfg["optical"]["bits"])
        p1,p2 = speech.decode(raw1).probabilities(x1),glyph.decode(raw2).probabilities(x2)
        obs.append(((1-mix)*p1+mix/4,(1-mix)*p2+mix/4))
        models.append({"seed":seed,"voice":sha256(raw1).hexdigest(),"visual":sha256(raw2).hexdigest()})
    meta = {"seeds":voice["seeds"],"models":models,"voice_test_sha256":digest(x1,y1,ids1),
            "visual_test_sha256":digest(x2,y2,ids2),"population":[len(y1),len(y2)]}
    return (y1,y2),obs,meta


def make_cases(seed,n,labels,layout):
    """Only the fixture generator sees the underlying labels. Codes are independent per variable."""
    rng = np.random.default_rng(seed)
    count = max(layout)+1
    codes = rng.integers(4,size=(n,count))
    x = rng.integers(8,size=(n,len(layout)+1))
    rows = []
    for y in labels:
        selected = np.empty_like(codes)
        for i in range(4):
            mask = codes==i
            selected[mask] = rng.choice(np.flatnonzero(y==i),size=int(mask.sum()))
        rows.append(selected)
    target = execute_top1(codes[:,layout],x)
    return {"voice_ids":rows[0].astype("<u2"),"visual_ids":rows[1].astype("<u2"),
            "codes":codes.astype("u1"),"x":x.astype("u1"),"truth":target.astype("u1")}


def world_table(x,layout):
    """Independent ordinary arithmetic, with one column per consistent world."""
    acc = np.broadcast_to(x[:,0,None],(len(x),len(WORLDS)))
    for v,b in zip(layout,x[:,1:].T):
        y = b[:,None]
        acc = np.choose(WORLDS[:,v].astype(int),[(acc+y)%8,acc^y,np.minimum(acc,y),np.maximum(acc,y)])
    return acc.astype("u1")


def enumerate_marginal(p,table):
    mass = np.ones_like(table,dtype="f8")
    for i in range(4):
        mass *= p[:,i,WORLDS[:,i]]
    index = table+8*np.arange(len(table))[:,None]
    return np.bincount(index.ravel(),weights=mass.ravel(),minlength=8*len(p)).reshape(-1,8)


def posterior_inputs(cases,obs):
    a,b = obs
    pa,pb = a[cases["voice_ids"]],b[cases["visual_ids"]]
    return pa,pb,fuse(pa,pb)


def infer(layout,x,p,table,clocks):
    def timed(fn):
        t = perf_counter()
        answer = fn()
        return answer,perf_counter()-t
    hard,elapsed = timed(lambda:execute_top1(p.argmax(2)[:,layout],x))
    independent,ordinary = timed(lambda:execute_distribution(p[:,layout],x))
    shared,actual = timed(lambda:execute_shared(p,x,layout))
    ref,other = timed(lambda:enumerate_marginal(p,table))
    err = float(np.max(abs(shared-ref)))
    if not np.isfinite(err) or err>1e-11:
        raise ArithmeticError("assignment enumeration differs from the executor")
    clocks.append({"hard_s":elapsed,"independent_s":ordinary,"shared_s":actual,
                   "enumerate_cached_s":other,"max_abs_error":err})
    return np.eye(8)[hard],independent,shared


def score(distributions,truth):
    p = np.stack(distributions)
    if not np.isfinite(p).all() or p.min()<0 or not np.allclose(p.sum(2),1,atol=1e-10,rtol=0):
        raise ArithmeticError("probability conservation failed")
    predictions = p.argmax(2)
    loss = -np.log(np.maximum(p[:,np.arange(len(truth)),truth],1e-15))
    squared = ((p-np.eye(8)[truth])**2).sum(2)
    return np.column_stack(((predictions==truth).mean(1),squared.mean(1),loss.mean(1))),predictions.astype("u1")


def summarize(methods,metrics,pairs):
    summary = {name:{m:stats(metrics[:,i,j]) for j,m in enumerate(METRICS)}
               for i,name in enumerate(methods)}
    results = {}
    for a,b in pairs:
        left,right = methods.index(a),methods.index(b)
        # Positive is better for all three paired metrics.
        results[a+" vs "+b] = {m:contrast(metrics[:,left,j],metrics[:,right,j]) if j==0
              else contrast(metrics[:,right,j],metrics[:,left,j]) for j,m in enumerate(METRICS)}
    return {"summary":summary,"paired_improvement":results}


def block(cases,bank,layout):
    x,truth = cases["x"],cases["truth"]
    t = perf_counter()
    table = world_table(x,layout)
    clocks = {"world_table_s":perf_counter()-t,"timings":[]}
    if not np.array_equal(table[np.arange(len(x)),cases["codes"]@np.array([64,16,4,1])],truth):
        raise ArithmeticError("software oracle disagrees")
    mask = np.array([layout.index(v)==i for i,v in enumerate(layout)])[None,:,None]
    uniform = execute_shared(np.full((len(x),4,4),.25),x,layout)
    metrics,predictions = [],[]
    for observation in bank:
        p = posterior_inputs(cases,observation)
        results = []
        for posterior in p:
            results.extend(infer(layout,x,posterior,table,clocks["timings"]))
        voice,visual,_ = p
        mixed = np.where(mask,voice[:,layout],visual[:,layout])
        bad = fuse(voice,np.roll(visual,1,axis=1))
        wrong = execute_shared(bad,x,layout)
        if not np.allclose(wrong,enumerate_marginal(bad,table),atol=1e-11,rtol=0):
            raise ArithmeticError("wrong-link control mismatch")
        results.extend([execute_distribution(mixed,x),wrong,uniform,np.eye(8)[truth]])
        scores,y = score(results,truth)
        metrics.append(scores)
        predictions.append(y)
    values = np.stack(metrics)
    summary = summarize(METHODS,values,PAIRS)
    summary["work"] = compile_binding(layout).work
    summary["world_table_bytes"] = table.nbytes
    return summary,{**cases,"scores":values,"predictions":np.stack(predictions)},clocks


def independent(cases,bank):
    scores,predictions = [],[]
    for voice,visual in bank:
        a,b = voice[cases["voice_ids"]],visual[cases["visual_ids"]]
        mixed = np.where((np.arange(8)%2==0)[None,:,None],a,b)
        result = []
        for p in (a,b,mixed):
            result.append(np.eye(8)[execute_top1(p.argmax(2),cases["x"])])
            result.append(execute_distribution(p,cases["x"]))
        m,pred = score(result,cases["truth"])
        scores.append(m)
        predictions.append(pred)
    values = np.stack(scores)
    summary = summarize(SINGLE,values,[(SINGLE[i+1],SINGLE[i]) for i in (0,2,4)])
    return summary,{**cases,"scores":values,"predictions":np.stack(predictions)}


def save(path,arrays,check):
    if check:
        with np.load(path,allow_pickle=False) as loaded:
            if set(loaded.files)!=set(arrays) or any(not np.array_equal(loaded[k],a) for k,a in arrays.items()):
                raise ValueError(f"divergent binding evidence in {path.name}")
    else:
        np.savez_compressed(path,**arrays)
    return hash_file(path)


def run(output,check=False):
    t = perf_counter()
    if not check:
        space(ROOT)
        output.mkdir(exist_ok=False,parents=True)
    cfg = read(CONFIG)
    result = {"config":cfg,"methods":list(METHODS),"independent_methods":list(SINGLE),"metrics":list(METRICS),
              "log_loss_floor":1e-15,"groups":{},"archive_sha256":{},"primary_gate":True,"fusion_gate":True}
    timings = {}
    for first in (0,6):
        key = "".join(map(str,range(first,first+4)))
        labels,bank,meta = inputs(cfg,first)
        group = {"population":meta,"layouts":{}}
        for i,(name,layout) in enumerate([*cfg["layouts"].items(),("distinct",list(range(8)))]):
            seed = [cfg["seed"],first,i]
            cases = make_cases(seed,cfg["cases_per_layout"],labels,layout)
            if name=="distinct":
                info,arrays = independent(cases,bank)
            else:
                info,arrays,timings[key+"-"+name] = block(cases,bank,layout)
            archive = output/(key+"-"+name+".npz")
            result["archive_sha256"][archive.name] = save(archive,arrays,check)
            group["layouts"][name] = {**info,"seed":seed}
            print(key,name,{k:round(v["accuracy"]["mean"],5) for k,v in info["summary"].items()},flush=True)
        pairs = group["layouts"][cfg["primary_layout"]]["paired_improvement"]
        group["primary"] = pairs["shared_voice vs independent_voice"]["brier"]["ci95"][0]>0
        group["fusion"] = all(pairs["shared_fused vs shared_"+m]["accuracy"]["ci95"][0]>0
                              for m in ("voice","visual"))
        result["groups"][key] = group
        result["primary_gate"] &= group["primary"]
        result["fusion_gate"] &= group["fusion"]
    if check:
        if read(output/"receipt.json")!=result:
            raise ValueError("binding summary mismatch")
    else:
        write(output/"receipt.json",result,compact=True)
        write(output/"runtime.json",{"seconds":perf_counter()-t,"source":provenance(SOURCES),
                                     "runs":timings},compact=True)
    print("primary",result["primary_gate"],"fusion",result["fusion_gate"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    run(args.output,args.check)
