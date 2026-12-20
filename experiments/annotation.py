"""Test a two-question exact decoder on the frozen, reversed PenDigits split."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.annotation import annotate, expected_labels
from axiom.compiler.probes import compatible
from axiom.learning.pen import fit, kernel, GAMMA, RIDGE
from axiom.quantisation.pen import assets, decode, encode, export, inspect
from axiom.runtime import ROOT
from datasets.handwriting import digest
from datasets.pen import ALPHABETS, shuffled, simulator, split
from experiments.evidence import contrast, provenance, read, space, stats, write

CONFIG = ROOT/"configs/annotation.json"
EXACT = ("adaptive", "one_per_answer", "paired", "skip")
WEAK = {"fractional":(3,4,1), "blind":(0,0,0)}
QUESTIONS = (*EXACT, *WEAK)
DIRECT = ("direct_bits","direct_all")
METHODS = (*QUESTIONS,*DIRECT,"adaptive_int8","nearest","centroid")
SOURCES = ["experiments/annotation.py","experiments/evidence.py","configs/annotation.json",
           "datasets/pen.py","datasets/external.py","datasets/handwriting.py","axiom/compiler/__init__.py",
           "axiom/compiler/annotation.py","axiom/compiler/probes.py","axiom/learning/pen.py",
           "axiom/quantisation/pen.py","research/ANNOTATION_PROTOCOL.md"]


def acquire(name, budget, oracle):
    """The only label-dependent input is oracle(i,j,triple)."""
    if name in EXACT:
        trace = annotate(2*budget,oracle,budget=budget,strategy=name)
        selected = np.flatnonzero(np.asarray(trace.labels)>=0)
        y = np.eye(4)[np.asarray(trace.labels)[selected]]
        return selected, y, np.asarray(trace.questions,dtype="<u2")
    q = WEAK[name]
    history = np.array([(i,i+1,*q,oracle(i,i+1,q)) for i in range(0,2*budget,2)],dtype="<u2")
    valid = compatible(history[:,None,2:5],history[:,None,5])
    mass = valid / valid.sum((1,2),keepdims=True)
    targets = np.stack((mass.sum(2),mass.sum(1)),axis=1).reshape(-1,4)
    return np.arange(2*budget), targets, history


def controls(x,y,test,precomputed):
    nearest = y[precomputed.argmax(1)]
    centroids = np.array([x[y==i].mean(0) if (y==i).any() else np.full(16,np.inf)
                          for i in range(4)])
    centroid = ((test[:,None]-centroids)**2).sum(-1).argmin(1)
    return nearest,centroid


def evaluate(abc, x, labels, test, gram, cross, budget):
    oracle = simulator(labels[:2*budget])
    log, history, answers = {},[],{}
    raw = None
    for name in (*QUESTIONS,*DIRECT):
        t0 = perf_counter()
        if name in DIRECT:
            ids = np.arange(3*budget//2 if name=="direct_bits" else 2*budget)
            y = np.eye(4)[labels[ids]]
            replies,bits,direct = 0,2*len(ids),len(ids)
        else:
            ids,y,trace = acquire(name,budget,oracle)
            if trace.shape!=(budget,6):
                raise ValueError("incorrect number of answers")
            history.append(trace)
            replies,bits,direct = budget,budget*3,0
        acquisition = perf_counter()-t0
        known = y.max(1)==1
        # Validation is performed after acquisition. Fractional evidence must
        # contain the actual class. Any purportedly exact label must be correct.
        if not (y[np.arange(len(ids)),labels[ids]]>0).all() or (name in EXACT and not known.all()):
            raise ValueError("recovered an incorrect operator")
        t0 = perf_counter()
        model = fit(x[ids],y,abc[0],gram=gram[np.ix_(ids,ids)])
        training = perf_counter()-t0
        t0 = perf_counter()
        k = cross[:,ids]
        answers[name] = (k @ model.weights).argmax(1)
        scoring = perf_counter()-t0
        log[name] = {"items":len(ids),"exact":int(known.sum()),"questions":replies,
                     "direct_labels":direct,"reply_bits":bits,"input_bytes":len(ids)*16,
                     "fp64_model_bytes":len(ids)*48+8,"acquisition_s":acquisition,
                     "solve_s":training,"score_cached_s":scoring}
        if name=="adaptive":
            raw = encode(model)
            packed = decode(raw)
            t0 = perf_counter()
            answers["adaptive_int8"] = packed.predict(test)-abc[0]
            log[name].update(packed_inference_s=perf_counter()-t0)
            answers["nearest"],answers["centroid"] = controls(x[ids],y.argmax(1),test,k)
            log[name].update(packed_bytes=len(raw),package_bytes=sum(map(len,assets(raw).values())),
                             coefficient_count=4*len(ids))
    if raw is None:
        raise ValueError("missing package")
    return np.stack([answers[k] for k in METHODS]).astype("u1"),np.stack(history),raw,log


def summarize(scores,counts):
    main = scores[:,0]
    paired = {name:contrast(main,scores[:,i]) for i,name in enumerate(METHODS) if i}
    return {"scores":{k:stats(scores[:,i]) for i,k in enumerate(METHODS)},
            "adaptive_minus":paired, "positivity_gate":paired["one_per_answer"]["ci95"][0]>0,
            "exact":{k:stats([r[k]["exact"] for r in counts]) for k in (*QUESTIONS,*DIRECT)},
            "packed_package_bytes":stats([r["adaptive"]["package_bytes"] for r in counts])}


def group(cfg,abc):
    _,(test,truth,score_ids),summary = split(tuple(abc))
    summary = {**summary,"budgets":{}}
    arrays = {"truth":truth,"score_ids":score_ids.astype("<u2")}
    rows = {b:[] for b in cfg["budgets"]}
    support_ids, prep, costs = [],[],{}
    for seed in cfg["seeds"]:
        t0 = perf_counter()
        capacity = 2*max(cfg["budgets"])
        x,labels,indices = (a[:capacity] for a in shuffled(abc,seed,cfg["support_offset"]))
        support_ids.append(indices)
        gram, cross = kernel(x,x),kernel(test,x)
        prep.append(perf_counter()-t0)
        for b in cfg["budgets"]:
            rows[b].append(evaluate(abc,x,labels,test,gram,cross,b))
    arrays["support_ids"] = np.stack(support_ids).astype("<u2")
    summary["orders_sha256"] = digest(arrays["support_ids"])
    for b in cfg["budgets"]:
        key = str(b)
        predictions,histories,packages,records = zip(*rows[b])
        preds = np.stack(predictions)
        scores = (preds==truth).mean(2)
        n = max(map(len,packages))
        data = np.zeros((len(packages),n),dtype="u1")
        for i,raw in enumerate(packages):
            data[i,:len(raw)] = np.frombuffer(raw,"u1")
        times = []
        counts = []
        for record in records:
            counts.append({k:{f:v for f,v in r.items() if not f.endswith("_s")} for k,r in record.items()})
            times.append({k:{f:v for f,v in r.items() if f.endswith("_s")} for k,r in record.items()})
        costs[key] = times
        arrays.update({f"predictions_{key}":preds,f"scores_{key}":scores,
                       f"questions_{key}":np.stack(histories),f"axk_{key}":data,
                       f"lengths_{key}":np.asarray(list(map(len,packages)),dtype="<u2")})
        summary["budgets"][key] = {**summarize(scores,counts), "costs":counts,
            "iid_expected_exact":float(expected_labels(b)), "individual":scores.tolist(),
            "packed_vs_reference_disagreements":(preds[:,0]!=preds[:,METHODS.index("adaptive_int8")]).sum(1).tolist(),
            "model_sha256":[sha256(p).hexdigest() for p in packages]}
    idx = cfg["seeds"].index(cfg["export"]["seed"])
    selected = rows[cfg["export"]["budget"]][idx]
    summary["deployment"] = {"seed":cfg["export"]["seed"],"budget":cfg["export"]["budget"],
         "correct":int((selected[0][METHODS.index("adaptive_int8")]==truth).sum()),
         "n":len(truth),"bytes":selected[3]["adaptive"]["package_bytes"],
         "support":selected[3]["adaptive"]["items"],"sha256":sha256(selected[2]).hexdigest()}
    return summary,arrays,selected[2],{"kernel_prep_s":prep,"seeds_by_budget":costs}


def run(output,check=False,export_root=None):
    t0 = perf_counter()
    cfg = read(CONFIG)
    if (cfg["kernel"]!={"gamma":GAMMA,"ridge":RIDGE} or tuple(map(tuple,cfg["alphabets"]))!=ALPHABETS
            or cfg["primary"]!={"budget":64,"treatment":"adaptive","control":"one_per_answer"}):
        raise ValueError("unrecognised protocol")
    if not check:
        space(ROOT)
        output.mkdir(parents=True,exist_ok=False)
    report = {"config":cfg,"methods":list(METHODS),"transcript_order":list(QUESTIONS),
              "transcript_fields":["i","j","a","b","c","reply"],"groups":{}}
    timing = {}
    for abc in cfg["alphabets"]:
        key = "".join(map(str,abc))
        summary,arrays,raw,timing[key] = group(cfg,abc)
        path = output/(key+".npz")
        if check:
            with np.load(path,allow_pickle=False) as archive:
                if set(archive.files)!=set(arrays) or any(not np.array_equal(archive[k],v) for k,v in arrays.items()):
                    raise ValueError(f"annotation archive diverged for {key}")
        else:
            np.savez_compressed(path,**arrays)
        if export_root is not None:
            folder = export_root/("AXIOM-PEN-"+key)
            if not check:
                export(folder,raw)
            if inspect(folder)["asset_bytes"]!=summary["deployment"]["bytes"] or (folder/"pen.axk").read_bytes()!=raw:
                raise ValueError("unverified deployed package")
        summary["archive_sha256"] = hash_file(path)
        report["groups"][key] = summary
        primary = summary["budgets"]["64"]
        print(key,summary["deployment"],flush=True)
        print({k:round(v["mean"],5) for k,v in primary["scores"].items()},flush=True)
        print("change vs one per answer",primary["adaptive_minus"]["one_per_answer"],flush=True)
    report["primary_gate"] = all(s["budgets"]["64"]["positivity_gate"] for s in report["groups"].values())
    if check:
        if read(output/"receipt.json")!=report:
            raise ValueError("annotation result changed")
    else:
        write(output/"receipt.json",report,compact=True)
        write(output/"runtime.json",{"source":provenance(SOURCES),"seconds":perf_counter()-t0,
                                     "timings":timing},compact=True)
    print("primary gate",report["primary_gate"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--export-root",type=Path)
    args = parser.parse_args()
    run(args.output,args.check,args.export_root)
