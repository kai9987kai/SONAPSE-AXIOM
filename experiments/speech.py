"""Predeclared UCI speech acquisition, neural training and INT8 deployment."""
import argparse
import hashlib
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.replies import collect
from axiom.learning.speech import train, transform, Voice
from axiom.quantisation.speech import encode, decode, export, inspect
from axiom.router.selection import order, gaussian
from axiom.runtime import ROOT
from datasets.utterances import corpus, summary, oracle, pool
from experiments.evidence import read, write, space, provenance, stats, contrast

CONFIG = ROOT/"configs/speech.json"
SOURCES = ["configs/speech.json","research/SPEECH_PROTOCOL.md","experiments/speech.py",
    "experiments/evidence.py","scripts/prepare_speech.py","datasets/utterances.py",
    "axiom/compiler/__init__.py","axiom/compiler/annotation.py","axiom/compiler/probes.py",
    "axiom/compiler/replies.py","axiom/learning/speech.py","axiom/quantisation/speech.py",
    "axiom/quantisation/__init__.py","axiom/learning/glyph.py","axiom/router/selection.py"]
WIDTH = {"two":2,"three":3,"four":4}
PAIRS = [("random-four","random-two"),("variance-four","random-four"),
         ("variance-four","variance-two"),("variance-four","variance-labels_4b")]


def names(cfg):
    return [a+"-"+b for a,b in product(cfg["orders"],cfg["acquisition"])]


def evidence(kind,indices,truth,b):
    trace = np.zeros((b,6),dtype="<u2")
    if kind in WIDTH:
        w = WIDTH[kind]
        chosen = indices[:2*b]
        result = collect(len(chosen),w,oracle(truth[chosen]),budget=b)
        trace[:] = result.transcript.questions
        labelled = np.array(result.transcript.labels)
        ok = labelled>=0
        ids,y = chosen[ok],labelled[ok]
        if result.fixed_bits!=b*w or result.coded_bits!=2*len(y):
            raise ArithmeticError("incorrect cost")
        cost = {"replies":b,"direct_labels":0,"raw_bits":w*b,"prefix_bits":result.coded_bits}
    elif kind in ("labels_3b","labels_4b"):
        ids = indices[:3*b//2 if kind=="labels_3b" else 2*b]
        y = truth[ids]
        cost = {"replies":0,"direct_labels":len(ids),"raw_bits":2*len(ids),"prefix_bits":2*len(ids)}
    else:
        raise ValueError("unsupported evidence")
    if len(set(ids))!=len(ids) or not np.array_equal(truth[ids],y):
        raise ArithmeticError("duplicated or incorrect label")
    return ids,y,trace,{**cost,"items":len(ids)}


def fit_kernel(gram,cross,ids,y,ridge):
    k = gram[np.ix_(ids,ids)]
    w = np.linalg.solve(k+ridge*np.eye(len(k)),np.eye(4)[y])
    return (cross[:,ids]@w).argmax(1)


def trial(cfg,first,seed,saved=None):
    t = perf_counter()
    x,y,source_ids = pool(first,seed,cfg)
    mean,std = transform(x,cfg["training"]["std_floor"])
    z = (x-mean)/std
    gram = gaussian(z,z)
    ranking = {}
    timings = {"prepare_s":perf_counter()-t}
    for strategy in cfg["orders"]:
        t = perf_counter()
        ranking[strategy] = order(gram,2*max(cfg["budgets"]),strategy,cfg["ridge"])
        timings[strategy+"_order_s"] = perf_counter()-t
    # Test rows are only ever used for the cross kernel and neural predictions.
    test,truth,test_ids = corpus(first,False)
    cross = gaussian((test-mean)/std,z)
    arrays = {"support_rows":source_ids.astype("<u2"),"test_rows":test_ids.astype("<u2"),
              "order":np.stack(list(ranking.values())).astype("<u2"),"truth":truth.astype("u1")}
    scores = {}
    for b in cfg["budgets"]:
        key = str(b)
        scores[key],timings[key] = {},{}
        questions,counts,models,losses,packed = [],[],[],[],[]
        kernel,neural,quantized = [],[],[]
        for name in names(cfg):
            strategy,kind = name.split("-")
            t = perf_counter()
            ids,targets,trace,cost = evidence(kind,ranking[strategy],y,b)
            timings[key][name] = {"acquisition_s":perf_counter()-t}
            t = perf_counter()
            predicted = fit_kernel(gram,cross,ids,targets,cfg["ridge"])
            timings[key][name]["kernel_s"] = perf_counter()-t
            kernel.append(predicted)
            questions.append(trace)
            counts.append(len(ids))
            entry = {**cost,"kernel":float((predicted==truth).mean())}
            if name in cfg["train_neural"]:
                i = cfg["train_neural"].index(name)
                if i!=len(models):
                    raise ValueError("inconsistent neural ordering")
                if saved is None:
                    t = perf_counter()
                    model,history,error = train(first,x[ids],targets,mean,std,seed,cfg["training"])
                    timings[key][name].update(neural_train_s=perf_counter()-t,max_torch_numpy_error=error)
                else:
                    model = Voice.restore(first,saved["states_"+key][i])
                    history = saved["losses_"+key][i]
                    if not np.array_equal(model.mean,mean) or not np.array_equal(model.std,std):
                        raise ValueError("speech normalisation changed")
                t = perf_counter()
                fp = model.logits(test).argmax(1)
                raw = encode(model)
                qi = decode(raw).logits(test).argmax(1)
                timings[key][name]["neural_fp_and_pack_and_int8_s"] = perf_counter()-t
                packed.append(np.frombuffer(raw,dtype="u1"))
                neural.append(fp)
                quantized.append(qi)
                models.append(model.flatten())
                losses.append(history)
                entry.update(fp32=float((fp==truth).mean()),int8=float((qi==truth).mean()),
                             action_changes=int((fp!=qi).sum()),model_sha256=hashlib.sha256(raw).hexdigest(),
                             dense_training_mac_proxy=3*cfg["training"]["steps"]*len(ids)*2592)
            scores[key][name] = entry
        for name,a in (("kernel",kernel),("fp32",neural),("int8",quantized),("int8_bytes",packed)):
            arrays[name+"_"+key] = np.stack(a).astype("u1")
        arrays.update({"queries_"+key:np.stack(questions),"counts_"+key:np.asarray(counts,dtype="<u2"),
                       "states_"+key:np.stack(models),"losses_"+key:np.stack(losses)})
    return arrays,scores,timings


def aggregate(cfg,records,b):
    entries = [r[str(b)] for r in records]
    table = {}
    for metric in ("items","kernel","fp32","int8"):
        keys = names(cfg) if metric in ("kernel","items") else cfg["train_neural"]
        values = {k:[row[k][metric] for row in entries] for k in keys}
        pairs = PAIRS.copy()
        if metric in ("kernel","items"):
            pairs.extend([("random-three","random-two"),("variance-three","variance-labels_3b"),
                ("random-four","random-labels_4b"),("variance-four","farthest-four")])
        table[metric] = {"summary":{k:stats(v) for k,v in values.items()},
            "paired":{a+" vs "+c:contrast(values[a],values[c]) for a,c in pairs}}
    return table


def chosen(archive,cfg):
    target = cfg["deployment"]
    i = cfg["train_neural"].index(target["choice"])
    key = str(target["budget"])
    truth = archive["truth"]
    pred = archive["int8_"+key][i]
    conf = np.bincount(4*truth+pred,minlength=16).reshape(4,4)
    details = {"n":len(truth),"correct":int((pred==truth).sum()),"confusion_true_by_pred":conf.tolist()}
    return archive["int8_bytes_"+key][i].tobytes(),details


def trial_file(output,first,seed):
    return output/f"voice-{first}-{seed}.npz"


def run(output,check=False,retrain=False,export_root=None,smoke=False,resume=False):
    t0 = perf_counter()
    cfg = read(CONFIG)
    seeds = cfg["seeds"][:1] if smoke else cfg["seeds"]
    source = provenance(SOURCES)
    plan = {"config":cfg,"source_sha256":source["source_sha256"],"seeds":seeds,"smoke":smoke}
    if check or resume:
        if plan!=read(output/"plan.json"):
            raise ValueError("training plan or implementation changed")
        if resume and (output/"receipt.json").exists():
            raise ValueError("this campaign is already complete")
    else:
        space(ROOT)
        output.mkdir(exist_ok=False,parents=True)
        write(output/"plan.json",plan)
    if (retrain and not check) or (resume and check) or (smoke and export_root):
        raise ValueError("incompatible options")
    if retrain or not check:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        source["torch"] = str(torch.__version__)
    result = {"config":cfg,"seeds":seeds,"smoke":smoke,"kernel_order":names(cfg),
              "neural_order":cfg["train_neural"],"groups":{},"archive_sha256":{}}
    for abc in cfg["alphabets"]:
        key = "".join(map(str,abc))
        first = abc[0]
        group = {"source":summary(first),"individual":[]}
        for seed in seeds:
            path = trial_file(output,first,seed)
            rowpath = path.with_suffix(".json")
            if check or (resume and rowpath.exists()):
                row = read(rowpath)
                if hash_file(path)!=row["sha256"] or row["seed"]!=seed or row["alphabet"]!=abc:
                    raise ValueError("invalid saved trial")
                with np.load(path,allow_pickle=False) as loaded:
                    saved = {k:loaded[k] for k in loaded.files}
                arrays,score,_ = trial(cfg,first,seed,None if retrain else saved)
                if (score!=row["score"] or set(saved)!=set(arrays)
                        or any(not np.array_equal(saved[k],v) for k,v in arrays.items())):
                    raise ArithmeticError(f"speech replay diverged in {path}")
            else:
                space(ROOT)
                arrays,score,times = trial(cfg,first,seed)
                if path.exists():
                    raise FileExistsError("unregistered trial, use a new output directory")
                with path.open("xb") as out:
                    np.savez_compressed(out,**arrays)
                row = {"alphabet":abc,"seed":seed,"score":score,"timing":times,
                       "sha256":hash_file(path),"revision":source["revision"]}
                write(rowpath,row,compact=True)
            result["archive_sha256"][path.name] = hash_file(path)
            result["archive_sha256"][rowpath.name] = hash_file(rowpath)
            group["individual"].append(score)
            if seed==cfg["deployment"]["seed"]:
                raw,entry = chosen(arrays,cfg)
                entry.update(sha256=hashlib.sha256(raw).hexdigest(),model_bytes=len(raw))
                if export_root is not None:
                    folder = export_root/("AXIOM-VOICE-"+key)
                    if not check and not (resume and folder.exists()):
                        export(folder,raw)
                    if not inspect(folder)["ok"] or (folder/"voice.axs").read_bytes()!=raw:
                        raise ValueError("incorrect speech export")
                group["deployment"] = entry
            print(key,seed,"ok",flush=True)
        group["budgets"] = {str(b):aggregate(cfg,group["individual"],b) for b in cfg["budgets"]}
        result["groups"][key] = group
        selected = group["budgets"][str(cfg["primary_budget"])]["kernel"]["paired"]
        print(key,[(k,v["mean"],v["ci95"]) for k,v in list(selected.items())[:2]],flush=True)
    for title,(a,c) in zip(("primary","acquisition"),PAIRS):
        result[title+"_gate"] = None if smoke else all(
            g["budgets"][str(cfg["primary_budget"])]["kernel"]["paired"][a+" vs "+c]["ci95"][0]>0
            for g in result["groups"].values())
    if check:
        if result!=read(output/"receipt.json"):
            raise ValueError("speech aggregate mismatch")
    else:
        write(output/"runtime.json",{"seconds_this_invocation":perf_counter()-t0,
            "source":source,"resumed":resume},compact=True)
        write(output/"receipt.json",result,compact=True)
    print("primary",result["primary_gate"],"acquisition",result["acquisition_gate"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--export-root",type=Path)
    for k in ("check","retrain","resume","smoke"):
        p.add_argument("--"+k,action="store_true")
    run(**vars(p.parse_args()))
