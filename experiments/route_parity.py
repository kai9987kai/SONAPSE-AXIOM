"""Read-only native validation on both released seed-211 models and all eight route policies."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from axiom.runtime import ROOT
from axiom.runtime.motion import encode, output, simulate
from environments.contact import ARMS, FIELDS
from environments.courier import Courier
from experiments.evidence import read, write, provenance, space
from experiments.exg_native import STUDY, expected, targets, packets, model_path
from experiments.lab_native import machine
from experiments.loop import shard
from experiments.route_build import COMMANDS, fingerprint, require, execute

BASE = ROOT/"reports"
OUTPUT = BASE/"route-parity-v1"
PIN = {
    "exg-native-v1/receipt.json":"873fce674064067bbbbb20e732ec08ea85bebbe86bca88b78ded0384fa292210",
    "exg-test-v1/receipt.json":"734a45cc1b1b75915388af2257bcb94a2e10b2f76b11697c7ee4382f377bcb8f",
    "route-win-v1/build.json":"b41bd773b259b39161b66a09f483a4a4bbce14cdce33b33c8172f9b8411f7aa9",
    "loop-results-v1/receipt.json":"f8c36afedab610aa99c27affec844e2dc031e9823615a2d4fc3790d25778a908",
    "contact-v1/receipt.json":"c297c953bde69d9157a70481b3238437b5ded2f2336c31a979f8eacb85b6283c",
}
SOURCES = ["experiments/route_parity.py","experiments/route_build.py","experiments/exg_native.py",
           "experiments/courier_native.py","experiments/sensors_native.py","experiments/evidence.py",
           "experiments/loop.py","experiments/lab_native.py","research/ROUTE_VALIDATION.md",
           "scripts/export_ranked.py","environments/contact.py","environments/courier.py",
           "environments/loop.py","environments/__init__.py","axiom/compiler/loop.py",
           "axiom/memory/contacts.py","axiom/runtime/motion.py","native/c99/route_cli.c",
           "native/c99/loop.c","native/c99/contact.c","reports/loop-results-v1/models.csv",
           *("reports/"+k for k in PIN)]


def programs(arch):
    for path, pin in PIN.items():
        require(fingerprint(BASE/path)["sha256"] == pin, path)
    info=read(BASE/"route-win-v1/build.json")
    require(provenance(info["source"]["source_sha256"])["source_sha256"] == info["source"]["source_sha256"],
            "changed route sources")
    gate={row["machine"]:row for row in read(BASE/"exg-native-v1/receipt.json")["commands"]}
    pairs={}
    for key in COMMANDS if arch=="both" else [arch]:
        a,b=gate[key],info["programs"][key]
        pred,route=BASE/"exg-native-v1"/a["file"],BASE/"route-win-v1"/b["name"]
        for exe,row in ((pred,a),(route,b)):
            require(fingerprint(exe)=={"bytes":row["bytes"],"sha256":row["sha256"]},exe.name)
            require(machine(exe)==key,"incorrect machine")
        pairs[key]=(pred,route)
    return pairs


def payload(key, data, schedule, start, end):
    part={k:data[k][start:end] for k in ("missing","visual_ids","voice_ids")}
    part["links"]=data["links"][:,start:end]
    return "".join(packets(key,part,schedule)).encode("ascii")


def describe(rows):
    return b"".join((" ".join(map(str,row))+"\n").encode("ascii") for row in rows.tolist())


def predict(exe, key, features):
    folder=model_path(key)
    invocation=[exe,folder/"model.axf",folder/"rank.exg","154","128"]
    result=subprocess.run(invocation,input=features,timeout=180,capture_output=True,check=True)
    return result.stdout


def neural_batch(key, data, j, start, instructions, pairs, scratch):
    n=len(instructions)
    require(start%128==0 and n%128==0,"stream alignment")
    end=start+n
    features=payload(key,data,j,start,end)
    prediction=describe(instructions)
    metrics=np.empty((n,len(ARMS),len(FIELDS)),dtype="<u2")
    tape=np.full((n,len(ARMS),240),255,dtype="u1")
    layouts,actions=[],[]
    for i,(seed,side,value) in enumerate(zip(data["world_seed"][start:end],data["side"][start:end],
                                              instructions[:,0],strict=True)):
        board=Courier(int(seed),int(side))
        layouts.append(encode(board))
        lines,stats=simulate(board,int(value))
        actions.append(lines)
        metrics[i]=stats
        for a,line in enumerate(lines.splitlines()):
            path=line.rsplit(b" ",1)[1]
            require(len(path)==stats[a][1],"bad action length")
            tape[i,a,:len(path)]=np.frombuffer(path.translate(TRANSLATE),dtype="u1")
    maps=b"".join(layouts)
    scratch.write_bytes(maps)
    reference=b"".join(actions)
    for host,(gate,route) in pairs.items():
        raw=predict(gate,key,features)
        require(raw.replace(b"\r\n",b"\n")==prediction,(key,j,start,host,"decision mismatch"))
        require(execute(route,scratch,raw)==reference,(key,j,start,host,"route mismatch"))
    correct=instructions[:,0]==data["truth"][start:end]
    require(np.array_equal(metrics[correct,0,0],data["returns"][0,start:end][correct]),"original routes")
    require(np.all(tape[metrics[:,0,0]==1][:,[1,3,4,5,6,7]]==tape[metrics[:,0,0]==1][:,:1]),
            "an originally successful path changed")
    return {"decisions":instructions, "metrics":metrics, "tape":tape,
            "truth":data["truth"][start:end]}, {
        name:sha256(content).hexdigest() for name,content in
        [("features",features),("boards",maps),("predictions",prediction),("routes",reference)]}


TRANSLATE=bytes.maketrans(b"SENW.P",bytes(range(6)))


def assigned(block, pairs, scratch):
    folder=BASE/"contact-v1"
    name=f"contact-{block:02d}.npz"
    require(fingerprint(folder/name)==read(folder/"receipt.json")["shards"][name],"assigned fixture")
    with np.load(folder/name,allow_pickle=False) as arr:
        cases,metrics,tapes=arr["cases"],arr["metrics"],arr["tape"]
    layouts,orders,want=[],[],[]
    for row,entries,paths in zip(cases,metrics,tapes,strict=True):
        _,side,seed,a,b,c,d,phase,period,_=map(int,row)
        board=Courier(seed,side)
        require(period==len(board.track),"track length")
        board.track=board.track[phase:]+board.track[:phase]
        layouts.append(encode(board))
        value=64*a+16*b+4*c+d
        orders.append(str(value)+"\n")
        for arm,stats,steps in zip(ARMS,entries,paths,strict=True):
            want.append(output(arm,value,stats.tolist(),steps[:stats[1]].tobytes()))
    maps,inputs,reference=b"".join(layouts),"".join(orders).encode("ascii"),b"".join(want)
    scratch.write_bytes(maps)
    for host,(_,exe) in pairs.items():
        require(execute(exe,scratch,inputs,extra=["assigned"])==reference,(host,block,"assigned mismatch"))
    return {"rows":len(cases), "actions":int(metrics[:,:,1].sum()),
            "boards":sha256(maps).hexdigest(),"orders":sha256(inputs).hexdigest(),
            "routes":sha256(reference).hexdigest()}


def prior():
    source=BASE/"loop-results-v1/models.csv"
    require(fingerprint(source)["sha256"]==read(source.parent/"receipt.json")["tables"]["models.csv"],"score table")
    with source.open(encoding="utf8",newline="") as fp:
        return {(r["group"],r["schedule"],r["arm"]):int(r["successful"]) for r in csv.DictReader(fp)
                if r["seed"]=="211" and r["model"]=="constrained"}


def panel(key, schedule, batches):
    rows=np.concatenate([batch[0] for batch in batches])
    labels=np.concatenate([batch[1] for batch in batches])
    correct=rows==labels
    measure=np.concatenate([batch[2] for batch in batches]).astype(int)
    scores={"rows":len(correct),"correct_order":int(correct.sum()),"actions":int(measure[:,:,1].sum()),
            "policies":{}}
    expected_scores=prior()
    for j,name in enumerate(ARMS):
        result=measure[:,j,0].astype(bool)
        success=correct & result
        original=correct & (measure[:,0,0]==1)
        if name in ("local","six","wait"):
            require(success.sum()==expected_scores[key,schedule,name],"different earlier score")
        scores["policies"][name]={"returned":int(result.sum()),"delivered":int(success.sum()),
            "wrong_order_returns":int((result&~correct).sum()),"gained":int((success&~original).sum()),
            "lost":int((original&~success).sum()),"actions":int(measure[:,j,1].sum()),
            "triggers":int((measure[:,j,5]!=0).sum())}
    return scores


def validate(dest,arch,check=False,quick=False):
    if os.name!="nt":
        raise RuntimeError("Windows bundle check requires Windows")
    start=perf_counter()
    source=provenance(SOURCES)
    pairs=programs(arch)
    study=read(STUDY/"receipt.json")
    cfg=study["config"]
    require((cfg["deployment_seed"],cfg["length"],cfg["test_streams"])==(211,128,160),"unexpected stream")
    if not quick and not check:
        dest.mkdir(exist_ok=False,parents=True)
    report={"format":"axiom-route-parity-v1","policies":list(ARMS),"fields":list(FIELDS),
            "seed":211,"inputs":PIN,"neural":{},"assigned":[]}
    timing=[]
    def budget():
        space(ROOT,150_000_000)
        require(perf_counter()-start<7200,"validation exceeded time budget")
    with TemporaryDirectory(prefix="axn-parity-") as temp:
        scratch=Path(temp)/"maps.axn"
        for key in ("0123","6789"):
            data=targets(study,key)
            for j,schedule in enumerate(cfg["schedule"]):
                desired=expected(data,0,j,128)
                index={}
                batches=[]
                for block in range(1 if quick else 20):
                    then=perf_counter()
                    budget()
                    name=f"{key}-{schedule}-{block:02d}.npz"
                    pos=1024*block
                    arr,hashes=neural_batch(key,data,j,pos,desired[pos:pos+(128 if quick else 1024)],pairs,scratch)
                    if not quick:
                        index[name]={"canonical":hashes,**shard(dest/name,arr,check)}
                    batches.append((arr["decisions"][:,0],arr["truth"],arr["metrics"]))
                    timing.append(perf_counter()-then)
                    print(name,len(arr["truth"]),"trips checked",f"{timing[-1]:.2f}s",flush=True)
                if not quick:
                    report["neural"][key+"-"+schedule]={**panel(key,schedule,batches),"shards":index}
        for block in range(1 if quick else 32):
            budget()
            then=perf_counter()
            report["assigned"].append(assigned(block,pairs,scratch))
            timing.append(perf_counter()-then)
            print("assigned",block,f"{timing[-1]:.2f}s",flush=True)
    require(source["source_sha256"]==provenance(SOURCES)["source_sha256"],"source drift")
    if quick:
        print("Native pipeline smoke check passed",list(pairs))
        return
    report["neural_rows"]=sum(a["rows"] for a in report["neural"].values())
    report["neural_actions"]=sum(a["actions"] for a in report["neural"].values())
    report["assigned_rows"]=sum(a["rows"] for a in report["assigned"])
    report["assigned_actions"]=sum(a["actions"] for a in report["assigned"])
    require((report["neural_rows"],report["assigned_rows"],report["assigned_actions"])==
            (81920,32768,15347221),"unexpected totals")
    report["mismatches"]=0
    if check:
        require(read(dest/"receipt.json")==report,"different pipeline result")
        require(read(dest/"runtime.json")["source"]["source_sha256"]==source["source_sha256"],"source changes")
    else:
        write(dest/"receipt.json",report)
        write(dest/"runtime.json",{"source":source,"platforms":list(pairs),"seconds":perf_counter()-start,
              "batch_seconds":timing,"scope":"Known test inputs and deployed seed only. Reuse of observations "
              "and worlds across policies, architectures and schedules. Action sequences checked separately "
              "on each platform. Time includes Python simulation and file I/O."})
    print("Verified",report["neural_actions"],"predicted and",report["assigned_actions"],
          "assigned actions per platform",list(pairs),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--arch",choices=("x64","arm64","both"),required=True)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--quick",action="store_true")
    g.add_argument("--check",action="store_true")
    args=p.parse_args()
    validate(args.output,args.arch,args.check,args.quick)
