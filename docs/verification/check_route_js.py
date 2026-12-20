"""Replay the browser's local AXN1 solver via Node, away from the browser UI.

Uses the checked-in JS source with a small fixed driver, never executes the
recorded content. Python regenerates board geometry and serialises saved
actions. The JS solver receives the predicted order but no requested label.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np

from axiom.runtime.motion import encode
from environments.courier import Courier
from scripts.loop_report import ROOT, digest, read, check
from scripts.contact_report import ARMS

CORE=ROOT/"dashboard/offline/check.js"
VIEW=ROOT/"exports/SONAPSE-AXIOM-route.html"
DATA=ROOT/"reports"
INVOKE=r"""
const lines=require("fs").readFileSync(0,"ascii").trimEnd().split("\n");
if(!lines.length||lines.length%9)throw Error("incomplete record");
let actions=0,done=0;
for(let i=0;i<lines.length;i+=9){
  let word;
  for(let arm=0;arm<8;arm++){
    const result=MotionCheck.verify(lines[i],lines[i+1+arm]);
    if(result.policy!==MotionCheck.policies[arm]||(arm&&result.value!==word))throw Error("order or policy");
    word=result.value;
    actions+=result.tape.length;
    done+=result.metrics[0];
  }
}
console.log(JSON.stringify({actions,done,routes:8*lines.length/9}));
"""


def digest_bytes(x):
    return sha256(x).hexdigest()


def generate(phase):
    if phase=="assigned":
        folder=DATA/"contact-v1"
        ref=read(folder/"receipt.json")
        check(tuple(ref["arms"])==ARMS,"policy order")
        for name,meta in sorted(ref["shards"].items()):
            file=folder/name
            check(digest(file)==meta["sha256"],name)
            with np.load(file,allow_pickle=False) as z:
                cases,m,t=z["cases"],z["metrics"],z["tape"]
            orders=cases[:,3:7] @ np.array([64,16,4,1])
            yield name,cases[:,[1,2,7]],orders,m,t,None
    else:
        folder=DATA/"route-parity-v1"
        ref=read(folder/"receipt.json")
        check(tuple(ref["policies"])==ARMS,"policy order")
        old=read(DATA/"exg-test-v1/receipt.json")
        for alphabet in ("0123","6789"):
            archive=DATA/"exg-test-v1"/(alphabet+".npz")
            check(digest(archive)==old["groups"][alphabet]["archive_sha256"],"board digest")
            with np.load(archive,allow_pickle=False) as z:
                worlds=np.column_stack((z["side"],z["world_seed"],np.zeros(len(z["side"]),dtype=int)))
            for schedule in ("drift","independent"):
                group=ref["neural"][alphabet+"-"+schedule]
                for index,(name,meta) in enumerate(sorted(group["shards"].items())):
                    file=folder/name
                    check(digest(file)==meta["sha256"],name)
                    with np.load(file,allow_pickle=False) as z:
                        orders,m,t=z["decisions"][:,0],z["metrics"],z["tape"]
                    yield name,worlds[index*1024:(index+1)*1024],orders,m,t,meta["canonical"]


def materialise(worlds,orders,m,t):
    layouts=[]
    actions=[]
    translation=bytes.maketrans(bytes(range(6)),b"SENW.P")
    for i,(n,seed,phase) in enumerate(worlds.tolist()):
        env=Courier(seed,n)
        env.track=env.track[phase:]+env.track[:phase]
        layouts.append(encode(env))
        group=[]
        for j,name in enumerate(ARMS):
            row=m[i,j].tolist()
            tape=t[i,j,:row[1]].tobytes().translate(translation)
            group.append(f"{name} {orders[i]} ".encode()+" ".join(map(str,row)).encode()+b" "+tape+b"\n")
        actions.append(b"".join(group))
    return layouts,actions


def run(phase,node,output,preview):
    start=perf_counter()
    if output and output.exists():
        raise FileExistsError(output)
    core=CORE.read_bytes()
    check(VIEW.read_bytes().count(core)==1,"viewer has a different reference")
    version=subprocess.check_output([node,"--version"],text=True,timeout=30).strip()
    rows=[]
    with TemporaryDirectory(prefix="axn-js-") as tmp:
        app=Path(tmp)/"checker.cjs"
        app.write_bytes(core+b"\n"+INVOKE.encode())
        for name,boards,orders,m,t,canonical in generate(phase):
            then=perf_counter()
            check(then-start<10800,"time budget exceeded")
            check(len(boards)==len(orders)==len(m)==len(t)==1024,"shard size")
            layouts,actions=materialise(boards,orders,m,t)
            hashes={"boards":digest_bytes(b"".join(layouts)),"routes":digest_bytes(b"".join(actions))}
            if canonical:
                check(all(hashes[k]==canonical[k] for k in hashes),"native replay differs")
            payload=b"".join(b+r for b,r in zip(layouts,actions,strict=True))
            proc=subprocess.run([node,app],input=payload,stdout=subprocess.PIPE,cwd=tmp,timeout=180,check=True)
            actual=json.loads(proc.stdout)
            check(actual=={"actions":int(m[:,:,1].sum()),"done":int(m[:,:,0].sum()),"routes":8192},"JS totals")
            rows.append({"name":name,**actual,"canonical":hashes,"seconds":perf_counter()-then})
            print(name,actual["actions"],"actions",f"{rows[-1]['seconds']:.2f}s",flush=True)
            if preview:
                return
    check(len(rows)==(32 if phase=="assigned" else 80),"missing shards")
    report={"format":"axiom-route-js-replay-v1","phase":phase,"runtime":version,"checker_sha256":digest(Path(__file__)),
            "viewer_sha256":digest(VIEW),"core_sha256":digest(CORE),"batches":rows,"seconds":perf_counter()-start,
            "utc":datetime.now(timezone.utc).isoformat(),"actions":sum(r["actions"] for r in rows),
            "routes":sum(r["routes"] for r in rows),"scope":"Full trajectory solver under Node. "
            "Shared Python world generator. No browser interaction or neural forward pass."}
    if output:
        with output.open("x",encoding="utf8",newline="\n") as fp:
            json.dump(report,fp,indent=2,sort_keys=True)
            fp.write("\n")
    print("JS verification passed",phase,report["routes"],"routes",report["actions"],"actions")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("assigned","neural"),required=True)
    p.add_argument("--node",default="node")
    p.add_argument("--output",type=Path)
    p.add_argument("--preview",action="store_true",help="Only the first 1,024 cases, without a receipt.")
    args=p.parse_args()
    run(**vars(args))
