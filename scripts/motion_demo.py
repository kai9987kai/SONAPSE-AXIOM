"""Build compact, offline motion examples from the same EXG1 assets, with no network access."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from axiom.contact_lab import archived
from axiom.runtime import ROOT
from axiom.runtime.motion import encode, simulate
from environments.courier import Courier
from experiments.exg_native import targets, expected, STUDY
from experiments.route_build import require
from experiments.route_parity import payload
from scripts.package_lab import serialize

SITE = ROOT/"dashboard/offline"
GATE = ROOT/"exports/SONAPSE-AXIOM-gate-windows.zip"
GATE_SHA = "b66bcd71ee057b6bfe5ef7ae8f2b7ddc86b030d3d6861be0734d547ce2b9ae30"
EXAMPLES = [320,18,1090,9044,6485,14447,22165,32768]


def gate_bundle():
    data=GATE.read_bytes()
    require(sha256(data).hexdigest()==GATE_SHA,"different EXG1 archive")
    with ZipFile(BytesIO(data)) as z:
        return {k:z.read(k) for k in z.namelist()}


def group(title,key):
    return {"title":title,"key":key,"boards":[],"ids":[],"orders":[],"states":[],
            "truth":[],"routes":[]}


def append(g,index,env,decision,incoming,truth):
    g["boards"].append(encode(env).decode("ascii").rstrip())
    g["ids"].append(index)
    g["orders"].append(decision)
    g["states"].append(incoming)
    g["truth"].append(truth)
    lines=simulate(env,decision[0])[0].decode("ascii").splitlines()
    g["routes"].append(lines)


def examples(gate):
    ev=json.loads((STUDY/"receipt.json").read_bytes())
    examples={"focus":group("Selected trips · 0–3","0123"),"0123":group("First 32 · 0–3","0123"),
              "6789":group("First 32 · 6–9","6789"),"assigned":group("Assigned orders · 8 cases",None)}
    files={}
    for key in ("0123","6789"):
        data=targets(ev,key)
        desired=expected(data,0,0,128)
        require(gate["samples/"+key+".txt"]==payload(key,data,0,0,32),"feature samples changed")
        def add(target,index):
            t=index-1
            board=Courier(int(data["world_seed"][t]),int(data["side"][t]))
            incoming=int(desired[t-1,1]) if t%128 else 154
            append(examples[target],index,board,desired[t].tolist(),incoming,int(data["truth"][t]))
        for index in range(1,33):
            add(key,index)
        if key=="0123":
            for index in (49,110,23):
                add("focus",index)
                files[f"samples/trip-{index}.txt"]=payload(key,data,0,index-1,index)
                files[f"samples/trip-{index}.axn"]=(examples["focus"]["boards"][-1]+"\n").encode("ascii")
    for index in EXAMPLES:
        (_,n,seed,a,b,c,d,phase,_,_),_,_,_=archived(index)
        board=Courier(seed,n)
        board.track=board.track[phase:]+board.track[:phase]
        value=64*a+16*b+4*c+d
        append(examples["assigned"],index,board,[value],None,value)
    for key,g in examples.items():
        files["samples/"+key+".axn"]=("\n".join(g["boards"])+"\n").encode("ascii")
        files["samples/"+key+".routes"]=("\n".join(line for sample in g["routes"] for line in sample)+"\n").encode("ascii")
    files["samples/assigned.txt"]=("\n".join(str(row[0]) for row in examples["assigned"]["orders"])+"\n").encode("ascii")
    files["samples/decisions.json"]=serialize({key:{k:v for k,v in g.items() if k not in ("boards","routes")}
                                                for key,g in examples.items()})
    return files,examples


def viewer(examples):
    page=(SITE/"index.html").read_text(encoding="utf8")
    contents={"@STYLE@":(SITE/"style.css").read_text(encoding="utf8"),
              "@DATA@":json.dumps(examples,separators=(",",":"),ensure_ascii=False).replace("<","\\u003c"),
              "@CHECK@":(SITE/"check.js").read_text(encoding="utf8"),
              "@APP@":(SITE/"app.js").read_text(encoding="utf8")}
    for key,body in contents.items():
        require(page.count(key)==1,key)
        page=page.replace(key,body)
    return page.encode("utf8")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    dest=p.parse_args().file
    files,groups=examples(gate_bundle())
    with dest.open("xb") as fp:
        fp.write(viewer(groups))
    print(dest.name, dest.stat().st_size, "bytes")
