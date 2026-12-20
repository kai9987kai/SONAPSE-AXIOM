"""Score native motion traces independently with NumPy. No model or application imports."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import math

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"reports"
RAW=DATA/"route-parity-v1"
OUT=DATA/"route-results-v1"
EXG=DATA/"exg-test-v1"
LABELS=("local","six","wait","first","streak","count","hybrid","bank")
SCHEDULES=("drift","independent")
FIELDS=("returned","ticks","moves","cargo","walls","trigger","searches","senses")
T159=1.9749962127674756


def check(ok, what):
    if not ok:
        raise ValueError("inconsistent "+str(what))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def decision_matrix(z, methods, j):
    # Independent reconstruction of the expected decision columns for the deployed seed.
    predictions=z["orders"][0,j]
    post=z["constrained"][0,j]
    before=np.r_[154,post[:-1]].astype(int)
    before[::128]=154
    incoming=np.maximum(0,(before-155)//24+1)
    frame=predictions[methods.index("frame")]
    ids=np.arange(len(frame))[:,None]
    positions=np.where(z["missing"])[1].reshape(len(frame),2)
    check(np.all(z["missing"].sum(1)==2),"missing speech")
    digits=((frame[:,None]>>np.array([6,4,2,0]))&3).copy()
    digits[ids,positions]=digits[ids,positions[:,::-1]]
    mirror=digits@np.array([64,16,4,1])
    return np.column_stack([predictions[methods.index("constrained")],post,frame,mirror,
               predictions[methods.index("strict155")],incoming,z["ranks"][0,j],incoming==4]).astype("u1")


def inspect(file, ref, desired, truth, side):
    check(digest(file)==ref["sha256"] and file.stat().st_size==ref["bytes"],file.name)
    with np.load(file,allow_pickle=False) as arr:
        m,t,d,y=(arr[k] for k in ("metrics","tape","decisions","truth"))
    check(m.shape==(1024,8,8) and m.dtype=="<u2","measurements")
    check(t.shape==(1024,8,240) and t.dtype=="u1","paths")
    check(d.dtype=="u1" and np.array_equal(d,desired),"predictions")
    check(y.dtype=="u1" and np.array_equal(y,truth),"labels")
    m=m.astype("i4")
    done,ticks,moves,cargo,walls,trigger,searches,senses=m.transpose(2,0,1)
    bound=12*side[:,None].astype("i4")
    check(np.all((done==0)|(done==1)) and np.all((done==1)|(ticks==bound)),"timeout")
    check(np.all((ticks>0)&(ticks<=bound)&(trigger<=ticks)&(senses<=ticks)),"deadline")
    check(np.all((done==0)|(cargo==4)) and np.all(cargo<=4),"pickups")
    check(np.all((searches>=ticks-cargo)&(searches<=ticks-cargo+senses)),"search counts")
    check(np.all(walls<=side[:,None].astype("i4")**2//5),"terrain")
    check(np.all(np.where(np.arange(240)<ticks[...,None],t<6,t==255)),"action range")
    check(np.array_equal((t<4).sum(2),moves) and np.array_equal((t==5).sum(2),cargo),"tape counters")
    check(not trigger[:,[0,2]].any(),"switch on unmonitored policy")
    ok=done[:,0]==1
    for j in [1,3,4,5,6,7]:
        check(not trigger[ok,j].any() and np.array_equal(t[ok,j],t[ok,0]),"protected route")
        cut=np.where(trigger[:,j]==0,240,trigger[:,j]-(j!=1))
        prefix=np.arange(240)<cut[:,None]
        check(np.array_equal(t[:,j][prefix],t[:,0][prefix]),"prefix")
    # Compare with the byte streams that both native targets were required to reproduce.
    before=sha256()
    after=sha256()
    for word,rows,paths in zip(d.tolist(),m.tolist(),t,strict=True):
        before.update((" ".join(map(str,word))+"\n").encode("ascii"))
        for label,row,path in zip(LABELS,rows,paths,strict=True):
            fields=" ".join([label,str(word[0]),*map(str,row)])
            seq=path[:row[1]].tobytes().translate(TRANSLATE)
            after.update(fields.encode("ascii")+b" "+seq+b"\n")
    check(before.hexdigest()==ref["canonical"]["predictions"],"prediction stream")
    check(after.hexdigest()==ref["canonical"]["routes"],"action stream")
    return m


TRANSLATE=bytes.maketrans(bytes(range(6)),b"SENW.P")


def difference(streams):
    check(streams.shape==(160,),"paired streams")
    rates=streams/128
    mean=math.fsum(rates)/len(rates)
    sd=math.sqrt(math.fsum((v-mean)**2 for v in rates)/(len(rates)-1))
    half=sd*T159/math.sqrt(160)
    return {"mean":mean,"sd":sd,"ci95":[mean-half,mean+half],"dz":mean/sd if sd else None,
            "positive":int((rates>0).sum()),"ties":int((rates==0).sum()),"negative":int((rates<0).sum())}


def aggregate(m, right, prior, key, schedule, reported, rows):
    baseline=right & (m[:,0,0]==1)
    correct=right.reshape(160,128).sum(1)
    check(reported["correct_order"]==int(right.sum()) and reported["rows"]==len(right),"order count")
    check(reported["actions"]==int(m[:,:,1].sum()),"total activity")
    data={"n":len(right),"correct":int(right.sum()),"arms":{}}
    for j,arm in enumerate(LABELS):
        back=m[:,j,0]==1
        delivery=right & back
        values={"returned":back, "delivered":delivery, "wrong_order_returns":back&~right,
                "gained":delivery&~baseline,"lost":~delivery&baseline,"actions":m[:,j,1],
                "triggers":m[:,j,5]!=0}
        sums={k:v.reshape(160,128).sum(1) for k,v in values.items()}
        result={k:int(v.sum()) for k,v in sums.items()}
        check(result==reported["policies"][arm],(key,schedule,arm))
        if arm in ("local","six","wait"):
            check(result["delivered"]==prior[key,schedule,arm],"earlier factorised delivery")
        for i in range(160):
            rows.append({"digits":key,"schedule":schedule,"seed":211,"stream":i+1,"policy":arm,
                         "n":128,"correct_order":int(correct[i]),**{k:int(v[i]) for k,v in sums.items()}})
        result["versus_local"]=difference(sums["gained"]-sums["lost"])
        data["arms"][arm]=result
    return data


def recount():
    ref=read(RAW/"receipt.json")
    runtime=read(RAW/"runtime.json")
    check(ref["format"]=="axiom-route-parity-v1" and tuple(ref["policies"])==LABELS and
          tuple(ref["fields"])==FIELDS and ref["seed"]==211 and ref["mismatches"]==0,"contract")
    check(set(runtime["platforms"])=={"x64","arm64"},"platforms")
    for relative,h in runtime["source"]["source_sha256"].items():
        check(digest(ROOT/relative)==h,relative)
    for relative,h in ref["inputs"].items():
        check(digest(DATA/relative)==h,relative)
    original=read(EXG/"receipt.json")
    earlier=DATA/"loop-results-v1/models.csv"
    check(digest(earlier)==read(earlier.parent/"receipt.json")["tables"]["models.csv"],"earlier score table")
    with earlier.open(encoding="utf8",newline="") as fp:
        prior={(r["group"],r["schedule"],r["arm"]):int(r["successful"]) for r in csv.DictReader(fp)
               if r["model"]=="constrained" and r["seed"]=="211"}
    streams=[]
    panels={}
    for key in ("0123","6789"):
        src=EXG/(key+".npz")
        record=original["groups"][key]
        check(digest(src)==record["archive_sha256"] and record["models"][0]["seed"]==211,"model")
        with np.load(src,allow_pickle=False) as ds:
            for j,schedule in enumerate(SCHEDULES):
                report=ref["neural"][key+"-"+schedule]
                answers=decision_matrix(ds,original["methods"],j)
                groups=[]
                for k in range(20):
                    name=f"{key}-{schedule}-{k:02d}.npz"
                    s=slice(1024*k,1024*(k+1))
                    groups.append(inspect(RAW/name,report["shards"][name],answers[s],ds["truth"][s],ds["side"][s]))
                measurements=np.concatenate(groups)
                right=answers[:,0]==ds["truth"]
                saved=ds[schedule+"_delivery"][0,original["methods"].index("constrained")]
                actual=(right & (measurements[:,0,0]==1)).reshape(160,128).sum(1)
                check(np.array_equal(saved,actual),"original stream scores")
                panels[key+"-"+schedule]=aggregate(measurements,right,prior,key,schedule,report,streams)
    out=io.StringIO(newline="")
    writer=csv.DictWriter(out,fieldnames=list(streams[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(streams)
    table=out.getvalue().encode()
    actions=sum(r["actions"] for p in panels.values() for r in p["arms"].values())
    check(actions==ref["neural_actions"] and sum(p["n"] for p in panels.values())==ref["neural_rows"]==81920,
          "neural total")
    check(sum(r["actions"] for r in ref["assigned"])==ref["assigned_actions"]==15347221,"assigned actions")
    check(sum(r["rows"] for r in ref["assigned"])==ref["assigned_rows"]==32768,"assigned rows")
    receipt={"format":"axiom-route-scores-v1","deployed_seed":211,"score_sha256":digest(Path(__file__)),
             "raw_sha256":digest(RAW/"receipt.json"),"streams_sha256":sha256(table).hexdigest(),
             "groups":panels,"neural_actions_per_platform":actions,"neural_routes_per_platform":81920*8,
             "assigned_actions_per_platform":ref["assigned_actions"],"assigned_routes_per_platform":32768*8,
             "scope":"Deployment check. 160 paired streams of 128 trips per cell, same released sensors "
             "and previously evaluated inputs. Stream intervals are conditional on this one fit. No "
             "new model comparison or independent replications across architectures."}
    return {"streams.csv":table,"receipt.json":(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--output",type=Path,default=OUT)
    args=p.parse_args()
    files=recount()
    if not args.check:
        args.output.mkdir(exist_ok=False,parents=True)
    for name,raw in files.items():
        path=args.output/name
        if args.check:
            check(path.read_bytes()==raw,name)
        else:
            with path.open("xb") as fp:
                fp.write(raw)
    report=json.loads(files["receipt.json"])
    print("Recounted",report["neural_actions_per_platform"],"neural-pipeline actions per target")
    for group,r in report["groups"].items():
        print(group,r["correct"],{k:v["delivered"] for k,v in r["arms"].items()})
