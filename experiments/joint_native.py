"""Standalone native conditional-input verification for the complete AXJ1 packages."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import joint
from axiom.router.acquisition import compile_scores
from axiom.router.alignment import WORDS
from axiom.runtime import ROOT
from axiom.runtime.sensors import pair, KEYS
from datasets.utterances import corpus
from experiments.evidence import read, write, provenance, space
from experiments.lab_native import FLAGS, machine, cli
from experiments.sensors_native import checked, sensor_rows, line
from experiments.joint import ALIGNED, packages, PRECISIONS, CONFIG, SPEECH

NATIVE = ["native/c99/"+x+".c" for x in ("joint_cli","glyph","voice","orbits")]
STUDY = ROOT/"reports/joint-v1a"
SOURCES = NATIVE+["native/c99/skip.c","native/c99/orbits.h","axiom/quantisation/joint.py",
    "axiom/router/acquisition.py","experiments/lab_native.py","experiments/sensors_native.py",
    "experiments/joint.py","experiments/joint_native.py","reports/joint-v1a/receipt.json"]
EXPORTS = ROOT/"exports"


def build(cc,exe,arm=False):
    with TemporaryDirectory(prefix="axj-cc-") as tmp:
        env = dict(os.environ,ZIG_GLOBAL_CACHE_DIR=tmp,ZIG_LOCAL_CACHE_DIR=tmp)
        cmd = [str(cc)]
        flags = list(FLAGS)
        if arm:
            cmd = [sys.executable,"-m","ziglang","cc","-target","aarch64-windows-gnu"]
        else:
            if Path(cc).is_file():
                cmd = [str(Path(cc).resolve())]
                env["PATH"] = str(Path(cc).resolve().parent)+os.pathsep+env.get("PATH","")
            if os.name=="nt":
                flags.append("-Wl,--no-insert-timestamp")
        lib = "-lbcrypt" if os.name=="nt" else "-lcrypto"
        version = subprocess.check_output([*cmd,"--version"],env=env,text=True,timeout=30).splitlines()[0]
        binary = Path(tmp)/exe.name
        subprocess.run([*cmd,*flags,*(str(ROOT/s) for s in NATIVE),"-lm",lib,"-o",str(binary)],
                       cwd=tmp,env=env,check=True,timeout=540)
        with exe.open("xb") as f:
            f.write(binary.read_bytes())
        if os.name!="nt":
            exe.chmod(0o755)
    return {"compiler":version,"flags":flags,"library":lib}


def routes(raw,key,data):
    model = joint.decode(raw)
    features = corpus(int(key[0]),False)[0]
    voice = (.99*model.speech_model.probabilities(features)+.0025)[data["voice_ids"]]
    five = np.array([joint.speech_bound(a) for a in voice])
    rows = (five>joint.GUARD).astype("u1")
    better = rows.copy()
    # Independent decision certificate. Reduce to the binary question of whether
    # the leading speech word alone has a strict majority.
    for start in range(0,len(voice),64):
        batch = voice[start:start+64]
        table = (batch.argmax(2)[:,None,:]==WORDS[None]).all(2).astype("u1")
        s = compile_scores(batch,table)
        margin = (s[...,1]-s[...,0]).min((1,2,3,4))
        if np.any(margin+1e-9 < five[start:start+64]):
            raise ArithmeticError("inconsistent sufficient bound")
        part = better[start:start+64]
        part[(part==0)&(margin>joint.GUARD)] = 2
    return {"five":rows,"refined":better,"full":np.zeros_like(rows)}


def stream(key,cases,field,policy):
    speech, optical = sensor_rows(key)
    out = []
    for i,r in enumerate(policy):
        out.append(line(cases["x"][i])+" "+" ".join(speech[j] for j in cases["voice_ids"][i]))
        if not r:
            out.append(" ".join(optical[j] for j in cases[field][i]))
    return "\n".join(out)+"\n"


def execute(exe,args,packet,policy,targets):
    it = iter(cli(exe,args,packet).decode("ascii").splitlines())
    for route,target in zip(policy,targets,strict=True):
        if not route and next(it)!="? 4":
            raise ArithmeticError("missing or late request")
        tag,value,path,gap = next(it).split()
        if (tag!="=" or int(value)!=target or int(path)!=route or not np.isfinite(float(gap))
                or (route and float(gap)<=joint.GUARD)):
            raise ArithmeticError("unverified native answer, route or bound")
    if next(it,None) is not None:
        raise ArithmeticError("unexpected extra output")


def evaluate(exe,key,work,root=EXPORTS):
    base = read(ALIGNED/"receipt.json")
    study = read(STUDY/"receipt.json")["groups"][key]
    data = checked(ALIGNED/(key+".npz"),base["groups"][key]["archive_sha256"])
    choices = checked(STUDY/(key+".npz"),study["archive_sha256"])["choices"][0]
    folder = root/("AXIOM-SENSORS-"+key)
    model = folder/"model.axj"
    manifest = joint.inspect(folder)
    raw = model.read_bytes()
    if joint.sections(raw)!=pair(key,root) or manifest["sha256"]!=study["models"][0]["sha256"][0]:
        raise ValueError("unverified sensor pair")
    plans = routes(raw,key,data)
    report = {}
    for i,regime in enumerate(base["config"]["regimes"]):
        field = regime if i else "visual_ids"
        target = choices[i,0]
        reads = plans["five"]
        execute(exe,[model],stream(key,data,field,reads),reads,target)
        report[regime] = {"n":len(target),"speech_only":int(reads.sum()),"requests":int((reads==0).sum()),
            "correct":int((target==data["truth"]).sum()),"mismatches":0,
            "choice_sha256":sha256(target.tobytes()).hexdigest()}
    # Exercise every other supported precision and routing control on fixed rows.
    extras = []
    models = packages(key,211,read(CONFIG)["optical"],read(SPEECH/"receipt.json")["config"])
    for i,binary in enumerate(models):
        file = work/"precision.axj"
        file.write_bytes(binary)
        for name,policy in plans.items():
            head = policy[:128]
            execute(exe,[file,name],stream(key,data,"permutation",head),head,choices[2,i,:len(head)])
            extras.append({"precision":PRECISIONS[i],"mode":name,
                "routes":np.bincount(head,minlength=3).tolist(),"n":len(head),"mismatches":0})
    return {"sha256":manifest["sha256"],"bytes":manifest["asset_bytes"],"standard":report,"diagnostics":extras}


def rejects(exe, work):
    model = EXPORTS/"AXIOM-SENSORS-0123/model.axj"
    raw = model.read_bytes()
    path = work/"bad.axj"
    invalid = [raw[:-1],raw+b"!",bytes(4992),raw[:37],raw[:-1]+bytes([raw[-1]^1])]
    for j in (0,4,6,7,12,16,24,28,32,34,43,46,47,48,53,3704,3710):
        # Even validly hashed but inconsistent metadata should fail.
        body = raw[:j]+bytes([raw[j]^1])+raw[j+1:-32]
        invalid.append(body+sha256(body).digest())
    body = raw[:48+1032]+bytes([128])+raw[48+1033:-32]
    invalid.append(body+sha256(body).digest())
    for v in invalid:
        path.write_bytes(v)
        cli(exe,[path],invalid=True)
    zero = "0 "*424+"0"
    malformed = ["0 1","0 "*424+"33","0 "*424+"nan","8 "+"0 "*424,zero+" 1",zero+"\n",
                 zero+"\n"+"0 "*255+"17","0 "*424+"\0"," "*32769]
    for s in malformed:
        cli(exe,[model,"full"],s,invalid=True)
    cli(exe,[model,"unknown"],invalid=True)
    return len(invalid)+len(malformed)+1


def verify(exe):
    with TemporaryDirectory(prefix="axj-verify-") as tmp:
        work = Path(tmp)
        alphabets = {}
        for key in KEYS:
            alphabets[key] = evaluate(exe,key,work)
            print(exe.name,key,"verified",flush=True)
        return {"file":exe.name,"machine":machine(exe),"bytes":exe.stat().st_size,
                "sha256":hash_file(exe),"alphabets":alphabets,"rejections":rejects(exe,work)}


def run(output,cc="gcc",arm64=False,check=False):
    started = perf_counter()
    if check:
        r = read(output/"receipt.json")
        for row in r["verified"]:
            if row["file"] not in ("axiom-joint.exe","axiom-joint-arm64.exe","axiom-joint"):
                raise ValueError("unexpected executable name")
            exe = output/row["file"]
            if exe.is_symlink() or hash_file(exe)!=row["sha256"] or verify(exe)!=row:
                raise ValueError("native replay changed")
    else:
        if arm64 and os.name!="nt":
            raise ValueError("requires an ARM64 Windows host")
        space(ROOT)
        output.mkdir(parents=True,exist_ok=False)
        compilers,verified = [],[]
        for cross in ([False,True] if arm64 else [False]):
            exe = output/("axiom-joint-arm64.exe" if cross else "axiom-joint.exe" if os.name=="nt" else "axiom-joint")
            compilers.append(build(cc,exe,cross))
            if cross and machine(exe)!="arm64":
                raise ValueError("invalid cross build")
            verified.append(verify(exe))
        r = {"protocol":"axiom-joint-c99-v1","verified":verified,"compilers":compilers,
             "seconds":perf_counter()-started,"source":provenance(SOURCES)}
        write(output/"receipt.json",r)
    print([(row["machine"],row["bytes"],row["rejections"]) for row in r["verified"]])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc",default="gcc")
    p.add_argument("--arm64",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    run(**vars(p.parse_args()))
