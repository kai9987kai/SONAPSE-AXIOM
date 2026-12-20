"""Verify a SONAPSE-AXIOM motion bundle with Python's standard library.

Use a trusted external SHA-256 to identify the ZIP before running this code.
Inspection alone never runs native commands. Rebuild uses only bundled sources.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ARCHES = ("x64","arm64")
NAMES = ("local","six","wait","first","streak","count","hybrid","bank")
SENSOR = ("exg_cli.c","exg.c","exchange.c","fixed.c","voice.c","glyph.c")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(data):
    return {"bytes":len(data),"sha256":sha256(data).hexdigest()}


def names(arch):
    suffix="-arm64.exe" if arch=="arm64" else ".exe" if arch=="x64" else ""
    return ["axiom-"+stem+suffix for stem in ("gate","route")]


def verify(root, pin=None):
    root=root.resolve()
    manifest=root/"manifest.json"
    data=manifest.read_bytes()
    if pin is not None:
        require(sha256(data).hexdigest()==pin,"manifest digest")
    contents={}
    for entry in root.rglob("*"):
        require(not entry.is_symlink(),"symbolic link")
        if entry.is_file() and entry!=manifest:
            contents[entry.relative_to(root).as_posix()]=fingerprint(entry.read_bytes())
    require(json.loads(data)=={"format":"axiom-motion-windows-v1","files":contents},"unexpected file inventory")
    for key in ("0123","6789"):
        model=root/"models"/("AXIOM-GATE-"+key)
        raw,rule=(model/"model.axf").read_bytes(),(model/"rank.exg").read_bytes()
        require(len(raw)==4976 and len(rule)==20 and raw[:4]==b"AXF1" and
                raw[12:16]==bytes(map(int,key)) and rule[:8]==b"EXG1"+bytes.fromhex("23232727") and
                raw[-32:]==sha256(raw[:-32]).digest() and rule[8:]==sha256(rule[:8]+raw).digest()[:12],
                "invalid EXG1 binding")
    for arch in ARCHES:
        for file in names(arch):
            raw=(root/"bin"/file).read_bytes()
            offset=int.from_bytes(raw[60:64],"little")
            require(raw[offset:offset+4]==b"PE\0\0" and int.from_bytes(raw[offset+4:offset+6],"little")==
                    (0x8664 if arch=="x64" else 0xaa64),"wrong architecture")
    samples=root/"samples"
    groups=json.loads((samples/"decisions.json").read_bytes())
    require(set(groups)=={"0123","6789","focus","assigned"},"unknown sample sets")
    for name,group in groups.items():
        count={"0123":32,"6789":32,"focus":3,"assigned":8}[name]
        require(all(len(group[k])==count for k in ("orders","truth","ids","states")),"sample count")
        boards=(samples/(name+".axn")).read_bytes().splitlines()
        lines=(samples/(name+".routes")).read_bytes().decode("ascii").splitlines()
        require(len(boards)==count and len(lines)==8*count,"route count")
        for i,line in enumerate(lines):
            mode,value,done,ticks,moves,cargo,walls,trigger,searches,senses,tape=line.split()
            require(mode==NAMES[i%8] and int(value)==group["orders"][i//8][0],"different input order")
            require(len(tape)==int(ticks) and set(tape)<=set("SENW.P"),"action encoding")
            require(sum(tape.count(c) for c in "SENW")==int(moves) and tape.count("P")==int(cargo),"counters")
            require(int(done) in (0,1) and (done=="0" or cargo=="4") and
                    0<=int(trigger)<=len(tape) and int(searches)>=len(tape)-int(cargo) and
                    0<=int(senses)<=len(tape) and 0<=int(walls)<=400,"metrics")
    return contents


def checked_examples(root, programs):
    samples=root/"samples"
    gate,route=programs
    groups=json.loads((samples/"decisions.json").read_bytes())
    def call(exe, args, data):
        result=subprocess.run([exe,*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                              timeout=60,cwd=root,check=True)
        return result.stdout.replace(b"\r\n",b"\n")
    summary={"decisions":0,"assigned":0,"routes":0,"actions":0,"single_mode_routes":0}
    for name,g in groups.items():
        key=g["key"]
        if not key:
            outputs=(samples/"assigned.txt").read_bytes()
            summary["assigned"]+=len(g["ids"])
        else:
            path=root/"models"/("AXIOM-GATE-"+key)
            args=[path/"model.axf",path/"rank.exg"]
            if name=="focus":
                outputs=b"".join(call(gate,[*args,str(state)],(samples/f"trip-{index}.txt").read_bytes())
                    for index,state in zip(g["ids"],g["states"],strict=True))
                require(b"".join((samples/f"trip-{i}.axn").read_bytes() for i in g["ids"])==
                        (samples/"focus.axn").read_bytes(),"different focus boards")
            else:
                outputs=call(gate,args,(samples/(name+".txt")).read_bytes())
            summary["decisions"]+=len(g["ids"])
        require([list(map(int,r.split())) for r in outputs.splitlines()]==g["orders"],"gate output")
        options=[samples/(name+".axn")]+([] if key else ["assigned"])
        actual=call(route,["all",*options],outputs)
        want=(samples/(name+".routes")).read_bytes()
        require(actual==want,"different native action sequence")
        lines=actual.splitlines(keepends=True)
        summary["actions"]+=sum(len(r.split()[-1]) for r in lines)
        summary["routes"]+=len(lines)
        # Also prove that a single-policy invocation has exactly the same output.
        for j,mode in enumerate(NAMES):
            require(call(route,[mode,*options],outputs)==b"".join(lines[j::8]),"different selected policy")
            summary["single_mode_routes"]+=len(lines[j::8])
    require(summary=={"decisions":67,"assigned":8,"routes":600,"actions":41954,"single_mode_routes":600},
            "sample scope")
    return summary


def rebuild(root, arch, compiler="gcc"):
    """Compile both commands from the extracted sources, without running included binaries."""
    with TemporaryDirectory(prefix="axn-cc-") as tmp:
        base=Path(tmp).resolve()
        env=os.environ.copy()
        if arch=="arm64":
            require(os.name=="nt","arm64 in this command denotes Windows ARM64")
            cmd=[sys.executable,"-m","ziglang","cc","-target","aarch64-windows-gnu"]
            env.update(ZIG_GLOBAL_CACHE_DIR=tmp,ZIG_LOCAL_CACHE_DIR=tmp)
        else:
            cc=Path(shutil.which(compiler) or compiler).resolve(strict=True)
            env["PATH"]=str(cc.parent)+os.pathsep+env.get("PATH","")
            cmd=[str(cc)]
        targets=[base/n for n in names(arch)]
        data={}
        for output in targets:
            gate=output==targets[0]
            flags=["-std=c99"]+(["-O2","-ffp-contract=off"] if gate else ["-Os"])
            flags+=["-Wall","-Wextra","-Werror","-s"]
            if os.name=="nt" and arch!="arm64":
                flags.append("-Wl,--no-insert-timestamp")
            sources=[root/"src"/p for p in SENSOR] if gate else [root/"src/route_cli.c"]
            libs=["-lm","-lbcrypt" if os.name=="nt" else "-lcrypto"] if gate else []
            subprocess.run([*cmd,*flags,*sources,*libs,"-o",output],check=True,cwd=tmp,env=env,timeout=540)
            item=fingerprint(output.read_bytes())
            if arch in ARCHES:
                item["byte_identical"]=output.read_bytes()==(root/"bin"/output.name).read_bytes()
            data[output.name]=item
        return {"binaries":data,"examples":checked_examples(root,targets)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-sha256")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--execute",choices=(*ARCHES,"both"))
    g.add_argument("--rebuild",choices=(*ARCHES,"both","host"))
    p.add_argument("--cc",default="gcc")
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    records=verify(root,args.manifest_sha256)
    print("Verified",len(records),"payload files")
    mode=args.execute or args.rebuild
    if mode:
        if (os.name=="nt")==(mode=="host"):
            p.error("Use x64, arm64 or both on Windows. On other hosts use --rebuild host.")
        for arch in ARCHES if mode=="both" else [mode]:
            result=rebuild(root,arch,args.cc) if args.rebuild else checked_examples(root,[root/"bin"/n for n in names(arch)])
            print(arch,json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
