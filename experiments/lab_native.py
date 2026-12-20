"""Build and test the compact standalone AXIOM lab with no Python runtime dependency."""
import argparse
from functools import lru_cache
from itertools import product
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.annotation import annotate
from axiom.learning.geometry import CENTRE, VIEWS, Adapter
from axiom.quantisation import glyph, pen
from axiom.router.questions import PROFILES, FULL, ask
from axiom.router.switching import switch
from axiom.runtime import ROOT
from datasets.external import partition
from datasets.pen import ALPHABETS, split, simulator, shuffled
from experiments.evidence import read, write, provenance, space

NATIVE = ["native/c99/"+name+".c" for name in
          ("lab_cli","geometry","pen","annotation","glyph","questions","switch")]
SOURCES = NATIVE+["experiments/lab_native.py","axiom/router/questions.py","axiom/router/switching.py",
        "axiom/compiler/annotation.py","axiom/learning/geometry.py","axiom/learning/pen.py",
        "axiom/quantisation/pen.py","axiom/quantisation/glyph.py","datasets/external.py","datasets/pen.py"]
EXPORTS = ROOT/"exports"
GLYPH = EXPORTS/"AXIOM-GLYPH/glyph.axg"
FLAGS = ("-std=c99","-O2","-ffp-contract=off","-Wall","-Wextra","-Werror","-s")


def build(cc, executable, arm=False):
    with TemporaryDirectory(prefix="axlab-compile-") as cache:
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=cache, ZIG_LOCAL_CACHE_DIR=cache)
        cmd = [str(cc)]
        if arm:
            cmd = [sys.executable,"-m","ziglang","cc","-target","aarch64-windows-gnu"]
        elif Path(cc).is_file():
            env["PATH"] = str(Path(cc).resolve().parent)+os.pathsep+env.get("PATH","")
            cmd[0] = str(Path(cc).resolve())
        flags = list(FLAGS)
        if os.name=="nt" and not arm:
            flags.append("-Wl,--no-insert-timestamp")
        version = subprocess.check_output(cmd+["--version"],env=env,text=True,timeout=30).splitlines()[0]
        subprocess.run([*cmd,*flags,*(str(ROOT/p) for p in NATIVE),"-lm","-o",str(executable.resolve())],
                       cwd=cache,env=env,check=True,timeout=300)
    return {"compiler":version,"flags":flags}


def machine(exe):
    if os.name!="nt":
        return "host"
    raw = exe.read_bytes()
    offset = struct.unpack_from("<I",raw,60)[0]
    if raw[offset:offset+4]!=b"PE\0\0":
        raise ValueError("invalid PE file")
    return {0x8664:"x64",0xAA64:"arm64"}[struct.unpack_from("<H",raw,offset+4)[0]]


def cli(exe,args,data="",invalid=False):
    child = subprocess.run([str(exe.resolve()),*map(str,args)],input=data.encode("ascii"),
                           timeout=150,capture_output=True)
    if child.returncode!=(2 if invalid else 0):
        raise RuntimeError(f"unexpected exit {child.returncode} for {args[0]}: {child.stderr[:160]!r}")
    return child.stdout.replace(b"\r\n",b"\n")


def text_rows(array):
    return "".join(" ".join(map(str,row))+"\n" for row in array)


@lru_cache(maxsize=1)
def questions():
    inputs,rows,stats = [],[],{}
    for profile,name in enumerate(PROFILES):
        seen,pending = set(),{FULL}
        while pending:
            mask = min(pending)
            pending.remove(mask)
            seen.add(mask)
            for a,b in product(range(4),repeat=2):
                q = ask(mask,a,b,name)
                inputs.append((profile,mask,a,b))
                rows.append([q.width,*q.operands,*q.response_states,*([0]*(16-len(q.response_states)))])
                pending.update(x for x in q.response_states if x and x not in seen)
        stats[name] = len(seen)*16
    return text_rows(inputs),np.array(rows,dtype=np.int64),stats


@lru_cache(maxsize=1)
def annotations():
    cfg = read(ROOT/"configs/annotation.json")
    cases, output = [],[]
    def record(labels,budget):
        t = annotate(len(labels),simulator(labels),budget=budget)
        cases.append([len(labels),budget,*[q[-1] for q in t.questions]])
        output.extend([["?",*q[:5]] for q in t.questions])
        output.append(["=",*t.labels])

    for n in range(1,7):
        for labels in product(range(4),repeat=n):
            record(labels,n)
    full = len(cases)
    for abc in ALPHABETS:
        for seed in cfg["seeds"]:
            _,y,_ = shuffled(abc,seed,cfg["support_offset"])
            for b in cfg["budgets"]:
                record(y[:2*b],b)
    return text_rows(cases),text_rows(output).encode("ascii"),{
        "complete_through_length_six":full,"empirical":len(cases)-full,"questions":len(output)-len(cases)}


def verify_control(exe):
    inputs,expected,stats = questions()
    actual = np.fromstring(cli(exe,["ask"],inputs),dtype=np.int64,sep=" ").reshape(-1,20)
    if not np.array_equal(actual,expected):
        raise ArithmeticError("branch mask mismatch")
    inputs,expected,counts = annotations()
    if cli(exe,["annotate"],inputs)!=expected:
        raise ArithmeticError("annotation trace mismatch")
    observations = np.random.default_rng(341).dirichlet([.5]*4,size=2048)
    step = switch(observations)
    target = np.column_stack((step.contexts,step.hazards,step.log_evidence))
    output = np.fromstring(cli(exe,["filter"],text_rows(observations)),sep=" ").reshape(-1,8)
    if output.shape!=target.shape or not np.allclose(output,target,rtol=0,atol=1e-11):
        raise ArithmeticError("context filter mismatch")
    return {"questions":stats,"annotation":counts,"filter":{"steps":len(target),
            "max_abs_error":float(np.abs(output-target).max())}}


def classifier(exe,args,data,expected,first,tolerance):
    out = cli(exe,args,data)
    actual = np.fromstring(out,sep=" ").reshape(-1,5)
    if (len(expected)!=len(actual) or not np.isfinite(actual).all()
            or not np.array_equal(actual[:,0],expected.argmax(1)+first)
            or not np.allclose(actual[:,1:],expected,rtol=0,atol=tolerance)):
        raise ArithmeticError(f"classifier discrepancy in {args[0]}")
    return {"cases":len(expected),"mismatches":0,
            "max_abs_error":float(np.abs(actual[:,1:]-expected).max())}


def verify_images(exe,work):
    axes = np.eye(1024,dtype="u1").reshape(1024,32,32)
    actual = np.frombuffer(cli(exe,["basis"]),dtype="u1").reshape(len(VIEWS),1024,64)
    for i in range(len(VIEWS)):
        if not np.array_equal(actual[i],Adapter(i).transform(axes)+65):
            raise ArithmeticError("geometry linear map mismatch")
    glyph.inspect(GLYPH.parent)
    visual = glyph.decode(GLYPH.read_bytes())
    results = {"basis_images":len(axes)*len(VIEWS),"basis_coefficients":int(actual.size),
               "glyph_sha256":hash_file(GLYPH),"views":{},"pen":{}}
    cfg = read(ROOT/"configs/external.json")
    for source in cfg["sources"]:
        x,_,_ = partition(source,[0,1,2,3],cfg)
        x = x[cfg["support_images"]:]
        raw = b"\n".join(row.tobytes() for row in x.reshape(len(x),1024)+48)+b"\n"
        with np.load(ROOT/"reports/external-v1"/(source+"-0123.npz"),allow_pickle=False) as archived:
            selected = Adapter.decode(archived["adapters_64"][0].tobytes())
        for name,adapter in (("centre",Adapter(CENTRE)),("selected",selected)):
            path = work/(source+"-"+name+".axt")
            path.write_bytes(adapter.encode())
            expected = visual.probabilities(adapter.transform(x))
            results["views"][source+"-"+name] = {"code":adapter.code,
                **classifier(exe,["classify",GLYPH,path],raw.decode("ascii"),expected,0,1e-4)}
    for abc in ALPHABETS:
        key = "".join(map(str,abc))
        path = EXPORTS/("AXIOM-PEN-"+key)/"pen.axk"
        pen.inspect(path.parent)
        model = pen.decode(path.read_bytes())
        _,(x,_,_),_ = split(abc)
        results["pen"][key] = {"model_sha256":hash_file(path),
            **classifier(exe,["pen",path],text_rows(x),model.scores(x),abc[0],1e-11)}
    return results


def malformed(exe, work):
    path = EXPORTS/"AXIOM-PEN-0123/pen.axk"
    temp = work/"corrupt.bin"
    tests = [(["pen",path],"100 100"),(["pen",path],"101"),(["ask"],"2 0 0 1"),
             (["ask"],"3 1 0 0"),(["ask"],"0 1 0"),(["ask"],"-1"),
             (["filter"],"nan 0 0 0"),(["filter"],"1 1 1 1"),(["filter"],".1 .9"),
             (["annotate"],"4097 2"),(["annotate"],"1 1 1"),(["annotate"],"2 2 0 7"),
             (["classify",GLYPH,work/"semeion-centre.axt"],"1"*1023)]
    for args,s in tests:
        cli(exe,args,s,invalid=True)
    raw = path.read_bytes()
    n = struct.unpack_from("<H",raw,6)[0]
    invalid = [raw[:7], raw+b"!", raw[:-1], b"AXG1"+raw[4:], raw[:5]+b"\x01"+raw[6:],
               raw[:6]+b"\xff\xff"+raw[8:], raw[:8]+b"\xff"+raw[9:], raw[:-1]+b"\x80",
               raw[:8+16*n]+struct.pack("<f",float("nan"))+raw[12+16*n:]]
    for x in invalid:
        temp.write_bytes(x)
        cli(exe,["pen",temp],invalid=True)
    for x in (b"",b"AXT1\x01\x7e",b"AXT1\x02\x00",b"AXT1\x01\x00!"):
        temp.write_bytes(x)
        cli(exe,["classify",GLYPH,temp],invalid=True)
    return len(tests)+len(invalid)+4


def verify(exe):
    with TemporaryDirectory(prefix="axlab-validate-") as tmp:
        work = Path(tmp)
        return {"file":exe.name,"machine":machine(exe),"sha256":hash_file(exe),"bytes":exe.stat().st_size,
                **verify_control(exe),**verify_images(exe,work),"invalid_rejected":malformed(exe,work)}


def run(output,cc="gcc",arm=False,check=False):
    t = perf_counter()
    if arm and os.name!="nt":
        raise ValueError("ARM64 standalone execution requires a compatible Windows host")
    output = output.resolve()
    if check:
        saved = read(output/"receipt.json")
        for row in saved["verified"]:
            if row["file"] not in ("axiom-lab","axiom-lab.exe","axiom-lab-arm64.exe"):
                raise ValueError("unexpected binary")
            exe = output/row["file"]
            if exe.is_symlink() or hash_file(exe)!=row["sha256"] or verify(exe)!=row:
                raise ValueError("native results differ")
        result = saved
    else:
        space(ROOT)
        output.mkdir(parents=True,exist_ok=False)
        compilers,verified = [],[]
        for cross in ([False,True] if arm else [False]):
            exe = output/("axiom-lab-arm64.exe" if cross else "axiom-lab.exe" if os.name=="nt" else "axiom-lab")
            compilers.append(build(cc,exe,cross))
            if cross and machine(exe)!="arm64":
                raise ValueError("wrong cross target")
            verified.append(verify(exe))
            print("verified",exe.name,flush=True)
        result = {"protocol":"axiom-native-lab-v1","verified":verified,"compilers":compilers,
                  "seconds":perf_counter()-t,"source":provenance(SOURCES)}
        write(output/"receipt.json",result)
    for row in result["verified"]:
        print(row["file"],row["bytes"],row["machine"],row["annotation"],row["pen"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cc",default="gcc")
    parser.add_argument("--arm64",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    run(args.output,args.cc,args.arm64,args.check)
