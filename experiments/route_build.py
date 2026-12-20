"""Build the small AXN1 command. Run CLI and invalid-record checks before retaining an artifact."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from axiom.runtime import ROOT
from axiom.runtime.motion import encode, simulate
from environments.courier import Courier
from environments.contact import ARMS
from experiments.evidence import provenance, space, write
from experiments.lab_native import machine

SOURCES = ["native/c99/route_cli.c", "native/c99/contact.c", "native/c99/loop.c"]
COMMANDS = {"x64":"axiom-route.exe", "arm64":"axiom-route-arm64.exe"}
DEST = ROOT/"reports/route-native-v1"


def require(truth, message):
    if not truth:
        raise ValueError(message)


def fingerprint(path):
    return {"bytes":path.stat().st_size,"sha256":sha256(path.read_bytes()).hexdigest()}


def compile_cli(dest, cc="gcc", arm=False, src=None):
    src = ROOT/SOURCES[0] if src is None else Path(src)
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(prefix="axiom-axn-") as work:
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=work, ZIG_LOCAL_CACHE_DIR=work)
        flags = ["-std=c99", "-Os", "-Wall", "-Wextra", "-Werror", "-s"]
        if arm:
            cmd = [sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-windows-gnu"]
        else:
            program = Path(shutil.which(cc) or cc).resolve(strict=True)
            cmd = [str(program)]
            env["PATH"] = str(program.parent)+os.pathsep+env.get("PATH","")
            if os.name == "nt":
                flags.append("-Wl,--no-insert-timestamp")
        version = subprocess.check_output([*cmd, "--version"], env=env, timeout=30, text=True).splitlines()[0]
        binary = Path(work)/dest.name
        subprocess.run([*cmd, *flags, str(src.resolve()), "-o", str(binary)], cwd=work,
                       check=True, env=env, timeout=420)
        with dest.open("xb") as output:
            output.write(binary.read_bytes())
        if os.name != "nt":
            dest.chmod(0o755)
    return {"compiler":version,"flags":flags,"target":"aarch64-windows-gnu" if arm else "host"}


def execute(file, layout, inputs, policy="all", extra=(), invalid=False):
    """Use a fresh process. A failed stream is rejected even after a valid prefix."""
    proc = subprocess.run([str(file.resolve()),policy,str(layout.resolve()),*extra],
                          input=inputs,capture_output=True,timeout=120)
    require(proc.returncode == (2 if invalid else 0), (file.name,policy,proc.returncode,proc.stderr[:180]))
    return proc.stdout.replace(b"\r\n",b"\n")


def fixtures(exe):
    with TemporaryDirectory(prefix="axn-input-") as tmp:
        name = Path(tmp)/"boards.axn"
        env = Courier(675294592,9)
        env.track = env.track[3:]+env.track[:3]
        sample = encode(env)
        oracle = simulate(env,21)[0]  # stations 0,1,1,1
        decision = b"21 154 21 21 21 0 0 0\n"
        name.write_bytes(sample)
        require(execute(exe,name,decision) == oracle, "sample")
        require(execute(exe,name,b"21",extra=["assigned"]) == oracle, "assigned")
        for arm in ARMS:
            require(execute(exe,name,decision,arm) == simulate(env,21,arm)[0],arm)
        name.write_bytes(sample.rstrip())
        require(execute(exe,name,decision.rstrip()) == oracle,"EOF")
        name.write_bytes(sample.replace(b"\n",b"\r\n"))
        require(execute(exe,name,decision.replace(b"\n",b"\r\n")) == oracle,"CRLF")
        invalid = []
        parts = sample.split()
        for field, bad in [(0,b"AXN2"),(1,b"4"),(1,b"21"),(2,b"0"),(2,b"51"),(3,b"81"),
                           (4,parts[3]),(5,parts[6]),(9,b"9"),(10,parts[11]),(11,b"9"),
                           (12,b"4"),(13,b"0"*80),(13,b"1"*81),(13,b"0"*80+b"2")]:
            changed=parts.copy()
            changed[field]=bad
            invalid.append((b" ".join(changed)+b"\n",decision))
        # Unreachable sites, wall on gate, trailing board and invalid framing.
        open_board=b"AXN1 5 12 0 24 2 3 4 8 2 0 4 0 "
        for mask in (b"010001"+b"0"*19,b"0"*12+b"1"+b"0"*12):
            invalid.append((open_board+mask+b"\n",decision))
        for layout in (b"",b"\n",sample*2,sample.replace(b"\n",b" extra\n"),
                       sample.replace(b" ",b"\x00",1),b"x"*650):
            invalid.append((layout,decision))
        for row in (b"",b"\n",decision*2,b"21",decision.replace(b"\n",b" 2\n"),b"x"*640,
                    b"21\x00 0 21 21 21 0 0 0\n",b"21 0 21 21 21 0 0 0\x1a\n",
                    b"21 251 21 21 21 0 0 0\n", b"256 0 21 21 21 0 0 0\n",
                    b"21 0 21 21 21 0 1 0\n",b"21 0 21 21 21 0 0 1\n",
                    b"21 0 21 21 23 0 0 0\n",b"20 0 21 21 21 0 0 0\n"):
            invalid.append((sample,row))
        for layout, record in invalid:
            name.write_bytes(layout)
            execute(exe,name,record,invalid=True)
        name.write_bytes(sample)
        for row in (b"-1", b"256", b"1.0", b"1 2", b"1"*600):
            execute(exe,name,row,extra=["assigned"],invalid=True)
        execute(exe,name,decision,"badmode",invalid=True)
        execute(exe,name,decision,extra=["badarg"],invalid=True)
        execute(exe,Path(tmp)/"absent.axn",decision,invalid=True)
        boards, words, expected = [], [], []
        for value in range(256):
            n=5+value%16
            env=Courier(99081241+value,n, (1,4,6,12,50)[value%5])
            phase=value%len(env.track)
            env.track=env.track[phase:]+env.track[:phase]
            boards.append(encode(env))
            words.append(str(value)+"\n")
            expected.append(simulate(env,value)[0])
        name.write_bytes(b"".join(boards))
        actual=execute(exe,name,"".join(words).encode(),extra=["assigned"])
        require(actual == b"".join(expected),"all-order comparison")
    return {"word_cases":256,"policies":list(ARMS),"edge_sha256":sha256(actual).hexdigest(),
            "invalid_rejected":len(invalid)+8, "sample_cases":12}


def prepare(dest, cc, arm64):
    space(ROOT,200_000_000)
    dest.mkdir(parents=True,exist_ok=False)
    sources = [*SOURCES,"experiments/route_build.py","experiments/lab_native.py","axiom/runtime/motion.py",
               "environments/contact.py","environments/loop.py","environments/courier.py",
               "environments/__init__.py","axiom/memory/contacts.py","axiom/compiler/loop.py"]
    info = provenance(sources)
    records={}
    for arm in ([False,True] if arm64 else [False]):
        expected = "arm64" if arm else "x64" if os.name=="nt" else "host"
        exe=dest/COMMANDS.get(expected,"axiom-route")
        print("Building",exe.name,flush=True)
        description=compile_cli(exe,cc,arm)
        require(machine(exe) == expected, "machine")
        records[expected] = {"name":exe.name, **fingerprint(exe), **description, "tests":fixtures(exe)}
        print(expected,records[expected],flush=True)
    require(provenance(sources)["source_sha256"] == info["source_sha256"],"changed sources")
    write(dest/"build.json",{"format":"axiom-route-build-v1","source":info,"programs":records})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=DEST)
    p.add_argument("--cc",default="gcc")
    p.add_argument("--arm64",action="store_true")
    args=p.parse_args()
    prepare(args.output,args.cc,args.arm64)
