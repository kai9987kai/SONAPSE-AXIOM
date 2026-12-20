"""Exercise a fresh archive of the current Git commit on loopback. No changes to a live lab.

Playwright and a Chromium browser are required. Optional --train runs one
bounded CPU smoke campaign only inside the temporary extraction. Supply a
new filename to retain a record. Use a trusted source checkout.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from urllib.request import build_opener, ProxyHandler
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
PAGES={"contacts":"contacts","loops":"loops","gate":"gate","courier_ui":"courier",
       "studio":"studio","lab":"lab","dashboard":""}


def require(ok,what):
    if not ok:
        raise ValueError(what)


def check(args):
    if args.record and args.record.exists():
        raise FileExistsError(args.record)
    start=perf_counter()
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    require(re.fullmatch("[0-9a-f]{40}",revision),"expected Git revision")
    require(shutil.disk_usage(ROOT).free>600_000_000,"less than 600 MB available")
    scratch=ROOT/"build"
    scratch.mkdir(exist_ok=True)
    require(scratch.resolve().parent==ROOT,"scratch directory must be local")
    tmp=TemporaryDirectory(dir=scratch,prefix="ui-")
    base=Path(tmp.name).resolve()
    require(base.parent==scratch.resolve() and base.name.startswith("ui-"),"temporary location")
    source=base/"src"
    source.mkdir()
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONUTF8="1",
             PYTHONIOENCODING="utf-8",PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH",None)
    env.pop("PYTHONOPTIMIZE",None)
    jobs=[]
    browser=["--browser",str(args.browser.resolve(strict=True))]
    server=""
    def run(name,command):
        print("Checking",name,flush=True)
        then=perf_counter()
        proc=subprocess.run([sys.executable,"-u",*command],cwd=source,env=env,
                            capture_output=True,timeout=640)
        logs=proc.stdout+proc.stderr
        if proc.returncode:
            print(logs.decode(errors="replace")[-3200:],flush=True)
            raise RuntimeError(name+" failed")
        out=proc.stdout.decode(errors="replace").strip()
        print(out[-300:],flush=True)
        clean=["<loopback>" if server and s==server else "<browser>" if s in browser[1:] else s for s in command]
        row={"job":name,"args":clean,"seconds":perf_counter()-then,"exit":proc.returncode,
             "log_sha256":sha256(logs).hexdigest()}
        if name=="tests":
            passed=re.search(r"(\d+) passed",out)
            require(passed is not None,"missing pytest count")
            row["passed"]=int(passed[1])
            skipped=re.search(r"(\d+) skipped",out)
            row["skipped"]=int(skipped[1]) if skipped else 0
        jobs.append(row)

    try:
        zipfile=base/"src.zip"
        subprocess.run(["git","archive","--format=zip","--output",str(zipfile),revision],
                       check=True,cwd=ROOT,timeout=300)
        with ZipFile(zipfile) as z:
            require(z.comment.decode()==revision,"archive identity")
            names=[k for k in z.namelist() if not k.endswith("/")]
            require(all(source in (source/name).resolve().parents for name in z.namelist()),"member outside source")
            z.extractall(source)
        meta={"revision":revision,"archive_sha256":sha256(zipfile.read_bytes()).hexdigest(),
              "archive_bytes":zipfile.stat().st_size,"files":len(names)}
        print("Extracted",meta,flush=True)
        run("imports",["-c","from pathlib import Path;import axiom,experiments,datasets,environments;"
             "assert all(Path.cwd() in Path(x.__file__).resolve().parents for x in [axiom,experiments,datasets,environments]);"
             "print('Local modules verified')"])
        if args.tests:
            run("tests",["-m","pytest","-q","--disable-warnings"])
        run("preflight",["-m","docs.verification.exchange_preflight"])
        run("historical",["docs/verification/check_history.py"])
        for label,cmd in [
            ("decision_view",["docs/verification/check_action_ui.py"]),
            ("recovery_view",["-m","docs.verification.check_recovery_ui"]),
            ("route_view",["scripts/check_offline_motion.py"]),
            ("stream_view",["-m","docs.verification.check_stream_ui"]),
            ("delivery_view",["-m","docs.verification.check_delivery_ui"])]:
            run(label,[*cmd,*browser])
        flags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0
        http=subprocess.Popen([sys.executable,"-u","-m","axiom.contact_lab","--port","0"],cwd=source,
                              env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,creationflags=flags,text=True)
        try:
            banner=http.stdout.readline().strip()
            match=re.fullmatch(r"SONAPSE-AXIOM at (http://127\.0\.0\.1:\d+)/contacts",banner)
            require(match,"server failed to start")
            server=match[1]
            direct=build_opener(ProxyHandler({}))
            for test,route in PAGES.items():
                with direct.open(server+"/"+route,timeout=10) as body:
                    want=(source/"dashboard"/((route or "index")+".html")).read_bytes()
                    require(body.status==200 and body.read()==want,route+" page differs")
                run(test,["scripts/check_"+test+".py",*browser,"--url",server,
                          *(["--train"] if args.train and test=="dashboard" else [])])
        finally:
            if http.poll() is None:
                http.terminate()
            http.wait(timeout=30)
            http.stdout.close()
        with ZipFile(zipfile) as z:
            for name in names:
                require((source/name).read_bytes()==z.read(name),"changed file "+name)
        report={"format":"axiom-integrated-browser-v1","source":meta,"jobs":jobs,
                "unchanged_members":len(names),"smoke_training":args.train,"pages":list(PAGES.values()),
                "python":platform.python_version(),"system":platform.platform(),"seconds":perf_counter()-start,
                "utc":datetime.now(timezone.utc).isoformat(),"scope":"Local tests on a fresh Git archive "
                "and isolated loopback server. No changes to the live dashboard or promotion of models."}
        if args.record:
            with args.record.open("x",encoding="utf-8",newline="\n") as fp:
                json.dump(report,fp,indent=2,sort_keys=True)
                fp.write("\n")
        print("Checked",len(jobs),"jobs,",len(names),"immutable archive members")
    finally:
        for k in range(8):
            try:
                tmp.cleanup()
                break
            except PermissionError:
                if k==7:
                    raise
                sleep(.4)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser",type=Path,required=True,help="Chrome or Edge executable")
    parser.add_argument("--tests",action="store_true")
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--record",type=Path)
    check(parser.parse_args())
