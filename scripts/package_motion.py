"""Package the two original EXG1 predictors and optional AXN1 simulator without altering either."""
import argparse
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

from axiom.runtime import ROOT
from experiments.evidence import read, write
from experiments.route_build import require, COMMANDS, SOURCES
from experiments.route_parity import PIN
from scripts.motion_demo import examples, gate_bundle, viewer, GATE_SHA
from scripts.package_lab import serialize, pack, fingerprint, isolated
from scripts.verify_motion import verify, checked_examples, names, ARCHES

DEST=ROOT/"exports"
NAME="SONAPSE-AXIOM-motion-windows.zip"
INDEX="motion-release.json"
OFFLINE="SONAPSE-AXIOM-route.html"


def contents():
    base=gate_bundle()
    files={k:v for k,v in base.items() if k not in ("verify.py","manifest.json","README.md")}
    files["GATE.md"]=base["README.md"]
    files["README.md"]=(ROOT/"docs/NATIVE_MOTION.md").read_bytes()
    files["verify.py"]=(ROOT/"scripts/verify_motion.py").read_bytes()
    folder=ROOT/"reports/route-win-v1"
    description=(folder/"build.json").read_bytes()
    require(fingerprint(description)["sha256"]==PIN["route-win-v1/build.json"],"build digest")
    files["reports/route-build.json"]=description
    build=read(folder/"build.json")
    for host,command in COMMANDS.items():
        raw=(folder/command).read_bytes()
        item=build["programs"][host]
        require(fingerprint(raw)=={k:item[k] for k in ("bytes","sha256")} and item["name"]==command,
                "binary differs from build")
        files["bin/"+command]=raw
    for path in SOURCES:
        src=(ROOT/path).read_bytes()
        require(fingerprint(src)["sha256"]==build["source"]["source_sha256"][path],"source drift")
        files["src/"+Path(path).name]=src
    samples,groups=examples(base)
    require(not (set(samples)&set(files)),"sample file collision")
    files.update(samples)
    files["route.html"]=viewer(groups)
    files["manifest.json"]=serialize({"format":"axiom-motion-windows-v1",
                                      "files":{k:fingerprint(v) for k,v in files.items()}})
    return files


def inspect_bundle(raw,original,execute=None):
    with isolated() as directory, ZipFile(BytesIO(raw)) as z:
        files=z.namelist()
        require(len(files)==len(original) and set(files)==set(original),"file set")
        for name in files:
            local=directory/name
            require(directory.resolve() in local.resolve().parents,"outside archive")
            data=z.read(name)
            require(data==original[name],"content mismatch "+name)
            local.parent.mkdir(exist_ok=True,parents=True)
            with local.open("xb") as fp:
                fp.write(data)
        verify(directory,fingerprint(original["manifest.json"])["sha256"])
        if execute:
            require(os.name=="nt","Windows executables require Windows")
            for arch in ARCHES if execute=="both" else (execute,):
                result=checked_examples(directory,[directory/"bin"/k for k in names(arch)])
                print(arch,result,flush=True)


def run(output,check=False,execute=None):
    original=contents()
    raw=pack(original)
    if check:
        old=(output/NAME).read_bytes()
        print("byte-identical recompression",old==raw)
        raw=old
        require((output/OFFLINE).read_bytes()==original["route.html"],"offline HTML")
    record={"format":"axiom-motion-release-v1","archive":NAME,**fingerprint(raw),
            "uncompressed_bytes":sum(map(len,original.values())),"files":len(original),
            "manifest_sha256":fingerprint(original["manifest.json"])["sha256"],
            "gate_archive_sha256":GATE_SHA,"view":{**fingerprint(original["route.html"]),"file":OFFLINE},
            "binary_files":{k:fingerprint(v) for k,v in original.items() if k.startswith("bin/")},
            "per_model_assets":{k:sum(len(v) for p,v in original.items() if p.endswith((".exg",".axf")) and k in p)
                                for k in ("0123","6789")}}
    require(record["per_model_assets"]=={"0123":4996,"6789":4996},"changed model")
    if check:
        require(read(output/INDEX)==record,"different archive metadata")
    inspect_bundle(raw,original,execute)
    if not check:
        output.mkdir(parents=True,exist_ok=True)
        if any((output/key).exists() for key in (NAME,OFFLINE,INDEX)):
            raise FileExistsError("use a new directory for any experimental packaging change")
        for name,content in ((NAME,raw),(OFFLINE,original["route.html"])):
            with (output/name).open("xb") as fp:
                fp.write(content)
        write(output/INDEX,record)
    print(NAME,record["files"],"files",len(raw),"bytes",record["sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=DEST)
    p.add_argument("--check",action="store_true")
    p.add_argument("--execute",choices=(*ARCHES,"both"))
    run(**vars(p.parse_args()))
