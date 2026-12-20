"""Check the published model files against this source tree and all three EXG1 distributions.

Reads only local records unless --public is supplied. The optional anonymous
mode fetches public metadata and small model assets at fixed revisions. No
model code is imported or executed and no cache or credentials are used.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
EXPORT = HERE.parents[1]/"exports"
PILOT = "Kai9987kai/SONAPSE-AXIOM"
LAB = PILOT+"-Lab"
GATE = PILOT+"-EXG1"
REVISIONS = {PILOT:"e2b09557583a6a4b92aa03e5ec6293658b9e6b69",
             LAB:"dde6470cd7c414b8c7ab50fe11a7597e14591a79", GATE:"4ee1d951bd3fcbbc0f7e03046b61f18f12f90899"}
HUB = "https://huggingface.co/"
NUMPY = "SONAPSE-AXIOM-gate-numpy.zip"
NATIVE = "SONAPSE-AXIOM-gate-windows.zip"
MOTION = "SONAPSE-AXIOM-motion-windows.zip"


def require(value, label):
    if not value:
        raise ValueError(str(label))


def fetch(relative, limit):
    require(0 < limit <= 1_000_000, "download budget")
    req = Request(HUB+relative, headers={"User-Agent":"SONAPSE-AXIOM-release-check"})
    with urlopen(req, timeout=30) as res:
        body = res.read(limit+1)
        require(res.status == 200 and len(body) <= limit, relative)
        return body


def info(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def verify(public=False):
    results = {}
    for name, pin in REVISIONS.items():
        if public:
            meta = json.loads(fetch("api/models/"+name, 1_000_000))
            require(meta["sha"] == pin and not meta["private"] and meta["id"].lower()==name.lower(),
                    "unexpected public revision for "+name)
        results[name] = {"sha":pin, "files":{}}
    for repo, path in ((LAB,"public-downloads.json"), (GATE,"exg-public-downloads.json")):
        receipt = json.loads((HERE/path).read_bytes())
        require(receipt["repository"] == repo and receipt["hugging_face_commit"] == REVISIONS[repo],
                "release revision")
        require(receipt["original_repository"] == PILOT and receipt["original_unchanged_sha"] == REVISIONS[PILOT],
                "pilot revision")
        for entry, fingerprint in receipt["hugging_face"].items():
            if entry.startswith("models/"):
                require(re.fullmatch(r"models/AXIOM-[A-Z0-9-]+/[a-zA-Z0-9_-]+\.[a-z0-9]+", entry), entry)
            elif repo != GATE or entry not in ("releases/"+NUMPY, "releases/"+NATIVE):
                continue
            local = EXPORT/entry.split("/", 1)[1]
            require(EXPORT in local.resolve().parents and not local.is_symlink(), local)
            raw = local.read_bytes()
            require(info(raw) == fingerprint, entry)
            if public:
                body = fetch(repo+"/resolve/"+REVISIONS[repo]+"/"+entry, len(raw))
                require(raw == body, "download differs for "+entry)
            results[repo]["files"][entry] = fingerprint
        print(repo, len(results[repo]["files"]), "files matched", flush=True)
    pairs = results[GATE]["files"]
    models = sorted(k for k in pairs if k.startswith("models/"))
    require(len(models) == 6 and len(pairs) == 8 and len(results[LAB]["files"]) == 36, "coverage")
    motion = json.loads((EXPORT/"motion-release.json").read_bytes())
    require(info((EXPORT/MOTION).read_bytes()) == {k:motion[k] for k in ("bytes", "sha256")}, MOTION)
    with ZipFile(EXPORT/NUMPY) as app, ZipFile(EXPORT/NATIVE) as native, ZipFile(EXPORT/MOTION) as combined:
        for z in (app, native, combined):
            require(sorted(k for k in z.namelist() if k.startswith("models/")) == models, "model membership")
            for k in models:
                require(info(z.read(k)) == pairs[k], k)
        executables = {}
        for k in ("bin/axiom-gate.exe", "bin/axiom-gate-arm64.exe"):
            require(combined.read(k) == native.read(k), k)
            executables[k] = info(native.read(k))
    return {"format":"axiom-published-models-v1", "files":results,
            "check_sha256":info(Path(__file__).read_bytes())["sha256"], "motion_sha256":motion["sha256"],
            "shared_models":models, "shared_binaries":executables,
            "bytes":sum(x["bytes"] for v in results.values() for x in v["files"].values())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", action="store_true", help="use the public Hub and confirm unchanged repository tips")
    p.add_argument("--record", type=Path, help="new receipt for a live check")
    args = p.parse_args()
    if args.record and (not args.public or args.record.exists()):
        p.error("--record requires --public and a fresh path")
    result = verify(args.public)
    if args.record:
        with args.record.open("x", encoding="utf8", newline="\n") as f:
            json.dump({"result":result,"utc":datetime.now(timezone.utc).isoformat(),
                       "scope":"Anonymous Hub metadata for all three repositories plus actual model, card, "
                               "contract and EXG1 ZIP downloads for the two recent releases. The first "
                               "pilot was checked by revision only."}, f, indent=2, sort_keys=True)
            f.write("\n")
    print("Verified", result["bytes"], "bytes", "including public downloads" if args.public else "offline")
