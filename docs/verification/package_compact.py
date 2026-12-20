"""Reconstruct the compact glyph ZIP from verified releases and compact builds."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAB = ROOT/"exports/SONAPSE-AXIOM-lab-windows.zip"
ARCHIVE = HERE/"SONAPSE-AXIOM-glyph-compact-windows.zip"
META = HERE/"compact-glyph.json"
BINARY = ("glyph.exe", "glyph-arm64.exe")


def dump(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("utf8")


def identify(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def package(binaries, parity):
    require(identify(LAB.read_bytes())["sha256"] ==
            "2963b3dcb690ab313ef041bd705c11ae935ee4cc3dd131be1b08a65a8599632a", "unexpected lab ZIP")
    builds = (HERE/"rebuilt-commands.json").read_bytes()
    targets = {rec["machine"]: rec["commands"]["glyph"]["sha256"]
               for rec in json.loads(builds)["rebuilds"] if rec["bundle"] == "lab"}
    reports = json.loads(parity)
    require(reports["script"] == identify((HERE/"compact_glyph.py").read_bytes())
            and reports["rebuild"] == identify(builds), "different verification code")
    require({(v["key"], v["machine"]) for v in reports["checks"]} ==
            {(key, arch) for key in ("0123", "6789") for arch in ("x64", "arm64")}, "missing checks")
    contents = {"README.md": (HERE/"GLYPH.md").read_bytes(), "verify.py": (HERE/"verify_compact.py").read_bytes(),
                "parity.json": parity, "rebuild.json": builds}
    for name, arch in zip(BINARY, ("x64", "arm64"), strict=True):
        require(identify(binaries[name])["sha256"] == targets[arch], name)
        contents["bin/"+name] = binaries[name]
    for test in reports["checks"]:
        require(test["compact"]["sha256"] == targets[test["machine"]], "wrong test binary")
        for mode in ("hard", "marginal"):
            require(test["stdout"][mode]["same_as_original"] and test["compact"][mode]["cases"] == 3072
                    and test["compact"][mode]["mismatches"] == 0, "failed action comparison")
    with ZipFile(LAB) as z:
        for name in ("LICENSE", "src/glyph.c", "src/glyph_cli.c", "samples/glyph-0123.txt", "samples/glyph-6789.txt"):
            contents[name] = z.read(name)
        for model in ("AXIOM-GLYPH", "AXIOM-GLYPH-6789"):
            for filename in ("glyph.axg", "manifest.json", "contract.json", "README.md"):
                key = "models/"+model+"/"+filename
                original = (ROOT/"exports"/model/filename).read_bytes()
                require(original == z.read(key), key)
                contents[key] = original
        contents["samples/expected.json"] = dump({k: v["glyph"] for k, v in json.loads(
            z.read("samples/expected.json")).items()})
    files = {path: identify(value) for path, value in contents.items()}
    contents["manifest.json"] = dump({"format": "axiom-compact-glyph-bundle-v1", "files": files})
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        for name, data in sorted(contents.items()):
            meta = ZipInfo(name)
            meta.create_system = 3
            meta.external_attr = 0o100644 << 16
            z.writestr(meta, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    archive = buffer.getvalue()
    record = {"archive": identify(archive), "name": ARCHIVE.name, "payloads": len(files),
              "binaries": {k: identify(v) for k, v in binaries.items()},
              "parity": identify(parity), "manifest": identify(contents["manifest.json"]),
              "packer_sha256": identify(Path(__file__).read_bytes())["sha256"]}
    return archive, record


@contextmanager
def workspace():
    temp = TemporaryDirectory(prefix="axg-pack-")
    try:
        yield temp.name
    finally:
        # On Windows a just-exited executable can remain mapped briefly.
        for attempt in range(10):
            try:
                temp.cleanup()
                break
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(0.15*(1+attempt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--from-build", type=Path)
    group.add_argument("--check", action="store_true")
    parser.add_argument("--execute", choices=("x64", "arm64", "both"))
    args = parser.parse_args()
    if args.check:
        with ZipFile(ARCHIVE) as z:
            data, record = package({k: z.read("bin/"+k) for k in BINARY}, z.read("parity.json"))
        require(META.read_bytes() == dump(record) and data == ARCHIVE.read_bytes(), "archive differs")
    else:
        if ARCHIVE.exists() or META.exists():
            raise FileExistsError("release exists")
        f = args.from_build
        data, record = package({k: (f/k).read_bytes() for k in BINARY}, (f/"parity.json").read_bytes())
    with workspace() as tmp, ZipFile(BytesIO(data)) as z:
        z.extractall(tmp)
        run = ["--execute", args.execute] if args.execute else []
        subprocess.run([sys.executable, "-I", "verify.py", *run], cwd=tmp, check=True, timeout=100)
    if not args.check:
        with ARCHIVE.open("xb") as fp:
            fp.write(data)
        with META.open("xb") as fp:
            fp.write(dump(record))
    print(record["name"], record["archive"])


if __name__ == "__main__":
    main()
