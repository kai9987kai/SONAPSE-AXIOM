"""Verify an extracted AXIOM Courier bundle. Requires only the Python standard library."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


def verify(root):
    root = root.resolve()
    contents = {}
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError("unexpected symbolic link")
        if p.is_file() and p != root/"manifest.json":
            contents[p.relative_to(root).as_posix()] = {
                "sha256": sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    manifest = json.loads((root/"manifest.json").read_bytes())
    if manifest["format"] != "axiom-courier-windows-v1" or manifest["files"] != contents:
        raise ValueError("unrecognised bundle")
    return len(contents)


def smoke(root, arch):
    verify(root)
    suffix = {"x64": ".exe", "arm64": "-arm64.exe"}[arch]
    exe = root/"bin"/("axiom-courier"+suffix)
    targets = json.loads((root/"samples/expected.json").read_bytes())
    count = 0
    for key in ("0123", "6789"):
        source = (root/"samples"/(key+".txt")).read_bytes().splitlines(keepends=True)
        path = root/"models"/("AXIOM-COURIER-"+key)/"model.axw"
        expected = targets[key]
        for args, packet, wanted in [([], source, expected["code"]),
                                     (["edges"], source, expected["edges"]),
                                     ([expected["code"][3].split()[1]], source[4:], expected["code"][4:])]:
            result = subprocess.run([exe, path, *args], input=b"".join(packet), check=True, cwd=root,
                                    capture_output=True, timeout=30)
            if result.stdout.decode("ascii").splitlines() != wanted:
                raise ArithmeticError("native stream mismatch")
            count += len(wanted)
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", choices=("x64", "arm64", "both"),
                   help="only execute after independently verifying the release checksum")
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    print(verify(here), "verified payloads")
    if args.execute:
        for host in (("x64", "arm64") if args.execute == "both" else (args.execute,)):
            print(host, smoke(here, host), "sample decisions")
