"""Verify an unpacked AXIOM Gate archive with the standard library only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

KEYS = ("0123", "6789")
COMMANDS = {"x64": "axiom-gate.exe", "arm64": "axiom-gate-arm64.exe"}


def verify(root):
    root = root.resolve()
    manifest = root/"manifest.json"
    actual = {}
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError("unexpected symbolic link")
        if p.is_file() and p != manifest:
            actual[p.relative_to(root).as_posix()] = {
                "bytes": p.stat().st_size, "sha256": sha256(p.read_bytes()).hexdigest()}
    meta = json.loads(manifest.read_bytes())
    if meta != {"format": "axiom-gate-windows-v1", "files": actual}:
        raise ValueError("different files or unknown bundle")
    expected = json.loads((root/"samples/expected.json").read_bytes())
    if set(expected) != set(KEYS):
        raise ValueError("missing sample answers")
    for key in KEYS:
        model = root/"models"/("AXIOM-GATE-"+key)
        gate, axf = (model/"rank.exg").read_bytes(), (model/"model.axf").read_bytes()
        if (len(gate) != 20 or gate[:8] != b"EXG1"+bytes.fromhex("23232727")
                or len(axf) != 4976 or axf[:4] != b"AXF1" or axf[12:16] != bytes(map(int, key))
                or gate[8:] != sha256(gate[:8]+axf).digest()[:12]
                or axf[-32:] != sha256(axf[:-32]).digest()):
            raise ValueError("different controller or neural package")
        if len(expected[key]) != 32 or any(len(line.split()) != 8 for line in expected[key]):
            raise ValueError("incomplete answers")
        if len((root/"samples"/(key+".txt")).read_bytes().splitlines()) != 32:
            raise ValueError("incomplete sample stream")
    return len(actual)


def smoke(root, arch):
    root = root.resolve()
    verify(root)
    exe = root/"bin"/COMMANDS[arch]
    targets = json.loads((root/"samples/expected.json").read_bytes())
    count = 0
    for key in KEYS:
        source = (root/"samples"/(key+".txt")).read_bytes().splitlines(keepends=True)
        folder = root/"models"/("AXIOM-GATE-"+key)
        expected = targets[key]
        def invoke(args, lines):
            result = subprocess.run([exe, folder/"model.axf", folder/"rank.exg", *args], cwd=root,
                                    input=b"".join(lines), check=True, capture_output=True, timeout=30)
            return result.stdout.decode("ascii").splitlines()
        if invoke(["audit"], []) != ["EXG1 23232727 16 5201 10956 2760"]:
            raise ArithmeticError("unexpected native audit")
        for args, packet, wanted in [([], source, expected),
                                     ([expected[14].split()[1]], source[15:], expected[15:]),
                                     (["154", "32"], source*2, expected*2)]:
            if invoke(args, packet) != wanted:
                raise ArithmeticError("native stream mismatch")
            count += len(wanted)
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", choices=("x64", "arm64", "both"),
                   help="execute only after checking the archive against a trusted digest")
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    print(verify(here), "verified payload files")
    if args.execute:
        for host in (COMMANDS if args.execute == "both" else (args.execute,)):
            print(host, smoke(here, host), "sample decisions")
