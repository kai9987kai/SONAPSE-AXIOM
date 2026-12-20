"""Check a trusted, extracted AXIOM lab release. Only the standard library is needed."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess


def verify(folder):
    folder = folder.resolve()
    recorded = json.loads((folder/"manifest.json").read_bytes())
    if recorded["format"] != "axiom-lab-windows-v1":
        raise ValueError("unknown release format")
    observed = {}
    for file in folder.rglob("*"):
        if file.is_symlink():
            raise ValueError("unexpected link")
        key = file.relative_to(folder).as_posix()
        if file.is_file() and key != "manifest.json":
            observed[key] = {"bytes": file.stat().st_size, "sha256": sha256(file.read_bytes()).hexdigest()}
    if observed != recorded["files"]:
        raise ValueError("release files do not match the manifest")
    return len(observed)


def smoke(folder, machine):
    """Run local, trusted executables only after verifying the external archive hash."""
    folder = folder.resolve()
    verify(folder)
    suffix = {"x64": ".exe", "arm64": "-arm64.exe"}[machine]
    expected = json.loads((folder/"samples/expected.json").read_bytes())

    def run(exe, args, sample):
        data = (folder/"samples"/sample).read_bytes()
        program = folder/"bin"/(exe+suffix)
        out = subprocess.run([str(program), *args], input=data, cwd=folder, capture_output=True,
                             timeout=30, check=True).stdout.decode("ascii").splitlines()
        return [line.split() for line in out]

    def equal(actual, target):
        if actual != target:
            raise ValueError(f"sample mismatch {actual} versus {target}")

    decisions = 0
    for key in ("0123", "6789"):
        exp = expected[key]
        visual = "models/AXIOM-GLYPH"+("" if key == "0123" else "-6789")+"/glyph.axg"
        voice = f"models/AXIOM-VOICE-{key}/voice.axs"
        model = f"models/AXIOM-SENSORS-{key}/model.axj"
        pen = f"models/AXIOM-PEN-{key}/pen.axk"
        suffix_txt = "-"+key+".txt"
        records = iter(run("axiom-joint", [model], "joint"+suffix_txt))
        for answer, route in exp["joint"]:
            if not route:
                equal(next(records), ["?", "4"])
            tag, value, mode, bound = next(records)
            equal((tag, int(value), int(mode)), ("=", answer, route))
            if not math.isfinite(float(bound)) or (route and float(bound) <= 1e-8):
                raise ValueError("invalid decision bound")
            decisions += 1
        equal(next(records, None), None)
        for exe, args, task in (("axiom-lab", ["pen", pen], "pen"),
                                ("axiom-sensors", ["voice", voice], "voice"),
                                ("axiom-sensors", ["orbit", voice, visual], "orbit"),
                                ("glyph", [visual], "glyph")):
            rows = run(exe, args, task+suffix_txt)
            equal(len(rows), len(exp[task]))
            for row, target in zip(rows, exp[task]):
                values = list(map(float, row))
                if not all(map(math.isfinite, values)):
                    raise ValueError("non-finite sample scores")
                if task == "glyph":
                    equal(len(values), 8)
                    equal(values.index(max(values)), target)
                else:
                    equal(len(values), 13 if task == "orbit" else 5)
                    equal(values[0], target)
                decisions += 1
    return decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path(__file__).parent)
    p.add_argument("--run", choices=("x64", "arm64", "both"),
                   help="execute the sample suite in a trusted extracted release")
    args = p.parse_args()
    print(verify(args.folder), "files match the manifest")
    if args.run:
        for arch in (("x64", "arm64") if args.run == "both" else (args.run,)):
            print(arch, smoke(args.folder, arch), "sample decisions matched")
