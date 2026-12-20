"""Package the EXG1 model pair, portable C99 sources and checked example streams."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from axiom.auditing import hash_file
from axiom.router import exchange as ex, ranked
from axiom.runtime import ROOT
from experiments.evidence import read, write
from experiments.exg_native import FILES, HEADERS, STUDY, packets, targets, expected
from scripts.export_ranked import DEST, KEYS, model_path, run as check_models
from scripts.package_lab import fingerprint, isolated, pack, serialize
from scripts.verify_gate import COMMANDS, smoke, verify

FOLDER = ROOT/"reports/exg-native-v1"
NAME = "SONAPSE-AXIOM-gate-windows.zip"
MANIFEST = "gate-release.json"


def samples(key, study, files):
    data = targets(study, key)
    j = study["config"]["schedule"].index("drift")
    want = expected(data, 0, j, study["config"]["length"])[:32]
    subset = {k: data[k][:32] for k in ("missing", "visual_ids", "voice_ids")}
    subset["links"] = data["links"][:, :32]
    lines = packets(key, subset, j)
    files["samples/"+key+".txt"] = "".join(lines).encode("ascii")
    model = ranked.load(model_path(key))
    results = []
    state = ex.RESET
    for line, reference in zip(lines, want, strict=True):
        fields = line.split()
        audio = np.asarray(fields[1:209], dtype="f4").reshape(2, 104)
        images = np.asarray(fields[209:], dtype=int).reshape(4, 64)
        y = model.predict(int(fields[0]), audio, images, state)
        state = y["state"]
        got = [int(y[k]) for k in ("word", "state", "frame", "mirror", "strict", "streak", "rank", "exception")]
        if got != reference.tolist():
            raise ArithmeticError("sample differs from frozen prediction")
        results.append(" ".join(map(str, got)))
    return results


def contents():
    check_models(check=True)
    build = read(FOLDER/"build.json")
    report = read(FOLDER/"receipt.json")
    study = read(STUDY/"receipt.json")
    if (report["build_sha256"] != hash_file(FOLDER/"build.json") or
            report["study_sha256"] != hash_file(STUDY/"receipt.json")):
        raise ValueError("native evidence does not match test or build")
    files = {"LICENSE": (ROOT/"LICENSE").read_bytes(), "README.md": (ROOT/"docs/GATE.md").read_bytes(),
             "verify.py": (ROOT/"scripts/verify_gate.py").read_bytes(),
             "reports/receipt.json": (FOLDER/"receipt.json").read_bytes(),
             "reports/build.json": (FOLDER/"build.json").read_bytes(),
             "reports/exg-models.json": (DEST/"exg-models.json").read_bytes()}
    if sorted(r["machine"] for r in report["commands"]) != sorted(COMMANDS):
        raise ValueError("unexpected executables")
    for name in FILES+HEADERS:
        if hash_file(ROOT/name) != build["sources"][name]:
            raise ValueError("native sources changed")
        files["src/"+Path(name).name] = (ROOT/name).read_bytes()
    for row in report["commands"]:
        name = COMMANDS[row["machine"]]
        path = FOLDER/name
        if (name != row["file"] or path.is_symlink() or hash_file(path) != row["sha256"]
                or any(r["differences"] or r["rows"] != 20480
                       for key in KEYS for r in row["groups"][key].values())):
            raise ValueError("native executable differs from successful test")
        files["bin/"+name] = path.read_bytes()
    answers = {}
    for key in KEYS:
        folder = model_path(key)
        for name in ("README.md", "model.axf", "rank.exg"):
            files["models/"+folder.name+"/"+name] = (folder/name).read_bytes()
        answers[key] = samples(key, study, files)
    files["samples/expected.json"] = serialize(answers)
    files["manifest.json"] = serialize({"format": "axiom-gate-windows-v1",
                                        "files": {k: fingerprint(v) for k, v in files.items()}})
    return files


def run(output=DEST, check=False, execute=None):
    files = contents()
    raw = pack(files)
    if check:
        old = (output/NAME).read_bytes()
        print("byte-identical recompression", old == raw)
        raw = old
    elif (output/NAME).exists() or (output/MANIFEST).exists():
        raise FileExistsError("refusing to overwrite an archive")
    record = {"archive": NAME, **fingerprint(raw), "files": len(files),
              "manifest_sha256": fingerprint(files["manifest.json"])["sha256"],
              "uncompressed_bytes": sum(map(len, files.values())),
              "model_asset_bytes": {"AXIOM-GATE-"+k: 4996 for k in KEYS},
              "executables": {k: fingerprint(v) for k, v in files.items() if k.startswith("bin/")}}
    if check and read(output/MANIFEST) != record:
        raise ValueError("release digest mismatch")
    with ZipFile(BytesIO(raw)) as z, isolated() as folder:
        if z.namelist() != sorted(files):
            raise ValueError("unexpected archive entry")
        for k, v in files.items():
            if z.getinfo(k).file_size != len(v) or z.read(k) != v:
                raise ValueError("archive content differs")
            path = folder/k
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(v)
        print(verify(folder), "payload files verified")
        if execute:
            for arch in (COMMANDS if execute == "both" else (execute,)):
                print(arch, smoke(folder, arch), "native decisions verified")
    if not check:
        output.mkdir(parents=True, exist_ok=True)
        with (output/NAME).open("xb") as out:
            out.write(raw)
        write(output/MANIFEST, record)
    print(record["bytes"], record["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--execute", choices=("x64", "arm64", "both"))
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
