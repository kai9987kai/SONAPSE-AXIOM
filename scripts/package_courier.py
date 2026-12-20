"""Make a reproducible Windows AXW1 stream release and exercise both native builds."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import courier
from axiom.runtime import ROOT
from datasets.handwriting import population
from datasets.utterances import corpus
from experiments.courier_native import NATIVE, EXPORTS, KEYS, STUDY, checked, packets
from experiments.evidence import read, write
from scripts.package_lab import fingerprint, isolated, pack, serialize
from scripts.verify_courier import verify, smoke

FOLDER = ROOT/"reports/courier-native-v1"
NAME = "SONAPSE-AXIOM-courier-windows.zip"
MANIFEST = "courier-release.json"


def samples(key, raw, files):
    target = read(STUDY/"receipt.json")["groups"][key]
    cases = checked(STUDY/(key+".npz"), target["archive_sha256"])
    lines = packets(key, cases, 1)[:8]
    files["samples/"+key+".txt"] = "".join(lines).encode("ascii")
    model = courier.decode(raw)
    audio = corpus(int(key[0]), False)[0]
    pixels = population(list(map(int, key)), train=False)[0]
    state = bytes(3)
    results = {"code": [], "edges": []}
    for j, line in enumerate(lines):
        words = line.split()
        speech = np.array(words[1:209], dtype="f4").reshape(2, 104)
        images = np.array(words[209:], dtype=int).reshape(4, 64)
        if (not np.array_equal(speech, audio[cases["voice_ids"][j, ~cases["missing"][j]]])
                or sorted(map(tuple, images)) != sorted(map(tuple, pixels[cases["visual_ids"][j]]))):
            raise ValueError("wrong sensor rows")
        y = model.predict(int(words[0]), speech, images, state)
        state = y["code"]
        if (state != cases["codes"][0, 1, j].tobytes() or y["word"] != cases["words"][0, 1, 8, j]):
            raise ArithmeticError("Python sample decision mismatch")
        strengths = cases["edges"][0, 1, j].tobytes().hex()
        for key2, code in (("code", int.from_bytes(state, "little")), ("edges", strengths)):
            results[key2].append(" ".join(map(str, [y["word"], code, y["best"], y["event"],
                                                 int(y["inconsistent"]), *y["voice"], *y["camera"]])))
    return results


def contents():
    files = {"LICENSE": (ROOT/"LICENSE").read_bytes(), "README.md": (ROOT/"docs/COURIER.md").read_bytes(),
             "verify.py": (ROOT/"scripts/verify_courier.py").read_bytes(),
             "reports/receipt.json": (FOLDER/"receipt.json").read_bytes()}
    report = read(FOLDER/"receipt.json")
    if {row["machine"] for row in report["verified"]} != {"arm64", "x64"}:
        raise ValueError("missing processor architecture")
    for name in (*NATIVE, "native/c99/wiring.h"):
        if hash_file(ROOT/name) != report["source"]["source_sha256"][name]:
            raise ValueError("native sources changed")
        files["src/"+Path(name).name] = (ROOT/name).read_bytes()
    for row in report["verified"]:
        binary = FOLDER/row["file"]
        if (binary.name not in ("axiom-courier-arm64.exe", "axiom-courier.exe") or binary.parent != FOLDER
                or binary.is_symlink() or row["mismatches"] or hash_file(binary) != row["sha256"]):
            raise ValueError("experimental binary does not match")
        files["bin/"+binary.name] = binary.read_bytes()
    expected = {}
    for key in KEYS:
        folder = EXPORTS/("AXIOM-COURIER-"+key)
        info = courier.inspect(folder)
        if any(row["groups"][key]["sha256"] != info["sha256"] for row in report["verified"]):
            raise ValueError("model changed")
        for name in ("model.axw", "README.md"):
            files["models/"+folder.name+"/"+name] = (folder/name).read_bytes()
        expected[key] = samples(key, (folder/"model.axw").read_bytes(), files)
    files["samples/expected.json"] = serialize(expected)
    files["manifest.json"] = serialize({"format": "axiom-courier-windows-v1",
                                        "files": {k: fingerprint(v) for k, v in files.items()}})
    return files


def run(output, check=False, execute=None):
    files = contents()
    raw = pack(files)
    if check:
        old = (output/NAME).read_bytes()
        print("byte-identical recompression", old == raw)
        raw = old
    elif (output/NAME).exists() or (output/MANIFEST).exists():
        raise FileExistsError("existing archive")
    record = {"archive": NAME, **fingerprint(raw), "files": len(files),
              "manifest_sha256": fingerprint(files["manifest.json"])["sha256"],
              "uncompressed_bytes": sum(map(len, files.values())),
              "model_asset_bytes": {"AXIOM-COURIER-"+k: courier.SIZE for k in KEYS},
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
            for arch in (("x64", "arm64") if execute == "both" else (execute,)):
                print(arch, smoke(folder, arch), "native decisions verified")
    if not check:
        output.mkdir(parents=True, exist_ok=True)
        with (output/NAME).open("xb") as out:
            out.write(raw)
        write(output/MANIFEST, record)
    print(record["bytes"], record["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPORTS)
    parser.add_argument("--execute", choices=("x64", "arm64", "both"))
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
