"""Build a directly runnable two-model archive and compare it with frozen C99 sample outputs."""
import argparse
import ast
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

from axiom.runtime import ROOT
from experiments.evidence import read, write
from scripts.export_ranked import DEST, model_path, run as check_models
from scripts.package_gate import KEYS, MANIFEST as WINDOWS_INDEX, NAME as WINDOWS_NAME
from scripts.package_lab import fingerprint, isolated, pack, serialize

NAME = "SONAPSE-AXIOM-gate-numpy.zip"
MANIFEST = "gate-numpy.json"
MODULES = ("axiom/__init__", "axiom/connectome/courier", "axiom/connectome/wiring",
           "axiom/learning/glyph", "axiom/learning/speech", "axiom/memory/faces",
           "axiom/quantisation/courier", "axiom/quantisation/fixed",
           "axiom/router/alignment", "axiom/router/exchange", "axiom/router/ranked")
NAMESPACES = ("connectome", "learning", "memory", "router")


def codec(name, definitions):
    """Include the checked codec definitions verbatim without unrelated training and export paths."""
    path = ROOT/"axiom/quantisation"/(name+".py")
    source = path.read_text(encoding="utf8")
    output, found = [], []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            take = node.names[0].name in ("numpy", "struct")
        elif isinstance(node, ast.ImportFrom):
            take = node.module in ("axiom.learning.glyph", "axiom.learning.speech", "axiom.quantisation")
        elif isinstance(node, ast.Assign):
            take = name != "__init__" and node.targets[0].id in ("HEADER", "SIZE")
        elif isinstance(node, ast.FunctionDef) and node.name in definitions:
            if node.decorator_list:
                raise ValueError("unexpected codec decorator")
            found.append(node.name)
            take = True
        else:
            take = False
        if take:
            output.append(ast.get_source_segment(source, node))
    if tuple(found) != definitions:
        raise ValueError("missing codec definition")
    return ("\n\n".join(output)+"\n").encode("utf8")


def distribution():
    exports = check_models(check=True)
    files = {k+".py": (ROOT/(k+".py")).read_bytes() for k in MODULES}
    for name in NAMESPACES:
        files["axiom/"+name+"/__init__.py"] = b'"""Namespace for portable inference."""\n'
    for name, definitions in (("__init__", ("pack", "unpack")), ("glyph", ("size", "encode", "decode")),
                              ("speech", ("encode", "decode"))):
        files["axiom/quantisation/"+name+".py"] = codec(name, definitions)
    files["__main__.py"] = (ROOT/"scripts/gate_numpy_entry.py").read_bytes()
    files["LICENSE"] = (ROOT/"LICENSE").read_bytes()
    files["README.md"] = (ROOT/"docs/GATE_NUMPY.md").read_bytes()
    archive = (DEST/WINDOWS_NAME).read_bytes()
    if fingerprint(archive)["sha256"] != read(DEST/WINDOWS_INDEX)["sha256"]:
        raise ValueError("sample source archive differs")
    study = ROOT/"reports/exg-test-v1"
    meta = read(study/"receipt.json")
    with ZipFile(BytesIO(archive)) as reference:
        expected = json.loads(reference.read("samples/expected.json"))
        streams = {k: reference.read("samples/"+k+".txt").splitlines(keepends=True) for k in KEYS}
    for key in KEYS:
        folder = model_path(key)
        for name in ("rank.exg", "model.axf", "README.md"):
            files["models/"+folder.name+"/"+name] = (folder/name).read_bytes()
        cases = []
        source = study/(key+".npz")
        if fingerprint(source.read_bytes())["sha256"] != meta["groups"][key]["archive_sha256"]:
            raise ValueError("different annotations")
        with np.load(source, allow_pickle=False) as data:
            target, returned = data["truth"], data["returns"][0]
            for i in (0, 1, 16, 17):
                word = int(target[i])
                entry = {"trip": i+1, "input": streams[key][i].decode("ascii").strip(),
                         "incoming": int(expected[key][i-1].split()[1]) if i else 154,
                         "target": "".join(key[(word >> j) & 3] for j in (6, 4, 2, 0)),
                         "returned": bool(returned[i]), "expected": expected[key][i]}
                cases.append(entry)
        files["samples/"+key+".json"] = serialize(cases)
    files["manifest.json"] = serialize({"format": "axiom-gate-numpy-v1", "models": exports["models"],
                                        "files": {k: fingerprint(v) for k, v in files.items()}})
    return files, expected, streams


def smoke(raw, expected, streams):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    with isolated() as scratch:
        app = scratch/NAME
        app.write_bytes(raw)

        def invoke(*args, data=b"", invalid=False, path=app):
            result = subprocess.run([sys.executable, "-I", path, *args], cwd=scratch, env=env, input=data,
                                    capture_output=True, timeout=60)
            if result.returncode != (2 if invalid else 0):
                raise ArithmeticError(result.stderr.decode(errors="replace"))
            return result.stdout.decode("ascii").splitlines()

        if json.loads("\n".join(invoke("verify")))["samples_checked"] != 8:
            raise ArithmeticError("missing packaged examples")
        decisions = 0
        for key in KEYS:
            packet = b"".join(streams[key])
            examples = [json.loads(s) for s in invoke("demo", key)]
            for n, item in zip((1, 2, 17, 18), examples, strict=True):
                row = expected[key][n-1].split()
                if item["trip"] != n or int(row[0]) != item["predicted"]["word"]:
                    raise ArithmeticError("example differs")
            if invoke("predict", key, "--period", "32", data=packet*2) != expected[key]*2:
                raise ArithmeticError("stream differs")
            if invoke("predict", key, "--state", expected[key][14].split()[1],
                      data=b"".join(streams[key][15:])) != expected[key][15:]:
                raise ArithmeticError("restart differs")
            sample = invoke("sample", key)
            demo = [json.loads(s) for s in invoke("predict", key, "--json", data="\n".join(sample).encode())]
            if demo != [x["predicted"] for x in examples[:2]]:
                raise ArithmeticError("JSON stream differs")
            decisions += len(expected[key])*2+len(expected[key][15:])+len(demo)
        invoke("predict", "0123", "--state", "251", invalid=True)
        invoke("predict", "6789", "--period", "0", invalid=True)
        invoke("predict", "0123", data=b"3 nan 5\n", invalid=True)
        invoke("predict", "6789", data=streams["6789"][0].rstrip()+b" 0\n", invalid=True)
        with ZipFile(app) as original:
            members = {k: original.read(k) for k in original.namelist()}
        bad = scratch/"invalid.zip"
        members["models/AXIOM-GATE-0123/rank.exg"] = bytes(20)
        bad.write_bytes(pack(members))
        invoke("verify", invalid=True, path=bad)
    return {"predictions": decisions, "example_decisions": 8, "rejections": 5, "isolated_python": True}


def run(output=DEST, check=False):
    files, expected, streams = distribution()
    path = output/NAME
    if not check and (path.exists() or (output/MANIFEST).exists()):
        raise FileExistsError("choose a new output location")
    raw = pack(files)
    if check:
        saved = path.read_bytes()
        print("byte-identical recompression", saved == raw)
        raw = saved
    with ZipFile(BytesIO(raw)) as z:
        if z.namelist() != sorted(files) or any(z.read(k) != data for k, data in files.items()):
            raise ValueError("portable payload differs")
    evidence = smoke(raw, expected, streams)
    result = {"archive": NAME, "files": len(files), **fingerprint(raw),
              "uncompressed_bytes": sum(map(len, files.values())), "verbatim_modules": len(MODULES),
              "codec_subsets": 3, "package_namespaces": len(NAMESPACES),
              "manifest_sha256": fingerprint(files["manifest.json"])["sha256"], "checks": evidence}
    if check:
        if read(output/MANIFEST) != result:
            raise ValueError("different portable package receipt")
    else:
        output.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(raw)
        write(output/MANIFEST, result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
