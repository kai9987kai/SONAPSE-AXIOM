"""Build or reproduce the AXIOM lab release from verified assets and frozen inputs."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


from axiom.auditing import hash_file
from axiom.compiler.marginal import execute_distribution
from axiom.learning.geometry import Adapter, CENTRE, SQUARE
from axiom.quantisation import joint, glyph, pen, speech
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS, inspect, pair
from datasets.handwriting import population
from datasets.pen import split
from datasets.utterances import corpus
from experiments.evidence import read, write
from experiments.sensors_native import checked, line, packet, sensor_rows
from scripts.verify_lab_folder import verify, smoke

NAME = "SONAPSE-AXIOM-lab-windows.zip"
MANIFEST = "lab-release.json"
EXPORT = ROOT/"exports"
PROGRAMS = ("glyph-native-verified", "lab-native-v1", "sensors-native-v1", "joint-native-v1")
SOURCES = ("annotation.c", "geometry.c", "glyph.c", "glyph_cli.c", "joint_cli.c", "lab_cli.c",
           "orbits.c", "orbits.h", "parallel.c", "pen.c", "questions.c", "sensors_cli.c",
           "skip.c", "switch.c", "voice.c")
MODELS = ("AXIOM-GLYPH", "AXIOM-GLYPH-6789", "AXIOM-PEN-0123", "AXIOM-PEN-6789",
          "AXIOM-VOICE-0123", "AXIOM-VOICE-6789", "AXIOM-SENSORS-0123", "AXIOM-SENSORS-6789")


def serialize(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def fingerprint(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def samples(key, files):
    """Examples are deterministic illustrations. Choose one request and one skip."""
    digits = tuple(map(int, key))
    a, b = pair(key)
    binary = (EXPORT/("AXIOM-SENSORS-"+key)/"model.axj").read_bytes()
    if (joint.sections(binary) != (a, b) or
            read(ROOT/"reports/joint-v1a/receipt.json")["groups"][key]["models"][0]["sha256"][0]
            != fingerprint(binary)["sha256"]):
        raise ValueError("unverified sensor model")
    model = joint.decode(binary)
    bank = ROOT/"reports/alignment-v1"
    receipt = read(bank/"receipt.json")
    cases = checked(bank/(key+".npz"), receipt["groups"][key]["archive_sha256"])
    source, _, _ = corpus(digits[0], False)
    pixels, _, _ = population(list(digits), train=False)
    voices, images = sensor_rows(key)
    rows, targets = [], []
    for i, (x, v, g) in enumerate(zip(cases["x"], cases["voice_ids"], cases["permutation"], strict=True)):
        response = model.predict(x, source[v], lambda: pixels[g])
        skip = int(response["images"] == 0)
        if skip in [s for _, s in targets]:
            continue
        if response["answer"] != cases["predictions"][0, 2, receipt["methods"].index("mixture"), i]:
            raise ArithmeticError("incorrect joint sample")
        rows.append(line(x)+" "+" ".join(voices[j] for j in v))
        if not skip:
            rows.append(" ".join(images[j] for j in g))
        targets.append([response["answer"], skip])
        if len(targets) == 2:
            break
    if len(targets) != 2:
        raise ValueError("incomplete routing sample")
    name = "-"+key+".txt"
    files["samples/joint"+name] = ("\n".join(rows)+"\n").encode("ascii")
    files["samples/orbit"+name] = packet(key, cases, joint.LAYOUT, "permutation", count=4).encode("ascii")
    orbit = cases["predictions"][0, 2, receipt["methods"].index("mixture"), :4].tolist()
    files["samples/voice"+name] = ("\n".join(voices[:4])+"\n").encode("ascii")
    voice = speech.decode(a).probabilities(source[:4]).argmax(1)+digits[0]
    coords = split(digits)[1][0][:4]
    pen_model = pen.decode((EXPORT/("AXIOM-PEN-"+key)/"pen.axk").read_bytes())
    files["samples/pen"+name] = "".join(line(row)+"\n" for row in coords).encode("ascii")
    ids, x = cases["visual_ids"][:4, :2], cases["x"][:4, :3]
    files["samples/glyph"+name] = "".join("2 "+line(y)+" "+line(pixels[idx].ravel())+"\n"
        for y, idx in zip(x, ids, strict=True)).encode("ascii")
    p = glyph.decode(b).probabilities(pixels)[ids]
    actions = execute_distribution(p, x, backend="software").argmax(1)
    return {"joint": targets, "orbit": orbit, "voice": voice.tolist(),
            "pen": pen_model.predict(coords).tolist(), "glyph": actions.tolist()}


def contents():
    files = {"README.md": (ROOT/"docs/LAB_RELEASE.md").read_bytes(), "LICENSE": (ROOT/"LICENSE").read_bytes(),
             "verify.py": (ROOT/"scripts/verify_lab_folder.py").read_bytes(),
             "adapters/centre.axt": Adapter(CENTRE).encode(), "adapters/square.axt": Adapter(SQUARE).encode()}
    for name in ("NATIVE_LAB.md", "SENSORS.md"):
        doc = (ROOT/"docs"/name).read_text(encoding="utf-8")
        base = "https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/"
        files["docs/"+name] = doc.replace("](../research/", "]("+base+"research/").encode()
    for name in SOURCES:
        files["src/"+name] = (ROOT/"native/c99"/name).read_bytes()
    sizes = {}
    for name in MODELS:
        folder = EXPORT/name
        info = joint.inspect(folder) if name.startswith("AXIOM-SENSORS") else inspect(folder)
        total = 0
        for p in sorted(folder.iterdir()):
            if p.is_symlink() or not p.is_file():
                raise ValueError("unregistered asset")
            files["models/"+name+"/"+p.name] = p.read_bytes()
            if p.name != "README.md":
                total += p.stat().st_size
        if not info["ok"] or total != info["asset_bytes"] or total >= 5000 or not (folder/"README.md").is_file():
            raise ValueError("incomplete model")
        sizes[name] = total
    for program in PROGRAMS:
        path = ROOT/"reports"/program
        receipt = read(path/"receipt.json")
        files["reports/"+program+"/receipt.json"] = (path/"receipt.json").read_bytes()
        for row in receipt.get("standalone", receipt.get("verified")):
            file = path/row["file"]
            if (file.parent != path or file.suffix != ".exe" or file.is_symlink()
                    or hash_file(file) != row["sha256"] or file.stat().st_size != row["bytes"]):
                raise ValueError("invalid program")
            files["bin/"+file.name] = file.read_bytes()
    files["samples/expected.json"] = serialize({k: samples(k, files) for k in KEYS})
    files["manifest.json"] = serialize({"format": "axiom-lab-windows-v1", "model_asset_bytes": sizes,
                                         "files": {k: fingerprint(v) for k, v in files.items()}})
    return files


def pack(files):
    handle = BytesIO()
    with ZipFile(handle, "w") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".exe") else 0o100644) << 16
            archive.writestr(info, data, ZIP_DEFLATED, compresslevel=9)
    return handle.getvalue()


@contextmanager
def isolated():
    work = TemporaryDirectory(prefix="ax-lab-")
    try:
        yield Path(work.name)
    finally:
        # Windows may briefly retain a handle after the child process exits.
        for attempt in range(10):
            try:
                work.cleanup()
                break
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(.15)


def run(output, check=False, execute=None):
    files = contents()
    manifest = json.loads(files["manifest.json"])
    raw = pack(files)
    record = {"archive": NAME, **fingerprint(raw), "uncompressed_bytes": sum(map(len, files.values())),
              "files": len(files), "models": manifest["model_asset_bytes"],
              "executables": {k: fingerprint(v) for k, v in files.items() if k.startswith("bin/")},
              "manifest_sha256": fingerprint(files["manifest.json"])["sha256"],
              "licences": "See README.md and individual model cards inside the archive."}
    if check:
        # Different zlib releases can wrap identical content differently.
        previous = read(output/MANIFEST)
        published = (output/NAME).read_bytes()
        if previous != {**record, **fingerprint(published)}:
            raise ArithmeticError("incorrect archive digest or release metadata")
        print("byte-identical recompression", raw == published)
        raw = published
        record = previous
    elif (output/NAME).exists() or (output/MANIFEST).exists():
        raise FileExistsError("existing release")
    with ZipFile(BytesIO(raw)) as archive, isolated() as folder:
        if archive.namelist() != sorted(files):
            raise ValueError("unrecognised archive entry")
        for name, expected in files.items():
            if archive.getinfo(name).file_size != len(expected) or archive.read(name) != expected:
                raise ValueError(f"content mismatch for {name}")
            file = folder/name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(expected)
        print(verify(folder), "payload files verified")
        if execute:
            for arch in (("x64", "arm64") if execute == "both" else (execute,)):
                print(arch, smoke(folder, arch), "sample decisions verified")
    if not check:
        output.mkdir(parents=True, exist_ok=True)
        with (output/NAME).open("xb") as out:
            out.write(raw)
        write(output/MANIFEST, record)
    print(record["bytes"], record["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPORT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--execute", choices=("x64", "arm64", "both"),
                        help="run trusted executables after matching every packaged byte")
    run(**vars(parser.parse_args()))
