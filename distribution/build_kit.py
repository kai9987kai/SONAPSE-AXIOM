"""Reassemble this release locally using the tracked model and runtime files."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from verify_release import digest, require, verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXPORTS = ROOT / "exports"
CHECKS = ROOT / "docs" / "verification"
SOURCE = "85dc163f4cb1f24a2747cece0e2d432d653a9e35"
KIT = "SONAPSE-AXIOM-CPU-kit.zip"


def read(path):
    return json.loads(path.read_bytes())


def collect():
    payload = {}
    prior = {}
    for name in ("public-downloads.json", "exg-public-downloads.json"):
        prior.update(read(CHECKS / name)["hugging_face"])
    nano = read(EXPORTS / "release-manifest.json")
    nano_files = {**nano["inference_assets"], "README.md": nano["portable_model_card"]}
    for filename, record in nano_files.items():
        prior["models/AXIOM-NANO/" + filename] = record
    assets = {}
    for package in sorted(EXPORTS.glob("AXIOM-*")):
        require(package.is_dir(), package)
        files = sorted(package.iterdir())
        require((package / "README.md").is_file(), package)
        for path in files:
            key = "models/" + package.name + "/" + path.name
            data = path.read_bytes()
            require(digest(data) == prior[key], key)
            payload[key] = data
        assets[package.name] = sum(f.stat().st_size for f in files if f.name != "README.md")
    require(len(assets) == 15 and len(payload) == 46 and max(assets.values()) < 5000,
            "Specialist coverage changed")
    archives = {"SONAPSE-AXIOM-nano-windows-x64.zip": nano["windows_archive"]}
    compact = read(CHECKS / "compact-glyph.json")
    archives[compact["name"]] = compact["archive"]
    for label in ("lab-release", "courier-release", "faces-release", "gate-release",
                  "gate-numpy", "motion-release"):
        record = read(EXPORTS / (label + ".json"))
        archives[record["archive"]] = {k: record[k] for k in ("bytes", "sha256")}
    paths = [*EXPORTS.glob("*.zip"), *CHECKS.glob("SONAPSE-*.zip")]
    require(sorted(p.name for p in paths) == sorted(archives) and len(paths) == 8,
            "Runtime coverage changed")
    for path in paths:
        key = "releases/" + path.name
        data = path.read_bytes()
        require(digest(data) == archives[path.name], key)
        if key in prior:
            require(digest(data) == prior[key], "Previous archive changed " + key)
        payload[key] = data
    for path in [*EXPORTS.glob("*.json"), CHECKS / "compact-glyph.json"]:
        payload["releases/" + path.name] = path.read_bytes()
    viewers = [*EXPORTS.glob("SONAPSE-*.html"), CHECKS / "decision-lab.html", CHECKS / "recovery-lab.html"]
    require(len(viewers) == 7, "Viewer coverage changed")
    for path in viewers:
        payload["viewers/" + path.name] = path.read_bytes()
    for name in ("START.md", "LICENSE", "verify_release.py"):
        payload[name] = (HERE / name).read_bytes()
    return payload, assets


def assemble(out):
    payload, assets = collect()
    index = {"format": "axiom-kit-v1", "git_commit": SOURCE, "model_inference_bytes": assets,
             "files": {k: digest(v) for k, v in payload.items()}}
    raw = (json.dumps(index, sort_keys=True, indent=2) + "\n").encode()
    if (HERE / "kit-index.json").exists():
        require(raw == (HERE / "kit-index.json").read_bytes(), "Published kit inputs changed")
    payload["kit-index.json"] = raw
    out.mkdir(exist_ok=True, parents=True)
    with ZipFile(out / KIT, "x") as bundle:
        for filename in sorted(payload):
            member = ZipInfo(filename, (2026, 12, 20, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            bundle.writestr(member, payload[filename], compress_type=ZIP_DEFLATED, compresslevel=9)
    result = verify(out / KIT, digest(raw)["sha256"])
    return {"archive": digest((out / KIT).read_bytes()), "contents": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, help="must not already contain the kit ZIP")
    print(json.dumps(assemble(parser.parse_args().output_directory), indent=2))
