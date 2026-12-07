"""Assemble a deterministic Windows x64 runtime archive and portable HF model folder."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import zipfile
from axiom.auditing import verify_package
from axiom.runtime import ROOT

PAYLOAD = ("decoder.axm", "contract.json", "manifest.json")


def fingerprint(path):
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def generate(source, output, graph=None, arm=None):
    source = source.resolve()
    native = source / "runtime" / "axiom.dll"
    raw = native.read_bytes()
    pe = int.from_bytes(raw[60:64], "little")
    if raw[pe:pe+4] != b"PE\0\0" or struct.unpack_from("<H", raw, pe+4)[0] != 0x8664:
        raise ValueError("the Windows distribution requires an x64 PE library")
    receipt_path = source / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt["runtime_sha256"] != fingerprint(native)["sha256"] or receipt["native"]["action_mismatches"]:
        raise ValueError("unverified or mismatched runtime binary")
    seed = receipt["config"]["seeds"][0]
    model_source = source / f"seed-{seed}" / "axiom-nano"
    inspected = verify_package(model_source)
    if not inspected["ok"]:
        raise ValueError(inspected["failure"])
    output.mkdir(parents=True, exist_ok=True)
    model = output / "AXIOM-NANO"
    model.mkdir(exist_ok=True)
    for file in PAYLOAD:
        if (model / file).exists() and (model / file).read_bytes() != (model_source / file).read_bytes():
            raise ValueError("existing model export uses different inference assets")
        shutil.copyfile(model_source / file, model / file)
    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    card = card.replace(
        "See [dataset card](DATASET_CARD.md), [scientific report](SCIENTIFIC_REPORT.md), and [pilot receipts](reports/pilot/receipt.json).",
        "The companion SONAPSE-AXIOM checkout contains the dataset card, scientific report, and full pilot receipts.")
    (model / "README.md").write_text(card, encoding="utf-8")
    if not verify_package(model)["ok"]:
        raise ValueError("copied release failed verification")
    archive = output / "SONAPSE-AXIOM-nano-windows-x64.zip"
    sources = {"runtime/axiom.dll": native, "LICENSE": ROOT / "LICENSE",
               "REPRODUCTION_GUIDE.md": ROOT / "REPRODUCTION_GUIDE.md",
               "reports/pilot/receipt.json": receipt_path,
               **{f"exports/AXIOM-NANO/{x.name}": x for x in model.iterdir()}}
    supplementary = {}
    for report_path, name in ((graph, "axiom_graph.dll"), (arm, "axiom-decoder-windows-arm64.exe")):
        if report_path is None:
            continue
        probe = json.loads((report_path / "receipt.json").read_text())
        binary = report_path / name
        measured = fingerprint(binary)
        if measured["sha256"] != probe.get("sha256", probe.get("runtime_sha256")):
            raise ValueError("supplementary runtime digest mismatch")
        sources["runtime/" + name] = binary
        sources["reports/" + report_path.name + "/receipt.json"] = report_path / "receipt.json"
        supplementary[name] = measured
    for folder in ("axiom", "datasets", "environments", "dashboard", "native"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in (".py", ".js", ".css", ".html", ".c"):
                sources[path.relative_to(ROOT).as_posix()] = path
    for folder, pattern in (("benchmarks", "*.py"), ("configs", "*.json")):
        for path in (ROOT / folder).glob(pattern):
            sources[path.relative_to(ROOT).as_posix()] = path
    for name in ("experiments/__init__.py", "experiments/mechanisms.py", "pyproject.toml"):
        sources[name] = ROOT / name
    with tempfile.TemporaryDirectory(dir=output) as directory:
        candidate = Path(directory) / archive.name
        with zipfile.ZipFile(candidate, "x", zipfile.ZIP_DEFLATED) as z:
            for name, file in sorted(sources.items()):
                z.writestr(zipfile.ZipInfo(name), file.read_bytes(), zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(candidate) as z:
            if z.testzip() is not None:
                raise RuntimeError("archive integrity check failed")
        candidate.replace(archive)
    release = {"model": "AXIOM-NANO", "source_seed": seed, "source_commit": receipt["git_commit"],
               "profile": receipt["profile"], "inference_assets": {file: fingerprint(model / file) for file in PAYLOAD},
               "runtime": {"architecture": "windows-x64", **fingerprint(native)},
               "supplementary_runtimes": supplementary,
               "portable_model_card": fingerprint(model / "README.md"),
               "windows_archive": fingerprint(archive)}
    (output / "release-manifest.json").write_text(json.dumps(release, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(release, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("reports/pilot"))
    parser.add_argument("--output", type=Path, default=Path("exports"))
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--arm", type=Path)
    args = parser.parse_args()
    generate(args.source, args.output, args.graph, args.arm)


if __name__ == "__main__":
    main()
