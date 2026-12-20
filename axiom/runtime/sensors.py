"""Model-folder contracts for offline speech and optical sensor pairs."""
from hashlib import sha256
from pathlib import Path
import json

from axiom.quantisation import glyph, speech, pen
from axiom.runtime import ROOT

KEYS = ("0123", "6789")


def optical_assets(raw):
    """AXG1 encodes operators. A separate explicit contract binds digits 6..9."""
    glyph.decode(raw)
    if raw[6] != 8:
        raise ValueError("second alphabet requires eight-bit row codes")
    config = dict(glyph.contract(8), digits=[6, 7, 8, 9])
    parts = {"glyph.axg": raw, "contract.json": speech.serialized(config)}
    parts["manifest.json"] = speech.serialized({
        "schema": "axiom-glyph-6789-v1",
        "assets": {k: {"bytes": len(v), "sha256": sha256(v).hexdigest()} for k, v in parts.items()}})
    return parts


def inspect_optical(folder):
    folder = Path(folder)
    names = {p.name for p in folder.iterdir()}
    required = glyph.FILES | {"manifest.json"}
    if not required <= names or names - required - {"README.md"}:
        raise ValueError("unexpected optical package contents")
    for name in names:
        p = folder / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 16384:
            raise ValueError("invalid optical package file")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("invalid optical manifest")
    if manifest.get("schema") == glyph.SCHEMA:
        return glyph.inspect(folder)
    parts = optical_assets((folder / "glyph.axg").read_bytes())
    if any((folder/k).read_bytes() != data for k, data in parts.items()):
        raise ValueError("alternate optical package integrity mismatch")
    return {"ok": True, "parameters": 1108, "asset_bytes": sum(map(len, parts.values())),
            "manifest": manifest, "contract": json.loads(parts["contract.json"])}


def inspect(folder):
    folder = Path(folder)
    if (folder / "voice.axs").is_file():
        return speech.inspect(folder)
    if (folder / "pen.axk").is_file():
        return pen.inspect(folder)
    return inspect_optical(folder)


def pair(key, root=ROOT / "exports"):
    """Check the alphabet in both audited contracts before using either model."""
    if key not in KEYS:
        raise ValueError("unknown alphabet")
    voice = Path(root) / ("AXIOM-VOICE-" + key)
    visual = Path(root) / ("AXIOM-GLYPH" + ("" if key == "0123" else "-" + key))
    info = {}
    for folder, name in ((voice, "voice.axs"), (visual, "glyph.axg")):
        report = inspect(folder)
        if report["contract"]["digits"] != list(map(int, key)):
            raise ValueError("incompatible alphabets")
        raw = (folder / name).read_bytes()
        if sha256(raw).hexdigest() != report["manifest"]["assets"][name]["sha256"]:
            raise ValueError("sensor model changed")
        info[name] = raw
    return info["voice.axs"], info["glyph.axg"]
