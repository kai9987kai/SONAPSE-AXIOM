"""AXG1. Separate fixed-width format for the 64-input handwritten operator classifier."""
import json
from pathlib import Path
import struct
import numpy as np
from axiom.auditing import hash_file
from axiom.compiler import SYMBOLS
from axiom.learning.glyph import Glyph
from axiom.quantisation import pack, unpack

HEADER = struct.Struct("<4sBBBB")
FILES = {"glyph.axg", "contract.json"}
SCHEMA = "axiom-glyph-manifest-v1"


def size(bits):
    if type(bits) is not int or bits not in (2, 4, 8):
        raise ValueError("unsupported glyph precision")
    return HEADER.size + 20 * 8 + (16 * 64 + 4 * 16) * bits // 8


def encode(model, bits=8):
    size(bits)
    chunks = [HEADER.pack(b"AXG1", 1, 16, bits, 1)]
    for weight, bias in ((model.w1, model.b1), (model.w2, model.b2)):
        scales, values = pack(weight, bits, "row")
        chunks.extend((scales.tobytes(), bias.astype("<f4").tobytes(), values.tobytes()))
    return b"".join(chunks)


def decode(raw):
    if len(raw) < HEADER.size:
        raise ValueError("missing glyph header")
    magic, version, hidden, bits, rows = HEADER.unpack_from(raw)
    if (magic, version, hidden, rows) != (b"AXG1", 1, 16, 1) or len(raw) != size(bits):
        raise ValueError("invalid AXG1 header or size")
    offset = HEADER.size
    arrays = []
    for out, inputs in ((16, 64), (4, 16)):
        scale = np.frombuffer(raw, "<f4", out, offset)
        bias = np.frombuffer(raw, "<f4", out, offset + out * 4)
        offset += out * 8
        n = inputs * out
        values = unpack(np.frombuffer(raw, "u1", n * bits // 8, offset), bits, n)
        if (not np.isfinite(scale).all() or np.any(scale <= 0) or np.any(scale > 100)
                or np.any(values == -(1 << (bits - 1)))):
            raise ValueError("invalid glyph weights or scales")
        arrays.extend((scale[:, None] * values.reshape(out, inputs), bias))
        offset += n * bits // 8
    return Glyph(*arrays)


def contract(bits):
    return {"format": "AXG1", "precision": bits, "scales": "row-fp32", "bias": "fp32",
            "layers": [64, 16, 4], "activation": "relu", "input": "8x8 row-major block counts 0..16 / 16",
            "digits": [0, 1, 2, 3], "operators": list(SYMBOLS), "accumulator_bits": 3,
            "execution": "independent symbol softmax and finite-state sum-product",
            "min_operations": 1, "max_operations": 8}


def _write(path, obj):
    path.write_bytes((json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode())


def _manifest(folder):
    return {"schema": SCHEMA, "assets": {
        name: {"bytes": (folder / name).stat().st_size, "sha256": hash_file(folder / name)}
        for name in sorted(FILES)}}


def export(folder, model, bits=8):
    folder = Path(folder)
    payload = encode(model, bits)
    decode(payload)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "glyph.axg").write_bytes(payload)
    _write(folder / "contract.json", contract(bits))
    _write(folder / "manifest.json", _manifest(folder))
    return inspect(folder)


def inspect(folder):
    """Verify a complete deployment folder with no unregistered runtime assets."""
    folder = Path(folder)
    required = FILES | {"manifest.json"}
    names = {p.name for p in folder.iterdir()}
    if not required <= names or names - required - {"README.md"}:
        raise ValueError("unexpected glyph package contents")
    for name in names:
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
            raise ValueError("invalid glyph package file")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if manifest != _manifest(folder):
        raise ValueError("glyph integrity mismatch")
    raw = (folder / "glyph.axg").read_bytes()
    model = decode(raw)
    configuration = contract(HEADER.unpack_from(raw)[3])
    if json.loads((folder / "contract.json").read_bytes()) != configuration:
        raise ValueError("unrecognised glyph contract")
    return {"ok": True, "parameters": model.parameters, "contract": configuration, "manifest": manifest,
            "asset_bytes": sum((folder / name).stat().st_size for name in required)}
