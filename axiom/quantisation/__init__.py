"""Versioned AXM1 decoder package. Signed INT4 nibbles use row or matrix scales."""
from pathlib import Path
import struct
import numpy as np
from axiom.learning import Decoder

HEADER = struct.Struct("<4sBBBB")
MAGIC = b"AXM1"


def pack(weight, bits=4, axis="row"):
    qmax = {2: 1, 4: 7, 8: 127}[bits]
    if axis not in ("row", "matrix"):
        raise ValueError("unknown scale granularity")
    scale = np.maximum(np.max(np.abs(weight), axis=1 if axis == "row" else None,
                              keepdims=True) / qmax, 1e-9).astype("<f4").reshape(-1)
    values = np.rint(weight / (scale[:, None] if axis == "row" else scale[0]))
    values = np.clip(values, -qmax, qmax).astype(np.int8).ravel()
    per_byte = 8 // bits
    padded = np.pad(values, (0, (-len(values)) % per_byte)).astype(np.uint8)
    masked = (padded & ((1 << bits) - 1)).reshape(-1, per_byte)
    stream = np.bitwise_or.reduce(masked << np.arange(0, 8, bits, dtype=np.uint8), axis=1)
    return scale, stream


def unpack(stream, bits, size):
    pieces = ((stream[:, None] >> np.arange(0, 8, bits, dtype=np.uint8))
              & ((1 << bits) - 1)).ravel()[:size].astype(np.int16)
    top = 1 << (bits - 1)
    return ((pieces ^ top) - top).astype(np.int8)


def encode(decoder, bits=4, axis="row"):
    hidden = decoder.w1.shape[0]
    header = HEADER.pack(MAGIC, 1, hidden, bits, axis == "row")
    chunks = [header]
    for w, bias in ((decoder.w1, decoder.b1), (decoder.w2, decoder.b2)):
        scale, packed = pack(w, bits, axis)
        chunks.extend((scale.tobytes(), bias.astype("<f4").tobytes(), packed.tobytes()))
    return b"".join(chunks)


def decode(raw):
    if len(raw) < HEADER.size:
        raise ValueError("truncated AXM header")
    magic, version, hidden, bits, rows = HEADER.unpack_from(raw)
    if (magic, version) != (MAGIC, 1) or not 1 <= hidden <= 128 or bits not in (2, 4, 8) or rows not in (0, 1):
        raise ValueError("unsupported AXM package")
    offset, arrays = HEADER.size, []
    for out, inputs in ((hidden, 16), (4, hidden)):
        scales = out if rows else 1
        extent = (out * inputs * bits + 7) // 8
        end = offset + 4 * (scales + out) + extent
        if end > len(raw):
            raise ValueError("truncated AXM weights")
        scale = np.frombuffer(raw, "<f4", scales, offset)
        bias = np.frombuffer(raw, "<f4", out, offset + 4 * scales).copy()
        q = np.frombuffer(raw, "u1", extent, end - extent)
        quantised = unpack(q, bits, out * inputs).reshape(out, inputs)
        if (scale <= 0).any() or not np.isfinite(scale).all() or (quantised == -(1 << (bits - 1))).any():
            raise ValueError("invalid AXM quantisation coefficients")
        arrays.extend((quantised * scale[:, None], bias))
        offset = end
    if offset != len(raw):
        raise ValueError("trailing AXM data")
    return Decoder(*arrays)


def load(path, mmap_weights=False):
    file = Path(path)
    if file.stat().st_size > 16_384:
        raise ValueError("AXM weight file exceeds format bound")
    if mmap_weights:
        mapped = np.memmap(file, mode="r", dtype=np.uint8)
        return decode(mapped)
    return decode(file.read_bytes())
