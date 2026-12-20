"""AXW1. Two partial speech readings, four unordered images and a three-byte link state."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import struct

import numpy as np

from axiom.connectome import wiring
from axiom.connectome.courier import prepare, readout, SHIFTS, WORDS
from axiom.learning.glyph import Glyph
from axiom.learning.speech import Voice
from axiom.quantisation import glyph, speech

HEADER = struct.Struct("<4sBBBBHH20B")
DIGEST = 32
SIZE = HEADER.size + speech.SIZE + glyph.size(8) + DIGEST


def header(first):
    if first not in (0, 6):
        raise ValueError("unsupported station alphabet")
    return HEADER.pack(b"AXW1", 1, 1, first, 4, speech.SIZE, glyph.size(8),
                       *range(first, first+4), 0, 1, 2, 3, 8, 13, 8, 8, 8, 16, 8,
                       2, 1, 100, 10, 20)


def encode(voice, visual):
    """AXG1 has no digit identity. The caller must supply the companion alphabet."""
    first = speech.decode(voice).first
    glyph.decode(visual)
    if visual[6] != 8:
        raise ValueError("AXW1 requires INT8 visual weights")
    body = header(first)+voice+visual
    return body+sha256(body).digest()


def sections(raw):
    if type(raw) is not bytes or len(raw) != SIZE or raw[:HEADER.size] != header(raw[6]):
        raise ValueError("unsupported AXW1 file")
    if sha256(raw[:-DIGEST]).digest() != raw[-DIGEST:]:
        raise ValueError("AXW1 checksum mismatch")
    start = HEADER.size+speech.SIZE
    a, b = raw[HEADER.size:start], raw[start:-DIGEST]
    if speech.decode(a).first != raw[6] or b[6] != 8:
        raise ValueError("AXW1 section mismatch")
    glyph.decode(b)
    return a, b


def inspect(path):
    p = Path(path)
    if p.is_dir():
        if p.is_symlink() or {f.name for f in p.iterdir()} - {"model.axw", "README.md"}:
            raise ValueError("unexpected courier model asset")
        p = p/"model.axw"
    if p.is_symlink() or not p.is_file() or p.stat().st_size != SIZE:
        raise ValueError("invalid courier model file")
    raw = p.read_bytes()
    a, b = sections(raw)
    return {"ok": True, "format": "AXW1", "asset_bytes": SIZE, "parameters": 3728, "statistics": 208,
            "digits": list(raw[12:16]), "stations": list(raw[16:20]), "erasures": 2,
            "precision": [8, 8], "ordinal_state_bytes": 3, "sha256": sha256(raw).hexdigest(),
            "section_sha256": {"voice": sha256(a).hexdigest(), "visual": sha256(b).hexdigest()},
            "cost": {"contract": HEADER.size, "voice": len(a), "visual": len(b), "digest": DIGEST}}


@dataclass(frozen=True)
class Decoder:
    speech_model: Voice
    visual_model: Glyph

    def predict(self, revealed, features, images, code=bytes(3)):
        """Only the supplied code persists. Row j corresponds to the j-th set bit, low bit first."""
        if type(revealed) is not int or not 0 < revealed < 16 or revealed.bit_count() != 2:
            raise ValueError("expected a four-bit mask with exactly two set bits")
        if np.shape(features) != (2, 104) or np.shape(images) != (4, 64):
            raise ValueError("expected two 104-value features and four 64-pixel images")
        active = (revealed & (1 << np.arange(4))) != 0
        a = np.full((4, 4), .25)
        a[active] = .99*self.speech_model.probabilities(features)+.0025
        b = .99*self.visual_model.probabilities(images)+.0025
        packet = prepare(a[None], b[None], ~active[None])
        event = int((packet.possible[0].astype("u4") << SHIFTS).sum()) or wiring.FULL
        after = wiring.update(code, event)
        best = wiring.decode(after)[0]
        word = int(readout(packet, ((best >> SHIFTS) & 1)[None])[0])
        return {"word": word, "stations": WORDS[word].tolist(), "code": after, "best": best,
                "event": event, "voice": packet.voice_top[0].tolist(), "camera": packet.visual_top[0].tolist(),
                "inconsistent": not packet.possible.any()}


def decode(raw):
    a, b = sections(raw)
    return Decoder(speech.decode(a), glyph.decode(b))


def package(key, folder):
    from axiom.runtime.sensors import pair
    path = Path(folder)/("AXIOM-COURIER-"+key)
    data = encode(*pair(key, folder))
    if data[6] != int(key[0]):
        raise ValueError("selected the wrong alphabet")
    path.mkdir(exist_ok=False)
    with (path/"model.axw").open("xb") as stream:
        stream.write(data)
    return inspect(path)
