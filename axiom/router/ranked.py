"""EXG1. A four-byte threshold program for the one-byte EX1 sensor controller."""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations_with_replacement, product
from math import prod
from pathlib import Path

import numpy as np

from axiom.quantisation import fixed
from axiom.router import exchange as ex

FIXED = bytes([0x33]*4)
LIMIT = Fraction(1, 256)
HOLD = (3, 5, 7, 9)
SIZE = 20
# A base code has no run. The additional 96 codes encode a singleton and level.
BASE = np.concatenate([np.arange(155), np.tile(np.arange(24), 4)]).astype("u1")
BASE.flags.writeable = False


def parameters(program):
    if type(program) is not bytes or len(program) != 4:
        raise ValueError("four EXG1 instruction bytes required")
    up = [b >> 4 for b in program]+[0]
    stay = [up[0]]+[b & 15 for b in program]
    if (any(not 1 <= x <= 6 for x in up[:4]) or any(x not in HOLD for x in stay[1:])
            or sorted(stay) != stay or any(u > v for u, v in zip(up, stay))):
        raise ValueError("thresholds outside the monotone family")
    return up, stay


def programs():
    for v in combinations_with_replacement(HOLD, 4):
        for u in product(range(1, 7), repeat=4):
            if u[0] <= v[0] and all(u[i] <= v[i-1] for i in range(1, 4)):
                yield bytes(a*16+b for a, b in zip(u, v))


def weights(program):
    u, v = parameters(program)
    leave = [12-v[j]+u[j] for j in range(1, 5)]
    return tuple(prod(u[:j])*prod(leave[j:]) for j in range(5))


def exposure(program):
    w = weights(program)
    return Fraction(w[-1], sum(w))


def table(program):
    """Rows are incoming levels. Column zero means a failed singleton check."""
    up, stay = parameters(program)
    code = np.zeros((5, 13), dtype="u1")
    for level in range(5):
        code[level, 1:stay[level]+1] = level
        code[level, 1:up[level]+1] = level+1
    code.flags.writeable = False
    return code


def bind(program, axf):
    """Bind the rule to an exact model. The digest is an integrity check, not authentication."""
    parameters(program)
    fixed.sections(axf)
    head = b"EXG1"+program
    return head+sha256(head+axf).digest()[:12]


def unpack(raw, axf, *, require_bound=True):
    if (type(raw) is not bytes or len(raw) != SIZE or raw[:4] != b"EXG1"
            or type(require_bound) is not bool or bind(raw[4:8], axf) != raw):
        raise ValueError("invalid EXG1 file or wrong paired sensor")
    program = raw[4:8]
    if require_bound and exposure(program) > LIMIT:
        raise ValueError("EXG1 rule exceeds the exposure limit")
    return program


def tokens(codes, ranks, initial=None):
    """Compress the transition input to zero or one of twelve inclusive ranks."""
    codes, ranks = np.asarray(codes), np.asarray(ranks)
    if (codes.ndim != 2 or not codes.size or codes.shape != ranks.shape or codes.dtype != np.uint8
            or ranks.dtype != np.uint8 or codes.max() >= ex.CODES or ranks.max() > 24 or (ranks % 2).any()):
        raise ValueError("expected equally shaped EX1 byte and even rank arrays")
    start = (np.full(len(codes), ex.RESET, dtype="u1") if initial is None
             else ex._codes(initial, len(codes)))
    post = BASE[codes]
    pre = np.column_stack((BASE[start], post[:, :-1]))
    if not np.array_equal(pre < 24, ranks > 0):
        raise ValueError("rank does not match prior singleton status")
    return np.where(pre == post, ranks//2, 0).astype("u1")


def stream(program, likelihood, initial=None):
    """Run the projected filter. The only input required on resume is the stored byte."""
    code, rank = ex.stream(likelihood, initial)
    events = tokens(code, rank, initial)
    lut = table(program)
    level = np.zeros(len(code), dtype="u1") if initial is None else ex.RUN[np.asarray(initial)]
    states = np.empty_like(code)
    for t in range(code.shape[1]):
        level = lut[level, events[:, t]]
        post = BASE[code[:, t]]
        states[:, t] = np.where(level > 0, 131+24*level.astype("i8")+post, post)
    return states, rank


@dataclass(frozen=True)
class Decoder:
    model: ex.Decoder
    program: bytes

    def predict(self, revealed, observations, images, state=ex.RESET):
        row = self.model.predict(revealed, observations, images, state, policy="free")
        base = int(BASE[row["state"]])
        event = row["rank"]//2 if base == BASE[state] else 0
        level = int(table(self.program)[row["streak"], event])
        if row["rank"] % 2 or (level and base >= 24):
            raise ArithmeticError("unexpected rank or invalid level")
        post = base if not level else 131+24*level+base
        use = row["streak"] == 4
        word = row["free"] if use else row["strict"]
        row.update(protocol="EXG1", program=self.program.hex(), state=post, event=event, level=level,
                   policy="learned", exception=use, word=word, stations=ex.WORDS[word].tolist())
        return row


def decode(raw, axf, *, require_bound=True):
    program = unpack(raw, axf, require_bound=require_bound)
    return Decoder(ex.decode(axf), program)


def assets(folder):
    root = Path(folder)
    if (root.is_symlink() or not root.is_dir() or
            {p.name for p in root.iterdir()}-{"model.axf", "rank.exg", "README.md"}):
        raise ValueError("unexpected EXG1 directory")
    pair = []
    for name, size in (("rank.exg", SIZE), ("model.axf", fixed.SIZE)):
        path = root/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError("invalid EXG1 asset")
        pair.append(path.read_bytes())
    return tuple(pair)


def load(folder):
    return decode(*assets(folder))


def inspect(folder):
    rule, axf = assets(folder)
    program = unpack(rule, axf)
    return {"format": "EXG1", "program": program.hex(), "bound": str(exposure(program)),
            "asset_bytes": len(rule)+len(axf), "state_bytes": 1, "reset": ex.RESET,
            "files": {n: {"bytes": len(x), "sha256": sha256(x).hexdigest()}
                      for n, x in (("rank.exg", rule), ("model.axf", axf))},
            "alphabet": list(axf[12:16]), "ok": True}
