"""AXF1. Float32 sensor layers followed by exact discrete wiring and itinerary arithmetic."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import struct

import numpy as np

from axiom.connectome.courier import WORDS, PERMS, INDEX
from axiom.connectome.wiring import EDGES
from axiom.learning.glyph import Glyph, validate_images
from axiom.learning.speech import Voice, features
from axiom.memory.faces import family, POWERS
from axiom.quantisation import courier, glyph, speech

D = 512
RESET = 250
SIZE = 4976
HEAD = struct.Struct("<4sBBBBHH20B")
MASKS = family("byte").masks
ACTIVE = ((MASKS[:, None] & POWERS) != 0).astype(np.int64)
K = ACTIVE.sum(1)[:, None]
if sorted(set(K.ravel())) != [1, 2, 4, 6, 12, 24] or MASKS[RESET] != 0xffffff:
    raise ArithmeticError("unknown matching family")
PREDICT = np.where(K == 24, 1, 1+ACTIVE*(276//K))
OBJECTIVE = np.ascontiguousarray(((2*ACTIVE-1)*(24//K)).T)
for _array in (ACTIVE, K, PREDICT, OBJECTIVE):
    _array.flags.writeable = False


def contract(first):
    if first not in (0, 6):
        raise ValueError("unsupported AXF1 alphabet")
    return HEAD.pack(b"AXF1", 1, 1, first, 4, 3656, 1256, *range(first, first+4),
                     0, 1, 2, 3, 8, 8, 2, 1, 100, 2, 25, 9, 30, 16, 32, 251)


def encode(voice, visual):
    """Use an audited alphabet pair. AXG1 does not itself store digit names."""
    first = speech.decode(voice).first
    glyph.decode(visual)
    if visual[6] != 8:
        raise ValueError("AXF1 requires INT8 visual weights")
    block = contract(first)+voice+visual
    return block+sha256(block).digest()


def sections(raw):
    if type(raw) is not bytes or len(raw) != SIZE or raw[:32] != contract(raw[6]):
        raise ValueError("invalid AXF1 contract")
    if sha256(raw[:-32]).digest() != raw[-32:]:
        raise ValueError("invalid AXF1 digest")
    parts = raw[32:3688], raw[3688:-32]
    if encode(*parts) != raw:
        raise ValueError("AXF1 section mismatch")
    return parts


def inspect(path):
    p = Path(path)
    if p.is_dir():
        if p.is_symlink() or {f.name for f in p.iterdir()}-{"model.axf", "README.md"}:
            raise ValueError("extra AXF1 asset")
        p = p/"model.axf"
    if p.is_symlink() or not p.is_file() or p.stat().st_size != SIZE:
        raise ValueError("invalid AXF1 file")
    raw = p.read_bytes()
    a, b = sections(raw)
    return {"format": "AXF1", "ok": True, "version": 1, "asset_bytes": len(raw),
            "sha256": sha256(raw).hexdigest(), "digits": list(raw[12:16]), "precision": [8, 8],
            "state_bytes": 1, "states": 251, "reset": RESET, "hazard": [2, 25], "scale": D,
            "parameters": 3728, "statistics": 208, "section_sha256": {
                "voice": sha256(a).hexdigest(), "visual": sha256(b).hexdigest()},
            "cost": {"contract": 32, "voice": 3656, "visual": 1256, "digest": 32}}


def probabilities(logits):
    """Return exact nonnegative integer counts using Q30 scaling and squaring."""
    x = np.asarray(logits, dtype="f8")
    if x.ndim != 2 or x.shape[1] != 4 or not len(x) or not np.isfinite(x).all() or abs(x).max() > 1e20:
        raise ValueError("expected bounded four-class logits")
    gap = np.minimum(x.max(1, keepdims=True)-x, 32.)
    r = (1 << 30)-np.floor(gap*(1 << 14)+.5).astype("i8")
    for _ in range(16):
        r = (r*r+(1 << 29)) >> 30
    total = r.sum(1, keepdims=True)
    counts, rest = np.divmod(D*(396*r+total), 400*total)
    need = D-counts.sum(1)
    priority = np.argsort(-rest, axis=1, kind="stable")
    counts += np.argsort(priority, axis=1) < need[:, None]
    if counts.min() < 1 or not (counts.sum(1) == D).all():
        raise ArithmeticError("invalid integer allocation")
    return counts.astype("<u2")


def affine(x, weights, bias, bias_first):
    """Separate float32 multiplication and addition in the published C order."""
    shape = len(x), len(bias)
    z = np.broadcast_to(bias, shape).copy() if bias_first else np.zeros(shape, dtype="f4")
    for i, col in enumerate(weights.T):
        z += x[:, i, None]*col
    if not bias_first:
        z += bias
    return z


def classify(model, x):
    if isinstance(model, Voice):
        z, first = (features(x)-model.mean)/model.std, False
    elif isinstance(model, Glyph):
        z, first = validate_images(x), True
        if z.ndim != 2:
            raise ValueError("expected a matrix of optical counts")
    else:
        raise ValueError("unknown sensor model")
    z = np.maximum(0, affine(z, model.w1, model.b1, first))
    return probabilities(affine(z, model.w2, model.b2, first))


def _validate(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if (a.ndim != 3 or a.shape != b.shape or a.shape[1:] != (4, 4) or not 1 <= len(a) <= 65536
            or any(not np.issubdtype(x.dtype, np.integer) or x.min() < 1 or x.max() >= D for x in (a, b))):
        raise ValueError("expected bounded token counts")
    a, b = a.astype("i8", copy=False), b.astype("i8", copy=False)
    missing = (a == 1).all(2)
    if not ((b.sum(2) == D).all() and (missing.sum(1) == 2).all() and (a.sum(2)[~missing] == D).all()):
        raise ValueError("wrong total or erasure mask")
    return a, b, missing


def likelihood(a, b):
    a, b, missing = _validate(a, b)
    inner = a @ b.transpose(0, 2, 1)
    inner[missing] = 1
    return inner.reshape(len(a), 16)[:, EDGES].prod(2)


def _states(ids, n):
    raw = np.asarray(ids)
    if (raw.shape != (n,) or not np.issubdtype(raw.dtype, np.integer) or raw.min() < 0 or raw.max() > RESET):
        raise ValueError("invalid one-byte state")
    return raw.astype("u1", copy=False)


def memory(values, initial=None):
    """Update independent [stream,time,24] likelihoods. Returned IDs are post-update."""
    x = np.asarray(values)
    if (x.ndim != 3 or x.shape[2] != 24 or not 1 <= x.shape[0] <= 2048 or not 1 <= x.shape[1] <= 512
            or not np.issubdtype(x.dtype, np.integer) or x.min() < 1 or x.max() > D**4):
        raise ValueError("invalid fixed likelihoods")
    states = np.empty(x.shape[:2], dtype="u1")
    current = np.full(len(x), RESET, dtype="u1") if initial is None else _states(initial, len(x))
    for t in range(x.shape[1]):
        score = (x[:, t].astype("i8")*PREDICT[current]) @ OBJECTIVE
        states[:, t] = score.argmax(1)
        current = states[:, t]
    return states


def _product(x):
    return np.prod(x[:, np.arange(4), WORDS], axis=-1)


def decide(a, b, before):
    """Exhaust all 256 words. Independently compute a certificate against every rival."""
    a, b, _ = _validate(a, b)
    if len(a) > 512:
        raise ValueError("decision scratch limit is 512 frames")
    w = PREDICT[_states(before, len(a))]
    speech_mass, camera_mass = _product(a), _product(b)
    joint = speech_mass*np.einsum("bp,bpx->bx", w, camera_mass[:, INDEX], optimize=False)
    result = joint.argmax(1)
    if joint.min() <= 0 or joint.max() > 300*D**6:
        raise ArithmeticError("itinerary score outside proven bound")
    parts = a[:, None, :, :]*b[:, PERMS, :]
    leaders = parts.argmax(3) @ np.array([64, 16, 4, 1])
    best = np.sort(parts, axis=-1)
    high = best[..., -1].prod(2)
    rival = ((high[:, :, None]//best[..., -1])*best[..., -2]).max(2)
    chosen = (w*high).argmax(1)
    proposal = leaders[np.arange(len(a)), chosen]
    bound = np.sum(w*np.where(proposal[:, None] == leaders, rival, high), axis=1)
    candidate = joint[np.arange(len(a)), proposal]
    strict = candidate > bound
    if (strict & (result != proposal)).any():
        raise ArithmeticError("invalid winner certificate")
    return {"word": result.astype("u1"), "candidate": proposal.astype("u1"), "strict": strict,
            "candidate_mass": candidate, "upper": bound}


@dataclass(frozen=True)
class Decoder:
    speech_model: Voice
    visual_model: Glyph

    def predict(self, revealed, observations, images, state=RESET):
        if (type(revealed) is not int or revealed not in (3, 5, 6, 9, 10, 12)
                or type(state) is not int or not 0 <= state <= RESET
                or np.shape(observations) != (2, 104) or np.shape(images) != (4, 64)):
            raise ValueError("invalid AXF1 packet")
        active = (revealed & (1 << np.arange(4))) != 0
        a = np.ones((1, 4, 4), dtype="<u2")
        a[0, active] = classify(self.speech_model, observations)
        b = classify(self.visual_model, images)[None]
        after = memory(likelihood(a, b)[None], [state])
        result = {k: v[0].item() for k, v in decide(a, b, [state]).items()}
        return {**result, "state": int(after[0, 0]), "stations": WORDS[result["word"]].tolist(),
                "voice": a[0, active].tolist(), "camera": b[0].tolist()}


def decode(raw):
    a, b = sections(raw)
    return Decoder(speech.decode(a), glyph.decode(b))


def export(key, root):
    from axiom.runtime.sensors import pair
    voice, visual = pair(key, root)
    if courier.sections((root/("AXIOM-COURIER-"+key)/"model.axw").read_bytes()) != (voice, visual):
        raise ValueError("different paired sensor weights")
    folder = root/("AXIOM-FACES-"+key)
    folder.mkdir(exist_ok=False)
    with (folder/"model.axf").open("xb") as handle:
        handle.write(encode(voice, visual))
    return inspect(folder)
