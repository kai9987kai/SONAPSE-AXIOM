"""Offline UCI conversions for external transfer. Each source is immutable and hashed."""
from functools import lru_cache
import gzip
from hashlib import sha256
import io
from pathlib import Path
import numpy as np
from axiom.learning.geometry import Adapter, SQUARE
from datasets.handwriting import read_original, digest

BASE = Path(__file__).parent/"transfer"
SOURCES = {
    "semeion": ("semeion.data.gz", 2889702, "f43228ae3da5ea6a3c95069d53450b86166770e3b719dcc333182128fe08d4b1"),
    "pendigits": ("pendigits.tes.gz", 234366, "8bd03229c5c5291fefe43e45465dd948d2645bf23328b9d993e0b777666b2015")}


def rasterize(points):
    """Draw pen trails using exact integer segment distances in hundredths of a pixel."""
    z = np.asarray(points)
    if (z.ndim != 3 or not 1 <= len(z) <= 3500 or z.shape[1:] != (8,2)
            or not np.issubdtype(z.dtype, np.integer) or z.min() < 0 or z.max() > 100):
        raise ValueError("expected one set of eight coordinate pairs per digit")
    xy = z.astype(np.int64)*27 + 200
    xy[:,:,1] = 3100-xy[:,:,1]
    gy, gx = np.indices((32,32), dtype=np.int64) * 100
    pixels = np.zeros((len(z),32,32),dtype=np.uint8)
    for start in range(0, len(z), 64):
        rows = slice(start, start+64)
        for i in range(7):
            x, y = xy[rows,i,:,None,None].transpose(1,0,2,3)
            u, v = xy[rows,i+1,:,None,None].transpose(1,0,2,3)
            dx, dy = u-x, v-y
            sq = dx*dx+dy*dy
            dot = (gx-x)*dx+(gy-y)*dy
            cross = (gy-y)*dx-(gx-x)*dy
            dist = np.where(dot <= 0, (gx-x)**2+(gy-y)**2 <= 40000,
                            np.where(dot >= sq, (gx-u)**2+(gy-v)**2 <= 40000, cross**2 <= 40000*sq))
            pixels[rows] |= dist
    return pixels


@lru_cache(maxsize=2)
def load(source):
    if source not in SOURCES:
        raise ValueError("unknown handwriting source")
    name, length, sha = SOURCES[source]
    with gzip.open(BASE/name, "rb") as stream:
        raw = stream.read(length+1)
    if len(raw) != length or sha256(raw).hexdigest() != sha:
        raise ValueError("changed handwriting file")
    if source == "semeion":
        data = np.loadtxt(io.BytesIO(raw))
        if data.shape != (1593,266) or not np.isin(data, (0,1)).all() or not (data[:,256:].sum(1)==1).all():
            raise ValueError("invalid Semeion scan")
        labels = data[:,256:].argmax(1)
        images = data[:,:256].astype(np.uint8).reshape(-1,16,16).repeat(2,1).repeat(2,2)
    else:
        data = np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.int64)
        if data.shape != (3498,17) or set(data[:,-1]) != set(range(10)):
            raise ValueError("invalid PenDigits trajectory")
        images, labels = rasterize(data[:,:16].reshape(-1,8,2)), data[:,-1]
    images.flags.writeable = labels.flags.writeable = False
    return images, labels


def partition(source, alphabet, cfg):
    images, labels = load(source)
    ids = np.flatnonzero(np.isin(labels, alphabet))
    _, first = np.unique(images[ids], axis=0, return_index=True)
    gen = np.random.default_rng([cfg["seed_offset"], cfg["sources"].index(source), *alphabet])
    order = gen.permutation(ids[np.sort(first)])
    support, scoring = np.split(order, [cfg["support_images"]])
    if not len(scoring) or set(map(bytes,images[support])) & set(map(bytes,images[scoring])):
        raise ValueError("missing or overlapping external split")
    mapping = np.full(10, -1, dtype=np.int64)
    mapping[alphabet] = np.arange(4)
    inputs = mapping[labels[order]]
    selected = images[order]
    original = set(map(bytes, read_original()[0][:,:64]))
    counts = Adapter(SQUARE).transform(selected)
    overlap = sum(bytes(row) in original for row in counts)
    meta = {"support": len(support), "scoring": len(scoring), "removed_duplicates": len(ids)-len(order),
            "opt_training_count_matches": overlap, "support_sha256": digest(support.astype("<i4")),
            "test_sha256": digest(scoring.astype("<i4")), "source_sha256": SOURCES[source][2],
            "labels": np.bincount(inputs[len(support):], minlength=4).tolist()}
    return selected, inputs, meta
