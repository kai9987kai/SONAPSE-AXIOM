"""UCI Optdigits image streams and a two-step terminal-answer oracle."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import numpy as np
from axiom.auditing import hash_file
from axiom.compiler import SYMBOLS, reference
from axiom.compiler.probes import PAIR, catalogue, compatible, wide_pair

BASE = Path(__file__).parent / "optdigits"
HASHES = {"tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
          "tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"}


def digest(*arrays):
    h = hashlib.sha256(b"axiom-outcome-arrays-v1")
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(repr((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def read_original():
    files = []
    for split, count in (("tra", 3823), ("tes", 1797)):
        path = BASE / ("optdigits." + split)
        if hash_file(path) != HASHES[split]:
            raise ValueError(f"unverified Optdigits source {split}")
        data = np.loadtxt(path, delimiter=",", dtype=np.int16)
        if (data.shape != (count, 65) or data.min() < 0 or data.max() > 16 or data[:, -1].max() > 9):
            raise ValueError("Optdigits record outside contract")
        files.append(data.astype(np.uint8))
    if set(map(bytes, files[0][:, :-1])) & set(map(bytes, files[1][:, :-1])):
        raise ValueError("cross-split image overlap")
    for data in files:
        data.flags.writeable = False
    return tuple(files)


def population(alphabet, *, train):
    if (len(alphabet) != 4 or len(set(alphabet)) != 4
            or any(type(i) is not int or not 0 <= i <= 9 for i in alphabet)):
        raise ValueError("expected four distinct UCI digit classes")
    data = read_original()[0 if train else 1]
    mapping = np.full(10, -1, dtype=np.int64)
    mapping[list(alphabet)] = np.arange(4)
    ids = np.flatnonzero(mapping[data[:, -1]] >= 0)
    if train:
        # Filter duplicate training bitmaps without inspecting any test score.
        _, first = np.unique(data[ids, :-1], axis=0, return_index=True)
        ids = ids[np.sort(first)]
    return data[ids, :-1], mapping[data[ids, -1]], ids


def _oracle(symbols, operands, width):
    # The simulator uses ordinary software. The learner inverts the separate circuit table.
    return np.asarray([[reference(tuple(SYMBOLS[int(k)] for k in ops), triple, width)
                        for triple in probes] for ops, probes in zip(symbols, operands)], dtype=np.uint8)


@dataclass(frozen=True)
class Examples:
    images: np.ndarray
    allowed: np.ndarray

    def __post_init__(self):
        if (self.images.shape != (len(self.images), 2, 64) or self.images.dtype != np.uint8
                or self.images.max() > 16 or self.allowed.dtype != bool
                or self.allowed.shape != (len(self.images), 4, 4)
                or not self.allowed.any(axis=(1, 2)).all()):
            raise ValueError("invalid final-answer evidence")


def supervision(alphabet, seed, budget, policy):
    """Return only image pairs and masks to the learner. Log the observable transcript."""
    images, symbols, ids = population(alphabet, train=True)
    if type(budget) is not int or not 2 <= budget <= len(images)//2 or budget % 2:
        raise ValueError("expected an even query budget with no reused images")
    order = np.random.default_rng([seed, 7411]).permutation(len(images))
    rng = np.random.default_rng([seed, 7617])
    count = budget // 2 if policy == "pair" else budget
    picked = order[:2 * count].reshape(-1, 2)
    width = 4 if policy == "wide" else 3
    if policy == "labels":
        # Explicit, separately costed supervised comparator.
        targets = symbols[picked]
        allowed = np.eye(16, dtype=bool)[4 * targets[:, 0] + targets[:, 1]].reshape(-1, 4, 4)
        probes = np.empty((count, 0, 3), dtype=np.uint8)
        answers = targets.astype(np.uint8)
    else:
        if policy in ("pair", "wide", "blind"):
            template = {"pair": PAIR, "wide": wide_pair(4)[:1], "blind": ((0, 0, 0),)}[policy]
            probes = np.repeat(np.array(template, dtype=np.uint8)[None], count, axis=0)
        else:
            cat = catalogue(width)
            selected = rng.choice(cat.indices(policy), size=count, replace=True)
            probes = cat.operands[selected, None, :].astype(np.uint8)
        answers = _oracle(symbols[picked], probes, width)
        allowed = compatible(probes, answers, width)
    transcript = {"pairs": count, "images": count * 2, "answers": budget if policy != "labels" else 0,
                  "direct_labels": 2 * count if policy == "labels" else 0,
                  "feedback_bits": budget * (4 if policy in ("wide", "labels") else 3),
                  "image_order_sha256": digest(ids[picked].astype("<i4")),
                  "transcript_sha256": digest(ids[picked].astype("<i4"), probes, answers),
                  "allowed_sha256": digest(allowed),
                  "mean_compatible_programs": float(allowed.sum((1, 2)).mean()),
                  "uniquely_determined_symbols": int(sum(((allowed.any(axis=d)).sum(1) == 1).sum()
                                                         for d in (1, 2)))}
    return Examples(images[picked], allowed), transcript


@dataclass(frozen=True)
class QuerySet:
    rows: np.ndarray
    values: np.ndarray
    answers: np.ndarray
    sha256: str


def evaluation(alphabet, lengths, count, seed):
    images, labels, ids = population(alphabet, train=False)
    groups = {}
    for length in lengths:
        rng = np.random.default_rng([seed, length, *alphabet])
        rows = rng.integers(len(images), size=(count, length))
        values = rng.integers(8, size=(count, length + 1))
        targets = np.array([reference(tuple(SYMBOLS[k] for k in labels[row]), x)
                            for row, x in zip(rows, values)])
        groups[length] = QuerySet(rows, values, targets,
                                  digest(ids[rows].astype("<i4"), values.astype("u1"), targets.astype("u1")))
    return images, labels, groups
