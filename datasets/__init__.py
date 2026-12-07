"""Frozen synthetic instruction corpus with structure-disjoint splits."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from axiom.compiler import SYMBOLS, bits_of, reference

DIM = 16
WIDTH = 3
MAX_STEPS = 4
VERSION = "axiom-noisy-instructions-v1"
SPLITS = {"train": 917021, "support": 917023, "validation": 917029,
          "in_domain": 917033, "composition": 917039, "long": 917041, "shift": 917053}
# Frozen synthetic sensor signatures. Conventional matched filtering uses these directly.
CODE = np.asarray([[1 if ((i & j).bit_count() % 2 == 0) else -1 for j in range(DIM)]
                   for i in (3, 5, 9, 14)], dtype=np.float32)
PERM = np.array([6, 9, 4, 14, 11, 15, 2, 0, 13, 10, 1, 5, 3, 7, 12, 8])


@dataclass(frozen=True)
class Task:
    symbols: tuple[int, ...]
    values: tuple[int, ...]
    sensor: np.ndarray
    answer: int

    @property
    def operations(self):
        return tuple(SYMBOLS[i] for i in self.symbols)

    def features(self):
        rows = np.zeros((MAX_STEPS + 1, DIM + WIDTH + 1), dtype=np.float32)
        rows[:len(self.values), DIM:DIM+WIDTH] = bits_of(self.values)
        rows[:len(self.values), -1] = 1
        rows[1:len(self.values), :DIM] = self.sensor
        return rows


def observe(index, rng, noise=0.75, shift=False, style=0):
    raw = CODE[index]
    if shift:
        raw = 0.2 * raw + 0.8 * raw[PERM]
    raw = raw * rng.uniform(0.55, 1.45, DIM)
    raw = raw + rng.normal(0, noise, DIM) + style * 0.18
    return (np.round(np.clip(raw, -7, 7) * 256) / 256).astype(np.float32)


def load(split, count, seed=0):
    if split not in SPLITS or count < 1:
        raise ValueError("unknown split or empty corpus")
    # The evaluation observations are independent of training seed.
    rng = np.random.default_rng([SPLITS[split], seed if split in ("train", "support") else 0])
    tasks, seen = [], set()
    while len(tasks) < count:
        if split in ("train", "validation", "in_domain"):
            first = int(rng.integers(4))
            symbols = (first,) * int(rng.integers(1, 3))
        elif split == "support":
            symbols = (len(tasks) % 4,)
        elif split in ("composition", "shift"):
            symbols = tuple(int(x) for x in rng.choice(4, 2, replace=False))
        else:
            symbols = tuple(int(x) for x in rng.integers(4, size=4))
        values = tuple(int(x) for x in rng.integers(8, size=len(symbols) + 1))
        # Reserve structural keys in shared program families.
        key = (symbols, values)
        h = int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:4], "little")
        partition = h % 10
        needed = {"train": range(7), "validation": (7,), "in_domain": (8, 9)}.get(split)
        if needed is not None and partition not in needed:
            continue
        # Noise creates distinct observations even when training keys recur.
        levels = {"train": 0.72, "validation": 0.72, "in_domain": 0.72,
                  "composition": 0.82, "long": 0.82, "support": 0.65, "shift": 0.75}
        sensor = np.stack([observe(x, rng, levels[split], split in ("support", "shift"),
                                   style=int(rng.integers(-1, 2))) for x in symbols])
        identity = (key, sensor.tobytes())
        if identity in seen:
            continue
        seen.add(identity)
        ops = tuple(SYMBOLS[x] for x in symbols)
        tasks.append(Task(symbols, values, sensor, reference(ops, values)))
    return tasks


def digest(tasks):
    h = hashlib.sha256(VERSION.encode())
    for task in tasks:
        h.update(json.dumps([task.symbols, task.values, task.answer], separators=(",", ":")).encode())
        h.update(task.sensor.astype("<f4").tobytes())
    return h.hexdigest()
