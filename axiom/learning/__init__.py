"""Deployment-side NumPy perception and safe tensor loading."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Decoder:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def __post_init__(self):
        arrays = [self.w1, self.b1, self.w2, self.b2]
        hidden = self.w1.shape[0]
        if [x.shape for x in arrays] != [(hidden, 16), (hidden,), (4, hidden), (4,)]:
            raise ValueError("decoder shape mismatch")
        if not 1 <= hidden <= 128 or any(not np.isfinite(x).all() for x in arrays):
            raise ValueError("invalid decoder values")

    def __call__(self, sensor):
        hidden = np.maximum(0, np.asarray(sensor, dtype=np.float32) @ self.w1.T + self.b1)
        return hidden @ self.w2.T + self.b2

    def save(self, path):
        with Path(path).open("wb") as file:
            np.savez(file, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as file:
            if set(file.files) != {"w1", "b1", "w2", "b2"}:
                raise ValueError("unregistered decoder tensors")
            return cls(*(np.array(file[key], dtype=np.float32) for key in ("w1", "b1", "w2", "b2")))

    @property
    def parameters(self):
        return sum(x.size for x in (self.w1, self.b1, self.w2, self.b2))
