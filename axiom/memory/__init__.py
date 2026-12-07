"""Bounded associative replay with an optional transactional SQLite journal."""
from collections import OrderedDict, deque
from contextlib import closing
import sqlite3
from pathlib import Path
import numpy as np


class Memory:
    def __init__(self, capacity=32, path=None):
        if not 4 <= capacity <= 256:
            raise ValueError("memory capacity out of bounds")
        self.capacity = capacity
        self.episodic = deque(maxlen=capacity)
        self.working = deque(maxlen=8)
        self.procedural = OrderedDict()
        self.environment = {}
        self.semantic = {}
        self.path = Path(path) if path is not None else None
        if self.path:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS samples(id INTEGER PRIMARY KEY, label INT, sensor BLOB)")
                db.execute("DELETE FROM samples WHERE id NOT IN (SELECT id FROM samples ORDER BY id DESC LIMIT ?)",
                           (capacity,))
                for label, sensor in db.execute("SELECT label,sensor FROM samples ORDER BY id"):
                    x = np.frombuffer(sensor, dtype="<f4")
                    self._validate(label, x)
                    self.episodic.append((label, x.copy()))
            self.consolidate()

    @staticmethod
    def _validate(label, x):
        if label not in range(4) or x.shape != (16,) or not np.isfinite(x).all():
            raise ValueError("invalid memory record")

    def remember(self, label, sensor):
        x = np.asarray(sensor, dtype="<f4").copy()
        self._validate(label, x)
        if self.path:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("INSERT INTO samples(label,sensor) VALUES (?,?)", (label, x.tobytes()))
                db.execute("DELETE FROM samples WHERE id NOT IN (SELECT id FROM samples ORDER BY id DESC LIMIT ?)",
                           (self.capacity,))
        self.episodic.append((label, x))
        self.consolidate()

    def consolidate(self):
        self.semantic.clear()
        for label in range(4):
            examples = [x for i, x in self.episodic if i == label]
            if examples:
                vec = np.mean(examples, axis=0)
                self.semantic[label] = vec / max(float(np.linalg.norm(vec)), 1e-6)

    def associative(self, sensor):
        unit = sensor / max(float(np.linalg.norm(sensor)), 1e-6)
        return np.array([self.semantic[i] @ unit if i in self.semantic else 0.0 for i in range(4)])

    def recall(self, key, make):
        if key not in self.procedural:
            self.procedural[key] = make()
        self.procedural.move_to_end(key)
        if len(self.procedural) > self.capacity:
            self.procedural.popitem(last=False)
        return self.procedural[key]

    def stats(self):
        return {"episodic": len(self.episodic), "semantic": len(self.semantic),
                "working": len(self.working), "procedural": len(self.procedural),
                "environment": len(self.environment),
                "array_payload_bytes": sum(x.nbytes for _, x in self.episodic)
                + sum(x.nbytes for x in self.semantic.values()),
                "persistent_file_bytes": self.path.stat().st_size if self.path else 0}
