"""Sparse recurrent module graph with bounded state and reversible topology."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Edge:
    source: int
    target: int
    weight: float


class Connectome:
    def __init__(self, topology="modular", seed=0):
        self.names = ["add", "xor", "min", "max"]
        rng = np.random.default_rng(seed)
        competitors = {"modular": [1, 0, 3, 2], "degree_matched": [2, 3, 0, 1],
                       "random": [int(rng.choice([x for x in range(4) if x != i]))
                                  for i in range(4)]}
        if topology not in competitors:
            raise ValueError("unknown experimental topology")
        self.edges = [Edge(i, i, 0.25) for i in range(4)]
        self.edges += [Edge(source, target, -0.10)
                       for target, source in enumerate(competitors[topology])]
        self.edges += [Edge((i + 1) % 4, i, 0.055) for i in range(4)]
        self._check()

    def _check(self):
        sums = np.zeros(len(self.names))
        for edge in self.edges:
            if min(edge.source, edge.target) < 0 or max(edge.source, edge.target) >= len(self.names):
                raise ValueError("edge outside topology")
            sums[edge.target] += abs(edge.weight)
        if np.max(sums) > 0.75 or len(self.edges) > 32 or len(self.names) > 8:
            raise ValueError("topology exceeds stability or resource bound")

    def snapshot(self):
        return tuple(self.names), tuple(self.edges)

    def restore(self, snapshot):
        names, edges = snapshot
        previous = self.snapshot()
        self.names, self.edges = list(names), list(edges)
        try:
            self._check()
        except ValueError:
            self.names, self.edges = list(previous[0]), list(previous[1])
            raise

    def graft(self, name, sources, weight=0.15):
        if name in self.names:
            raise ValueError("module already registered")
        self.restore(([*self.names, name],
                      [*self.edges, *(Edge(i, len(self.names), weight) for i in sources)]))

    def prune(self, source, target):
        self.edges = [e for e in self.edges if (e.source, e.target) != (source, target)]

    def remove(self, name):
        i = self.names.index(name)
        if i < 4:
            raise ValueError("core module is protected")
        self.restore(([n for n in self.names if n != name],
                      [Edge(e.source - (e.source > i), e.target - (e.target > i), e.weight)
                       for e in self.edges if i not in (e.source, e.target)]))

    def route(self, logits, gain=0.35, steps=3, detailed=False):
        drive = np.zeros(len(self.names))
        drive[:4] = np.tanh((logits - np.mean(logits)) / 3)
        state = np.zeros(len(self.names))
        trace = []
        alpha = np.array([0.75, 0.65, 0.55, 0.45] + [0.50] * (len(self.names) - 4))
        for _ in range(steps):
            local = drive.copy()
            for edge in self.edges:
                local[edge.target] += edge.weight * state[edge.source]
            state += alpha * (np.tanh(local) - state)
            if detailed:
                trace.append(state.tolist())
        correction = state[:4].copy()
        if len(state) > 4:
            for edge in self.edges:
                if edge.source >= 4 and edge.target < 4:
                    correction[edge.target] += edge.weight * state[edge.source]
        return logits + gain * correction, trace

    def describe(self):
        return {"nodes": self.names.copy(), "edges": [e.__dict__ for e in self.edges],
                "bound": "incoming absolute weight <= 0.75, at most 8 nodes and 32 edges"}
