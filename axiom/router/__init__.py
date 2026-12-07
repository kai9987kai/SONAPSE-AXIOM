"""Explicit module registry and task execution provenance."""
from dataclasses import dataclass
import numpy as np
from axiom.compiler import SYMBOLS, bits_of, compile_program, from_bits, reference
from axiom.connectome import Connectome
from axiom.memory import Memory
from axiom.plasticity import Calibrator
from datasets import CODE, WIDTH

MODULES = {"prototype", "decoder", "connectome", "plasticity", "memory", "compiler", "software"}
VARIANTS = {
    "A3": {"prototype", "software"},
    "A4": {"prototype", "compiler"},
    "A6": {"decoder", "compiler"},
    "A7": {"decoder", "compiler", "connectome"},
    "A8": {"decoder", "compiler", "connectome", "plasticity"},
    "A9": {"decoder", "compiler", "connectome", "plasticity", "memory"},
    "A10": {"decoder", "compiler", "connectome", "plasticity", "memory", "prototype"},
    "A11": {"decoder", "compiler", "connectome", "plasticity", "memory", "prototype"},
    "A3-L": {"decoder", "software"},
}


@dataclass
class Decision:
    answer: int
    operations: tuple[str, ...]
    records: list[dict]
    activations: list[dict]
    work: int


class Router:
    def __init__(self, decoder=None, variant="A10", disabled=(), memory=None, topology="modular"):
        if variant not in VARIANTS or set(disabled) - MODULES:
            raise ValueError("unknown routing variant or intervention")
        self.decoder = decoder
        self.enabled = VARIANTS[variant] - set(disabled)
        self.graph = Connectome(topology)
        self.plastic = Calibrator()
        self.memory = memory if memory is not None else Memory()

    def classify(self, sensors, detail=False):
        sensors = np.asarray(sensors, dtype=np.float32)
        if sensors.ndim != 2 or sensors.shape[1] != 16 or not np.isfinite(sensors).all():
            raise ValueError("expected finite [steps,16] sensor data")
        scores, records, states, work = [], [], [], 0
        for sensor in sensors:
            local = []
            if "decoder" in self.enabled and self.decoder is not None:
                logits = self.decoder(sensor)
                weights = self.decoder.parameters - (self.decoder.b1.size + self.decoder.b2.size)
                local.append(("decoder", "learned sensor classification", weights))
            elif "prototype" in self.enabled:
                logits = CODE @ sensor
                local.append(("prototype", "fixed sensor matched filter", 64))
            else:
                logits = np.zeros(4)
                local.append(("default", "no enabled perception module, stable tie break", 0))
            before = logits.copy()
            if "connectome" in self.enabled:
                logits, trace = self.graph.route(logits, detailed=detail)
                local.append(("connectome", "sparse recurrent class competition", 3 * len(self.graph.edges)))
            else:
                trace = []
            if "plasticity" in self.enabled and self.plastic.observations:
                logits = logits + self.plastic.score(sensor)
                local.append(("plasticity", "feedback calibration", 64))
            if "memory" in self.enabled and self.memory.semantic:
                logits = logits + 6 * self.memory.associative(sensor)
                local.append(("memory", "cosine retrieval from support exemplars", len(self.memory.semantic) * 16))
            best = np.sort(logits)
            if ("prototype" in self.enabled and "decoder" in self.enabled and self.decoder is not None
                    and best[-1] - best[-2] < 0.65):
                logits = logits + 0.12 * (CODE @ sensor)
                local.append(("prototype", "second vote after margin < 0.65", 64))
            scores.append(logits)
            work += sum(item[2] for item in local)
            if detail:
                records.extend({"module": m, "reason": why, "work": cost, "step": len(scores)}
                               for m, why, cost in local)
                states.append({"decoder": before.tolist(), "routing": trace, "final": logits.tolist()})
        return np.argmax(scores, axis=1), records, states, work

    def observe(self, sensor, label):
        if "plasticity" in self.enabled:
            predicted = int(self.classify(np.asarray([sensor]))[0][0])
            self.plastic.update(sensor, label, predicted)
        if "memory" in self.enabled:
            self.memory.remember(label, sensor)

    def run(self, sensor, values, detail=False):
        prediction, records, activation, work = self.classify(sensor, detail)
        operations = tuple(SYMBOLS[i] for i in prediction)
        if "compiler" in self.enabled:
            def make():
                return compile_program(operations)

            key = ("circuit", operations)
            reused = "memory" in self.enabled and key in self.memory.procedural
            graph = self.memory.recall(key, make) if "memory" in self.enabled else make()
            output = graph(bits_of(values, WIDTH).reshape(-1), "int8", trace=detail)
            if detail:
                output, states = output
                activation.append({"circuit": [int(x) for x in states]})
            answer, cost = int(from_bits(output)), len(graph.nodes)
            module, reason = "compiler", "cached graph" if reused else "verified INT8 threshold graph"
        elif "software" in self.enabled:
            answer, cost = reference(operations, values), len(operations)
            module, reason = "software", "ordinary software control"
        else:
            answer, cost = int(values[0]), 0
            module, reason = "default", "no enabled execution module, initial state returned"
        if detail:
            records.append({"module": module, "reason": reason, "work": cost})
        if "memory" in self.enabled:
            self.memory.working.append((operations, answer))
        return Decision(answer, operations, records, activation, work + cost)
