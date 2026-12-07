"""Lower bounded algorithms to Boolean graphs or fixed threshold neurons.

Bit vectors are unsigned, little endian. All arithmetic wraps at the declared width.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np


@dataclass(frozen=True)
class Node:
    op: str
    inputs: tuple[int, ...]
    weights: tuple[int, ...]
    bias: int


GATES = {"and": ((2, 2), -3), "or": ((2, 2), -1), "not": ((-2,), 1)}
SYMBOLS = ("add", "xor", "min", "max")
OPS = {"add": lambda a, b: a + b, "xor": lambda a, b: a ^ b, "min": min, "max": max}


class Circuit:
    def __init__(self, purpose, inputs, output, nodes, width):
        self.purpose, self.inputs, self.output = purpose, inputs, tuple(output)
        self.nodes, self.width = tuple(nodes), width

    def __call__(self, bits, mode="int8", trace=False):
        supplied = np.asarray(bits)
        if supplied.ndim == 0 or supplied.shape[-1] != self.inputs:
            raise ValueError("circuit input width mismatch")
        if mode not in ("boolean", "threshold", "int8", "soft"):
            raise ValueError("invalid circuit representation")
        if not np.all((supplied == 0) | (supplied == 1)):
            raise ValueError("circuit inputs must be binary")
        values = [supplied[..., i].astype(np.int8) for i in range(self.inputs)]
        for node in self.nodes:
            args = [values[i] for i in node.inputs]
            if node.op in ("zero", "one"):
                value = np.full(supplied.shape[:-1], node.bias > 0, dtype=np.int8)
            elif mode == "boolean":
                value = {"and": np.bitwise_and, "or": np.bitwise_or, "not": np.logical_not}[node.op](*args)
            else:
                z = node.bias + sum(w * x for w, x in zip(node.weights, args))
                value = 1 / (1 + np.exp(-8 * z.astype(np.float64))) if mode == "soft" else z > 0
            values.append(value if mode == "soft" else value.astype(np.int8))
        output = np.stack([values[i] for i in self.output], axis=-1)
        return (output, values) if trace else output

    def describe(self):
        depth = [0] * self.inputs
        for n in self.nodes:
            depth.append(1 + max((depth[i] for i in n.inputs), default=0))
        return {"purpose": self.purpose, "inputs": self.inputs, "outputs": list(self.output),
                "width": self.width, "gates": len(self.nodes),
                "connections": sum(len(n.inputs) for n in self.nodes),
                "depth": max(depth[i] for i in self.output),
                "precision": "binary signals, signed INT8 coefficients, abs(preactivation)<=3",
                "provenance": "AXIOM restricted Boolean lowering v1",
                "nodes": [{"id": self.inputs + i, "op": n.op, "inputs": n.inputs,
                           "weights": n.weights, "bias": n.bias} for i, n in enumerate(self.nodes)]}


class Builder:
    def __init__(self, inputs):
        self.inputs, self.nodes, self.memo = inputs, [], {}
        self.zero = self.gate("zero")
        self.one = self.gate("one")

    def gate(self, op, *inputs):
        key = (op, tuple(sorted(inputs)) if op in ("and", "or") else inputs)
        if key not in self.memo:
            weights, bias = GATES.get(op, ((), 1 if op == "one" else -1))
            self.memo[key] = self.inputs + len(self.nodes)
            self.nodes.append(Node(op, key[1], weights, bias))
        return self.memo[key]

    def xor(self, a, b):
        return self.gate("and", self.gate("or", a, b), self.gate("not", self.gate("and", a, b)))

    def select(self, cond, yes, no):
        return self.gate("or", self.gate("and", cond, yes), self.gate("and", self.gate("not", cond), no))

    def add(self, a, right):
        carry = self.zero
        output = []
        for x, y in zip(a, right):
            mixed = self.xor(x, y)
            output.append(self.xor(mixed, carry))
            carry = self.gate("or", self.gate("and", x, y), self.gate("and", mixed, carry))
        return output

    def less(self, a, right):
        less = self.zero
        for x, y in zip(a, right):
            less = self.select(self.xor(x, y), y, less)
        return less

    def apply(self, op, a, right):
        if op == "add":
            return self.add(a, right)
        if op == "xor":
            return [self.xor(x, y) for x, y in zip(a, right)]
        less = self.less(a, right)
        if op == "max":
            a, right = right, a
        return [self.select(less, x, y) for x, y in zip(a, right)]

    def build(self, name, output, width):
        return Circuit(name, self.inputs, output, self.nodes, width)


@lru_cache(maxsize=256)
def compile_program(operations, width=3):
    if not 1 <= width <= 16 or not 1 <= len(operations) <= 8 or any(op not in OPS for op in operations):
        raise ValueError("program requires 1–8 registered operations at widths 1–16")
    graph = Builder(width * (len(operations) + 1))
    state = list(range(width))
    for i, op in enumerate(operations, start=1):
        state = graph.apply(op, state, list(range(i * width, (i + 1) * width)))
    return graph.build(" / ".join(operations), state, width)


def compile_primitive(name, size=4, width=3, transition=None):
    """Lower count, sort, reverse, vector XOR, comparison, all-of, DFA or reachability."""
    if not 1 <= size <= 8 or not 1 <= width <= 8:
        raise ValueError("primitive dimensions out of bounds")
    if name == "count":
        if size >= 2 ** width:
            raise ValueError("count output width cannot represent size")
        b = Builder(size)
        value = [b.zero] * width
        for bit in range(size):
            value = b.add(value, [bit] + [b.zero] * (width - 1))
    elif name == "all":
        b = Builder(size)
        acc = b.one
        for bit in range(size):
            acc = b.gate("and", acc, bit)
        value = [acc]
    elif name in ("less", "vector_xor"):
        b = Builder(2 * width)
        lhs, rhs = range(width), range(width, 2 * width)
        value = [b.less(lhs, rhs)] if name == "less" else b.apply("xor", lhs, rhs)
    elif name in ("sort", "reverse"):
        b = Builder(size * width)
        words = [list(range(i * width, (i + 1) * width)) for i in range(size)]
        if name == "reverse":
            words.reverse()
        else:
            for _ in range(size - 1):
                for i in range(size - 1):
                    lhs, rhs = words[i:i+2]
                    keep = b.less(lhs, rhs)
                    words[i:i+2] = [[b.select(keep, x, y) for x, y in zip(lhs, rhs)],
                                    [b.select(keep, y, x) for x, y in zip(lhs, rhs)]]
        value = [bit for word in words for bit in word]
    elif name == "dfa":
        if not transition or len(transition) > 8 or any(
            len(row) != 2 or any(not 0 <= q < len(transition) for q in row) for row in transition
        ):
            raise ValueError("DFA needs a total binary transition table")
        b = Builder(size)
        value = [b.one] + [b.zero] * (len(transition) - 1)
        for symbol in range(size):
            new = [b.zero] * len(value)
            for state, pair in enumerate(transition):
                for bit, target in enumerate(pair):
                    event = symbol if bit else b.gate("not", symbol)
                    new[target] = b.gate("or", new[target], b.gate("and", value[state], event))
            value = new
    elif name in ("reach", "grid_reach"):
        count = size if name == "reach" else size * size
        if count > 16 or count < 2:
            raise ValueError("reachability requires 2–16 vertices")
        b = Builder(count * count if name == "reach" else count)
        value = [b.one if name == "reach" else 0] + [b.zero] * (count - 1)
        for _ in range(count - 1):
            new = value.copy()
            for i, j in product(range(count), repeat=2):
                if name == "grid_reach" and abs(i // size - j // size) + abs(i % size - j % size) != 1:
                    continue
                edge = i * count + j if name == "reach" else j
                new[j] = b.gate("or", new[j], b.gate("and", value[i], edge))
            value = new
    else:
        raise ValueError("unknown primitive")
    return b.build(name, value, width)


def bits_of(values, width=3):
    return ((np.asarray(values)[..., None] >> np.arange(width)) & 1).astype(np.int8)


def from_bits(bits):
    return np.asarray(bits, dtype=np.int64) @ (1 << np.arange(np.shape(bits)[-1]))


def reference(operations, values, width=3):
    if len(values) != len(operations) + 1:
        raise ValueError("program operand count mismatch")
    output = int(values[0])
    for op, operand in zip(operations, values[1:]):
        output = int(OPS[op](output, int(operand))) % (1 << width)
    return output


def execute(operations, values, width=3, mode="int8", trace=False):
    array = np.asarray(values)
    graph = compile_program(tuple(operations), width)
    if not np.issubdtype(array.dtype, np.integer) or np.any((array < 0) | (array >= 1 << width)):
        raise ValueError("unsigned operand outside declared width")
    result = graph(bits_of(array, width).reshape(-1), mode, trace=trace)
    if trace:
        bits, states = result
        return int(from_bits(bits >= 0.5)), [float(x) for x in states]
    return int(from_bits(result >= 0.5))
