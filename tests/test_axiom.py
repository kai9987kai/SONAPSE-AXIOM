from itertools import product
import numpy as np
import pytest

from axiom.auditing import check_trace, exhaust, verify_package, write_manifest
from axiom.compiler import bits_of, compile_primitive, execute, from_bits
from axiom.compiler.constraints import compile_cnf, compile_horn, satisfying_assignment
from axiom.connectome import Connectome
from axiom.learning import Decoder
from axiom.memory import Memory
from axiom.plasticity import Calibrator, oja_update
from axiom.quantisation import decode, encode
from axiom.router import Router
from axiom.runtime import export
from datasets import CODE, digest, load
from environments import episode


@pytest.fixture
def decoder():
    rng = np.random.default_rng(193)
    return Decoder(*(rng.normal(size=s).astype(np.float32) for s in ((12, 16), (12,), (4, 12), (4,))))


def test_finite_verification():
    result = exhaust()
    assert result["ok"]
    assert result["operand_cases"] == 8448
    assert execute(("add", "xor"), (7, 2, 3)) == 2
    with pytest.raises(ValueError):
        execute(("add",), (1, 9))


def test_compiler_primitives():
    values = np.asarray(list(product([0, 1], repeat=4)))
    assert np.all(from_bits(compile_primitive("count")(values)) == values.sum(1))
    assert np.all(compile_primitive("all")(values)[:, 0] == values.all(1))
    dfa = compile_primitive("dfa", transition=((0, 1), (1, 0)))
    assert np.array_equal(dfa(values)[:, 1], values.sum(1) % 2)
    lhs, rhs = np.asarray(list(product(range(8), repeat=2))).T
    pair = bits_of(np.stack((lhs, rhs), axis=1)).reshape(-1, 6)
    assert np.array_equal(compile_primitive("less")(pair)[:, 0], lhs < rhs)
    assert np.array_equal(from_bits(compile_primitive("vector_xor")(pair)), lhs ^ rhs)
    values = np.asarray(list(product(range(4), repeat=4)))
    words = bits_of(values, 2).reshape(-1, 8)
    for op, expected in (("sort", np.sort(values, axis=1)), ("reverse", values[:, ::-1])):
        assert np.array_equal(from_bits(compile_primitive(op, 4, 2)(words).reshape(-1, 4, 2)), expected)


def test_reachability():
    assert list(compile_primitive("grid_reach", 2)([1, 0, 1, 1])) == [1, 0, 1, 1]
    assert list(compile_primitive("grid_reach", 2)([0, 1, 1, 1])) == [0, 0, 0, 0]
    adjacency = np.zeros((4, 4), dtype=int)
    adjacency[0, 2] = adjacency[2, 3] = 1
    assert list(compile_primitive("reach", 4)(adjacency.ravel())) == [1, 0, 1, 1]


def test_constraint_and_symbolic_lowering():
    bits = np.asarray(list(product((0, 1), repeat=3)))
    cnf = compile_cnf(3, [(1, -2), (-1, 3), (2, 3)])
    expected = [((a or not b) and (not a or c) and (b or c)) for a,b,c in bits]
    assert np.array_equal(cnf(bits)[:, 0], expected)
    assert satisfying_assignment(cnf) == (0, 0, 1)
    assert satisfying_assignment(compile_cnf(1, [(1,), (-1,)])) is None
    horn = compile_horn(3, [((0,), 1), ((1,), 2)])
    expected = [(a, a or b, a or b or c) for a,b,c in bits]
    assert np.array_equal(horn(bits), expected)


@pytest.mark.parametrize("bits,granularity", product((2, 4, 8), ("row", "matrix")))
def test_quantised_format(decoder, bits, granularity):
    payload = encode(decoder, bits, granularity)
    loaded = decode(payload)
    assert loaded.parameters == decoder.parameters
    assert np.isfinite(loaded(CODE)).all()
    for invalid in (payload[:-1], payload + b"x", b"PICO" + payload[4:]):
        with pytest.raises(ValueError):
            decode(invalid)


def test_auditor_deliberate_fixtures(tmp_path, decoder):
    export(tmp_path, decoder)
    assert verify_package(tmp_path)["ok"]
    asset = tmp_path / "decoder.axm"
    asset.write_bytes(asset.read_bytes() + b"x")
    assert "integrity mismatch" in verify_package(tmp_path)["failure"]
    export(tmp_path, decoder)
    contract = tmp_path / "contract.json"
    contract.write_text(contract.read_text().replace('"memory"', '"unknown"'), encoding="utf-8")
    write_manifest(tmp_path)
    assert "unexpected module" in verify_package(tmp_path)["failure"]
    export(tmp_path, decoder)
    (tmp_path / "unregistered.txt").write_text("benign fixture")
    assert "unregistered" in verify_package(tmp_path)["failure"]


def test_split_structure_is_disjoint():
    train, validation = load("train", 256, 9), load("validation", 96)
    comp, long = load("composition", 96), load("long", 96)
    def keys(rows):
        return {(t.symbols, t.values) for t in rows}

    assert not keys(train) & keys(validation)
    assert all(len(set(t.symbols)) == 1 for t in train)
    assert all(len(set(t.symbols)) == 2 for t in comp)
    assert all(len(t.symbols) == 4 for t in long)
    assert digest(comp) == digest(load("composition", 96, 887))


def test_graph_intervention_is_reversible():
    graph = Connectome()
    old = graph.snapshot()
    graph.graft("helper", [0])
    graph.prune(0, 0)
    assert graph.snapshot() != old
    graph.restore(old)
    assert graph.snapshot() == old
    with pytest.raises(ValueError):
        graph.graft("too-heavy", [0, 0], weight=0.5)
    assert graph.snapshot() == old


def test_persistent_memory_and_update_limits(tmp_path):
    state = tmp_path / "memory.sqlite"
    memory = Memory(4, state)
    cal = Calibrator()
    for i in range(48):
        memory.remember(i % 4, CODE[i % 4])
        cal.update(CODE[i % 4], i % 4, (i+1) % 4)
    assert np.max(np.abs(cal.fast)) <= 0.45
    assert np.linalg.norm(oja_update(np.ones(16) / 8, CODE[0])) <= 1
    restored = Memory(4, state)
    assert restored.stats()["episodic"] == 4
    assert restored.associative(CODE[0]).argmax() == 0


def test_trace_and_intervention(decoder):
    r = Router(decoder)
    task = load("composition", 1)[0]
    decision = r.run(task.sensor, task.values, True)
    assert check_trace(decision, r.enabled)
    stopped = Router(decoder, disabled=("compiler",))
    assert stopped.run(task.sensor, task.values).answer == task.values[0]
    r.observe(CODE[0], 0)
    assert "memory" in [x["module"] for x in r.run(task.sensor, task.values, True).records]


def test_world_replays(decoder):
    a = episode(Router(decoder), 42, 7, detail=True)
    b = episode(Router(decoder), 42, 7, detail=True)
    assert a == b
    assert a["steps"] <= 49
    assert len(a["timeline"]) == a["steps"]
