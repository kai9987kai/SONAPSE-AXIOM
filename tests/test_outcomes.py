"""Mathematical checks independent of the training loss and GUI."""
from itertools import product
import json
import math

import numpy as np
import pytest

from axiom.auditing.probes import certificate
from axiom.compiler import SYMBOLS, reference
from axiom.compiler.marginal import execute_distribution, execute_top1, transitions
from axiom.compiler.probes import PAIR, catalogue, compatible, surviving_maps, wide_pair
from axiom.learning.glyph import Glyph, SHAPES, validate_images
from axiom.quantisation import decode as axm_decode
from axiom.quantisation.glyph import encode, decode, export, inspect, size
from datasets.handwriting import supervision, population, evaluation
from experiments.evidence import contrast, write


def test_design_certificate_and_identifiability():
    audit = certificate()
    a, b = audit["exhaustive"]
    assert (a["program_cases"], b["program_cases"]) == (8192, 65536)
    assert a["unordered_pairs"] == math.comb(512, 2)
    assert a["separating_pairs"] == 700
    assert a["max_singletons"] == 4 and b["max_singletons"] == 12
    assert a["policies"]["credit"]["mean_individual_bits"] == [1, 1.75]
    assert len(surviving_maps(catalogue().answers[:1])) == 256
    assert a["policies"]["credit"]["maps_preserving_every_program"] == [[0, 1, 2, 3]]
    for rec in audit["constructive_witnesses"]:
        assert rec["mean_queries_with_early_stop"] == (1.75 if rec["width"] == 3 else 1.25)
    with pytest.raises(ValueError):
        wide_pair(3)


@pytest.mark.parametrize("width,pair", [(3, PAIR), (4, wide_pair(4))])
def test_inverse_is_exact_for_two_probes(width, pair):
    programs = list(product(SYMBOLS, repeat=2))
    probes = np.repeat(np.array(pair)[None], 16, axis=0)
    y = np.array([[reference(p, t, width) for t in pair] for p in programs])
    assert np.array_equal(compatible(probes, y, width).reshape(16, 16), np.eye(16))
    assert np.all(compatible(probes[:, :1], y[:, :1], width).reshape(16, 16).diagonal())
    with pytest.raises(ValueError, match="contradictory"):
        compatible([[(0, 0, 0)]], [[1]], width)
    with pytest.raises(ValueError):
        compatible([[(-1, 1, 2)]], [[0]], width)


def test_forward_against_all_hidden_programs():
    rng = np.random.default_rng(998)
    for length in (1, 2, 3, 4, 8):
        probs = rng.dirichlet([.8]*4, size=(1, length))
        values = rng.integers(8, size=(1, length + 1))
        states = execute_distribution(probs, values, trace=True)
        assert np.allclose(states.sum(axis=2), 1)
        assert np.array_equal(states[:, -1], execute_distribution(probs, values, backend="software"))
        if length <= 4:
            expected = np.zeros(8)
            for ops in product(range(4), repeat=length):
                y = reference(tuple(SYMBOLS[k] for k in ops), values[0])
                expected[y] += math.prod(probs[0, i, k] for i, k in enumerate(ops))
            assert np.allclose(states[0, -1], expected, atol=1e-13, rtol=0)
    assert np.array_equal(transitions("circuit"), transitions("software"))


def test_marginal_can_differ_from_best_program():
    # 1 + 1 = 2, 1 XOR 1 = 0 and min/max both vote for 1.
    p = np.array([[[0.35, 0.15, 0.25, 0.25]]])
    assert execute_top1(p.argmax(2), [[1, 1]]).item() == 2
    assert execute_distribution(p, [[1, 1]]).argmax() == 1
    for bad in (p * 2, -p, p * np.nan):
        with pytest.raises(ValueError):
            execute_distribution(bad, [[1, 1]])
    for values in ([[0, 8]], [[-1, 0]], [[1, 2, 3]], [[1.5, 2.5]]):
        with pytest.raises(ValueError):
            execute_distribution(p, values)


def test_uci_split_and_matched_examples():
    a = [0, 1, 2, 3]
    train = population(a, train=True)
    test_images, _, groups = evaluation(a, [4], 64, 12)
    assert len(test_images) == 720 and not set(map(bytes, train[0])) & set(map(bytes, test_images))
    assert groups[4].sha256 == evaluation(a, [4], 64, 12)[2][4].sha256
    data = {p: supervision(a, 13, 32, p) for p in
            ("random", "entropy", "credit", "guaranteed", "blind", "wide", "pair", "labels")}
    assert set(vars(data["credit"][0])) == {"images", "allowed"}
    assert len({m["image_order_sha256"] for p, (_, m) in data.items() if p != "pair"}) == 1
    assert all(m["feedback_bits"] == 96 for p, (_, m) in data.items() if p not in ("labels", "wide"))
    assert data["blind"][0].allowed.all()
    assert data["pair"][1]["pairs"] == 16
    assert np.array_equal(data["labels"][0].allowed[:16], data["pair"][0].allowed)
    assert data["guaranteed"][1]["uniquely_determined_symbols"] >= 32
    assert data["wide"][1]["direct_labels"] == 0
    for examples, _ in data.values():
        assert np.all(examples.allowed[data["labels"][0].allowed[:len(examples.images)]])


def test_likelihood_gradient_matches_conditional_credit():
    torch = pytest.importorskip("torch")
    from axiom.learning.outcomes import outcome_loss
    ex, _ = supervision([6, 7, 8, 9], 23, 32, "random")
    mask = torch.from_numpy(ex.allowed)
    logits = torch.randn(32, 2, 4, dtype=torch.float64, requires_grad=True)
    loss = outcome_loss(logits, mask)
    loss.backward()
    with torch.no_grad():
        p = logits.softmax(dim=-1)
        joint = p[:, 0, :, None] * p[:, 1, None, :] * mask
        total = joint.sum(dim=(1, 2), keepdim=True)
        assert torch.allclose(loss, -total.log().mean())
        posterior = joint / total
        marginals = torch.stack((posterior.sum(2), posterior.sum(1)), dim=1)
        assert torch.allclose(logits.grad, (p-marginals)/len(p), atol=1e-12)
    logits.grad = None
    outcome_loss(logits, torch.ones_like(mask)).backward()
    assert not logits.grad.any()
    with pytest.raises(ValueError):
        outcome_loss(logits, torch.zeros_like(mask))


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_distinct_wire_format_and_audit(tmp_path, bits):
    rng = np.random.default_rng(7)
    model = Glyph(*(rng.normal(size=shape) for shape in SHAPES))
    binary = encode(model, bits)
    assert len(binary) == size(bits) and decode(binary).parameters == 1108
    with pytest.raises(ValueError):
        axm_decode(binary)
    for bad in (binary[:7], binary[:-1], binary+b".", b"AXM1"+binary[4:],
                binary[:8]+np.float32(np.nan).tobytes()+binary[12:]):
        with pytest.raises(ValueError):
            decode(bad)
    with pytest.raises(ValueError):
        validate_images([17]*64)
    folder = tmp_path / "model"
    assert export(folder, model, bits)["asset_bytes"] < 5000
    assert inspect(folder)["ok"]
    with pytest.raises(FileExistsError):
        export(folder, model)
    (folder / "glyph.axg").write_bytes(binary[:-1])
    with pytest.raises(ValueError, match="integrity"):
        inspect(folder)


def test_paired_stats_and_evidence_no_clobber(tmp_path):
    stats = contrast([1, 0, 1, 1, 1], [0, 1, 1, 0, 0])
    assert stats["mean"] == .4 and stats["wins"] == 3 and stats["ties"] == 1
    path = tmp_path / "data.json"
    write(path, stats)
    with pytest.raises(FileExistsError):
        write(path, {})
    assert json.loads(path.read_bytes()) == stats
