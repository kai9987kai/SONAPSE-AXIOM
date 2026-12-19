"""Cross-check probe design against ordinary arithmetic and exhaustive pair collisions."""
import hashlib
from itertools import combinations, product
import math
import numpy as np
from axiom.compiler.probes import PAIR, catalogue, circuit_answers, surviving_maps, wide_pair


def _ordinary(triple, width):
    def apply(a, b):
        return ((a + b) % (1 << width), a ^ b, min(a, b), max(a, b))

    a, b, c = map(int, triple)
    return [out for left in apply(a, b) for out in apply(left, c)]


def _separating_pairs(answers):
    # Bit i marks a still-confused pair of programs. No pair may collide twice.
    left, right = np.triu_indices(16, k=1)
    packed = np.packbits(answers[:, left] == answers[:, right], axis=1)
    masks = [int.from_bytes(row.tobytes(), "little") for row in packed]
    return sum((a & b) == 0 for a, b in combinations(masks, 2))


def _witness(width, pair):
    expected = np.asarray([_ordinary(triple, width) for triple in pair])
    actual = circuit_answers(pair, width)
    if not np.array_equal(expected, actual) or len(set(zip(*actual))) != 16:
        raise ValueError(f"invalid distinguishing pair at {width} bits")
    counts = np.unique(expected[0], return_counts=True)[1]
    entropy = sum(-n/16 * math.log2(n/16) for n in counts)
    singletons = int((counts == 1).sum())
    if width >= 4 and (singletons != 12 or entropy != 3.5):
        raise ValueError("structural bound not attained")
    return {"width": width, "operands": [list(t) for t in pair], "answers": actual.tolist(),
            "first_singletons": singletons, "first_entropy_bits": float(entropy),
            "mean_queries_with_early_stop": 2 - singletons / 16,
            "worst_case_queries": 2, "distinct_answer_pairs": 16}


def certificate():
    """Widths 3 and 4 exhaustive for one query. All unordered pairs at width 3 only."""
    audits = []
    for width in (3, 4):
        cat = catalogue(width)
        independent = np.asarray([_ordinary(t, width) for t in product(range(1 << width), repeat=3)],
                                 dtype=np.uint8)
        if not np.array_equal(independent, cat.answers):
            raise ValueError("ordinary arithmetic disagrees with compiled circuit")
        policies = {}
        for policy in ("random", "entropy", "credit", "guaranteed"):
            ids = cat.indices(policy)
            policies[policy] = {
                "designs": len(ids), "first": cat.describe(cat.operands[ids[0]]),
                "mean_answer_bits": float(cat.entropy[ids].mean()),
                "mean_individual_bits": cat.information[ids].mean(axis=0).tolist(),
                "maps_preserving_every_program": surviving_maps(independent[ids]).tolist()}
        audits.append({"width": width, "triples": len(independent), "program_cases": independent.size,
                       "table_sha256": hashlib.sha256(independent.tobytes()).hexdigest(),
                       "singleton_histogram": np.bincount(cat.singletons).tolist(),
                       "max_singletons": int(cat.singletons.max()),
                       "max_distinct_answers": max(len(set(row)) for row in independent),
                       "policies": policies})
        if width == 3:
            audits[-1]["unordered_pairs"] = math.comb(len(independent), 2)
            audits[-1]["separating_pairs"] = _separating_pairs(independent)
    witnesses = [_witness(3, PAIR)] + [_witness(w, wide_pair(w)) for w in range(4, 17)]
    if witnesses[0]["first_singletons"] != audits[0]["max_singletons"]:
        raise ValueError("first query fails the three-bit average lower bound")
    return {"schema": "axiom-probe-certificate-v1", "ok": True,
            "scope": "two unknown independent uniform operators, exact terminal answers, "
                     "same pair on re-query, no image side information",
            "exhaustive": audits, "constructive_witnesses": witnesses}
