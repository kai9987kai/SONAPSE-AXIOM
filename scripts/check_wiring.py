"""Independent finite premises for the four-channel rank memory result."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.connectome import wiring
from experiments.evidence import read, write, provenance, space

SOURCES = ("research/WIRING_THEOREM.md", "axiom/connectome/wiring.py", "scripts/check_wiring.py",
           "experiments/evidence.py")


def edges():
    """Use scalar graph masks, no production matching code or catalogue recursion."""
    words = list(product(range(4), repeat=4))
    ps = [x for x in words if len(set(x)) == 4]
    graphs = [sum(1 << (4*i+x) for i, x in enumerate(p)) for p in ps]
    # Boolean subset zeta transform. Which permutations fit each possible graph?
    table = [0]*65536
    for i, graph in enumerate(graphs):
        table[graph] = 1 << i
    for bit in range(16):
        for graph in range(65536):
            if graph & (1 << bit):
                table[graph] |= table[graph ^ (1 << bit)]
    # Map each packet to its allowed matching set via edge membership.
    events, valid, invalid = {}, 0, 0
    for cam in words:
        for i, j in combinations(range(4), 2):
            for u, v in product(range(4), repeat=2):
                observed = {i: u, j: v}
                graph = sum(1 << (4*r+c) for r in range(4) for c in range(4)
                            if r not in observed or observed[r] == cam[c])
                z = table[graph]
                if z:
                    events.setdefault(z, graph)
                    valid += 1
                else:
                    invalid += 1
    return table, graphs, events, valid, invalid


def graph_counts():
    table, graphs, events, valid, invalid = edges()
    if sorted(events) != list(wiring.alphabet()):
        raise ArithmeticError("observation alphabet mismatch")
    # At every intersection keep one representative graph. Intersection of
    # graphs accepts precisely the matchings accepted by both parents.
    root = table[-1]
    seen = {root: 65535}
    children, queue = {}, [root]
    for parent in queue:
        below = set()
        for g in events.values():
            h = seen[parent] & g
            z = table[h]
            if not z or z == parent:
                continue
            below.add(z)
            if z not in seen:
                seen[z] = h
                queue.append(z)
        children[parent] = sorted(below)
    # Count incoming paths in reverse inclusion order, independent of the
    # runtime's outgoing subtree recursion and preorder indices.
    counts = Counter({root: 1})
    for parent in sorted(queue, key=int.bit_count, reverse=True):
        for child in children[parent]:
            counts[child] += counts[parent]
    catalogue = wiring.catalogue()
    if (set(catalogue) != set(seen) or any(children[p] != list(catalogue[p][1]) for p in queue)
            or sum(counts.values()) != catalogue[root][0]):
        raise ArithmeticError("intersection paths disagree")
    missing = []
    for x, y in combinations(range(24), 2):
        pair = (1 << x) | (1 << y)
        if pair in seen:
            continue
        # The union also contains a complementary pair. Any two pairs of
        # equal union have the same minimum bottleneck strength.
        others = table[graphs[x] | graphs[y]] ^ pair
        ids = [i for i in range(24) if others >> i & 1]
        if len(ids) != 2 or (graphs[ids[0]] | graphs[ids[1]]) != (graphs[x] | graphs[y]):
            raise ArithmeticError("no equal-union complementary pair")
        if any(((1 << a) | (1 << b)) not in seen for a, b in product((x, y), ids)):
            raise ArithmeticError("unobservable cross comparison")
        missing.append([x, y, *ids])
    # Check the equality-of-minima argument on all possible weak orders
    # of four values. Ties must also be distinguished.
    relation = {}
    for p, q, a, b in product(range(4), repeat=4):
        if min(p, q) != min(a, b):
            continue
        obs = tuple((i > j)-(i < j) for i, j in product((p, q), (a, b)))
        truth = (p > q)-(p < q)
        if relation.setdefault(obs, truth) != truth:
            raise ArithmeticError("unobservable order relation")
    n = sum(counts.values())
    return {"observations": valid+invalid, "possible_observations": valid,
            "inconsistent_observations": invalid, "matching_graphs_checked": len(table),
            "support_masks": len(events), "intersections": len(seen),
            "strict_arcs": sum(map(len, children.values())), "distinct_rankings": n,
            "pair_tests": 276-len(missing), "complementary_pairs": missing,
            "cross_relation_patterns": len(relation), "states_by_map_cardinality": {
                str(size): sum(v for k, v in counts.items() if k.bit_count() == size)
                for size in sorted({k.bit_count() for k in counts})},
            "log2_states": log2(n), "minimum_fixed_bits": (n-1).bit_length()}


def posterior_check():
    """Use integers with a common denominator. Test multiple varying hazards."""
    digest = sha256()
    draws = np.random.default_rng(973057)
    cases = 0
    for _ in range(8):
        state = wiring.ZERO
        code = bytes(3)
        p = [1]*24
        for _ in range(256):
            cam = draws.integers(4, size=4)
            voice = draws.permutation(cam)
            voice[draws.choice(4, size=2, replace=False)] = -1
            e = wiring.observation(voice, cam)
            event = wiring.mask(e)
            a = int(draws.choice([1, 7, 53, 99]))
            total = sum(p)
            p = [(24*(100-a)*v+a*total if event >> k & 1 else 0) for k, v in enumerate(p)]
            state = wiring.step(state, e)
            code = wiring.update(code, event)
            ranks = sorted(set(p), reverse=True)
            chain = tuple(sum(1 << i for i, x in enumerate(p) if x >= level) for level in ranks)
            if chain != wiring.ranking(state) or chain != wiring.decode(code):
                raise ArithmeticError("exact integer posterior order disagrees")
            digest.update(state+code)
            cases += 1
    return {"integer_updates": cases, "trajectory_sha256": digest.hexdigest()}


def enumerate_identifiers():
    digest = sha256()
    nodes = wiring.catalogue()
    count = 0
    longest = 0

    def visit(chain):
        nonlocal count, longest
        word = count.to_bytes(3, "little")
        if wiring.decode(word) != chain or wiring.encode(chain) != word:
            raise ArithmeticError("rank/unrank disagreement")
        count += 1
        longest = max(longest, len(chain))
        digest.update(word+bytes([len(chain)])+b"".join(k.to_bytes(3, "little") for k in chain))
        for child in nodes[chain[0]][1]:
            visit((child, *chain))

    visit((wiring.FULL,))
    return {"roundtrips": count, "max_levels": longest, "encoding_sha256": digest.hexdigest()}


def run(output, check=False):
    start = perf_counter()
    if not check:
        space(output.parent)
        output.mkdir(exist_ok=False)
    result = {"protocol": "axiom-wiring-certificate-v1", **graph_counts(), **posterior_check(),
              **enumerate_identifiers()}
    if result["roundtrips"] != result["distinct_rankings"]:
        raise ArithmeticError("graph and identifier counts differ")
    if check:
        if result != read(output/"certificate.json"):
            raise ArithmeticError("certificate mismatch")
    else:
        write(output/"certificate.json", result)
        write(output/"runtime.json", {"seconds": perf_counter()-start, "source": provenance(SOURCES)})
    print(result["distinct_rankings"], "states", result["minimum_fixed_bits"], "bits",
          result["roundtrips"], "rank round trips", result["integer_updates"], "integer updates")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
