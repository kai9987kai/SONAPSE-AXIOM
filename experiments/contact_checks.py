"""Check every scalar state and per-byte ternary transition using independent count arithmetic."""
import argparse
from pathlib import Path

from axiom.memory.contacts import Contacts, MODES, LATCH, token
from axiom.runtime import ROOT
from experiments.contact_native import native
from experiments.evidence import read, write, provenance
from experiments.loop_checks import require


def finite_codes(mode, n):
    z = 3*n
    yield 0, 0, None
    if mode == "count":
        for i in range(1, 2*z+1):
            yield i, i, None
    else:
        for visits in (1, 2):
            for j in range(z):
                yield j+1+(visits-1)*z, visits, j
        if mode == "hybrid":
            for total in range(2, 2*z+1):
                yield 2*z+total, total, None
    yield LATCH, -1, None


def scalar_expected(mode, n, q, visits, stored, symbol):
    z = n*3
    if visits == -1 or symbol is None:
        return q
    if stored is None:
        if mode == "count" or (mode == "hybrid" and visits >= 2):
            return LATCH if visits == 2*z else q+1
        return symbol+1
    if symbol == stored:
        return LATCH if visits == 2 else z+stored+1
    if mode == "hybrid":
        return 2*z+visits+1
    return q if mode == "first" else symbol+1


def one(host, mode, n, incoming, symbol, reset, expected):
    monitor = Contacts(mode, n, incoming)
    output = monitor.observe(symbol, reset=reset)
    require(monitor.snapshot() == expected and output == (expected[0] == LATCH), "Python state")
    require(Contacts(mode, n, expected).snapshot() == expected, "reload")
    if host:
        require(host.update_bytes(mode, n, incoming, symbol, reset) == expected, "C99 state")


def invalid(host, mode, n, state):
    try:
        Contacts(mode, n, state)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid code accepted")
    if host:
        try:
            host.update_bytes(mode, n, state, None, False)
        except ValueError:
            return
        raise AssertionError("C99 invalid code accepted")


def check_states(n, host=None):
    count = rejected = trits = phases = 0
    z = n*3
    for mode in MODES[:4]:
        codes = list(finite_codes(mode, n))
        valid = set(k for k, *_ in codes)
        require(len(valid) == (4*z+1 if mode == "hybrid" else 2*z+2), "state space")
        for q in set(range(256))-valid:
            invalid(host, mode, n, bytes([q]))
            rejected += 1
        for q, visits, last in codes:
            for symbol in (None, *range(z)):
                expected = scalar_expected(mode, n, q, visits, last, symbol)
                first = scalar_expected(mode, n, 0, 0, None, symbol)
                one(host, mode, n, bytes([q]), symbol, False, bytes([expected]))
                one(host, mode, n, bytes([q]), symbol, True, bytes([LATCH if q == LATCH else first]))
                count += 2
    size = (z+4)//5
    latch = bytes([LATCH])+bytes(size-1)
    for j in range(size):
        width = min(5, z-5*j)
        for code in range(256):
            before = bytearray([1]*size)
            before[j] = code
            if code >= 3**width:
                invalid(host, "bank", n, bytes(before))
                rejected += 1
                continue
            # Surround the byte under test by nonzero valid neighbours.
            for k in range(width):
                symbol = 5*j+k
                x = code
                for _ in range(k):
                    x //= 3
                if x % 3 == 2:
                    after = latch
                else:
                    after = before.copy()
                    after[j] += 3**k
                one(host, "bank", n, bytes(before), symbol, False, bytes(after))
                reset = bytearray(size)
                reset[j] = 3**k
                one(host, "bank", n, bytes(before), symbol, True, bytes(reset))
                trits += 2
    for k in (None, *range(z)):
        for reset in (True, False):
            one(host, "bank", n, latch, k, reset, latch)
            trits += 1
    # All contiguous vertical tracks, every phase, every column and all adjacent actors.
    # Count fibres of (token, preferred cell), since a fixed map and target
    # assign only one preferred cell to a given position.
    for col in range(n):
        for low in range(n-1):
            for high in range(low+1, n):
                pos, fibres = {}, {}
                for y in [*range(low, high+1), *range(high-1, low, -1)]:
                    for x1, y1 in [(col-1, y), (col+1, y), (col, y+1), (col, y-1)]:
                        if not 0 <= x1 < n or not 0 <= y1 < n:
                            continue
                        label = token(n, y1, x1-col)
                        require(pos.setdefault(label, (x1, y1)) == (x1, y1), "label collision")
                        key = label, y
                        fibres[key] = fibres.get(key, 0)+1
                        phases += 1
                require(max(fibres.values()) <= 2, "more than two phases")
    return {"side": n, "scalar": count, "bank_per_byte": trits, "reserved": rejected,
            "adjacent_actor_phases": phases, "unrestricted_count_states": str(3**z+1),
            "minimum_bits": (3**z).bit_length(), "packed_bytes": size}


def run(output, check=False, host=None):
    rows = [check_states(n, host) for n in range(5, 21)]
    totals = {k: sum(r[k] for r in rows) for k in ("scalar", "bank_per_byte", "reserved", "adjacent_actor_phases")}
    result = {"protocol": "contact-encoding-v1", "rows": rows, "totals": totals,
              "scope": "All scalar transitions. Ternary transitions per byte with fixed other bytes. "
                       "All vertical tracks and adjacent contacts on sizes 5 through 20."}
    if check:
        historical = read(output)
        require(historical["results"] == result, "different audit")
        sources = historical["source"]["source_sha256"]
        require(provenance(sources)["source_sha256"] == sources, "source audit")
    else:
        write(output, {"results": result, "source": provenance(["experiments/contact_checks.py",
              "axiom/memory/contacts.py", "native/c99/contact.c", "native/c99/loop.c",
              "experiments/contact_native.py", "experiments/loop_native.py", "experiments/loop_checks.py"]),
              "native": host.build if host else None})
    print(totals, "with C99" if host else "Python")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT/"reports/contact-encoding.json")
    p.add_argument("--cc")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.cc:
        native(run, (args.output, args.check), args.cc)
    else:
        run(args.output, args.check)
