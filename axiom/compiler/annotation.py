"""Zero-error recovery of independent four-way labels from terminal-answer queries.

Only an (index, index, operand triple) callback can reveal information. Unknown
labels at a hard budget boundary are marked -1, never filled with guesses.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from axiom.compiler.probes import catalogue

START = (3, 6, 7)
FINISH = (2, 6, 7)


@dataclass(frozen=True)
class Transcript:
    labels: tuple[int, ...]
    questions: tuple[tuple[int, int, int, int, int, int], ...]

    @property
    def recovered(self):
        return sum(v >= 0 for v in self.labels)


@lru_cache(maxsize=1)
def codebook():
    """Compile the two reply tables from the threshold graphs and find the useful coordinate."""
    cat = catalogue()
    first, second = [cat.answers[cat.index(q)].reshape(4,4).tolist() for q in (START, FINISH)]
    pairs = [(i,j) for i in range(4) for j in range(4)]
    repeat = {first[k][k]: k for k in range(4)}
    single, extend, tail = {}, {}, {}
    for y in range(8):
        cell = [p for p in pairs if first[p[0]][p[1]] == y]
        if len(cell) == 1:
            single[y] = cell[0]
        elif len(cell) == 2:
            for axis in (0, 1):
                resolve = {second[z][p[axis]]: (*p,z) for z in range(4) for p in cell}
                if len(resolve) == 8:
                    extend[y] = (axis, resolve)
                    break
        elif y != 7 or cell != [(k,3) for k in range(4)]:
            raise ArithmeticError("unexpected four-way reply")
        pair = [p for p in pairs if second[p[0]][p[1]] == y]
        resolve = {first[j][i]: (i,j) for i,j in pair}
        if len(resolve) != len(pair):
            raise ArithmeticError("terminal two-label table is ambiguous")
        tail[y] = resolve
    if (len(repeat), len(single), len(extend), sum(len(t)==1 for t in tail.values())) != (4,2,5,4):
        raise ArithmeticError("unexpected rate certificate")
    return repeat, single, extend, tail


def annotate(count, oracle, *, budget=None, strategy="adaptive"):
    """Use at most budget replies, or collect every label if budget is omitted.

    Oracle signature: oracle(left_id, right_id, triple) -> int in 0..7.
    For fixed-budget asymptotic results provide at least 2*budget items.
    """
    if (type(count) is not int or not 1 <= count <= 65536
            or (budget is not None and (type(budget) is not int or not 0 <= budget <= 65536))
            or strategy not in ("adaptive", "one_per_answer", "paired", "skip")):
        raise ValueError("invalid acquisition limits")
    limit = count if budget is None else budget
    repeat, single, extend, tail = codebook()
    labels, queries = [-1]*count, []

    def ask(i,j,q):
        y = oracle(i, j, q)
        if type(y) is not int or not 0 <= y <= 7:
            raise ValueError("expected a three-bit terminal reply")
        queries.append((i,j,*q,y))
        return y

    # A four-way answer preserves the first unknown and reveals the second.
    # Holding one index avoids copying or storing an unbounded queue of images.
    retained = None
    cursor = 0
    while (cursor < count or retained is not None) and len(queries) < limit:
        if retained is None:
            i = cursor
            cursor += 1
        else:
            i, retained = retained, None
        if cursor == count or strategy == "one_per_answer" or len(queries)+1 == limit:
            y = ask(i,i,START)
            if y not in repeat:
                raise ValueError("inconsistent repeated-label answer")
            labels[i] = repeat[y]
            continue
        j = cursor
        cursor += 1
        if cursor == count or strategy in ("paired","skip"):
            possible = tail[ask(i,j,FINISH)]
            if len(possible) == 1 and strategy != "paired":
                labels[i], labels[j] = next(iter(possible.values()))
            else:
                y = ask(j,i,START)
                if y not in possible:
                    raise ValueError("inconsistent terminal reply")
                labels[i], labels[j] = possible[y]
            continue
        y = ask(i,j,START)
        if y in single:
            labels[i], labels[j] = single[y]
        elif y == 7:
            labels[j] = 3
            retained = i
        else:
            axis, resolve = extend[y]
            k = cursor
            cursor += 1
            labels[i], labels[j], labels[k] = resolve[ask(k, (i,j)[axis], FINISH)]
    return Transcript(tuple(labels), tuple(queries))


def expected_cost(n):
    """Expected questions for exact recovery of all n iid uniform labels."""
    if type(n) is not int or not 0 <= n <= 4096:
        raise ValueError("expected n in 0..4096")
    a,b,c = Fraction(0), Fraction(1), Fraction(7,4)
    if n < 3:
        return (a,b,c)[n]
    for _ in range(3,n+1):
        a,b,c = b,c,(13+2*c+b+5*a)/8
    return c


def expected_labels(b):
    """Expected exact count with b replies and at least 2b opaque iid items."""
    if type(b) is not int or not 0 <= b <= 4096:
        raise ValueError("expected budget in 0..4096")
    return Fraction(19*b,13) - Fraction(48,169)*(1-Fraction(-5,8)**b)
