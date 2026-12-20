"""AXR1. Lossless, public coding of adaptive arithmetic replies.

The terminal oracle never receives or returns a symbol label. All coding
decisions are functions of the question and the public transcript so far.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import struct
import numpy as np
from axiom.compiler.annotation import START, FINISH, Transcript, codebook
from axiom.compiler.probes import circuit_answers

MAGIC = b"AXR1"
HEADER = struct.Struct("<4sBBH")
CAP = 4096
DIAGONAL = (1,2,3)


def _settings(n,width):
    if (type(width) is not int or not 2<=width<=16 or type(n) is not int or not 1<=n<=CAP):
        raise ValueError("expected 1..4096 items and a width in 2..16")


def _codes(values):
    """Build a canonical prefix assignment for a dyadic reply partition."""
    count = Counter(values)
    n = len(values)
    if not n or n & (n-1) or any(v & (v-1) or v==n for v in count.values()):
        raise ValueError("need a nontrivial dyadic partition")
    answer, code, previous = [],0,0
    for r,size in sorted(count.items(),key=lambda item:(-item[1],item[0])):
        width = n.bit_length()-size.bit_length()
        code <<= width-previous
        answer.append((int(r),code,width))
        code,previous = code+1,width
    if code!=1<<previous:
        raise ArithmeticError("incomplete code")
    return tuple(answer)


def _table(q,width):
    return tuple(map(int,circuit_answers(np.asarray([q]),width)[0]))


@lru_cache(maxsize=15)
def _plan(width):
    diag = _table(DIAGONAL,width)[::5]
    if len(set(diag))!=4:
        raise ArithmeticError("ambiguous single item")
    if width==2:
        return diag,_codes(diag),None,None,{}
    q = START if width==3 else (4,(1<<width)-3,(1<<width)-1)
    pair = _table(q,width)
    lookup = {}
    for idx,y in enumerate(pair):
        lookup.setdefault(y,[]).append(divmod(idx,4))
    if lookup[(1<<width)-1]!=[(a,3) for a in range(4)]:
        raise ArithmeticError("bad carry cell")
    if width>=4 and len(lookup)!=13:
        raise ArithmeticError("incorrect wide projection")
    return diag,_codes(diag),q,_codes(pair),lookup


@dataclass(frozen=True)
class Exchange:
    width: int
    transcript: Transcript
    lengths: tuple[int,...]

    @property
    def fixed_bits(self):
        return self.width*len(self.lengths)

    @property
    def coded_bits(self):
        return sum(self.lengths)


def _exchange(n,width,reply,budget=None):
    _settings(n,width)
    if budget is not None and (type(budget) is not int or not 0<=budget<=CAP):
        raise ValueError("invalid budget")
    diag,one,triple,two,pairs = _plan(width)
    limit = budget if budget is not None else n
    logs, lengths, labels = [],[],[-1]*n

    def ask(i,j,q,book):
        value = reply(i,j,q,width,book)
        if type(value) is not int:
            raise ValueError("expected a terminal answer")
        for y,_,bits in book:
            if y==value:
                lengths.append(bits)
                logs.append((i,j,*q,y))
                return y
        raise ValueError("impossible reply")

    i = 0
    retained = None
    while (i<n or retained is not None) and len(logs)<limit:
        if retained is None:
            left = i
            i += 1
        else:
            left,retained = retained,None
        if width==2 or i==n or (width==3 and len(logs)+1==limit):
            y = ask(left,left,DIAGONAL,one)
            labels[left] = diag.index(y)
            continue
        right = i
        i += 1
        y = ask(left,right,triple,two)
        cell = pairs[y]
        if len(cell)==1:
            labels[left],labels[right] = cell[0]
        elif y==(1<<width)-1:
            labels[right] = 3
            retained = left
        else:
            axis,resolve = codebook()[2][y]
            pivot = (left,right)[axis]
            if i==n:
                # One bit separates the two remaining pairs via a diagonal query.
                options = {diag[p[axis]]:p for p in cell}
                z = ask(pivot,pivot,DIAGONAL,_codes(tuple(options)))
                labels[left],labels[right] = options[z]
            else:
                z = ask(i,pivot,FINISH,_codes(tuple(range(8))))
                labels[left],labels[right],labels[i] = resolve[z]
                i += 1
    transcript = Transcript(tuple(labels),tuple(logs))
    result = Exchange(width,transcript,tuple(lengths))
    if result.coded_bits!=2*transcript.recovered or (budget is None and transcript.recovered!=n):
        raise ArithmeticError("inconsistent exchange")
    return result


def collect(n,width,oracle,*,budget=None):
    """Counted exchange. The callback signature is oracle(i,j,triple,width)."""
    return _exchange(n,width,lambda i,j,q,w,book: oracle(i,j,q,w),budget)


def encode(n,width,oracle):
    """Return identical public questions and a framed stream with exactly 2*n payload bits."""
    _settings(n,width)
    data = bytearray((2*n+7)//8)
    cursor = 0

    def send(i,j,q,w,book):
        nonlocal cursor
        value = oracle(i,j,q,w)
        if type(value) is not int:
            raise ValueError("invalid reply type")
        for y,code,bits in book:
            if value==y:
                for k in reversed(range(bits)):
                    data[cursor//8] |= ((code>>k)&1)<<(7-cursor%8)
                    cursor += 1
                break
        return value

    trace = _exchange(n,width,send)
    return HEADER.pack(MAGIC,1,width,n)+bytes(data), trace


def decode(raw):
    """Reconstruct every question, reply and label using only AXR1 bytes."""
    if type(raw) is not bytes or len(raw)<HEADER.size:
        raise ValueError("expected a byte string with an AXR1 header")
    magic,version,width,n = HEADER.unpack_from(raw)
    _settings(n,width)
    if (magic!=MAGIC or version!=1 or len(raw)!=HEADER.size+(n+3)//4
            or raw[-1] & ((1<<((-2*n)%8))-1)):
        raise ValueError("wrong version, length or padding")
    cursor = 0

    def receive(i,j,q,w,book):
        nonlocal cursor
        code = 0
        for bits in range(1,5):
            if cursor>=2*n:
                raise ValueError("incomplete reply")
            code = code*2+((raw[HEADER.size+cursor//8]>>(7-cursor%8))&1)
            cursor += 1
            for y,v,L in book:
                if bits==L and code==v:
                    return y
        raise ValueError("invalid prefix")

    trace = _exchange(n,width,receive)
    if cursor!=2*n:
        raise ValueError("unconsumed replies")
    return trace


def expected_replies(n,width):
    """Exact mean cost of full AXR1 collection under independent uniform labels."""
    _settings(n,width)
    if width==2:
        return Fraction(n)
    if width==3:
        a,b,c = Fraction(0),Fraction(1),Fraction(15,8)
        if n<3:
            return (a,b,c)[n]
        for _ in range(3,n+1):
            a,b,c = b,c,(13+2*c+b+5*a)/8
        return c
    return Fraction(4*n,7)+Fraction(12,49)*(1-Fraction(-3,4)**n)
