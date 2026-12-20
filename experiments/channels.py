"""Exhaust the AXR1 stream encoder, inverse transcript and exact reply counts."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from axiom.compiler.annotation import expected_labels
from axiom.compiler.replies import collect, encode, decode, expected_replies
from axiom.runtime import ROOT
from experiments.evidence import read, write, provenance
from scripts.check_channels import table


def trial(width,n,budget):
    m = 1<<width
    questions = [(1,2,3)]
    if width==3:
        questions.extend([(3,6,7),(2,6,7)])
    elif width>=4:
        questions.append((4,m-3,m-1))
    lookup = {q:table(width,q) for q in questions}
    total,known,codes = 0,0,set()
    for x in product(range(4),repeat=n):
        def oracle(i,j,q,w):
            if w!=width:
                raise ValueError("incorrect precision")
            return lookup[q][x[i]][x[j]]
        if budget is None:
            blob,t = encode(n,width,oracle)
            if (len(blob)!=8+(n+3)//4 or decode(blob)!=t or t.transcript.labels!=x
                    or blob in codes or t.coded_bits!=2*n):
                raise ArithmeticError("AXR1 is not lossless")
            codes.add(blob)
        else:
            t = collect(n,width,oracle,budget=budget)
            if any(v not in (-1,y) for v,y in zip(t.transcript.labels,x)) or len(t.lengths)!=budget:
                raise ArithmeticError("budget or partial label mismatch")
        total += len(t.lengths)
        known += t.transcript.recovered
    mean = Fraction(total,4**n)
    recovered = Fraction(known,4**n)
    if budget is None:
        if mean!=expected_replies(n,width) or len(codes)!=4**n:
            raise ArithmeticError("completion mean")
    elif recovered!=(expected_labels(budget) if width==3 else Fraction(7*budget,4)):
        raise ArithmeticError("budget mean")
    return {"width":width,"n":n,"budget":budget,"worlds":4**n,"replies":str(mean),"labels":str(recovered)}


def benchmark():
    """Warm Python calls, including simulated answers. Same 1,024-label source."""
    labels = np.random.default_rng(13521).integers(4,size=1024,dtype="u1")
    def sample(fn):
        result = fn()
        elapsed = []
        for _ in range(7):
            start = perf_counter()
            for _ in range(10):
                fn()
            elapsed.append((perf_counter()-start)*1e5)
        return result,{"median_us":float(np.median(elapsed)),"samples_us":elapsed}

    def direct():
        return bytes((labels[::4]<<6)|(labels[1::4]<<4)|(labels[2::4]<<2)|labels[3::4])

    packed,direct_time = sample(direct)
    data = {"n":len(labels),"seed":13521,"direct":{"bytes":len(packed),"encode":direct_time}}
    for w in (2,3,4):
        def oracle(i,j,q,width):
            return table(width,q)[labels[i]][labels[j]]
        (blob,t),send_time = sample(lambda:encode(len(labels),w,oracle))
        out,receive_time = sample(lambda:decode(blob))
        if t!=out or out.transcript.labels!=tuple(labels):
            raise ArithmeticError("incorrect benchmark")
        data[str(w)] = {"interactions":len(t.lengths),"raw_reply_bits":t.fixed_bits,
             "payload_bits":t.coded_bits,"packet_bytes":len(blob),"encode":send_time,"decode":receive_time}
    return data


def run(output,check=False):
    start = perf_counter()
    premise = json.loads(subprocess.check_output([sys.executable,"-I","-S",str(ROOT/"scripts/check_channels.py")]))
    complete = [trial(w,n,None) for w in range(2,17) for n in range(1,9 if w<=4 else 5)]
    partial = [trial(w,b*2,b) for w in (3,4) for b in range(1,5)]
    report = {"protocol":"axiom-reply-channel-v1","premises":premise,"completion":complete,
              "hard_budget":partial,"transcripts":sum(x["worlds"] for x in complete+partial)}
    if check:
        if read(output/"certificate.json")!=report:
            raise ValueError("channel certificate changed")
    else:
        output.mkdir(parents=True,exist_ok=False)
        write(output/"certificate.json",report)
        write(output/"runtime.json",{"benchmark":benchmark(),"seconds":perf_counter()-start,
              "source":provenance(["experiments/channels.py","experiments/evidence.py","scripts/check_channels.py",
                "axiom/compiler/annotation.py","axiom/compiler/replies.py","axiom/compiler/probes.py",
                "axiom/compiler/__init__.py","research/REPLY_CHANNEL.md"])})
    print(report["transcripts"],"finite transcript checks passed")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    run(args.output,args.check)
