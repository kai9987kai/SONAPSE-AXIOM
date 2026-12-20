"""Cross-check the terminal annotation bound and the real acquisition code."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from subprocess import check_output
import sys
from time import perf_counter

from axiom.compiler.annotation import annotate, expected_cost, expected_labels
from axiom.compiler.probes import catalogue
from axiom.runtime import ROOT
from experiments.evidence import provenance, read, write
from scripts.check_rate import table

CHECKER = "scripts/check_rate.py"


def exhaustive(n, budget=None):
    """Independently generate every label stream, then run the actual callback."""
    total = 0
    hist = {}
    lookup = {(a,b,7): table(a,b,7) for a,b in ((3,6),(2,6))}
    for truth in product(range(4),repeat=n):
        def oracle(i,j,triple):
            return lookup[triple][truth[i]][truth[j]]

        t = annotate(n,oracle,budget=budget)
        if any(x != -1 and x != y for x,y in zip(t.labels,truth)) or len(t.labels)!=n:
            raise ArithmeticError("false label")
        if budget is None and t.labels != truth:
            raise ArithmeticError("omitted an item")
        if budget is not None and len(t.questions) != budget:
            raise ArithmeticError("unexpected reply count")
        score = t.recovered if budget is not None else len(t.questions)
        hist[str(score)] = hist.get(str(score),0)+1
        total += score
    mean = Fraction(total,4**n)
    target = expected_cost(n) if budget is None else expected_labels(budget)
    if mean != target:
        raise ArithmeticError("expectation mismatch")
    return {"items":n,"budget":budget,"worlds":4**n,"histogram":hist,"mean":str(mean)}


def run(output,check=False):
    start = perf_counter()
    independent = json.loads(check_output([sys.executable,"-I","-S",str(ROOT/CHECKER)]))
    cat = catalogue()
    for q,row in zip(cat.operands,cat.answers):
        if row.reshape(4,4).tolist() != [list(r) for r in table(*map(int,q))]:
            raise ArithmeticError("independent compiler table mismatch")
    full = [exhaustive(n) for n in range(1,9)]
    fixed = [exhaustive(2*b,b) for b in range(1,5)]
    report = {"protocol":"terminal-rate-v1", "integer_checks":independent,
              "compiler_cases":int(cat.answers.size),"completion":full,"hard_budget":fixed,
              "transcripts":sum(x["worlds"] for x in full+fixed)}
    path = output/"certificate.json"
    if check:
        if read(path) != report:
            raise ValueError("rate certificate mismatch")
    else:
        output.mkdir(parents=True,exist_ok=False)
        write(path,report)
        write(output/"runtime.json",{"seconds":perf_counter()-start, "source":provenance([
            CHECKER,"axiom/compiler/__init__.py","axiom/compiler/annotation.py","axiom/compiler/probes.py",
            "experiments/rate.py","experiments/evidence.py","research/ANNOTATION_RATE.md"])})
    print(report["compiler_cases"],"circuit outputs and",report["transcripts"],"transcripts verified")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    run(args.output,args.check)
