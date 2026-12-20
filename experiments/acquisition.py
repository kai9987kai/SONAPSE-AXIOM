"""Prospective conditional acquisition on unseen programs with real held-out sensor features."""
import argparse
from pathlib import Path
from time import perf_counter, perf_counter_ns
from hashlib import sha256

import numpy as np

from axiom.router.acquisition import (compile_scores, optimal, hindsight, acquire, POLICIES, GUARD)
from axiom.router.alignment import combine, answers, mass
from axiom.runtime import ROOT
from axiom.quantisation import glyph
from datasets.handwriting import population
from experiments.alignment import fixture
from experiments.binding import inputs, world_table, save, OPTICAL, CONFIG as BINDING
from experiments.glyph_native import archived_model
from experiments.evidence import read, write, stats, contrast, provenance, space
from scripts.check_acquisition import check as witnesses

CONFIG = ROOT/"configs/acquisition.json"
SOURCES = ["research/ACQUISITION_PROTOCOL.md", "configs/acquisition.json", "configs/binding.json",
    "axiom/router/acquisition.py", "axiom/router/alignment.py", "axiom/learning/glyph.py",
    "axiom/quantisation/glyph.py", "experiments/binding.py", "experiments/alignment.py",
    "experiments/evidence.py", "experiments/acquisition.py", "scripts/check_acquisition.py"]
COLUMNS = ("full", "speech", "threshold", "hindsight", *POLICIES)
IDEAL = ("optimal_discrete", "fixed", "information")


def forward(voice, visual, table):
    return answers(combine(voice, .99*visual+.0025)[0]["mixture"], table)


def measure(cfg, model, a, image, table, target):
    """Live recognition. Both strategies receive the same prepared speech and program table."""
    times = {k: [] for k in ("full", *POLICIES)}
    n = len(a)

    def read_image(indices, j):
        return model.probabilities(image[indices, j])

    for iteration in range(cfg["timing_repeats"]):
        for idx in (np.arange(len(times))+iteration) % len(times):
            k = list(times)[idx]
            start = perf_counter_ns()
            if k == "full":
                b = model.probabilities(image.reshape(-1,64)).reshape(n,4,4)
                action = forward(a,b,table).argmax(1)
            else:
                action = acquire(a, table, read_image, k).actions
            times[k].append((perf_counter_ns()-start)/1000/n)
            if not np.array_equal(action,target):
                raise ArithmeticError("live classification mismatch")
    return {k: {"samples_us": v, "median_us": float(np.median(v))} for k,v in times.items()}


def check_reads(scores, a, b, table, ref, lower, method):
    reads = np.zeros((len(a),4), dtype="i1")

    def observe(indices, j):
        if reads[indices,j].any() or len(np.unique(indices)) != len(indices):
            raise ArithmeticError("duplicate optical reads")
        reads[indices,j] = np.count_nonzero(reads[indices], axis=1)+1
        return b[indices,j]

    result = acquire(a, table, observe, method, precompiled=scores)
    for j in range(4):
        ids = np.flatnonzero(result.reads > j)
        if (reads[ids,result.route[ids,j]] != j+1).any():
            raise ArithmeticError("undeclared optical read")
    if (not np.array_equal(ref, result.actions) or (lower > result.reads).any()
            or not np.array_equal(result.reads, (reads>0).sum(1))
            or (result.minimum_gap[result.reads<4] <= GUARD).any()):
        raise ArithmeticError("acquisition check failed")
    return result


def run_one(cfg, a, visual, model, cases, images, table, *, timed):
    n = len(a)
    scores = compile_scores(a, table)
    if not np.allclose(scores.sum((1,2,3,4,5)),1024,rtol=0,atol=1e-9):
        raise ArithmeticError("wrong likelihood normalisation")
    tree = optimal(scores, controls=True)
    ideal = np.stack([tree.expected, tree.fixed, tree.information])
    if (ideal[0] > np.minimum(ideal[1],ideal[2])+1e-10).any():
        raise ArithmeticError("discrete recurrence exceeded a feasible policy")
    voice = answers(mass(a), table)
    all_rows, times = [], {}
    for i, name in enumerate(cfg["regimes"]):
        rows = cases[name if i else "visual_ids"]
        b = visual[rows]
        ref = forward(a,b,table).argmax(1)
        lower = hindsight(scores,b)
        plans = [check_reads(scores,a,b,table,ref,lower,k) for k in POLICIES]
        skip = voice.max(1) >= .99
        baseline = voice.argmax(1)
        actions = np.stack([ref, baseline, np.where(skip,baseline,ref), ref,
                            *[p.actions for p in plans]]).astype("u1")
        reads = np.stack([np.full(n,4),np.zeros(n),4*(~skip),lower,
                          *[p.reads for p in plans]]).astype("u1")
        all_rows.append({"actions": actions, "reads": reads, "order": np.stack([p.route for p in plans]),
                         "lead": np.stack([p.minimum_gap for p in plans]),
                         "fallback": np.stack([p.fallback for p in plans])})
        if timed:
            times[name] = measure(cfg, model, a, images[rows], table, ref)
    return {"ideal": ideal, **{k: np.stack([row[k] for row in all_rows]) for k in all_rows[0]}}, times


def summarize(cfg, arrays):
    truth = arrays["truth"][None,None,None,:]
    acc = (arrays["actions"] == truth).mean(-1)
    changes = (arrays["actions"] != arrays["actions"][:,:,:1]).astype(int)
    avg = arrays["reads"].mean(-1)
    rows = {}
    primary = COLUMNS.index(cfg["primary"])
    for i, name in enumerate([*cfg["regimes"], "average"]):
        use = slice(i,i+1) if i<4 else slice(None)
        rates, accuracy = avg[:,use].mean(1), acc[:,use].mean(1)
        summary = {}
        for j, key in enumerate(COLUMNS):
            counts = arrays["reads"][:,use,j].reshape(-1)
            summary[key] = {"accuracy": stats(accuracy[:,j]), "reads": stats(rates[:,j]),
                            "read_histogram": np.bincount(counts,minlength=5).tolist(),
                            "disagreements": int(changes[:,use,j].sum()),
                            "individual_reads": rates[:,j].tolist(),
                            "individual_accuracy": accuracy[:,j].tolist()}
        rows[name] = {"summary": summary,
            "reads_saved": {k: contrast(rates[:,j],rates[:,primary]) for j,k in enumerate(COLUMNS)
                            if k not in (cfg["primary"], "speech")},
            "excess_vs_hindsight": contrast(rates[:,primary],rates[:,COLUMNS.index("hindsight")])}
    primary_row = rows["average"]
    return {"regimes":rows, "all_fallbacks":int(arrays["fallback"].sum()),
            "ideal_expected":{k:stats(arrays["ideal"][:,i].mean(1)) for i,k in enumerate(IDEAL)},
            "primary": primary_row["reads_saved"]["full"]["ci95"][0]>1 and not changes[:,:,4:].any(),
            "ordering": all(primary_row["reads_saved"][k]["ci95"][0] > 0 for k in ("fixed","information"))}


def run(output, check=False):
    started = perf_counter()
    cfg, base = read(CONFIG),read(BINDING)
    if (tuple(cfg["policies"]) != POLICIES or cfg["guard"] != GUARD or cfg["prior"] != [.25]*4
            or cfg["smoothing"] != base["smoothing"] or cfg["smoothing"] != .01):
        raise ValueError("unsupported configuration")
    if not check:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    report = {"config": cfg, "columns": list(COLUMNS), "discrete_columns": list(IDEAL),
              "arithmetic": witnesses(), "groups": {}, "vertex_buffer_bytes_per_case": 256*8*8}
    timings = {}
    for first in (0,6):
        abc = list(range(first, first+4))
        key = "".join(map(str,abc))
        labels, bank, population_meta = inputs(base, first)
        cases = fixture(cfg,labels,first)
        images = population(abc, train=False)[0]
        table = world_table(cases["x"], cfg["layout"])
        all_seeds = []
        for index,(voice, expected) in enumerate(bank):
            seed = population_meta["seeds"][index]
            spec = {"alphabet":abc, **base["optical"]}
            raw = glyph.encode(archived_model(OPTICAL/f"seed-{seed}",spec),spec["bits"])
            model = glyph.decode(raw)
            visual = model.probabilities(images)
            if (sha256(raw).hexdigest()!=population_meta["models"][index]["visual"]
                    or not np.array_equal(.99*visual+.0025,expected)):
                raise ValueError("incorrect image batch")
            a = voice[cases["voice_ids"]]
            data, times = run_one(cfg, a, visual, model, cases, images, table, timed=not check and index==0)
            all_seeds.append(data)
            if index==0:
                timings[key] = times
            print(key,seed,np.round(data["reads"].mean((0,2)),3),flush=True)
        arrays = {**cases, **{k:np.stack([row[k] for row in all_seeds]) for k in all_seeds[0]}}
        report["groups"][key] = {**summarize(cfg,arrays), "population":population_meta,
                                  "archive_sha256":save(output/(key+".npz"),arrays,check)}
    for gate in ("primary","ordering"):
        report[gate+"_gate"] = all(g[gate] for g in report["groups"].values())
    if check:
        if read(output/"receipt.json") != report:
            raise ArithmeticError("acquisition evidence mismatch")
    else:
        write(output/"receipt.json",report)
        write(output/"runtime.json",{"source":provenance(SOURCES),"seconds":perf_counter()-started,
            "timings":timings,"boundary":"Seed 211. Prepared speech and answer map, batch 256. "
            "Includes live NumPy optical inference, all routing, planning and decision operations."})
    print("read saving gate", report["primary_gate"], "ordering gate", report["ordering_gate"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path,required=True)
    p.add_argument("--check",action="store_true")
    run(**vars(p.parse_args()))
