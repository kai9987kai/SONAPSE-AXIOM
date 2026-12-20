"""External Semeion and PenDigits transfer using only frozen AXG1 checkpoints."""
import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.marginal import execute_distribution, execute_top1
from axiom.compiler.probes import compatible
from axiom.learning.geometry import (SQUARE, CENTRE, Adapter, calibrate, model_average, supervised,
                                     unlabeled, views, VIEWS)
from axiom.learning.glyph import centroids, centroid_logits, softmax
from axiom.quantisation.glyph import decode, encode
from axiom.router.mapping import deployment_posterior
from axiom.runtime import ROOT
from datasets.external import partition
from datasets.handwriting import Examples, digest
from experiments.bit_budget import CAMPAIGN
from experiments.evidence import read, write, provenance, space, stats, contrast
from experiments.glyph_native import archived_model

CONFIG = ROOT/"configs/external.json"
METHODS = ("square", "centred", "unsupervised", "answers", "averaged", "labels",
           "weak_centroid", "label_centroid")
METRICS = ("symbols", "programs", "greedy", "marginal")
SELECTIONS = ("unsupervised", "answers", "labels")


def feedback(cfg, labels):
    """Truthful two-step simulator. Only the returned mask enters the answer selector."""
    x = np.tile(cfg["triple"], (len(labels)//2, 1))
    replies = execute_top1(labels.reshape(-1,2), x)
    return compatible(x[:,None], replies[:,None]), replies


def evaluate(probs, truth, cases, operands, targets):
    y = probs.argmax(axis=1)
    predicted = y[cases]
    hard = execute_top1(predicted, operands)
    marginal = execute_distribution(probs[cases], operands).argmax(axis=1)
    result = np.array([(y == truth).mean(), (predicted == truth[cases]).all(axis=1).mean(),
                       (hard == targets).mean(), (marginal == targets).mean()])
    return result, np.concatenate((y, hard, marginal)).astype("u1")


def bootstrap(x, seed):
    gen = np.random.default_rng(seed)
    means = []
    for _ in range(20):
        ids = gen.integers(len(x), size=(100, len(x)))
        means.extend(x[ids].mean(axis=1))
    return np.quantile(means, [.025,.975]).tolist()


def summarize(measures, predictions, truth, codes, seed):
    # Shape is model, method, metric. The bootstrap unit is the image,
    # after averaging over the entire prespecified model cohort.
    summary, contrasts = {}, {}
    for i, name in enumerate(METHODS):
        summary[name] = {metric: stats(measures[:, i, j]) for j, metric in enumerate(METRICS)}
        if name != "answers":
            contrasts[name] = {metric: contrast(measures[:, 3, j], measures[:, i, j])
                               for j, metric in enumerate(METRICS)}
    correct = predictions[:,:,:len(truth)] == truth[None,None]
    image_difference = correct[:,3].mean(axis=0) - correct[:,1].mean(axis=0)
    interval = bootstrap(image_difference, seed)
    return {"summary": summary, "answers_minus": contrasts,
            "view_counts": {key: np.bincount(codes[:,i], minlength=len(VIEWS)).tolist()
                            for i,key in enumerate(SELECTIONS)},
            "better_equal_worse_images": [int((np.sign(image_difference)==z).sum()) for z in (1,0,-1)],
            "image_interval": interval, "gate": interval[0] > 0 and contrasts["centred"]["symbols"]["ci95"][0] > 0}


def group(cfg, training, source, alphabet, receipt):
    started = perf_counter()
    rasters, labels, meta = partition(source, alphabet, cfg)
    images = views(rasters)
    size = cfg["support_images"]
    truth = labels[size:]
    seed = cfg["seed_offset"]+100*cfg["sources"].index(source)+alphabet[0]
    gen = np.random.default_rng(seed)
    cases = gen.integers(len(truth), size=(cfg["test_programs"],cfg["length"]))
    x = gen.integers(8, size=(len(cases),cfg["length"]+1))
    targets = execute_top1(truth[cases], x)
    meta.update(program_sha256=digest(cases, x, targets), view_sha256=digest(images),
                model_seeds=training["seeds"], program_seed=seed, model_digests=[])
    dataset_time = perf_counter()-started
    scoring = images[:,size:]
    rows = {q: [] for q in cfg["queries"]}
    arrays = {"truth":truth.astype("u1"), "program_images":cases.astype("<u2"),
              "operands":x.astype("u1"), "targets":targets.astype("u1")}
    times = []
    masks, replies = feedback(cfg, labels[:size])
    arrays["replies"] = replies.astype("u1")
    meta["feedback_sha256"] = digest(replies, masks)
    for seed_id in training["seeds"]:
        folder = CAMPAIGN / f"seed-{seed_id}"
        if hash_file(folder/"runs.json") != receipt["files_sha256"][f"seed-{seed_id}/runs.json"]:
            raise ValueError("unregistered model")
        raw = encode(archived_model(folder,{**training["export"], "alphabet": alphabet}), 8)
        model = decode(raw)
        meta["model_digests"].append(digest(np.frombuffer(raw,"u1")))
        t0 = perf_counter()
        support = deployment_posterior(model.probabilities(images[:,:size]), cfg["uniform_mix"])
        support_time = perf_counter()-t0
        timing = {"all_support_probabilities_ms": support_time*1e3}
        for q in cfg["queries"]:
            # Direct-label controls share the same ordered support. No selection
            # procedure receives the scoring tensor or a target from the test set.
            p = support[:,:2*q]
            t0 = perf_counter()
            selected, weights = calibrate(p, masks[:q])
            timing[f"selection_{q}_ms"] = (perf_counter()-t0)*1e3
            code = Adapter.decode(selected.encode())
            unsup = unlabeled(p)
            direct = supervised(p, labels[:2*q])
            centre = images[CENTRE,:2*q].reshape(q,2,64)
            labeled_mask = np.eye(16, dtype=bool)[4*labels[:2*q:2]+labels[1:2*q:2]].reshape(q,4,4)
            weak, labeled = [centroids(Examples(centre, mask)) for mask in (masks[:q], labeled_mask)]
            t0 = perf_counter()
            aligned = code.transform(rasters[size:])
            prediction = model.probabilities(aligned)
            timing[f"single_{q}_us"] = (perf_counter()-t0)*1e6/len(truth)
            if not np.array_equal(aligned, scoring[code.code]):
                raise ValueError("packed adapter does not recover the selected view")
            t0 = perf_counter()
            averaged = model_average(model, scoring, weights)
            timing[f"average_precomputed_{q}_us"] = (perf_counter()-t0)*1e6/len(truth)
            controls = [model.probabilities(scoring[ix]) for ix in (SQUARE,CENTRE,unsup.code)]
            controls += [prediction, averaged, model.probabilities(scoring[direct.code])]
            controls += [softmax(centroid_logits(c, scoring[CENTRE])) for c in (weak,labeled)]
            result = [evaluate(prob, truth, cases, x, targets) for prob in controls]
            rows[q].append((np.stack([r[0] for r in result]), np.stack([r[1] for r in result]),
                            np.array([unsup.code,code.code,direct.code],dtype="u1"),
                            np.frombuffer(selected.encode(),dtype="u1")))
        times.append(timing)
    for q in cfg["queries"]:
        scores, predictions, selections, adapters = (np.stack(t) for t in zip(*rows[q]))
        key = str(q)
        arrays.update({f"metrics_{key}":scores, f"predictions_{key}":predictions,
                       f"selections_{key}":selections, f"adapters_{key}":adapters})
        meta[key] = summarize(scores,predictions,truth,selections,seed+q)
    return meta, arrays, {"prepare_s":dataset_time, "records":times}


def run(output, check=False):
    start = perf_counter()
    cfg, plan, receipt = read(CONFIG), read(CAMPAIGN/"plan.json")["config"], read(CAMPAIGN/"receipt.json")
    if (tuple(product(*(cfg[k] for k in ("widths","heights","slants","offsets")))) != VIEWS
            or plan != read(ROOT/"configs/outcomes.json") or receipt["profile"] != "full"):
        raise ValueError("geometry contract or classifier bank changed")
    if not check:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
    report = {"protocol":cfg["protocol"], "config":cfg, "metrics":list(METRICS), "methods":list(METHODS),
              "views":[list(v) for v in VIEWS], "selection_order":list(SELECTIONS),
              "source_sha256":hash_file(CAMPAIGN/"receipt.json"), "groups":{}}
    times = {}
    for source in cfg["sources"]:
        for abc in plan["alphabets"]:
            key = source+"-"+"".join(map(str,abc))
            summary, arrays, timing = group(cfg, plan, source, abc, receipt)
            times[key] = timing
            path = output/(key+".npz")
            if check:
                with np.load(path, allow_pickle=False) as loaded:
                    if set(loaded.files) != set(arrays) or any(not np.array_equal(loaded[k],a) for k,a in arrays.items()):
                        raise ValueError("external transcript mismatch")
            else:
                np.savez_compressed(path,**arrays)
            summary["archive_sha256"] = hash_file(path)
            report["groups"][key] = summary
            print(key, summary["64"]["gate"], {k: round(v["symbols"]["mean"], 4)
                  for k,v in summary["64"]["summary"].items()},flush=True)
    report["primary_gate"] = all(row["64"]["gate"] for row in report["groups"].values())
    if check:
        if read(output/"receipt.json") != report:
            raise ValueError("external validation summary mismatch")
    else:
        write(output/"receipt.json", report, compact=True)
        write(output/"runtime.json", {"seconds":perf_counter()-start, "timings":times,
              "source":provenance(["configs/external.json", "research/EXTERNAL_PROTOCOL.md",
                                   "datasets/external.py", "datasets/handwriting.py", "axiom/learning/geometry.py",
                                   "axiom/learning/glyph.py", "axiom/compiler/probes.py", "axiom/compiler/marginal.py",
                                   "axiom/quantisation/glyph.py", "experiments/external.py", "experiments/evidence.py",
                                   "experiments/glyph_native.py"])},compact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.output, args.check)
