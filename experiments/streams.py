"""Test familiar retention and behaviour under unannounced recurring sensor shifts."""
import argparse
from pathlib import Path
import numpy as np
from axiom.auditing import hash_file
from axiom.compiler.marginal import execute_top1
from axiom.memory.contexts import SensorBank, labelled
from axiom.quantisation import load as load_axm
from axiom.router.stream import Stream
from axiom.runtime import ROOT
from datasets import CODE, PERM, load
from datasets.handwriting import digest
from experiments.evidence import stats, contrast, read, write, provenance
from experiments.sensors import arrays


def sample(seed, noise, regime):
    rng = np.random.default_rng([seed, 54289])
    # Recreate the two calibrated orientations without revealing them to the router.
    centres = [CODE, .2 * CODE + .8 * CODE[:, PERM]]
    for i in (2, 3):
        gen = np.random.default_rng([813767, seed, i])
        q, r = np.linalg.qr(gen.normal(size=(16, 16)))
        centres.append(CODE @ (q*np.sign(r.diagonal())))
    n = 1024
    if regime == "independent":
        states = rng.integers(4, size=n)
    elif regime == "blocks":
        states = [int(rng.integers(4))]
        for _ in range(1, n):
            states.append(int(rng.integers(4)) if rng.random() < .08 else states[-1])
        states = np.array(states)
    else:
        raise ValueError("invalid stream type")
    ops = rng.integers(4, size=(n, 2))
    values = rng.integers(8, size=(n, 3))
    clean = np.array(centres)[states[:, None], ops]
    observed = clean * rng.uniform(.55, 1.45, clean.shape) + rng.normal(0, noise, clean.shape)
    return observed, values, states, execute_top1(ops, values)


def block(seed, snapshot):
    bank = SensorBank.restore(snapshot)
    model = load_axm(ROOT / f"reports/full/seed-{seed}/axiom-nano/decoder.axm")
    familiar, x, _, answer = arrays(load("composition", 512))
    s, _, y, _ = arrays(load("support", 64, seed))
    means = labelled(s[-32:, 0], y[-32:, 0])
    familiar_predictions = execute_top1((familiar @ means.T).argmax(axis=2), x)
    retention = {"same32_no_source": float((familiar_predictions == answer).mean())}
    for name, decoder in (("bank", None), ("hybrid", model)):
        retention[name] = float((bank.infer(familiar, x, source_decoder=decoder).answers == answer).mean())
    streams = {}
    for regime in ("blocks", "independent"):
        for noise in (.85, 1.5):
            data, values, states, target = sample(seed, noise, regime)
            changes = np.flatnonzero(states[1:] != states[:-1])+1
            rec = {"switches": len(changes), "data_sha256": digest(data, values, states, target)}
            for label, hazard, decoder in (("memoryless", 1.0, None), ("filtered", .05, None),
                                             ("fast", .3, None), ("hybrid", .05, model)):
                # Use the same restored representation for each condition.
                stream = Stream(bank, hazard, decoder)
                answers, weights = stream.run(data, values)
                correct = answers.argmax(1) == target
                rec[label] = {"accuracy": float(correct.mean()), "first_after_switch": float(correct[changes].mean()),
                              "context_accuracy": float((weights.argmax(1)==states).mean()),
                              "prediction_sha256": digest(answers.argmax(1), weights.argmax(1))}
            streams[f"{regime}-{noise}"] = rec
    return {"seed": seed, "familiar": retention, "streams": streams}


def run(output, check=False):
    source = ROOT / "reports/context-bank-v1"
    params = read(source / "receipt.json")
    snap = source / "snapshots.npz"
    if hash_file(snap) != params["snapshots_sha256"]:
        raise ValueError("context snapshots changed")
    with np.load(snap, allow_pickle=False) as weights:
        rows = [block(item["seed"], weights[str(item["seed"])+"-credit"].tobytes())
                for item in params["records"]]
    summary = {"familiar": {key: stats([r["familiar"][key] for r in rows]) for key in rows[0]["familiar"]}}
    for stream in rows[0]["streams"]:
        data = [r["streams"][stream] for r in rows]
        summary[stream] = {m: {k: stats([v[m][k] for v in data])
                               for k in ("accuracy", "context_accuracy", "first_after_switch")}
                           for m in ("memoryless", "filtered", "fast", "hybrid")}
        for k in ("accuracy", "first_after_switch"):
            summary[stream]["difference_"+k] = contrast([v["filtered"][k] for v in data],
                                                       [v["memoryless"][k] for v in data])
    result = {"protocol": "axiom-stream-v1", "source_sha256": hash_file(source / "receipt.json"),
              "summary": summary, "rows": rows, "provenance": provenance([
                  "experiments/streams.py", "axiom/router/stream.py", "axiom/memory/contexts.py"])}
    if check:
        saved = read(output)
        result["provenance"] = saved["provenance"]
        if result != saved:
            raise ValueError("stream replay mismatch")
    else:
        write(output, result)
    print({k:round(v["mean"],5) for k,v in summary["familiar"].items()})
    for k, v in summary.items():
        if k != "familiar":
            print(k, v["memoryless"]["accuracy"]["mean"], v["filtered"]["accuracy"]["mean"],
                  v["difference_first_after_switch"]["mean"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.output, args.check)
