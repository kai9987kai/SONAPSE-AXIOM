"""Mixed-precision control and lossless wrapping of paired sensor classifiers."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.quantisation import glyph, joint
from axiom.router.alignment import combine, answers
from axiom.runtime import ROOT
from axiom.runtime.sensors import pair, KEYS
from datasets.handwriting import population
from experiments.binding import OPTICAL, SPEECH, CONFIG, save, score, summarize
from experiments.glyph_native import archived_model
from experiments.speech import trial_file, chosen
from experiments.evidence import read, write, space, provenance
from datasets.utterances import corpus

ALIGNED = ROOT/"reports/alignment-v1"
SOURCES = ["research/JOINT_PROTOCOL.md","experiments/joint.py","axiom/quantisation/joint.py",
    "axiom/quantisation/glyph.py","axiom/quantisation/speech.py","axiom/runtime/sensors.py",
    "axiom/router/alignment.py","experiments/glyph_native.py","experiments/evidence.py",
    "experiments/binding.py","experiments/speech.py","reports/alignment-v1/receipt.json"]
PRECISIONS = (8,4,2)
METHODS = ("INT8","INT4","INT2")


def packages(key, seed, spec, scfg):
    abc = list(map(int,key))
    with np.load(trial_file(SPEECH,abc[0],seed),allow_pickle=False) as archive:
        raw,_ = chosen(archive,scfg)
    visual = archived_model(OPTICAL/f"seed-{seed}",{"alphabet":abc,**spec})
    return [joint.encode(raw,glyph.encode(visual,bits)) for bits in PRECISIONS]


def run(output,check=False,export_root=None):
    start = perf_counter()
    if not check:
        space(ROOT)
        output.mkdir(parents=True,exist_ok=False)
    base = read(ALIGNED/"receipt.json")
    cfg = read(CONFIG)
    scfg = read(SPEECH/"receipt.json")["config"]
    if base["config"]["layout"]!=list(joint.LAYOUT) or cfg["smoothing"]!=.01:
        raise ValueError("unsupported comparison")
    report = {"protocol":"axiom-joint-v1","methods":list(METHODS),"groups":{},
              "description":"AXS1 INT8 held fixed, quantise optical weights from FP32"}
    for key in KEYS:
        first = int(key[0])
        images,_,_ = population(list(map(int,key)),train=False)
        features,_,_ = corpus(first,False)
        group = base["groups"][key]
        path = ALIGNED/(key+".npz")
        if hash_file(path)!=group["archive_sha256"]:
            raise ValueError("unverified study input")
        with np.load(path,allow_pickle=False) as archive:
            data = dict(archive)
        table = joint.program_table(data["x"])
        regimes = base["config"]["regimes"]
        records,details = [],[]
        for i, model in enumerate(group["population"]["models"]):
            seed = model["seed"]
            binaries = packages(key,seed,cfg["optical"],scfg)
            a,b = joint.sections(binaries[0])
            if (sha256(a).hexdigest()!=model["voice"] or sha256(b).hexdigest()!=model["visual"]
                    or len(binaries[0])!=4992):
                raise ArithmeticError("INT8 pair not recovered byte for byte")
            if not i:
                if seed!=211 or (a,b)!=pair(key):
                    raise ValueError("unrecognised example")
                if export_root:
                    folder = export_root/("AXIOM-SENSORS-"+key)
                    if not check:
                        folder.mkdir(parents=True,exist_ok=False)
                        (folder/"model.axj").write_bytes(binaries[0])
                    if joint.inspect(folder)["sha256"]!=sha256(binaries[0]).hexdigest():
                        raise ValueError("incorrect deployment")
            details.append({"seed":seed,"sha256":[sha256(raw).hexdigest() for raw in binaries]})
            models = [joint.decode(raw) for raw in binaries]
            voice = (.99*models[0].speech_model.probabilities(features)+.0025)[data["voice_ids"]]
            visual = [.99*m.visual_model.probabilities(images)+.0025 for m in models]
            results = []
            for j, regime in enumerate(regimes):
                ids = data[regime if j else "visual_ids"]
                scores = [answers(combine(voice,v[ids])[0]["mixture"],table) for v in visual]
                metrics,y = score(scores,data["truth"])
                expected = data["predictions"][i,j,base["methods"].index("mixture")]
                if not np.array_equal(y[0],expected):
                    raise ArithmeticError("joint INT8 reference changed")
                results.append((metrics,y))
            records.append([np.stack(t) for t in zip(*results)])
        metrics, predictions = [np.stack(t) for t in zip(*records)]
        summary = {}
        for j,name in enumerate(regimes+["average"]):
            values = metrics[:,j] if j<len(regimes) else metrics.mean(1)
            summary[name] = summarize(METHODS,values,[(k,"INT8") for k in METHODS[1:]])
        changes = (predictions!=predictions[:,:,:1]).sum((0,1,3)).tolist()
        report["groups"][key] = {"models":details,"archive_sha256":save(output/(key+".npz"),
            {"scores":metrics,"choices":predictions},check),"regimes":summary,
            "asset_bytes":list(map(len,binaries)),"disagreements":changes,
            "per_precision":int(predictions[:,:,0].size)}
        print(key,changes,{n:t["accuracy"]["mean"] for n,t in summary["average"]["summary"].items()},flush=True)
    if check:
        if read(output/"receipt.json")!=report:
            raise ArithmeticError("joint replay mismatch")
    else:
        write(output/"receipt.json",report)
        write(output/"runtime.json",{"source":provenance(SOURCES),"seconds":perf_counter()-start})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--export-root",type=Path)
    parser.add_argument("--check",action="store_true")
    run(**vars(parser.parse_args()))
