"""Opt-in EXG1 research server, model audit and single-stream replay."""
import argparse
from functools import lru_cache
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from urllib.parse import parse_qs

import numpy as np

from axiom.auditing import hash_file
from axiom.connectome.courier import PERMS
from axiom.quantisation import fixed
from axiom.router import exchange as ex, ranked
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS
from axiom.server import Handler, UI
from datasets.handwriting import population
from datasets.utterances import corpus

STUDY = ROOT/"reports/exg-test-v1"
SCHEDULES = ("drift", "independent")
PAGES = {"/gate": ("gate.html", "text/html"), "/gate.css": ("gate.css", "text/css"),
         "/gate.js": ("gate.js", "text/javascript")}
POLICIES = ("constrained", "rank", "strict155", "free155", "axf", "frame")


def folder(key):
    if key not in KEYS:
        raise ValueError("unknown digit set")
    return ROOT/"exports"/("AXIOM-GATE-"+key)


@lru_cache(maxsize=2)
def archive(key):
    study = json.loads((STUDY/"receipt.json").read_bytes())
    cfg, group = study["config"], study["groups"][key]
    if (cfg["protocol"] != "axiom-exg1-v1" or tuple(cfg["schedule"]) != SCHEDULES
            or cfg["length"] != 128 or cfg["test_streams"] != 160):
        raise ValueError("incorrect test configuration")
    path = STUDY/(key+".npz")
    if hash_file(path) != group["archive_sha256"]:
        raise ValueError("test archive differs")
    with np.load(path, allow_pickle=False) as source:
        data = {k: source[k] for k in ("truth", "missing", "voice_ids", "visual_ids", "links", "mirror", "returns")}
        for k in ("orders", "constrained", "ranks", "thin", "full"):
            data[k] = source[k][0].copy()
    for arr in data.values():
        arr.flags.writeable = False
    return group, data, study["methods"]


def before(after, start):
    initial = np.full_like(after, start)
    initial[1:] = after[:-1]
    return initial


def live(model, program, voice, images, missing):
    # Only the two observed voices, camera rows and erasure mask enter this function.
    a = np.ones((len(images), 4, 4), dtype="<u2")
    a[~missing] = fixed.classify(model.speech_model, voice)
    b = fixed.classify(model.visual_model, images.reshape(-1, 64)).reshape(a.shape)
    likelihood = fixed.likelihood(a, b)[None]
    learned, ranks = ranked.stream(program, likelihood)
    fixed_level = ex.stream(likelihood)[0][0]
    original = fixed.memory(likelihood)[0]
    incoming = before(learned[0], ex.RESET)
    fixed_in = before(fixed_level, ex.RESET)
    words = ex.components(a, b)
    choice = ex.decisions(words, ex.SUPPORT[incoming])
    universal = ex.decisions(words, before(original, fixed.RESET))
    def policy(states):
        return np.where(ex.RUN[states] == 4, choice["free"], choice["strict"])
    answers = {"frame": words[2], "axf": universal["free"], "constrained": policy(incoming),
               "rank": policy(fixed_in), "strict155": choice["strict"], "free155": choice["free"]}
    components = {"incoming": incoming, "post": learned[0], "level": ex.RUN[incoming],
                  "nextLevel": ex.RUN[learned[0]], "fixedLevel": ex.RUN[fixed_in], "rank": ranks[0],
                  "support": ex.SUPPORT[incoming], "size": fixed.K[ex.SUPPORT[incoming], 0],
                  "alternate": words[3], "original": original, "fixed": fixed_level}
    return answers, components, a, b, choice


def history(group, schedule, methods):
    block = group["schedules"][schedule]
    results = []
    for name in methods:
        cell = block["rates"]["delivery"][name]
        results.append({"name": name, "mean": cell["models"]["mean"], "seed": cell["deployed_seed"],
                        "conditional": cell.get("conditional_mean")})
    return {"rates": results, "gates": group["gates"], "count": block["decisions"],
            "vsFrame": block["contrasts"]["delivery"]["constrained_minus_frame"]["working_ci95"]}


def trial(key="0123", schedule="drift", stream=1):
    root = folder(key)
    if type(stream) is not int or not 1 <= stream <= 160 or schedule not in SCHEDULES:
        raise ValueError("expected a schedule and a stream in 1..160")
    group, data, methods = archive(key)
    audit = ranked.inspect(root)
    raw, axf = ranked.assets(root)
    deployment = group["models"][0]
    if (deployment["seed"] != 211 or sha256(axf).hexdigest() != deployment["sensor_sha256"]
            or sha256(raw).hexdigest() != deployment["gate_sha256"]["constrained"]):
        raise ValueError("model differs from the archived deployment checkpoint")
    program = ranked.unpack(raw, axf)
    j = SCHEDULES.index(schedule)
    s = slice((stream-1)*128, stream*128)
    missing = data["missing"][s]
    ids = np.take_along_axis(data["visual_ids"][s], np.argsort(PERMS[data["links"][j, s]], axis=1), axis=1)
    images = population(list(map(int, key)), train=False)[0][ids]
    voice = corpus(int(key[0]), False)[0][data["voice_ids"][s][~missing]]
    start = perf_counter_ns()
    answers, c, a, b, choice = live(fixed.decode(axf), program, voice, images, missing)
    elapsed = (perf_counter_ns()-start)/1e6
    for name, x in answers.items():
        if not np.array_equal(x, data["orders"][j, methods.index(name), s]):
            raise ArithmeticError("replay differs from the frozen trace")
    for field, name in (("rank", "ranks"), ("fixed", "thin"), ("original", "full"), ("post", "constrained")):
        if not np.array_equal(c[field], data[name][j, s]):
            raise ArithmeticError("replay differs from the recorded states")
    # Only after inference attach truth, paired truth and delivery annotations.
    rows = []
    for i in range(len(missing)):
        k = s.start+i
        packet = voice[2*i:2*i+2].astype("<f4").tobytes()+images[i].astype("u1").tobytes()+missing[i].tobytes()
        mask = int((~missing[i]) @ (1 << np.arange(4)))
        line = " ".join([str(mask), *(format(x, ".9g") for x in voice[2*i:2*i+2].ravel()),
                         *(str(int(x)) for x in images[i].ravel())])
        rows.append({"index": i+1, "orders": {name: int(v[i]) for name, v in answers.items()},
                     "input": line,
                     "byte": {field: int(v[i]) for field, v in c.items()},
                     "mask": missing[i].tolist(), "voice": a[i].tolist(), "camera": b[i].tolist(),
                     "pixels": images[i].tolist(), "truth": [int(data["truth"][k]), int(data["mirror"][k])],
                     "returned": data["returns"][:, k].tolist(), "packet_sha256": sha256(packet).hexdigest(),
                     "scores": {field: str(int(choice[field][i]))
                                for field in ("frame_score", "mirror_score", "free_score")}})
    return {"key": key, "schedule": schedule, "stream": stream, "audit": audit, "seed": 211,
            "program": list(ranked.parameters(program)), "rows": rows, "model_ms": elapsed,
            "history": history(group, schedule, methods), "traceVerified": True,
            "archive_sha256": group["archive_sha256"], "policies": list(POLICIES),
            "attribution": "Spoken Arabic Digit (Bedda & Hammami, https://doi.org/10.24432/C52C9Q) and "
                           "Optical Recognition of Handwritten Digits (Alpaydin & Kaynak, "
                           "https://doi.org/10.24432/C50P49), UCI, https://creativecommons.org/licenses/by/4.0/. "
                           "Pooled, selected, paired, erased and reordered examples.",
            "scope": "Recomputed neural scores and outputs, recorded procedural world returns. "
                     "Model time includes six choices and 128 packets. The mirror changes hidden truth only."}


class GateHandler(Handler):
    """Add a read-only workbench route while retaining the published dashboard endpoints."""

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path in PAGES:
            file, kind = PAGES[path]
            self._send((UI/file).read_bytes(), kind+"; charset=utf-8")
        elif path == "/api/gate":
            try:
                params = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=3)
                if set(params)-{"key", "schedule", "stream"} or any(len(x) != 1 for x in params.values()):
                    raise ValueError("invalid query parameters")
                number = params.get("stream", ["1"])[0]
                if not number.isascii() or not number.isdecimal() or len(number) > 3:
                    raise ValueError("expected decimal stream")
                self._json(trial(params.get("key", ["0123"])[0], params.get("schedule", ["drift"])[0], int(number)))
            except (ValueError, OSError, KeyError, ArithmeticError) as error:
                self._json({"error": str(error)}, 400)
        else:
            super().do_GET()


def predict(folder_path, state):
    if not 0 <= state < 251:
        raise ValueError("invalid EXG1 initial state")
    model = ranked.load(folder_path)
    while True:
        line = sys.stdin.buffer.readline(32769)
        if not line:
            break
        fields = line.split()
        if (len(line) > 32768 or len(fields) != 465 or
                any(not x.isdigit() or len(x) > 8 for x in fields[:1]+fields[209:]) or
                any(len(x) > 31 or not re.fullmatch(rb"[+.0-9eE-]+", x) for x in fields[1:209])):
            raise ValueError("one mask, 208 speech features and 256 camera counts expected")
        mask = int(fields[0])
        values = np.array([float(x) for x in fields[1:209]], dtype="f8")
        if not np.isfinite(values).all() or np.any(np.abs(values) > 32):
            raise ValueError("invalid speech feature")
        audio = values.astype("f4").reshape(2, 104)
        pixels = np.array(fields[209:], dtype="i8").reshape(4, 64)
        row = model.predict(mask, audio, pixels, state)
        state = row["state"]
        print(row["word"], state, row["frame"], row["mirror"], row["strict"], row["streak"],
              row["rank"], int(row["exception"]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8804)
    audit = sub.add_parser("audit")
    audit.add_argument("folder", type=Path)
    replay = sub.add_parser("trace")
    replay.add_argument("--key", choices=KEYS, default="0123")
    replay.add_argument("--schedule", choices=SCHEDULES, default="drift")
    replay.add_argument("--stream", type=int, default=1)
    run = sub.add_parser("predict")
    run.add_argument("folder", type=Path)
    run.add_argument("--state", type=int, default=ex.RESET)
    args = p.parse_args()
    try:
        if args.command == "serve":
            if not 0 <= args.port <= 65535:
                raise ValueError("invalid port")
            with ThreadingHTTPServer(("127.0.0.1", args.port), GateHandler) as server:
                print(f"SONAPSE-AXIOM at http://127.0.0.1:{server.server_port}/gate", flush=True)
                server.serve_forever()
        elif args.command == "trace":
            print(json.dumps(trial(args.key, args.schedule, args.stream), allow_nan=False))
        elif args.command == "predict":
            predict(args.folder, args.state)
        else:
            print(json.dumps(ranked.inspect(args.folder), indent=2))
    except (ValueError, OSError, ArithmeticError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
