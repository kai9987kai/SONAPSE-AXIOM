"""Replay motion interventions. All earlier workbench routes are also available."""
import argparse
from functools import lru_cache
from hashlib import sha256
from http.server import ThreadingHTTPServer
import io
import json
import re
from urllib.parse import parse_qs

import numpy as np
from axiom.compiler import bits_of, from_bits
from axiom.compiler.loop import compile_loop
from axiom.gate import GateHandler, trial
from axiom.runtime import ROOT
from axiom.server import UI
from environments.courier import Courier
from environments.loop import ARMS, run

DATA = ROOT/"reports"
FRESH = DATA/"loop-v1"
TRANSFER = DATA/"loop-transfer-v1"
RESULTS = DATA/"loop-results-v1"
FILES = {"/loops": ("loops.html", "text/html"), "/loops.css": ("loops.css", "text/css"),
         "/loops.js": ("loops.js", "text/javascript")}
LIMIT = {"fresh": 32768, "0123": 20480, "6789": 20480}


def read(path):
    return json.loads(path.read_bytes())


def summary():
    record = read(RESULTS/"receipt.json")
    if record["protocol"] != "axiom-loop-report-v1":
        raise ValueError("wrong report format")
    for path in [FRESH/"receipt.json", TRANSFER/"receipt.json", DATA/"exg-test-v1"/"receipt.json"]:
        actual = sha256(path.read_bytes()).hexdigest()
        if record["inputs"][path.relative_to(ROOT).as_posix()] != actual:
            raise ValueError("receipt mismatch")
    return {"fresh": record["fresh"], "timing": record["timing"], "audit": read(FRESH/"receipt.json")["audit"],
            "summary_sha256": sha256((RESULTS/"receipt.json").read_bytes()).hexdigest()}


def archived(source, number):
    if source not in LIMIT or type(number) is not int or not 1 <= number <= LIMIT[source]:
        raise ValueError("case outside this collection")
    folder = FRESH if source == "fresh" else TRANSFER
    page, index = divmod(number-1, 1024)
    name = f"{source}-{page:02d}.npz"
    ref = read(folder/"receipt.json")
    contents = (folder/name).read_bytes()
    if (ref["arms"] != list(ARMS) or ref["shards"][name] !=
            {"bytes": len(contents), "sha256": sha256(contents).hexdigest()}):
        raise ValueError("unexpected replay archive")
    with np.load(io.BytesIO(contents), allow_pickle=False) as arrays:
        return (arrays["cases"][index].tolist(), arrays["metrics"][index].tolist(),
                arrays["tape"][index], ref["shards"][name]["sha256"])


@lru_cache(maxsize=4)
def neural_stream(source, schedule, stream):
    return trial(source, schedule, stream)


def inspect_monitor(rows):
    packed = []
    for row in rows:
        symbol = row["action"]
        event = row["incoming"] + (128 + (symbol << 5) if symbol < 4 else 0)
        packed.append(event + 256*row["wall_change"])
    graph = compile_loop()
    output, activations = graph(bits_of(np.array(packed), 9), "int8", trace=True)
    if from_bits(output).tolist() != [r["outgoing"]+32 for r in rows]:
        raise ArithmeticError("threshold circuit disagrees with motion monitor")
    # Activation strings follow the graph's topological node order.
    for i, gates in enumerate(np.column_stack(activations[graph.inputs:])):
        rows[i]["activations"] = "".join(str(int(x)) for x in gates)


def replay(source, number=1, *, schedule="drift", side=7, seed=0, word="0123"):
    model = target = archive_hash = None
    if source == "custom":
        if (type(side) is not int or not 5 <= side <= 20 or type(seed) is not int or
                not 0 <= seed < 2**32 or not isinstance(word, str) or not re.fullmatch("[0-3]{4}", word)):
            raise ValueError("supply side 5–20, unsigned 32-bit seed and four stations 0–3")
        order = list(map(int, word))
        number = None
    else:
        if source in ("0123", "6789") and schedule not in ("drift", "independent"):
            raise ValueError("incorrect schedule")
        (_, side, seed, *target), recorded, tapes, archive_hash = archived(source, number)
        order = target
        if source != "fresh":
            stream, offset = divmod(number-1, 128)
            result = neural_stream(source, schedule, stream+1)
            row = result["rows"][offset]
            order = [(row["orders"]["constrained"] >> k) & 3 for k in (6, 4, 2, 0)]
            if target != [(row["truth"][0] >> k) & 3 for k in (6, 4, 2, 0)]:
                raise ArithmeticError("different EXG1 case")
            model = {"seed": 211, "stream": stream+1, "trip": offset+1, "schedule": schedule,
                     "prediction_correct": order == target, "packet_sha256": row["packet_sha256"],
                     "attribution": result["attribution"]}
    env = Courier(seed, side)
    paths = {}
    checked = target == order
    for i, arm in enumerate(ARMS):
        info, at, actions, history = run(env, order, arm, trace=True)
        if checked and ([*info, at] != recorded[i] or actions != tapes[i, :len(actions)].tobytes()):
            raise ArithmeticError("replay no longer matches archive")
        if arm == "local" and info != env.run(order):
            raise ArithmeticError("legacy result changed")
        if arm == "six":
            inspect_monitor(history)
        paths[arm] = {"returned": bool(info[0]), "ticks": info[1], "moves": info[2], "shortest": info[3],
                      "cargo": info[4], "trigger": at, "history": history}
    return {"format": "axiom-loop-trace-v1", "source": source, "number": number, "seed": seed,
            "order": order, "target": target, "model": model, "board": env.describe(), "arms": paths,
            "matched_saved_routes": checked, "shard_sha256": archive_hash,
            "circuit": compile_loop().describe(),
            "scope": "Simulated path from an assigned or predicted order. The full map and hidden schedule "
                     "are shown for inspection. Movement uses only local observations and remembered walls."}


def query(text):
    fields = parse_qs(text, strict_parsing=True, keep_blank_values=True, max_num_fields=4)
    if any(len(v) != 1 for v in fields.values()):
        raise ValueError("duplicate parameter")
    args = {k: v[0] for k, v in fields.items()}
    source = args.get("source", "fresh")
    expected = ({"source", "seed", "side", "word"} if source == "custom" else
                {"source", "number"} if source == "fresh" else {"source", "number", "schedule"})
    if set(args)-expected or source not in (*LIMIT, "custom"):
        raise ValueError("unknown replay option")
    for k in ("side", "seed", "number"):
        if k in args:
            if not re.fullmatch("[0-9]{1,10}", args[k]):
                raise ValueError("invalid integer")
            args[k] = int(args[k])
    args["source"] = source
    return replay(**args)


class LoopHandler(GateHandler):
    def do_GET(self):
        path, _, params = self.path.partition("?")
        try:
            if path in FILES:
                file, mime = FILES[path]
                self._send((UI/file).read_bytes(), mime+"; charset=utf-8")
            elif path == "/api/loops":
                self._json(query(params))
            elif path == "/api/loops/summary":
                self._json(summary())
            else:
                return super().do_GET()
        except (ValueError, OSError, KeyError, ArithmeticError) as err:
            self._json({"error": str(err) if not isinstance(err, OSError) else "local evidence unavailable"}, 400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8805)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("invalid port")
    with ThreadingHTTPServer(("127.0.0.1", args.port), LoopHandler) as http:
        print(f"SONAPSE-AXIOM at http://127.0.0.1:{http.server_port}/loops", flush=True)
        http.serve_forever()
