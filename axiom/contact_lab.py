"""Live, archive-checked obstruction sensing. Extends all earlier local workbenches."""
import argparse
from hashlib import sha256
from http.server import ThreadingHTTPServer
import io
import json
import re

import numpy as np
from axiom.loop_lab import DATA, LoopHandler, UI, inspect_monitor
from axiom.memory.contacts import MODES, Contacts
from axiom.runtime import ROOT
from environments.contact import ARMS, FIELDS, run
from environments.courier import Courier

FOLDER = DATA/"contact-v1"
SUMMARY = DATA/"contact-results-v1"/"receipt.json"
PIN = "cf72d9272d4a5f231453b260dd3ee776f5dc218effe8cb187c2427614a26fe08"
FILES = {"/contacts": ("contacts.html", "text/html"), "/contacts.css": ("contacts.css", "text/css"),
         "/contacts.js": ("contacts.js", "text/javascript")}


def verified(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("unexpected bytes for "+path.name)
    return raw


def inputs():
    report = json.loads(verified(SUMMARY, PIN))
    def source(path):
        return json.loads(verified(path, report["evidence"][path.relative_to(ROOT).as_posix()]))
    return report, source


def summary():
    report, source = inputs()
    for path in report["evidence"]:
        source(ROOT/path)
    return {"protocol": report["protocol"], "n": report["n"], "examples": report["examples"],
            "deadlines": report["deadlines"], "primary_passed": report["primary_passed"],
            "audit": source(DATA/"contact-encoding.json")["results"]["totals"], "summary_sha256": PIN}


def archived(number):
    if type(number) is not int or not 1 <= number <= 32768:
        raise ValueError("mission must be between 1 and 32768")
    _, source = inputs()
    ref = source(FOLDER/"receipt.json")
    if tuple(ref["arms"]) != ARMS or tuple(ref["fields"]) != FIELDS:
        raise ValueError("different simulation version")
    block, i = divmod(number-1, 1024)
    filename = f"contact-{block:02d}.npz"
    digest = ref["shards"][filename]["sha256"]
    blob = verified(FOLDER/filename, digest)
    with np.load(io.BytesIO(blob), allow_pickle=False) as arr:
        return arr["cases"][i].tolist(), arr["metrics"][i].tolist(), arr["tape"][i], digest


def witness(rows, trigger, phase, period):
    """Post-hoc proof witness. No access by the controller. Ticks are one-based."""
    if not trigger:
        return None
    epochs = {}
    for row in rows[:trigger]:
        if row["wall_change"] or row["action"] == 5:
            epochs.clear()
        j = row["token"]
        if j is None:
            continue
        matches = epochs.setdefault(j, [])
        matches.append(row)
        if len(matches) < 3:
            continue
        ticks = [r["tick"] for r in matches]
        phases = [(phase+t-1) % period for t in ticks]
        keys = [(r["before"], r["gate_seen"], r["target"], r["cargo"], r["known"]) for r in matches]
        # Count and hybrid can trigger later than the first actual triplicate.
        if len(set(keys)) != 1 or len(set(phases)) > 2:
            raise ArithmeticError("no recurrence witness")
        i, j2 = next((i, k) for k in range(1, 3) for i in range(k) if phases[i] == phases[k])
        return {"symbol": j, "ticks": ticks, "phases": phases,
                "repeat": [ticks[i], ticks[j2]], "period_ticks": ticks[j2]-ticks[i]}
    raise ArithmeticError("switch without a contact witness")


def replay(number):
    (_, side, seed, *word, phase, period, distance), measurements, tape, digest = archived(number)
    env = Courier(seed, side)
    if len(env.track) != period or not 0 <= phase < period:
        raise ArithmeticError("changed gate cycle")
    env.track = env.track[phase:]+env.track[:phase]
    original = env.run(word)
    paths = {}
    for j, arm in enumerate(ARMS):
        metrics, actual, history = run(env, word, arm, trace=True)
        if list(metrics) != measurements[j] or actual != tape[j, :len(actual)].tobytes():
            raise ArithmeticError("observed actions differ from archive")
        if arm == "local" and (*metrics[:3], distance, *metrics[3:5]) != original:
            raise ArithmeticError("original path metrics changed")
        if arm == "six":
            inspect_monitor(history)
        path = dict(zip(FIELDS, metrics, strict=True))
        path.update(returned=bool(metrics[0]), history=history)
        if arm in MODES:
            path["bytes"] = len(Contacts(arm, side).snapshot())
            path["witness"] = witness(history, path["trigger"], phase, period)
        paths[arm] = path
    return {"format": "axiom-contact-trace-v1", "number": number, "seed": seed, "order": word,
            "phase": phase, "period": period, "board": env.describe(), "arms": paths,
            "shortest": distance, "matched_saved_routes": True, "shard_sha256": digest, "summary_sha256": PIN,
            "scope": "Simulation with an assigned itinerary. All eight action sequences checked against "
                     "the archive. The gate phase and recurrence witness are for post-hoc inspection only."}


def query(params):
    match = re.fullmatch(r"number=([0-9]{1,5})", params)
    if not match:
        raise ValueError("expected one mission number")
    return replay(int(match.group(1)))


class ContactHandler(LoopHandler):
    def do_GET(self):
        path, _, params = self.path.partition("?")
        try:
            if path in FILES:
                file, mime = FILES[path]
                self._send((UI/file).read_bytes(), mime+"; charset=utf-8")
            elif path == "/api/contacts":
                self._json(query(params))
            elif path == "/api/contacts/summary" and not params:
                self._json(summary())
            else:
                return super().do_GET()
        except (ValueError, OSError, KeyError, ArithmeticError) as e:
            self._json({"error": str(e) if not isinstance(e, OSError) else "local evidence unavailable"}, 400)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8806)
    args = p.parse_args()
    if not 0 <= args.port <= 65535:
        p.error("invalid port")
    with ThreadingHTTPServer(("127.0.0.1", args.port), ContactHandler) as server:
        print(f"SONAPSE-AXIOM at http://127.0.0.1:{server.server_port}/contacts", flush=True)
        server.serve_forever()
