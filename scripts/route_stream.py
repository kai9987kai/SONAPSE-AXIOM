"""Regenerate one paired EXG1 stream from reset and export the two sets of routes.

Only the selected alphabet's 128-trip stream is scored here. Both runs use
the same targets and maps. Output is confined to a new directory.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from axiom.router import ranked
from axiom.router.exchange import RESET
from axiom.runtime.motion import output
from environments.contact import ARMS
from environments.courier import Courier
from experiments.exg_native import targets, model_path
from experiments.route_parity import payload
from scripts.gate_numpy_entry import predict, row
from scripts.motion_demo import append, group, viewer
from scripts.route_report import RAW, EXG, SCHEDULES, read, digest, check


def selected(stream, key, schedule, index):
    """Verify the shard before slicing the predictions for a single reset interval."""
    part, slot = divmod(stream-1, 8)
    name = f"{key}-{schedule}-{part:02d}.npz"
    data = RAW/name
    check(digest(data) == index["shards"][name]["sha256"], name)
    rows = slice(128*slot, 128*(slot+1))
    with np.load(data, allow_pickle=False) as z:
        return [z[k][rows] for k in ("decisions", "truth", "metrics", "tape")]


def render(panels, stream, trip, opening):
    """Specialise the frozen offline viewer while keeping the exact solver unchanged."""
    page = viewer(panels).decode("utf-8")
    intro = ("These are simulated trips with a single vertical gate. The first two highlighted cases are "
             "rescues on trips 49 and 110 of the 0–3 drift stream. Trip 23 is a wrong prediction and also "
             "appears in the first 32. The examples illustrate behaviours. They do not estimate accuracy.")
    version = f"Stream {stream} · paired wiring"
    paired = (f"Stream {stream} of 160. These 128 trips use the same maps, requests and observations before "
              "the optical inputs are permuted. Drift redraws the wiring with 8% probability per trip. "
              "Independent redraws it every trip. Changing the recording keeps the trip and policy fixed. "
              "Python checked both streams from reset against seed 211 before creating this page.")
    substitutions = [
        (intro, paired),
        ("<h1>Route replay</h1>", f"<h1>{version}</h1>"),
        ("Follow a recorded order through a moving gate. Check each action on this device.",
         "Change the recording to compare the same trip under two wiring schedules."),
        ('let name="focus",pos=0,', f'let name="{opening}",pos={trip-1},'),
        ('["focus","0123","6789","assigned","user"]', '["drift","independent","user"]'),
        ('["focus","0123","6789","assigned"]', '["drift","independent"]'),
        ('show($("group").value,0,key)', 'show($("group").value,name==="user"||$("group").value==="user"?0:pos,key)'),
        ('+" · drift";', '+" · "+name;'),
        ("Check all examples", "Check both streams"),
        ("all example groups.", "both schedules."),
    ]
    for needle, replacement in substitutions:
        check(page.count(needle) == 1, "unexpected viewer layout")
        page = page.replace(needle, replacement)
    return page.encode("utf-8")


def produce(key, stream, trip=1, opening="drift"):
    if opening not in SCHEDULES:
        raise ValueError("unknown wiring schedule")
    if (key not in ("0123", "6789") or type(stream) is not int or not 1 <= stream <= 160
            or type(trip) is not int or not 1 <= trip <= 128):
        raise ValueError("expected 0123 or 6789, a stream in 1–160 and a local trip in 1–128")
    archive = read(EXG/"receipt.json")
    inputs = targets(archive, key)
    recorded = read(RAW/"receipt.json")
    check(recorded["seed"] == archive["groups"][key]["models"][0]["seed"] == 211, "deployment")
    check(tuple(archive["config"]["schedule"]) == SCHEDULES and tuple(recorded["policies"]) == ARMS,
          "recording contract")
    model = ranked.load(model_path(key))
    base = (stream-1)*128
    files, panels, scores = {}, {}, {}
    for j, schedule in enumerate(SCHEDULES):
        info = recorded["neural"][key+"-"+schedule]
        d, y, m, t = selected(stream, key, schedule, info)
        data = payload(key, inputs, j, base, base+128)
        files[schedule+".txt"] = data
        state = RESET
        g = group("Drift · 8%" if not j else "Independent · 100%", key)
        totals = {arm: {"delivered": 0, "wrong_returns": 0, "timeouts": 0} for arm in ARMS}
        decisions = []
        check(len(data.splitlines()) == len(d) == 128, "stream length")
        for k, packet in enumerate(data.splitlines()):
            # Neither the target label nor incoming state is read from the decision archive.
            fresh = predict(model, packet, state)
            text = row(fresh)
            answer = list(map(int, text.split()))
            check(answer == d[k].tolist(), "sensor replay")
            decisions.append(text)
            pos = base+k
            env = Courier(int(inputs["world_seed"][pos]), int(inputs["side"][pos]))
            truth = int(inputs["truth"][pos])
            check(truth == y[k], "reference request")
            append(g, pos+1, env, answer, state, truth)
            for i, arm in enumerate(ARMS):
                metrics = m[k, i].tolist()
                tape = t[k, i, :metrics[1]].tobytes()
                expected = output(arm, answer[0], metrics, tape).decode("ascii").rstrip()
                check(g["routes"][-1][i] == expected, "motion replay")
                outcome = "timeouts" if not metrics[0] else "delivered" if answer[0] == truth else "wrong_returns"
                totals[arm][outcome] += 1
            state = answer[1]
        panels[schedule] = g
        scores[schedule] = totals
        files[schedule+".predictions"] = ("\n".join(decisions)+"\n").encode("ascii")
        files[schedule+".routes"] = ("\n".join(line for paths in g["routes"] for line in paths)+"\n").encode("ascii")
    a, b = (panels[name] for name in SCHEDULES)
    check(all(a[k] == b[k] for k in ("boards", "ids", "truth")), "paired missions")
    files["boards.axn"] = ("\n".join(a["boards"])+"\n").encode("ascii")
    files["replay.html"] = render(panels, stream, trip, opening)
    manifest = {"format": "axiom-route-stream-v1", "stream": stream, "digits": key, "seed": 211,
                "initial_state": RESET, "first_trip": base+1, "last_trip": base+128,
                "open_trip": base+trip, "open_schedule": opening, "scores": scores, "reference_orders": a["truth"],
                "different_predictions": sum(x[0] != y[0] for x, y in zip(a["orders"], b["orders"], strict=True)),
                "study": digest(RAW/"receipt.json"), "generator": digest(Path(__file__)),
                "files": {name: {"bytes": len(buf), "sha256": sha256(buf).hexdigest()} for name, buf in files.items()},
                "scope": "Previously evaluated stream. Test requests are included for retrospective scoring. "
                         "UCI features and attribution are described in DATASET_CARD.md."}
    files["stream.json"] = (json.dumps(manifest, indent=2, sort_keys=True)+"\n").encode("utf-8")
    return files, manifest


def export(key, stream, trip, dest, opening="drift"):
    if dest.exists():
        raise FileExistsError(dest)
    files, result = produce(key, stream, trip, opening)
    dest.mkdir(exist_ok=False, parents=True)
    for name, data in files.items():
        with (dest/name).open("xb") as fp:
            fp.write(data)
    print(dest/"replay.html")
    print("Verified 256 EXG1 predictions from reset and 2048 trajectories.",
          result["different_predictions"], "orders changed across the 128 pairs.")
    for mode in SCHEDULES:
        print(mode, "deliveries", {k: v["delivered"] for k, v in result["scores"][mode].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=int, help="1 to 160")
    parser.add_argument("--digits", default="0123", choices=("0123", "6789"))
    parser.add_argument("--trip", type=int, default=1, help="start on position 1 to 128 within the stream")
    parser.add_argument("--schedule", default="drift", choices=SCHEDULES, help="wiring schedule to display first")
    parser.add_argument("--output", type=Path, required=True, help="new folder")
    args = parser.parse_args()
    export(args.digits, args.stream, args.trip, args.output, args.schedule)
