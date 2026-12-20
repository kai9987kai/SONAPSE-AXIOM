"""Build the offline delivery explorer from the published CSV and three paired stream recordings."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts.route_report import ROOT, OUT, RAW, check, digest, read

SITE = ROOT/"dashboard/deliveries"
EXPORT = ROOT/"exports"
HTML = "SONAPSE-AXIOM-deliveries.html"
RECEIPT = "deliveries.json"


def build():
    scores = read(OUT/"receipt.json")
    csv = OUT/"streams.csv"
    check(scores["deployed_seed"] == 211 and digest(csv) == scores["streams_sha256"], "streams")
    check(scores["raw_sha256"] == digest(RAW/"receipt.json"), "routes")
    cases = {}
    index = read(EXPORT/"route-streams.json")
    check(index["scorer_sha256"] == digest(OUT/"receipt.json"), "scorer")
    paths = [OUT/"receipt.json", csv, EXPORT/"route-streams.json", Path(__file__).resolve()]
    for ex in index["examples"]:
        name = ex["file"]
        check(name == f"SONAPSE-AXIOM-trip-{ex['trip']}.html", name)
        file = EXPORT/name
        check(digest(file) == ex["sha256"], name)
        cases[ex["trip"]] = {"file": name, "content": file.read_bytes().decode("utf-8")}
        paths.append(file)
    check(set(cases) == {49, 18142, 15598}, "expected three examples")
    data = {"sha256": digest(csv), "csv": csv.read_bytes().decode("ascii"), "cases": cases}
    paths.extend([SITE/k for k in ("index.html", "style.css", "app.js")])
    template, css, app = [p.read_text(encoding="utf8") for p in paths[-3:]]
    for name, body in (("@STYLE@", css), ("@APP@", app),
                       ("@RECORDS@", json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c"))):
        check(template.count(name) == 1, "template")
        template = template.replace(name, body)
    payload = template.encode("utf-8")
    meta = {"format": "axiom-delivery-view-v1", "html": HTML, "bytes": len(payload),
            "sha256": sha256(payload).hexdigest(), "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
            "scope": "Local view of the 5120 paired stream rows and three selected recordings. "
                     "The browser replays saved orders. It does not perform EXG1 inference."}
    return {HTML: payload, RECEIPT: (json.dumps(meta, indent=2, sort_keys=True)+"\n").encode()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPORT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    members = build()
    if not args.check:
        args.output.mkdir(exist_ok=True, parents=True)
        if any((args.output/key).exists() for key in members):
            raise FileExistsError("use a new directory")
    for name, body in members.items():
        path = args.output/name
        if args.check:
            check(path.read_bytes() == body, name)
        else:
            with path.open("xb") as out:
                out.write(body)
        print(name, len(body), sha256(body).hexdigest())
