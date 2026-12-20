"""Exercise all seven downloaded HTML files in a separate offline Chromium session."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from check_public import PIN, REV
from verify_release import require, verify

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from docs.verification import check_action_ui, check_delivery_ui, check_recovery_ui
from scripts import check_offline_motion


def trip_views(folder, examples, hashes, browser):
    with sync_playwright() as pw:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url)
                if not r.url.startswith(("file:", "blob:", "data:")) else None)
        locator = page.locator
        trips = {}
        for entry in examples:
            file = folder / entry["file"]
            require(entry["sha256"] == hashes[file.name], file)
            page.goto(file.as_uri())
            expect(locator("#board")).to_contain_text("Trip " + str(entry["trip"]))
            expect(locator("#case")).to_have_value(str(entry["position"] - 1))
            expect(locator("#group")).to_have_value(entry["schedule"])
            for policy in ("bank", "wait", "local"):
                locator("#policy").select_option(policy)
                outcome = "Delivered" if entry["reference"] == entry["prediction"] else "Wrong order"
                if not entry["metrics"][policy][0]:
                    outcome = "Timed out"
                expect(locator("#outcome")).to_have_text(outcome)
            locator("#verify").click()
            expect(locator("#notice")).to_contain_text("2048 recorded routes matched", timeout=45000)
            expect(locator("#error")).to_be_hidden()
            trips[file.name] = 2048
            print(file.name, "2048 routes", flush=True)
        require(len(trips) == 3 and not errors, errors)
        version = app.version
        app.close()
    return trips, version


def check(snapshot, browser):
    require(__debug__, "Use Python without optimisation for the browser tests")
    verify(snapshot, PIN)
    raw = json.loads((snapshot / "release-index.json").read_bytes())
    paths = {k.split("/")[1]: v for k, v in raw["files"].items() if k.startswith("viewers/")}
    require(len(paths) == 7, "Viewer count")
    examples = json.loads((snapshot / "releases/route-streams.json").read_bytes())["examples"]
    scratch = ROOT / "build"
    scratch.mkdir(exist_ok=True)
    # The original tests record paths relative to the repository. Copy only
    # the seven pinned HTML files, so even an external snapshot can be checked.
    with TemporaryDirectory(dir=scratch, prefix="motion-views-") as tmp:
        folder = Path(tmp)
        hashes = {}
        for name, entry in paths.items():
            data = (snapshot / "viewers" / name).read_bytes()
            hashes[name] = sha256(data).hexdigest()
            require(hashes[name] == entry["sha256"], name)
            (folder / name).write_bytes(data)
        result = {"format": "axiom-downloaded-views-v1", "files": hashes, "revision": REV,
                  "scope": "Offline Chromium, public Motion HTML downloads against local project checks and published samples."}
        check_offline_motion.verify(folder / "SONAPSE-AXIOM-route.html", browser)
        result["route"] = {"trace_matches": 600, "widths": len(check_offline_motion.WIDTHS)}
        result["delivery"] = check_delivery_ui.verify(folder / "SONAPSE-AXIOM-deliveries.html", browser)
        with patch.object(check_action_ui, "HTML", folder / "decision-lab.html"):
            result["decision"] = check_action_ui.check(browser, None)
        with patch.object(check_recovery_ui, "HTML", folder / "recovery-lab.html"):
            result["recovery"] = check_recovery_ui.evaluate(browser, None)
            result["recovery"].pop("sources", None)
        result["trips"], result["browser"] = trip_views(folder, examples, hashes, browser)
        result["utc"] = datetime.now(timezone.utc).isoformat()
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="folder created by check_public.py")
    parser.add_argument("--browser", help="Chrome or Edge executable")
    parser.add_argument("--record", type=Path, help="optional fresh JSON path")
    args = parser.parse_args()
    if args.record and args.record.exists():
        parser.error("choose a fresh path")
    report = json.dumps(check(args.snapshot.resolve(), args.browser), indent=2, sort_keys=True) + "\n"
    if args.record:
        with args.record.open("x", encoding="utf8", newline="\n") as out:
            out.write(report)
    print("Verified all seven offline viewers")
