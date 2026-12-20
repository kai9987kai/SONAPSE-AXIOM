"""Exercise a paired, regenerated EXG1 stream in an offline Chromium session."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from scripts.route_stream import export, read
from scripts.route_report import ROOT, digest
from scripts.check_offline_motion import WIDTHS


def check(browser):
    with TemporaryDirectory(prefix="axiom-stream-") as tmp, sync_playwright() as pw:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url) if not r.url.startswith(("file:", "data:", "blob:")) else None)
        loc = page.locator
        for key, stream, trip in [("0123", 1, 49), ("6789", 160, 128)]:
            folder = Path(tmp)/key
            export(key, stream, trip, folder)
            meta = read(folder/"stream.json")
            page.goto((folder/"replay.html").as_uri())
            expect(loc("#status")).to_contain_text("checked")
            expect(loc("#case option")).to_have_count(128)
            expect(loc("#case")).to_have_value(str(trip-1))
            if stream == 1:
                expect(loc("#predicted")).to_have_text("1021")
                expect(loc("#outcome")).to_have_text("Delivered")
            loc("#policy").select_option("six")
            for name in ("independent", "drift"):
                loc("#group").select_option(name)
                expect(loc("#case")).to_have_value(str(trip-1))
                expect(loc("#policy")).to_have_value("six")
                expect(loc("#source")).to_contain_text(name)
                expect(loc("#board")).to_contain_text("Trip "+str(meta["open_trip"]))
            for width in WIDTHS:
                page.set_viewport_size({"width": width, "height": 940})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
            if stream == 1:
                loc("#case").select_option("22")
                expect(loc("#outcome")).to_have_text("Wrong order")
            loc("#verify").click()
            expect(loc("#notice")).to_contain_text("2048 recorded routes matched", timeout=45000)
            expect(loc("#error")).to_be_hidden()
        published = read(ROOT/"exports/route-streams.json")
        for entry in published["examples"]:
            file = ROOT/"exports"/entry["file"]
            assert digest(file) == entry["sha256"]
            page.goto(file.as_uri())
            expect(loc("#group")).to_have_value(entry["schedule"])
            expect(loc("#case")).to_have_value(str(entry["position"]-1))
            expect(loc("#board")).to_contain_text("Trip "+str(entry["trip"]))
            for policy in ("bank", "wait", "local"):
                loc("#policy").select_option(policy)
                right = entry["reference"] == entry["prediction"]
                expected = ("Timed out" if not entry["metrics"][policy][0]
                            else "Delivered" if right else "Wrong order")
                expect(loc("#outcome")).to_have_text(expected)
            loc("#verify").click()
            expect(loc("#notice")).to_contain_text("2048 recorded routes matched", timeout=45000)
            expect(loc("#error")).to_be_hidden()
        assert not errors, errors
        print("Offline paired stream replay passed for both alphabets at", len(WIDTHS),
              "widths plus three published pages, 10240 route checks with overlap, Chromium", app.version)
        app.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser")
    check(p.parse_args().browser)
