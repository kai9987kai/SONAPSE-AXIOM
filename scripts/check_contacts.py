"""Browser check for the Contact lab, including both sides of the primary test."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

WIDTHS = [1440, 1280, 1090, 1024, 931, 930, 800, 690, 626, 625, 540, 420, 393, 360, 320]


def run(url, browser=None, screenshot=None):
    origin = url.rstrip("/")
    errors = []
    with sync_playwright() as pw, TemporaryDirectory(prefix="contact-ui-") as tmp:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(viewport={"width": 1380, "height": 960}, accept_downloads=True)
        page.set_default_timeout(18000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url) if not r.url.startswith((origin+"/","blob:")) else None)
        loc = page.locator

        def load(action):
            with page.expect_response(lambda r: "/api/contacts?" in r.url) as request:
                action()
            response = request.value
            assert response.ok, response.text()
            data = response.json()
            expect(loc("#status")).to_have_text("Live · verified")
            expect(loc("#case")).to_have_text(f'Mission {data["number"]:,}')
            expect(loc("#scene")).to_be_visible()
            expect(loc("#error")).to_be_hidden()
            expect(loc("#table tr")).to_have_count(9)
            expect(loc("#save")).to_be_enabled()
            assert len(data["arms"]) == 8
            return data

        def export(record, base, arm, h):
            with page.expect_download() as download:
                loc("#save").click()
            target = Path(tmp)/download.value.suggested_filename
            download.value.save_as(target)
            body = json.loads(target.read_bytes())
            assert body.pop("view") == {"base": base, "arm": arm, "deadline": h*record["board"]["side"],
                                        "tick": int(loc("#tick").input_value()),
                                        "full_map":loc("#full").get_attribute("aria-pressed") == "true"}
            assert body == record

        def widths():
            for width in WIDTHS:
                page.set_viewport_size({"width": width,"height": 905})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
                for selector in ["#controls","#signals","#table","#right","#left","#arrows","#bits",".inspect"]:
                    if not loc(selector).is_visible():
                        continue
                    box = loc(selector).bounding_box()
                    assert 0 <= box["x"] and box["x"]+box["width"] <= width+.1, (width, selector)
                    assert loc(selector).evaluate("e=>e.scrollWidth<=e.clientWidth+1"), (width, selector)
            page.set_viewport_size({"width": 1380,"height": 960})

        first = load(lambda: page.goto(origin+"/contacts"))
        assert first["number"] == 320
        expect(loc("#tick")).to_have_value("33")
        expect(loc("#stateCode")).to_have_text("2F → FF")
        expect(loc("#witnessTicks button")).to_have_count(3)
        expect(loc("#arrows .end")).to_have_count(3)
        expect(loc("#finishOld")).to_have_text("Missed at 108")
        expect(loc("#finishNew")).to_have_text("Tick 50")
        expect(loc("#registered")).to_contain_text("missed its target")
        expect(loc("#lift")).to_have_text("+0.024 percentage points")
        if screenshot:
            page.screenshot(path=str(screenshot), full_page=True)
        export(first,"six","first",12)
        widths()
        for i, (tick, code) in enumerate([(25,"00 → 14"), (29,"14 → 2F"), (33,"2F → FF")]):
            loc("#witnessTicks button").nth(i).click()
            expect(loc("#tick")).to_have_value(str(tick))
            expect(loc("#stateCode")).to_have_text(code)
        loc("#previous").click()
        expect(loc("#tick")).to_have_value("32")
        loc("#trigger").click()
        expect(loc("#tick")).to_have_value("33")
        loc("#next").click()
        loc("#play").click()
        expect(loc("#tick")).not_to_have_value("34")
        loc("#play").click()
        before = loc("#right").inner_html()
        loc("#observed").click()
        assert before != loc("#right").inner_html()
        loc("#horizons [data-h='4']").click()
        expect(loc("#finishNew")).to_have_text("Missed at 36")
        export(first,"six","first",4)
        loc("#base").select_option("local")
        expect(loc("#contrast")).to_contain_text("54 gained, 0 lost")
        loc("#horizons [data-h='6']").click()
        expect(loc("#finishNew")).to_have_text("Tick 50")
        export(first,"local","first",6)
        loc("#arm").select_option("six")
        expect(loc("#signals")).to_contain_text("INT8 verified")
        loc("#base").select_option("six")
        expect(loc("#arm")).to_have_value("local")
        export(first,"six","local",6)
        for key, number, arm, returned in [
            ("first_lost",18,"first",False), ("bank_gain",1090,"bank",True),
            ("bank_late",14447,"bank",False), ("count_recovered",6485,"count",True),
            ("streak_lost",30,"streak",False), ("hybrid_lost",18,"hybrid",False),
            ("wait_lost",9044,"wait",False), ("timeout",22165,"bank",False)
        ]:
            data = load(lambda: loc("#examples").select_option(key))
            assert data["number"] == number and data["arms"][arm]["returned"] == returned
            expect(loc("#arm")).to_have_value(arm)
            export(data,loc("#base").input_value(),arm,12)
            if key == "first_lost":
                expect(loc("#witness")).to_be_hidden()
                expect(loc("#finishOld")).to_have_text("Tick 43")
                expect(loc("#trigger")).to_be_disabled()
            if key == "count_recovered":
                expect(loc("#tick")).to_have_value("91")
                loc("#witnessTicks button").last.click()
                expect(loc("#tick")).to_have_value("19")
                loc("#horizons [data-h='4']").click()
                expect(loc("#witness")).to_be_hidden()
                expect(loc("#trigger")).to_be_disabled()
        loc("#number").fill("32768")
        large = load(lambda: loc("#run").click())
        expect(loc("#bits span")).to_have_count(12)
        assert large["board"]["side"] == 20
        widths()
        loc("#proof summary").click()
        expect(loc("#cert")).to_contain_text("531,824")
        page.route("**/api/contacts?*",lambda r:r.fulfill(status=400,json={"error":"missing evidence"}))
        loc("#run").click()
        expect(loc("#error")).to_have_text("missing evidence")
        expect(loc("#scene")).to_be_hidden()
        expect(loc("#save")).to_be_disabled()
        page.unroute("**/api/contacts?*")
        load(lambda: loc("#run").click())
        restored = load(lambda: page.goto(origin+"/contacts?number=18&arm=bank&base=local&h=6"))
        export(restored,"local","bank",6)
        page.goto(origin+"/contacts?number=33e2")
        expect(loc("#error")).to_contain_text("Enter a mission number")
        expect(loc("#scene")).to_be_hidden()
        loc("#number").fill("18")
        load(lambda: loc("#run").click())
        assert not errors, errors
        print("Contact lab passed", len(WIDTHS), "widths, both controls, all eight policies, hidden-phase "
              "witnesses, three deadlines, archive export, error handling and recovery in", app.version)
        app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8806")
    parser.add_argument("--browser")
    parser.add_argument("--screenshot", type=Path)
    run(**vars(parser.parse_args()))
