"""Headless check of the interactive motion comparison on a running loopback server."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

WIDTHS = [1440, 1280, 1090, 1024, 931, 930, 800, 690, 626, 625, 540, 420, 393, 360, 320]


def run(url, browser=None, screenshot=None):
    base = url.rstrip("/")
    errors = []
    with sync_playwright() as pw, TemporaryDirectory(prefix="motion-ui-") as temp:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(viewport={"width": 1380, "height": 964}, accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url) if not r.url.startswith((base+"/", "blob:")) else None)
        page.set_default_timeout(24000)
        locate = page.locator

        def load(action):
            with page.expect_response(lambda r: "/api/loops?" in r.url) as request:
                action()
            response = request.value
            assert response.ok, response.text()
            body = response.json()
            expect(locate("#status")).to_have_text("Live · verified" if body["matched_saved_routes"] else
                                                   "Live · simulation")
            expect(locate("#error")).to_be_hidden()
            expect(locate("#case")).to_have_text(f'Mission {body["number"]:,}' if body["number"] else
                                                 "Custom mission")
            expect(locate("#scene")).to_be_visible()
            expect(locate("#save")).to_be_enabled()
            return body

        def save(body, arm, factor):
            with page.expect_download() as download:
                locate("#save").click()
            item = download.value
            target = Path(temp)/item.suggested_filename
            item.save_as(target)
            saved = json.loads(target.read_bytes())
            assert saved.pop("view") == {"arm": arm, "deadline": body["board"]["side"]*factor,
                                         "tick": int(locate("#tick").input_value()),
                                         "full_map": locate("#full").get_attribute("aria-pressed") == "true"}
            assert saved == body

        def layout():
            for width in WIDTHS:
                page.set_viewport_size({"width": width, "height": 860})
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), width
                for selector in ("#left", "#right", "#controls", "#table"):
                    box = locate(selector).bounding_box()
                    assert 0 <= box["x"] and box["x"]+box["width"] <= width+.1, (width, selector)
                    assert locate(selector).evaluate("e=>e.scrollWidth<=e.clientWidth+1"), (width, selector)
            page.set_viewport_size({"width": 1380, "height": 964})

        first = load(lambda: page.goto(base+"/loops"))
        assert first["number"] == 14 and first["arms"]["six"]["trigger"] == 17
        expect(locate("#tick")).to_have_value("19")
        expect(locate("#headline")).to_have_text("Loop detected")
        expect(locate("#arrows span.end")).to_have_count(6)
        expect(locate("#finishOld")).to_have_text("Missed at 60")
        expect(locate("#finishNew")).to_have_text("Tick 30")
        expect(locate("#study")).to_be_visible()
        expect(locate("#table tr")).to_have_count(5)
        if screenshot:
            page.screenshot(path=str(screenshot), full_page=True)
        save(first, "six", 12)
        layout()
        old = locate("#left").inner_html()
        locate("#observed").click()
        assert old != locate("#left").inner_html()
        locate("#trigger").click()
        expect(locate("#tick")).to_have_value("17")
        expect(locate("#stateCode")).to_have_text("22 → 24")
        locate("#previous").click()
        expect(locate("#arrows span.active")).to_have_count(5)
        locate("#next").click()
        locate("#play").click()
        expect(locate("#tick")).not_to_have_value("17")
        assert int(locate("#tick").input_value()) > 17
        locate("#play").click()
        save(first, "six", 12)
        locate("#arm").select_option("wait")
        expect(locate("#trigger")).to_be_disabled()
        expect(locate("#finishNew")).to_have_text("Tick 24")
        locate("#horizons button[data-h='4']").click()
        expect(locate("#finishNew")).to_have_text("Missed at 20")
        save(first, "wait", 4)
        second = load(lambda: locate("#examples").select_option("four_loses_at_6"))
        assert second["number"] == 5280
        expect(locate("#arm")).to_have_value("four")
        save(second, "four", 6)
        locate("#full").click()
        locate("#horizons button[data-h='12']").click()
        for key in ("0123", "6789"):
            body = load(lambda: locate("#source").select_option(key))
            assert body["source"] == key and body["model"]["seed"] == 211
            next_wire = "independent" if body["model"]["schedule"] == "drift" else "drift"
            body = load(lambda: locate("#schedule").select_option(next_wire))
            assert body["model"]["schedule"] == next_wire
            save(body, "four", 12)
        custom = load(lambda: locate("#source").select_option("custom"))
        assert custom["arms"] == first["arms"]
        layout()
        locate("#side").fill("20")
        locate("#word").fill("2222")
        large = load(lambda: locate("#run").click())
        assert large["board"]["side"] == 20 and large["order"] == [2]*4
        save(large, "four", 12)
        locate("#proof > summary").click()
        expect(locate("#cert")).to_contain_text("512")
        page.route("**/api/loops?*", lambda route: route.fulfill(status=400, json={"error": "test offline"}))
        locate("#run").click()
        expect(locate("#error")).to_have_text("test offline")
        expect(locate("#scene")).to_be_hidden()
        expect(locate("#save")).to_be_disabled()
        page.unroute("**/api/loops?*")
        load(lambda: locate("#run").click())
        assert not errors, errors
        print("Motion lab passed", len(WIDTHS), "widths, exports, interventions, both digit sets, custom "
              "simulation, short deadline, invalid response and recovery in", app.version)
        app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8805")
    parser.add_argument("--browser")
    parser.add_argument("--screenshot", type=Path)
    run(**vars(parser.parse_args()))
