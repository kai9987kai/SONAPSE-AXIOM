"""Verify the live memory workbench against exported traces in local Chromium."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright


def run(url, browser=None, screenshot=None):
    base = url.rstrip("/")
    errors = []
    with sync_playwright() as pw, TemporaryDirectory(prefix="gate-ui-") as scratch:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(viewport={"width": 1380, "height": 980}, accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("request", lambda r: errors.append(r.url) if not r.url.startswith((base+"/", "blob:")) else None)
        page.set_default_timeout(20000)
        locate = page.locator

        def refresh(fn):
            with page.expect_response(lambda r: "/api/gate?" in r.url) as pending:
                fn()
            reply = pending.value
            assert reply.ok, reply.text()
            expect(locate("#work")).to_have_attribute("aria-busy", "false")
            expect(locate("#status")).to_have_text("Live · verified")
            expect(locate("#error")).to_be_hidden()
            record = reply.json()
            assert record["traceVerified"] and len(record["rows"]) == 128
            assert record["audit"]["asset_bytes"] == 4996
            assert record["audit"]["bound"] == "16/5201"
            expect(locate(".stat")).to_have_count(len(record["history"]["rates"]))
            expect(locate("#images canvas")).to_have_count(4)
            expect(locate("#voices .absent")).to_have_count(2)
            expect(locate("#bits span")).to_have_count(8)
            return record

        def inspect(replay, policy="constrained", mirror=False):
            with page.expect_download() as download:
                locate("#export").click()
            out = Path(scratch)/"trace.json"
            download.value.save_as(out)
            trace = json.loads(out.read_bytes())
            i = int(locate("#trip").input_value())-1
            row = replay["rows"][i]
            assert trace["packet"] == row and trace["trip"] == i+1
            assert trace["policy"] == policy and trace["mirror"] == mirror
            assert trace["attribution"] == replay["attribution"] and trace["audit"] == replay["audit"]
            assert trace["archive_sha256"] == replay["archive_sha256"]
            assert len(row["input"].split()) == 465
            def digits(x):
                return [replay["key"][(x >> j) & 3] for j in [6, 4, 2, 0]]
            assert locate("#predicted .digit").all_text_contents() == digits(row["orders"][policy])
            assert locate("#target .digit").all_text_contents() == digits(row["truth"][int(mirror)])
            assert locate("#bits").text_content() == f"{row['byte']['incoming']:08b}"
            assert row["packet_sha256"] in locate("#audit").text_content()
            assert f"{int(row['scores']['free_score']):,}" in locate("#scores").text_content()
            return row

        record = refresh(lambda: page.goto(base+"/gate"))
        first = inspect(record)
        assert first["byte"]["level"] == 4
        assert first["truth"][0] != first["truth"][1]
        assert first["orders"]["frame"] != first["orders"]["constrained"]
        expect(locate("#result")).to_have_text("Delivered")
        widths = (1440, 1260, 1080, 1041, 940, 851, 768, 731, 600, 510, 430, 390, 360, 320)
        for w in widths:
            page.set_viewport_size({"width": w, "height": 980})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
            assert page.evaluate("""[...document.querySelectorAll('.panel, .tile, .voice, .digit')]
                .every(x => x.scrollWidth <= x.clientWidth + 1)"""), w
        page.set_viewport_size({"width": 1364, "height": 980})
        if screenshot:
            screenshot.parent.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=screenshot, full_page=True)
        locate("#mirror").click()
        assert inspect(record, mirror=True) == first
        expect(locate("#result")).to_have_text("Wrong order")
        locate("#actual").click()
        locate("#slider").press("Home")
        expect(locate("#trip")).to_have_value("1")
        expect(locate("#prev")).to_be_disabled()
        locate("#next").click()
        assert inspect(record)["index"] == 2
        locate("#slider").press("End")
        expect(locate("#next")).to_be_disabled()
        locate("#find").select_option("allowed")
        assert inspect(record)["byte"]["level"] == 4
        for name in record["policies"]:
            locate("#policy").select_option(name)
            inspect(record, name)
        locate("#find").select_option("helps")
        expect(locate("#notice")).to_be_visible()
        locate("#policy").select_option("constrained")
        locate(".audit summary").click()
        expect(locate("#risk")).to_contain_text("16/5201")
        second = refresh(lambda: locate("#key").select_option("6789"))
        assert second["key"] == "6789"
        inspect(second)
        independent = refresh(lambda: locate("#schedule").select_option("independent"))
        assert independent["schedule"] == "independent"
        expect(locate("#secondary")).to_contain_text("Averaging")
        def enter(n):
            locate("#stream").fill(n)
            locate("#stream").press("Enter")
        last = refresh(lambda: enter("160"))
        assert last["stream"] == 160
        inspect(last)
        assert refresh(lambda: enter("999"))["stream"] == 160
        for query in ("key=8888", "stream=0", "schedule=drift&schedule=independent", "omit=frame"):
            resp = page.request.get(base+"/api/gate?"+query)
            assert resp.status == 400 and resp.json()["error"]
        assert not errors, errors
        # Inject a benign unverified reply. Stale predictions must disappear until recovery.
        page.route("**/api/gate?*", lambda route: route.fulfill(json={"traceVerified": False}))
        locate("#key").select_option("0123")
        expect(locate("#status")).to_have_text("Offline")
        expect(locate("#work")).to_be_hidden()
        expect(locate("#track")).to_be_hidden()
        expect(locate("#export")).to_be_disabled()
        page.unroute("**/api/gate?*")
        refresh(lambda: enter("2"))
        expect(locate("#work")).to_be_visible()
        assert not errors, errors
        app.close()
        print("Memory lab passed on both alphabets, both schedules, six rules and", len(widths), "widths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8804")
    parser.add_argument("--browser")
    parser.add_argument("--screenshot", type=Path)
    run(**vars(parser.parse_args()))
