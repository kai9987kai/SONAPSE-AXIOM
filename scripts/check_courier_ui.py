"""Exercise local Courier, intervention, playback and verified model downloads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright, expect


def run(url, browser, screenshots):
    base = url.rstrip("/")
    errors = []
    with sync_playwright() as pw, TemporaryDirectory(prefix="courier-ui-") as scratch:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(viewport={"width": 1380, "height": 980}, accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("request", lambda r: errors.append(r.url) if not r.url.startswith((base+"/", "blob:")) else None)
        page.set_default_timeout(15000)

        def update(action):
            with page.expect_response(lambda r: r.url.endswith("/api/courier/trial")) as pending:
                action()
            response = pending.value
            assert response.ok, response.text()
            expect(page.locator("#workspace")).to_have_attribute("aria-busy", "false")
            expect(page.locator("#error")).to_be_hidden()
            expect(page.locator("#workspace")).to_be_visible()
            return response.json()

        def download(selector):
            with page.expect_download() as event:
                page.locator(selector).click()
            path = Path(scratch)/event.value.suggested_filename
            event.value.save_as(path)
            return path.read_bytes()

        home = update(lambda: page.goto(base+"/courier"))
        assert home["methods"]["ordinal"]["success"] and not home["methods"]["frame"]["success"]
        assert len(home["methods"]) == 10
        expect(page.locator("#connections button")).to_have_count(16)
        expect(page.locator("#connections canvas")).to_have_count(4)
        widths = (1440, 1200, 1050, 980, 930, 820, 768, 761, 720, 601, 540, 500, 430, 393, 360, 320)
        for w in widths:
            page.set_viewport_size({"width": w, "height": 980})
            if screenshots and w in (1440, 393):
                screenshots.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=screenshots/("courier"+("-mobile" if w == 393 else "")+".png"), full_page=True)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
        page.set_viewport_size({"width": 1330, "height": 920})
        assert json.loads(download("#export")) == home
        assert sha256(download("#model")).hexdigest() == home["sensors"]["model_sha256"]
        assert home["integer"]["strict"] and int(home["integer"]["candidate_mass"]) > 2**53
        expect(page.locator("#proofBars meter")).to_have_count(3)
        expect(page.locator("#proofBars")).to_contain_text(format(int(home["integer"]["candidate_mass"]), ","))
        page.click("#proofDetail summary")
        assert sha256(download("#axf")).hexdigest() == home["integer"]["sha256"]
        route = update(lambda: page.click("#useFixed"))
        assert route["config"]["method"] == "fixed" and route["integer"] == home["integer"]
        assert int(route["decision"]["state_hex"], 16) == route["integer"]["after"]
        update(lambda: page.select_option("#method", "ordinal"))
        page.click("#play")
        expect(page.locator("#counter")).to_have_text(re.compile(r"^[1-9] / "))
        page.click("#play")
        old = int(page.input_value("#tick"))
        page.click("#step")
        assert int(page.input_value("#tick")) == old+1
        page.click("#prevStep")
        assert int(page.input_value("#tick")) == old
        page.locator("#tick").press("Home")
        assert page.input_value("#tick") == "0"
        page.uncheck("#reveal")
        page.click("#diagnostics summary")
        expect(page.locator("#hash")).to_contain_text(home["sensors"]["model_sha256"])
        chosen = home["decision"]["matrix"][0].index(1.)
        blocked = update(lambda: page.locator("#connections button").nth(chosen).click())
        assert blocked["decision"]["fallback"] and blocked["decision"]["matrix"][0][chosen] == 0
        assert home["sensors"] == blocked["sensors"]
        same = update(lambda: page.click("#unblock"))
        assert same["decision"] == home["decision"]
        result = update(lambda: page.locator('[data-method="frame"]').click())
        assert result["config"]["method"] == "frame" and result["decision"]["support"] == 24
        result = update(lambda: page.check("#reset"))
        assert result["sensors"]["frames"] == 1
        result = update(lambda: page.select_option("#map", "forget"))
        assert result["config"]["map"] == "forget"
        result = update(lambda: page.click("#restoreAll"))
        assert result["history"] == home["history"]
        result = update(lambda: page.click("#next"))
        assert result["config"]["case"] == 5
        result = update(lambda: page.click("#back"))
        assert result["config"]["case"] == 4
        for control, value in [("corpus", "followup"), ("schedule", "independent"), ("alphabet", "6789"),
                               ("method", "byte"), ("map", "survey"), ("schedule", "forced")]:
            result = update(lambda: page.select_option("#"+control, value))
            assert result["config"][control] == value
        page.fill("#case", "512")
        result = update(lambda: page.locator("#case").press("Enter"))
        expect(page.locator("#next")).to_be_disabled()
        assert result["sensors"]["frames"] == 128
        assert len(result["decision"]["state_hex"]) == 2
        assert sha256(download("#model")).hexdigest() == result["sensors"]["model_sha256"]
        result = update(lambda: page.select_option("#corpus", "crossed"))
        assert result["config"]["schedule"] == "drift" and result["cases"] == 5120
        expect(page.locator("#streamTiles button")).to_have_count(40)
        page.select_option("#opponent", "bayes")
        expect(page.locator("#wins")).to_contain_text("/ 40")
        page.set_viewport_size({"width": 360, "height": 940})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        result = update(lambda: page.locator("#streamTiles button").nth(39).click())
        assert result["config"]["case"] == 4993 and result["sensors"]["frames"] == 1
        result = update(lambda: page.select_option("#alphabet", "0123"))
        result = update(lambda: page.select_option("#schedule", "independent"))
        page.fill("#case", "5120")
        result = update(lambda: page.locator("#case").press("Enter"))
        assert result["sensors"]["frames"] == 128 and result["world"]["side"] == 15
        route = update(lambda: page.locator('[data-method="fixed"]').click())
        assert route["methods"]["fixed"]["archive_word"] == route["integer"]["word"]
        assert route["methods"]["fixed"]["historical"]["n"] == 20
        assert sha256(download("#axf")).hexdigest() == route["integer"]["sha256"]
        blocked = update(lambda: page.locator("#connections button").nth(0).click())
        assert blocked["integer"]["after"] == route["integer"]["after"]
        assert blocked["decision"]["matrix"][0][0] == 0
        update(lambda: page.click("#unblock"))
        if screenshots:
            page.set_viewport_size({"width": 1380, "height": 980})
            page.locator("#crossing").screenshot(path=screenshots/"courier-crossed.png")
            page.locator("#routeProof").screenshot(path=screenshots/"courier-proof.png")
        wrong = update(lambda: page.click("#wrongWinner"))
        assert wrong["integer"]["strict"] and not wrong["methods"]["fixed"]["correct"]
        tied = update(lambda: page.click("#tiedWinner"))
        assert tied["integer"]["candidate_mass"] == tied["integer"]["rival_mass"]
        assert not tied["integer"]["strict"]
        assert not errors, errors
        app.close()
        print("Courier verified", len(widths), "widths, three archives, interventions, playback, traces and both models")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser")
    p.add_argument("--url", default="http://127.0.0.1:8801")
    p.add_argument("--screenshots", type=Path)
    run(**vars(p.parse_args()))
