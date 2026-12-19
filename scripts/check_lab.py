"""Test the local calibration lab in an isolated browser with real API calls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8788")
    parser.add_argument("--browser")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    errors = []
    with sync_playwright() as pw, TemporaryDirectory(prefix="axiom-lab-") as temp:
        browser = pw.chromium.launch(headless=True, executable_path=args.browser)
        page = browser.new_page(viewport={"width": 1380, "height": 980}, accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(args.url)
        expect(page.locator("#connection")).to_have_text("Local runtime online")
        page.get_by_role("link", name="Calibration lab").click()
        expect(page.locator("#connection")).to_have_text("Local CPU online")
        expect(page.locator("#comparison progress")).to_have_count(6)
        expect(page.locator("#bits")).to_have_text("4.58 bits")
        expect(page.locator("#matrix tbody td")).to_have_count(16)
        expect(page.locator("#truth")).to_be_hidden()
        expect(page.locator("#error")).to_be_hidden()

        def action(selector, option=None):
            with page.expect_response(lambda r: r.url.endswith("/api/lab/trial")) as reply:
                if option is None:
                    page.locator(selector).click()
                else:
                    page.locator(selector).select_option(option)
            data = reply.value.json()
            expect(page.locator("#progress")).to_have_text(f"{data['count']} / 8 replies")
            expect(page.locator("#live")).to_have_attribute("aria-busy", "false")
            expect(page.locator("#bits")).to_have_text(f"{data['uncertainty_bits']:.2f} bits")
            expect(page.locator("#history tbody tr")).to_have_count(data["count"])
            return data

        action("#ask")
        result = action("#ask")
        assert result["count"] == 2 and result["rule"] is None and result["correct"] == 16
        assert result["control_correct"] == 8
        if args.screenshots:
            args.screenshots.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=str(args.screenshots / "lab.png"), full_page=True)
        for width in (1360, 1024, 810, 768, 601, 480, 393, 360, 320):
            page.set_viewport_size({"width": width, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            if width == 393 and args.screenshots:
                page.screenshot(path=str(args.screenshots / "lab-mobile.png"), full_page=True)
        page.set_viewport_size({"width": 1360, "height": 980})
        revealed = action("#reveal")
        assert result["distribution"] == revealed["distribution"]
        expect(page.locator("#matrix .true")).to_have_count(4)
        expect(page.locator("#truth")).to_contain_text("0 → Max")
        action("#reveal")
        with page.expect_download() as download:
            page.locator("#export").click()
        trace = Path(temp) / "trial.json"
        download.value.save_as(trace)
        assert json.loads(trace.read_bytes()) == result
        with page.expect_download() as download:
            page.get_by_role("link", name="Download verified model").click()
        archive = Path(temp) / "glyph.zip"
        download.value.save_as(archive)
        with ZipFile(archive) as z:
            assert sha256(z.read("glyph.axg")).hexdigest() == result["model_sha256"]
        altered = action("#corrupt")
        assert altered["events"][0]["corrupted"] and altered["distribution"] != result["distribution"]
        assert action("#corrupt") == result
        action("#undo")
        assert action("#ask") == result
        action("#finish")
        expect(page.locator("#ask")).to_be_disabled()
        action("#next")
        assert action("#previous")["episode"] == 0
        for value in ("random", "fixed", "short_count", "information", "manual"):
            assert action("#policy", value)["policy"] == value
        for symbol in "abc":
            edited = action("#" + symbol, "0")
        assert edited["events"][0]["expected_gain_bits"] < 1e-12
        assert action("#ask")["uncertainty_bits"] > 4.58
        action("#reset")
        page.locator("#noise").select_option("modelled")
        page.locator("#alphabet").select_option("6789")
        page.locator("#budget").select_option("4")
        expect(page.locator("#timing")).to_contain_text("48.5")
        page.locator("#sample").click()
        expect(page.locator("#readout")).to_have_text("Model reads 0")
        page.locator("#clear").click()
        expect(page.locator("#ink progress")).to_have_count(0)
        pad = page.locator("#pad")
        pad.scroll_into_view_if_needed()
        box = pad.bounding_box()
        page.mouse.move(box["x"] + 80, box["y"] + 20)
        page.mouse.down()
        page.mouse.move(box["x"] + 90, box["y"] + 165, steps=12)
        page.mouse.up()
        expect(page.locator("#ink progress")).to_have_count(4)
        expect(page.locator("#error")).to_be_hidden()
        assert not errors, errors
        browser.close()
    print("Lab passed. Live, manual, reveal, noise, undo, paired replay, downloads, evidence, drawing and 9 widths.")


if __name__ == "__main__":
    main()
