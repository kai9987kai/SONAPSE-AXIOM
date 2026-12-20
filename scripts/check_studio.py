"""Exercise all three offline sensor studio views against a running local server."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser")
    p.add_argument("--url", default="http://127.0.0.1:8788")
    p.add_argument("--screenshots", type=Path)
    args = p.parse_args()
    base = args.url.rstrip("/")
    errors = []
    with sync_playwright() as pw, TemporaryDirectory(prefix="studio-playwright-") as tmp:
        browser = pw.chromium.launch(executable_path=args.browser, headless=True)
        page = browser.new_page(viewport={"width": 1380, "height": 980}, accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("request", lambda r: errors.append(r.url) if not r.url.startswith((base+"/", "blob:")) else None)
        page.set_default_timeout(12000)

        def action(selector, value=None, route="sensor"):
            expected = "/api/studio/"+route
            with page.expect_response(lambda r: r.url.endswith(expected)) as pending:
                el = page.locator(selector)
                if value is None:
                    el.click()
                else:
                    el.select_option(value)
            response = pending.value
            assert response.ok, response.text()
            expect(page.locator("#"+route)).to_have_attribute("aria-busy", "false")
            expect(page.locator("#error")).to_be_hidden()
            return response.json()

        def download(selector):
            with page.expect_download() as event:
                page.locator(selector).click()
            path = Path(tmp)/event.value.suggested_filename
            event.value.save_as(path)
            return path.read_bytes()

        def widths(name):
            for width in (1380, 1120, 1024, 930, 820, 768, 601, 540, 480, 393, 360, 320):
                page.set_viewport_size({"width": width, "height": 940})
                if args.screenshots and width in (1380, 393):
                    args.screenshots.mkdir(parents=True, exist_ok=True)
                    path = args.screenshots/(name+("-mobile" if width==393 else "")+".png")
                    page.screenshot(path=str(path), full_page=True)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (name, width)
            page.set_viewport_size({"width": 1380, "height": 980})

        page.goto(base)
        first = action('a[href="/studio"]')
        assert first["frozen_replay"] and first["case"] == 3
        assert first["predictions"]["mixture"]["answer"] == first["truth"] == 7
        assert first["predictions"]["paired"]["answer"] == 4
        for selector, count in (("#voices canvas",4),("#images canvas",4),("#choices svg",8),
                                ("#steps progress",9),("#methods button",8),("#regimes progress",4)):
            expect(page.locator(selector)).to_have_count(count)
        widths("studio")
        assert json.loads(download("#export")) == first
        assert first["acquisition"]["plans"]["five"]["requests"] == []
        expect(page.locator("#requests > div")).to_have_count(4)
        expect(page.locator("#read-summary")).to_contain_text("0 of 4")
        for bad in ("", "?alphabet=0000", "?alphabet=0123&alphabet=6789", "?alphabet=..%2F"):
            assert page.request.get(base+"/api/studio/model"+bad).status == 400
        asset = download("#model-download")
        assert asset[:4] == b"AXJ1" and len(asset) == 4992
        assert sha256(asset).hexdigest() == first["acquisition"]["sha256"]
        partial = action("#read-example")
        expect(page.locator("#read-summary")).to_contain_text("2 of 4")
        assert partial["acquisition"]["plans"]["optimal_discrete"]["requests"] == [0, 2]
        assert action("#next") == first
        page.locator("#reveal").click()
        expect(page.locator("#rule")).to_contain_text("True operators")
        page.locator("#reveal").click()
        page.locator("#images button").first.click()
        expect(page.locator("#images [aria-pressed=true]")).to_have_count(1)
        changed = action("#images button:nth-child(3)")
        assert not changed["frozen_replay"] and changed["order"] == [2, 1, 0, 3]
        assert changed["voice_ids"] == first["voice_ids"]
        assert action("#restore") == first
        for method in first["predictions"]:
            if method == "mixture":
                continue
            result = action("#method", method)
            assert result["predictions"] == first["predictions"]
            expect(page.locator("#answer")).to_have_text(str(first["predictions"][method]["answer"]))
        assert action("#methods button:first-child") == first
        action("#next")
        assert action("#back") == first
        for regime in ("unrelated", "aligned", "rotation", "permutation"):
            d = action("#regime", regime)
            assert d["regime"] == regime
        for mode in ("rescue", "loss", "both", "conflict"):
            d = action(f'[data-find="{mode}"]')
            mixed, voice, paired = (d["predictions"][k]["answer"] for k in ("mixture", "voice", "paired"))
            t = d["truth"]
            assert d["filter_size"] and {"rescue": mixed==t!=voice, "loss": mixed!=t==voice,
                "both": mixed!=t and voice!=t, "conflict": mixed!=paired}[mode]
        second = action("#alphabet", "6789")
        assert second["alphabet"] == "6789"
        alt = download("#model-download")
        assert asset != alt and sha256(alt).hexdigest() == second["acquisition"]["sha256"]

        def labels(selector, value=None):
            return action(selector, value, "lesson")

        start = labels('[data-page="lesson"]')
        assert start["step"] == 0 and start["packet"] is None
        expect(page.locator("#strokes canvas")).to_have_count(16)
        labels("#ask")
        assert labels("#undo") == start
        for _ in range(4):
            part = labels("#ask")
        assert part["step"] == 4
        widths("lesson")
        complete = labels("#finish")
        assert complete["known"] == 16 and complete["coded_bits"] == 32
        assert download("#save-packet") == bytes.fromhex(complete["packet"])
        assert json.loads(download("#save-lesson")) == complete
        assert labels("#restart") == start
        labels("#lesson-alphabet", "6789")
        labels("#items", "48")
        labels("#shuffle")
        for w in (2, 3, 4):
            labels("#width", str(w))
            result = labels("#finish")
            assert result["known"] == 48 and result["width"] == w and result["seed"] == 212
        archived = action('[data-page="evidence"]', route="evidence")
        assert archived["acquisition"]["cases"] == 40960
        expect(page.locator("#read-history tr")).to_have_count(6)
        widths("evidence")
        page.locator("#hist-alphabet").select_option("6789")
        expect(page.locator("#read-population")).to_contain_text("6789")
        page.locator("#hist-regime").select_option("unrelated")
        expect(page.locator("#delta")).to_have_text("-0.27 pp")
        page.locator("#hist-control").select_option("paired")
        expect(page.locator("#delta")).to_contain_text("+44.")
        assert json.loads(download("#save-data")) == archived
        page.goto(base+"/lab")
        for strategy in ("one_extra", "second", "wide", "gain_wide"):
            page.locator("#policy").select_option(strategy)
            expect(page.locator("#connection")).to_have_text("Local CPU online")
            page.locator("#finish").click()
            expect(page.locator("#progress")).to_have_text("8 / 8 replies")
            if strategy in ("wide", "gain_wide"):
                expect(page.locator("#reply-budget")).to_contain_text("32 for")
            page.locator("#reset").click()
            expect(page.locator("#progress")).to_have_text("0 / 8 replies")
        expect(page.locator("#error")).to_be_hidden()
        assert not errors, errors
        browser.close()
    print("Verified studio, swaps, controls, filters, 3 widths of replies, packet and JSON exports, 12 viewport sizes.")


if __name__ == "__main__":
    main()
