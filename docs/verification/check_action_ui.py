"""Check the offline proof explorer in an isolated browser context."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
HTML = HERE / "decision-lab.html"
WIDTHS = (1440, 1200, 980, 880, 820, 811, 810, 768, 601, 540, 500, 480, 430, 393, 360, 320)


def check(browser, image):
    errors = []
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(viewport={"width": 1250, "height": 970}, offline=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda s: errors.append(s.text) if s.type == "error" else None)
        page.on("request", lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None)
        page.goto(HTML.as_uri())
        page.set_default_timeout(8000)

        def text(field):
            return page.locator("#"+field).text_content()

        assert text("anyWord") == "3210" and text("lexWord") == "3201"
        if image:
            page.screenshot(path=image, full_page=True)
        page.locator("#swap").click()
        assert text("anyWord") == text("lexWord") == "3201"
        page.locator('[data-side="-1"]').click()
        assert text("anyWord") == text("lexWord") == "3210"
        page.locator('[data-side="1"]').click()
        assert text("anyWord") == text("lexWord") == "3201"
        page.locator("#range").press("End")
        assert text("position") == "Prior 145 of 145"
        page.locator("#range").press("Home")
        assert text("position") == "Prior 1 of 145"
        page.locator("#prev").click()
        assert text("pair") == "5 / 72"
        page.locator("#next").click()
        page.locator("#reset").click()
        page.locator("summary").click()
        with page.expect_download() as waiting:
            page.locator("#download").click()
        downloaded = Path(tmp)/"case.json"
        waiting.value.save_as(downloaded)
        data = json.loads(downloaded.read_bytes())
        assert data["matchingSums"] == 72 and data["anyCode"] == 6 and data["lexCode"] == 11
        assert sum(data["weights"]) == data["total"]
        for width in WIDTHS:
            page.set_viewport_size({"width": width, "height": 890})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
            assert page.evaluate("""() => Array.from(document.querySelectorAll('.panel,.choice,.step,button,pre'))
                .every(n => n.scrollWidth <= n.clientWidth + 1)"""), width
            if width == 393 and image:
                page.screenshot(path=image.with_name(image.stem+"-mobile.png"), full_page=True)
        cases = page.evaluate("""() => {
            let count = 0, disagreements = 0;
            for (let n=0; n<145; n++) for (let k=0; k<72; k++) for (const flip of [true,false]) {
                const d = compute(n,k,flip);
                const a = d.evenWire.map(i=>d.camera[i]).join("");
                const b = d.oddWire.map(i=>d.camera[i]).join("");
                const any = d.evenWeight >= d.oddWeight ? a : b;
                const lex = d.evenWeight===d.oddWeight ? [a,b].sort()[0] : any;
                if (d.matchingSums!==72 || d.anyWord!==any || d.lexWord!==lex ||
                        d.lexCode!==n || d.anyCode!==Math.floor((n+1)/2)) throw Error("decision mismatch");
                if (lex!==any) disagreements++;
                count++;
            }
            return {count,disagreements,cuts:pairs.map(p=>p.cut)};
        }""")
        ref = json.loads((HERE/"action-code-result.json").read_bytes())["hard"]
        assert cases.pop("cuts") == ref["pair_thresholds"]
        assert cases == {"count": 20880, "disagreements": 72}
        assert not errors, errors
        receipt = {"cases": cases, "widths": WIDTHS, "offline": True, "case_export": True,
                   "browser": app.version, "html_sha256": sha256(HTML.read_bytes()).hexdigest(),
                   "test_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
        app.close()
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    out = check(args.browser, args.image)
    print(out)
    if args.record:
        with args.record.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(out, file, indent=2, sort_keys=True)
            file.write("\n")
