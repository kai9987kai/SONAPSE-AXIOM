"""Exercise the workbench in a real Chromium browser against a running local server."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8788")
    parser.add_argument("--browser", help="installed Chrome or Edge executable")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--train", action="store_true", help="start a real bounded smoke run")
    args = parser.parse_args()
    errors = []
    with sync_playwright() as pw, TemporaryDirectory(prefix="axiom-dashboard-") as directory:
        browser = pw.chromium.launch(headless=True, executable_path=args.browser)
        page = browser.new_page(viewport={"width": 1360, "height": 980}, accept_downloads=True)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url)
        expect(page.locator("#connection")).to_have_text("Local runtime online")
        expect(page.locator("#trace-status")).to_have_text("Trace verified")
        assert page.locator("#routes li").count() >= 3
        initial_task = page.locator("#task").inner_text()
        with page.expect_response(lambda r: r.url.endswith("/api/run")):
            page.get_by_label("Circuit", exact=True).uncheck()
        expect(page.locator("#routes")).to_contain_text("no enabled execution module")
        expect(page.locator("#task")).to_have_text(initial_task)
        with page.expect_response(lambda r: r.url.endswith("/api/run")):
            page.get_by_label("Circuit", exact=True).check()
        expect(page.locator("#routes")).to_contain_text("verified INT8 threshold graph")
        page.get_by_label("Precision").select_option("2")
        page.get_by_role("button", name="Run paired trial").click()
        page.locator("#activations").wait_for(state="attached")
        expect(page.locator("#activations")).to_contain_text('"bits": 2')
        page.get_by_role("button", name="Verify").click()
        expect(page.locator("#audit-summary")).to_contain_text("8,448 circuit operand cases checked")
        page.get_by_role("button", name="Play", exact=True).click()
        expect(page.locator("#tick-label")).not_to_contain_text("Tick 1/")
        page.get_by_role("button", name="Pause", exact=True).click()
        with page.expect_download() as saved:
            page.get_by_role("link", name="Export checkpoint").click()
        archive = Path(directory) / "package.zip"
        saved.value.save_as(archive)
        page.locator("#import").set_input_files(archive)
        expect(page.locator("#audit-summary")).to_have_text("Imported and verified")
        assert page.locator("#model").input_value().startswith("dashboard-state/import-")
        expect(page.locator("#bars progress").first).to_be_visible()
        if args.train:
            with page.expect_response(lambda response: response.url.endswith("/api/experiments")) as job:
                page.get_by_role("button", name="Train smoke run").click()
            identifier = job.value.json()["id"]
            expect(page.locator("#training-status")).to_have_text("Smoke run complete", timeout=90000)
            page.locator("#record").select_option(identifier)
            expect(page.locator("#bars progress").first).to_be_visible()
        page.set_viewport_size({"width": 393, "height": 852})
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        if args.screenshot:
            page.set_viewport_size({"width": 1360, "height": 980})
            page.locator("#audit-raw").evaluate("(el) => { el.hidden = true; }")
            page.get_by_label("Precision").select_option("4")
            with page.expect_response(lambda response: response.url.endswith("/api/run")):
                page.locator("#model").select_option("exports/AXIOM-NANO")
            expect(page.locator("#activations")).to_contain_text('"bits": 4')
            page.screenshot(path=str(args.screenshot), full_page=True)
        if errors:
            raise RuntimeError(errors)
        browser.close()
    print("Passed browser checks for live trace, intervention, precision, audit, rollout, assets and mobile layout.")
    if args.train:
        print("Started a CPU smoke experiment and inspected its completed report in the browser.")


if __name__ == "__main__":
    main()
