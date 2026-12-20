"""Check the offline delivery explorer against the independent score file in Chromium."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from scripts.deployment_report import EXPORT, HTML, OUT, read, digest, build
from scripts.check_offline_motion import WIDTHS
from scripts.route_report import LABELS


def verify(file, browser=None, screenshot=None):
    if not __debug__:
        raise RuntimeError("run without Python optimisation")
    assert file.read_bytes() == build()[HTML]
    scores = read(OUT/"receipt.json")["groups"]
    checked = 0
    with sync_playwright() as pw, TemporaryDirectory(prefix="axiom-deliveries-") as tmp:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(offline=True, accept_downloads=True, viewport={"width":1350, "height":1040})
        errors, network = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("request", lambda r: network.append(r.url) if not r.url.startswith(("file:", "blob:", "data:", "about:")) else None)
        page.set_default_timeout(10000)
        page.goto(file.resolve().as_uri())
        loc = page.locator
        expect(loc("#error")).to_be_hidden()
        expect(loc("#rows tr")).to_have_count(8)
        if screenshot:
            page.screenshot(path=str(screenshot), full_page=True)
        for width in WIDTHS:
            page.set_viewport_size({"width":width, "height":900})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
            for selector in ["table", ".choices", ".board", ".stats", "nav", "article"]:
                assert loc(selector).first.evaluate("e=>e.scrollWidth<=e.clientWidth+1"), (width,selector)
                box = loc(selector).first.bounding_box()
                assert box["x"] >= 0 and box["x"]+box["width"] <= width+.1, (width,selector,box)
        page.set_viewport_size({"width":1150,"height":865})
        for key in ("all", *scores):
            loc("#panel").select_option(key)
            src = list(scores.values()) if key=="all" else [scores[key]]
            n = sum(g["n"] for g in src)
            for j, arm in enumerate(LABELS):
                def total(field):
                    return sum(g["arms"][arm][field] for g in src)
                if j%2:
                    loc("#policy").select_option(arm)
                else:
                    loc("#row-"+arm+" button").click()
                expect(loc("#row-"+arm+" button")).to_have_attribute("aria-pressed","true")
                expect(loc("#policy")).to_have_value(arm)
                for element, expected in (("delivered", total("delivered")), ("returned", total("returned")),
                                          ("timeout", n-total("returned")), ("actions",total("actions")),
                                          ("wrong",total("wrong_order_returns")), ("ceiling",sum(g["correct"] for g in src))):
                    expect(loc("#"+element)).to_have_text(f"{expected:,}")
                expect(loc("#paired")).to_have_text(f"{total('gained'):,} / {total('lost'):,}")
                pct = 100*total("delivered")/n
                actual = float(loc("#accuracy").inner_text().split("%")[0])
                assert abs(pct-actual) <= .000500001
                if len(src)==1 and arm!="local":
                    text = loc("#interval").inner_text()
                    effect = src[0]["arms"][arm]["versus_local"]
                    for value in (effect["mean"],*effect["ci95"]):
                        assert f"{value*100:.3f}" in text, (key, arm, value, text)
                checked += 1
        with page.expect_download() as event:
            loc("#csv").click()
        path = Path(tmp)/"table.csv"
        event.value.save_as(path)
        assert path.read_bytes() == (OUT/"streams.csv").read_bytes()
        expect(loc("#digest")).to_have_text(digest(path))
        for index, case in enumerate(read(EXPORT/"route-streams.json")["examples"]):
            width = (1280,390,320)[index]
            page.set_viewport_size({"width":width,"height":890})
            button = loc("button[data-case='"+str(case["trip"])+"']")
            button.click()
            dialog = loc("#replay")
            expect(dialog).to_be_visible()
            assert dialog.evaluate("el=>el.scrollWidth<=el.clientWidth+1")
            frame = page.frame_locator("#view")
            expect(frame.locator("#board")).to_contain_text("Trip "+str(case["trip"]))
            expect(frame.locator("#group")).to_have_value(case["schedule"])
            expect(frame.locator("#status")).to_contain_text("checked")
            for policy in ("bank","wait"):
                frame.locator("#policy").select_option(policy)
                outcome = ("Timed out" if not case["metrics"][policy][0] else
                           "Delivered" if case["prediction"]==case["reference"] else "Wrong order")
                expect(frame.locator("#outcome")).to_have_text(outcome)
            with page.expect_download() as event:
                loc("#separate").click()
            path = Path(tmp)/case["file"]
            event.value.save_as(path)
            assert digest(path)==case["sha256"]
            if index == 1:
                page.keyboard.press("Escape")
            else:
                loc("#close").click()
            expect(dialog).to_be_hidden()
            expect(button).to_be_focused()
        page.locator('a[href="#methods"]').click()
        expect(loc("#digest")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        # Benign integrity fixture in a temporary copy. A forged stream count must stop rendering.
        mutated = Path(tmp)/"duplicate.html"
        data = file.read_bytes()
        prefix = b"0123,drift,211,1,local,128,"
        assert data.count(prefix) == 1
        mutated.write_bytes(data.replace(prefix, b"0123,drift,211,2,local,128,", 1))
        page.goto(mutated.as_uri())
        expect(loc("#error")).to_contain_text("invalid stream")
        expect(loc("#csv")).to_be_disabled()
        assert not errors and not network, (errors, network)
        engine = app.version
        app.close()
    return {"format":"axiom-deployment-view-test-v1","html_sha256":digest(file),
            "checker_sha256":digest(Path(__file__)), "browser":engine,"widths":list(WIDTHS),
            "filter_policy_pairs":checked,"verified_downloads":4,"paired_recordings":3,"duplicate_rejected":True,
            "external_requests":len(network),"errors":len(errors),"utc":datetime.now(timezone.utc).isoformat()}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser")
    p.add_argument("--file",type=Path,default=EXPORT/HTML)
    p.add_argument("--screenshot",type=Path)
    p.add_argument("--record",type=Path)
    args=p.parse_args()
    if args.record and args.record.exists():
        raise FileExistsError(args.record)
    result=verify(args.file,args.browser,args.screenshot)
    print(result)
    if args.record:
        with args.record.open("x",encoding="utf8",newline="\n") as fp:
            json.dump(result,fp,indent=2,sort_keys=True)
            fp.write("\n")
