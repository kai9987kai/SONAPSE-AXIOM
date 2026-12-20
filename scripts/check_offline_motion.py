"""Inspect and exercise the standalone AXN1 replay in an offline browser."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import expect, sync_playwright

WIDTHS = (1440,1280,1110,1031,1024,956,881,880,800,635,611,610,512,420,390,375,360,320)


def verify(file, browser=None, screenshot=None):
    errors=[]
    with sync_playwright() as pw, TemporaryDirectory(prefix="axn-ui-") as tmp:
        app=pw.chromium.launch(executable_path=browser,headless=True)
        page=app.new_page(viewport={"width":1340,"height":1040},offline=True,accept_downloads=True)
        page.set_default_timeout(15000)
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("console",lambda e:errors.append(e.text) if e.type=="error" else None)
        page.on("request",lambda r:errors.append(r.url) if not r.url.startswith(("file:","blob:","data:")) else None)
        page.goto(file.resolve().as_uri())
        loc=page.locator

        def sizes():
            for width in WIDTHS:
                page.set_viewport_size({"width":width,"height":895})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
                for selector in ["#grid","#mapPanel",".choose","#packet","#paths","#choices",".transport"]:
                    assert loc(selector).evaluate("el=>el.scrollWidth<=el.clientWidth+1"), (width,selector)
                    box=loc(selector).bounding_box()
                    assert 0 <= box["x"] and box["x"]+box["width"]<=width+.2,(width,selector,box)
            page.set_viewport_size({"width":1340,"height":1040})

        expect(loc("#scene")).to_be_visible()
        expect(loc("#status")).to_have_text("Offline · checked")
        expect(loc("#source")).to_contain_text("EXG1")
        expect(loc("#tick")).to_have_value("20")
        expect(loc("#predicted")).to_have_text("1021")
        expect(loc("#expected")).to_have_text("1021")
        expect(loc("#byte")).to_have_text("30 → 30")
        expect(loc("#paths tr")).to_have_count(8)
        expect(loc("#paths .active")).to_contain_text("Packed bank")
        expect(loc("#outcome")).to_have_text("Delivered")
        if screenshot:
            page.screenshot(path=str(screenshot),full_page=True)
        sizes()
        loc("#verify").click()
        expect(loc("#notice")).to_have_text("600 recorded routes matched, including 41,954 actions across all example groups.")
        data=json.loads(loc("#examples").text_content())
        for idx,record in enumerate(data["focus"]["routes"][0]):
            loc("#paths button").nth(idx).click()
            assert loc("#policy").input_value()==record.split()[0]
            with page.expect_download() as saved:
                loc("#save").click()
            path=Path(tmp)/saved.value.suggested_filename
            saved.value.save_as(path)
            assert path.read_text().splitlines()==[data["focus"]["boards"][0],record]
        loc("#policy").select_option("local")
        expect(loc("#outcome")).to_have_text("Timed out")
        expect(loc("#detect")).to_be_disabled()
        loc("#policy").select_option("six")
        expect(loc("#tick")).to_have_value("21")
        loc("#prev").click()
        expect(loc("#tick")).to_have_value("20")
        loc("#next").click()
        loc("#jump").select_option("0")
        expect(loc("#tick")).to_have_value("0")
        loc("#detect").click()
        expect(loc("#tick")).to_have_value("21")
        loc("#play").click()
        expect(loc("#tick")).not_to_have_value("21")
        loc("#play").click()
        before=loc("#grid").evaluate("el=>el.toDataURL().length")
        loc("#local").click()
        assert loc("#grid").evaluate("el=>el.toDataURL().length")!=before
        loc("#map").click()
        loc("#forward").click()
        expect(loc("#board")).to_contain_text("Trip 110")
        expect(loc("#outcome")).to_have_text("Timed out")
        loc("#policy").select_option("first")
        expect(loc("#tick")).to_have_value("51")
        loc("#forward").click()
        expect(loc("#outcome")).to_have_text("Wrong order")
        expect(loc("#predicted")).not_to_have_text(loc("#expected").text_content())
        loc("#group").select_option("6789")
        expect(loc("#source")).to_contain_text("6–9")
        assert set(loc("#predicted").text_content()) <= set("6789")
        loc("#group").select_option("0123")
        loc("#case").select_option("22")
        expect(loc("#outcome")).to_have_text("Wrong order")
        loc("#group").select_option("assigned")
        expect(loc("#board")).to_contain_text("Mission 320")
        expect(loc("#tick")).to_have_value("33")
        loc("#case").select_option("7")
        expect(loc("#board")).to_contain_text("20 × 20")
        loc("#transfer > summary").click()
        sizes()
        loc("#copy").click()
        board=loc("#inputMap").input_value()
        line=loc("#inputRoute").input_value()
        for bad,route in [("AXN2"+board[4:],line),(board,"first 256 0"),(board,line[:-1]+"Q"),
                          (board,line.replace(" "+line.split()[3]+" "," 1000 ",1)),
                          (board+" <",line),(board,"<html>")]:
            loc("#inputMap").fill(bad)
            loc("#inputRoute").fill(route)
            loc("#import").click()
            expect(loc("#issue")).to_be_visible()
            expect(loc("#board")).to_contain_text("20 × 20")
        loc("#copy").click()
        loc("#import").click()
        expect(loc("#issue")).to_be_hidden()
        expect(loc("#source")).to_have_text("Imported output")
        expect(loc("#expected")).to_have_text("Unknown")
        expect(loc("#paths tr")).to_have_count(1)
        assert not errors,errors
        print("Offline browser passed",len(WIDTHS),"widths, 600 exact traces, wrong orders, transfers, malformed inputs, "
              "playback, local mode, 8 exports and no network in",app.version)
        app.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file",type=Path,default=Path("exports/SONAPSE-AXIOM-route.html"))
    p.add_argument("--browser")
    p.add_argument("--screenshot",type=Path)
    verify(**vars(p.parse_args()))
