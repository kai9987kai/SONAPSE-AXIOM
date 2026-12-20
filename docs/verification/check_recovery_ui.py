"""Check every legal program in the offline recovery explorer against Python."""
import argparse
from collections import Counter
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

from docs.verification.recovery import RECORD, ROOT, BOUND, digest, crossing, limit, read, require

HERE = RECORD.parent
HTML = HERE/"recovery-lab.html"
SIZES = [1420, 1170, 980, 880, 831, 824, 731, 680, 560, 520, 460, 390, 360, 320]


def evaluate(browser, screenshot):
    errors = []
    report = read(RECORD)
    seen = Counter()
    cases = []
    for holds in combinations_with_replacement((3, 5, 7, 9), 4):
        for ups in product(range(1, 7), repeat=4):
            if any(a > b for a, b in zip(ups, (holds[0], *holds[:3]))):
                continue
            rule = bytes(u*16+h for u, h in zip(ups, holds))
            risk = limit(rule)
            first = crossing(rule)[0] if risk <= BOUND else "rejected"
            cases.append([rule.hex(), str(risk), str(first)])
            seen[str(first)] += 1
    require(seen.pop("rejected") == 15828 and seen == report["bound"]["distribution"], "full grid")
    with sync_playwright() as pw:
        app = pw.chromium.launch(executable_path=browser, headless=True)
        page = app.new_page(viewport={"width": 1280, "height": 1024}, offline=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.on("request", lambda req: errors.append(req.url) if req.url.startswith(("http:", "https:")) else None)
        page.goto(HTML.as_uri())
        page.set_default_timeout(9000)
        locate = page.locator
        expect(locate("#passage")).to_have_text("13 readings")
        expect(locate("#fraction")).to_have_text("16/5201")
        expect(locate("#ratio")).to_have_text(report["bound"]["fits"][0]["after"])
        expect(locate("#chart polyline")).to_have_count(1)
        if screenshot:
            screenshot.parent.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=screenshot, full_page=True)
        for j, key in enumerate(("0123", "6789")):
            first = report["groups"][key]["bursts"]["by_lag"][0]["methods"]
            observed = [first["exg"]["open"], first["exg"]["outside"], first["clear_level"]["outside"]]
            labels = locate("#recorded .mini").nth(j).locator(":scope > *").all_text_contents()
            require(list(map(int, labels[1:])) == observed, "historical labels")
        for w in SIZES:
            page.set_viewport_size({"width": w, "height": 960})
            require(page.evaluate("document.documentElement.scrollWidth<=innerWidth"), "width "+str(w))
            locate("#step").press("Home")
            expect(locate("#current")).to_have_text("100.000000%")
            locate("#step").press("End")
            require(page.evaluate("document.documentElement.scrollWidth<=innerWidth"), "fraction "+str(w))
        for code, caption in (("33333333", "4 readings"), ("13233729", "36 readings"),
                              ("19191919", "Limit only"), ("69696969", "Above cap")):
            locate("#preset").select_option(code)
            expect(locate("#passage")).to_have_text(caption)
        locate("#program").fill("aa bb cc dd")
        locate("#program").press("Enter")
        expect(locate("#feedback")).to_be_visible()
        expect(locate("#result")).to_be_hidden()
        locate("#program").fill("23232727")
        locate("#program").press("Enter")
        expect(locate("#result")).to_be_visible()
        expect(locate("#feedback")).to_be_hidden()
        failures = page.evaluate("""rows => rows.filter(([code, bound, first]) => {
            const item=controller(code);
            const status = !item.allowed ? "rejected" : item.asymptotic ? "asymptotic" : String(item.start);
            return status!==first || ratio(item.bound)!==bound;
        }).slice(0,3)""", cases)
        require(not failures, "browser versus Python "+str(failures))
        require(not errors, "offline console "+str(errors))
        app.close()
    return {"programs": len(cases), "widths": SIZES, "mismatches": 0, "network_requests": 0,
            "sources": {p.relative_to(ROOT).as_posix(): digest(p) for p in (RECORD, HTML, Path(__file__).resolve())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    result = evaluate(args.browser, args.screenshot)
    if args.record:
        with args.record.open("x", encoding="utf8", newline="\n") as out:
            json.dump(result, out, sort_keys=True, indent=2)
            out.write("\n")
    print(result)
