"""Headless check of the interactive page: no JS errors, every what-if answer renders,
and moving the controls changes the answers.

Run after `quarto render report.qmd`:  python test_page.py [libs_dir]
libs_dir (optional): a node_modules folder with d3, @observablehq/plot, @observablehq/inputs,
htl, topojson-client and world-atlas, served in place of the jsdelivr CDN (for offline machines).
"""
import functools
import http.server
import json
import re
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent
LIBS = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def serve():
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    h.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def cdn(route):
    m = re.match(r"https://cdn\.jsdelivr\.net/npm/((?:@[^/]+/)?[^@/]+)(?:@[^/]*)?(/.*)?$", route.request.url)
    pkg, path = m.group(1), (m.group(2) or "").lstrip("/")
    base = LIBS / pkg
    meta = json.loads((base / "package.json").read_text()) if (base / "package.json").exists() else {}
    main_file = meta.get("jsdelivr") or meta.get("unpkg") or meta.get("main") or "index.js"
    f = base / (path if path and path != "+esm" else main_file)
    if not f.exists() and path.endswith(".js"):  # version layout differs: fall back to the package's main file
        f = base / main_file
    if not f.exists():
        print("missing from local libs:", route.request.url)
        return route.abort()
    ctype = "application/json" if f.suffix == ".json" else "application/javascript"
    route.fulfill(status=200, body=f.read_bytes(), headers={"content-type": ctype, "access-control-allow-origin": "*"})


def answers(page):
    return [t.strip() for t in page.locator(".qa").all_inner_texts()]


def main():
    port = serve()
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1200, "height": 900})
        if LIBS:
            page.route("https://cdn.jsdelivr.net/npm/**", cdn)
            # MathJax's polyfill is not needed by modern Chrome; stub it offline
            page.route("https://cdnjs.cloudflare.com/polyfill/**", lambda r: r.fulfill(status=200, body="", headers={"content-type": "application/javascript"}))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto(f"http://127.0.0.1:{port}/report.html")
        try:
            page.wait_for_function("document.querySelectorAll('.qa').length >= 6", timeout=60000)
        except Exception:
            print("page did not finish:", page.locator(".observablehq--error").all_inner_texts()[:5], errors[:8])
            raise
        page.wait_for_timeout(1500)
        a0 = answers(page)
        assert len(a0) == 6 and all(len(a) > 80 for a in a0), a0
        assert not page.locator(".observablehq--error").count(), page.locator(".observablehq--error").all_inner_texts()
        page.screenshot(path="/tmp/page_default.png", full_page=True)

        # yellow bar: another harbour and +50 cm of sea level change every harbour-specific answer
        page.locator(".assumptions select").select_option(label="Rødbyhavn")
        rng = page.locator(".assumptions input[type=range]")
        rng.fill("50")
        rng.dispatch_event("input")
        page.wait_for_timeout(1500)
        a1 = answers(page)
        changed = [i for i in range(6) if a1[i] != a0[i]]
        assert set(changed) >= {0, 1, 2, 3, 5}, changed  # Q5 has its own harbour choice
        assert "Rødbyhavn" in a1[0] and "+50 cm" in a1[0], a1[0]

        # each question's own control
        def pick(group, option):
            form = page.locator("form", has_text=group)
            form.get_by_text(option, exact=True).click()
        pick("Plan for a 1-in", "1,000")
        pick("Model knowledge", "After the storm")
        pick("Expert view", "Lighter tail (ξ ≈ −0.1)")
        r2 = page.locator("form", has_text="Sea-level rise (cm)").locator("input[type=range]")
        r2.fill("80")
        r2.dispatch_event("input")
        page.wait_for_timeout(1500)
        a2 = answers(page)
        assert "1-in-1,000-year" in a2[0], a2[0]
        assert "dashed grey line" in a2[4], a2[4]
        assert "lighter tail" in a2[5], a2[5]
        assert "+80 cm" in a2[1], a2[1]
        page.screenshot(path="/tmp/page_changed.png", full_page=True)
        b.close()
    assert not errors, errors
    print("page ok:", len(a0), "answers, controls update them, no errors")
    for a in a1:
        print("-", a[:220].replace("\n", " "))


if __name__ == "__main__":
    main()
