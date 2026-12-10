"""Browser behaviour: the diagnostics board (viz/jarvis.html, local only; roadmap Epic 8).

The static test server has no API, so `/api/*` is answered here with the board's REAL
read (`diagnostics.board()`), and the page must draw what it holds and compute nothing.
"""
from __future__ import annotations
import json
import pytest
from manamap import diagnostics
from conftest_viz import _record

pytestmark = pytest.mark.browser


def _open(browser, viz_server, doc=None):
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors: list[str] = []
    add = _record(errors)
    page.on("pageerror", lambda e: add(e))
    if doc is not None:
        body = json.dumps({"ok": True, "command": "diagnostics", "result": doc})
        page.route("**/api/health", lambda r: r.fulfill(
            status=200, content_type="application/json", body='{"result": {"ok": true}}'))
        page.route("**/api/", lambda r: r.fulfill(
            status=200, content_type="application/json", body='{"commands": ["diagnostics"]}'))
        page.route("**/api/diagnostics*", lambda r: r.fulfill(
            status=200, content_type="application/json", body=body))
    page.goto(f"{viz_server}/viz/jarvis.html")
    page.js_errors = errors
    return page


def test_the_board_draws_what_the_server_read(browser, viz_server):
    doc = diagnostics.board()
    page = _open(browser, viz_server, doc)
    try:
        page.wait_for_function("() => window.JarvisBoard && JarvisBoard.data", timeout=15_000)
        routes = [n for n in doc["routes"]["nodes"] if n["kind"] == "route"]
        assert page.locator(".jb-route").count() == len(routes)
        assert page.locator(".jb-agent").count() == len(doc["routes"]["nodes"]) - len(routes)
        assert page.locator(".jb-edge").count() == len(doc["routes"]["edges"])
        if "open" in doc["findings"]:
            assert page.locator(".jb-finding").count() == doc["findings"]["open"]
        if "roots" in doc["jobs"]:
            assert page.locator(".jb-job").count() == doc["jobs"]["n"]

        # Hovering a route lights exactly its own edges.
        swap = next(n for n in routes if n["key"] == "swap")
        mine = sum(1 for e in doc["routes"]["edges"] if e["from"] == swap["id"])
        page.hover(f".jb-route[data-route='{swap['id']}']")
        page.wait_for_function(f"() => document.querySelectorAll('.jb-edge.is-lit').length === {mine}")
        assert page.js_errors == []
    finally:
        page.close()


def test_without_a_server_the_board_says_it_is_local_only(browser, viz_server):
    page = _open(browser, viz_server)
    try:
        page.wait_for_function("() => !document.getElementById('jbAbsent').hidden", timeout=15_000)
        assert page.locator("#jbBoard").is_hidden()
        assert page.js_errors == []
    finally:
        page.close()
