"""Browser behaviour: the diagnostics board (viz/jarvis.html, local only; roadmap Epic 8).

The static test server has no API, so `/api/*` is answered here with the board's REAL
read (`diagnostics.board()`), and the page must draw what it holds and compute nothing.
"""
from __future__ import annotations
import pytest
from manamap import diagnostics
from kit.browser import open_page

pytestmark = pytest.mark.browser


def _open(browser, viz_server, doc=None):
    """The board with a local server that answers `doc` (None: no server)."""
    return open_page(browser, viz_server, "jarvis.html", viewport={"width": 1440, "height": 1000},
                     api=None if doc is None else {"diagnostics": doc, "term/state": {"open": False}})


def _board(tmp_path):
    """A board read from this test's own folder: two jobs (one nested) and two findings.
    The real `board()` reads whatever is on the machine, which no test should assert on."""
    import json
    now = 10_000.0
    jobs = tmp_path / "progress"
    jobs.mkdir()
    (jobs / "prepush-1.json").write_text(json.dumps(
        {"id": "prepush-1", "label": "prepush", "state": "running",
         "started_at": now - 100, "updated_at": now - 2}))
    (jobs / "pytest-2.json").write_text(json.dumps(
        {"id": "pytest-2", "label": "pytest unit", "state": "passed", "parent": "prepush-1",
         "started_at": now - 90, "updated_at": now - 50, "done": 10, "total": 10}))
    found = tmp_path / "findings.json"
    found.write_text(json.dumps({k: {"key": k, "status": "open", "kind": "queue", "deck": "d",
                                     "text": f"finding {k}", "act": "manamap pilot queue"}
                                 for k in ("a", "b")}))
    return {"at": now, "jobs": diagnostics.jobs(directory=jobs, now=now),
            "routes": diagnostics.route_graph(),
            "sla": {"absent": "no timed run yet"}, "latency": {"absent": "none logged yet"},
            "findings": diagnostics.findings(found)}


def test_the_board_draws_what_the_server_read(browser, viz_server, tmp_path):
    doc = _board(tmp_path)
    assert doc["findings"]["open"] == 2 and doc["jobs"]["n"] == 2
    page = _open(browser, viz_server, doc)
    try:
        page.wait_for_function("() => window.JarvisBoard && JarvisBoard.data", timeout=15_000)
        routes = [n for n in doc["routes"]["nodes"] if n["kind"] == "route"]
        assert page.locator(".jb-route").count() == len(routes)
        assert page.locator(".jb-agent").count() == len(doc["routes"]["nodes"]) - len(routes)
        assert page.locator(".jb-edge").count() == len(doc["routes"]["edges"])
        assert page.locator(".jb-finding").count() == 2
        assert page.locator(".jb-job").count() == 2

        # Hovering a route lights exactly its own edges.
        swap = next(n for n in routes if n["key"] == "swap")
        mine = sum(1 for e in doc["routes"]["edges"] if e["from"] == swap["id"])
        page.hover(f".jb-route[data-route='{swap['id']}']")
        page.wait_for_function(f"() => document.querySelectorAll('.jb-edge.is-lit').length === {mine}")
        assert page.errors == []
    finally:
        page.close()


def test_without_a_server_the_board_says_it_is_local_only(browser, viz_server):
    page = _open(browser, viz_server)
    try:
        page.wait_for_function("() => !document.getElementById('jbAbsent').hidden", timeout=15_000)
        assert page.locator("#jbBoard").is_hidden()
        assert page.errors == []
    finally:
        page.close()
