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
                     api=None if doc is None else {"diagnostics": doc})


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
            "findings": diagnostics.findings(found), "goldfish": _goldfish()}


def _goldfish():
    """Two decks: one with a thesis, a run under it and a hit under none; one with no runs
    and a gate the reading on disk does not hold."""
    def row(name, d, lo, hi, verdict):
        return {"tier": "primary", "row": name, "champion": .5, "branch": .5 + d, "delta": d,
                "mde": .03, "ci95_diff": [lo, hi], "verdict": verdict}
    run = {"at": "2026-12-12", "branch": None, "iterations": 4000, "stale": False}
    return {"decks": [
        {"slug": "alpha",
         "baseline": [{"tier": "primary", "name": "gate", "row": "4+ power on board by T4",
                       "rate": .41, "ci95": [.40, .42], "n": 10000},
                      {"tier": "secondary", "name": "win", "row": "killed by T8",
                       "rate": .57, "ci95": [.56, .58], "n": 10000}],
         "theses": [{"id": "wide", "question": "What if it went wide?", "state": "open",
                     "row": None, "why": None, "runs": 1}],
         "runs": [dict(run, n=1, kind="try", label="A -> B", thesis="wide", group="tokens",
                       rows=[row("4+ power on board by T4", .05, .02, .08, "better"),
                             row("killed by T8", .01, -.02, .04, "noise")]),
                  dict(run, n=2, kind="stress", label="a wipe before T5", thesis=None, group=None,
                       stale=True, rows=[row("killed by T8", -.39, -.41, -.37, "worse")])]},
        {"slug": "beta",
         "baseline": [{"tier": "primary", "name": "gate", "row": "a mana ahead on T5",
                       "absent": "not in the reading on disk"}],
         "theses": [], "runs": []}]}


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


def test_the_goldfish_panel_draws_the_pinned_rows_and_every_run(browser, viz_server, tmp_path):
    """A figure the server did not send is shown absent with its reason, a row a run did
    not read says so, and choosing a deck swaps the panel. PROVED RED by drawing an absent
    figure as 0."""
    doc = _board(tmp_path)
    page = _open(browser, viz_server, doc)
    try:
        page.wait_for_function("() => document.querySelectorAll('[data-gf-run]').length === 2", timeout=15_000)
        assert page.locator("[data-gf-deck]").count() == 2
        assert page.locator("[data-gf-base]").count() == 2
        assert page.locator("[data-gf-thesis='wide']").count() == 1
        assert page.locator("[data-gf-run='1'] svg.jb-forest").count() == 2
        assert page.locator("[data-gf-run='1'] svg.jb-better").count() == 1
        hit = page.locator("[data-gf-run='2']")       # read on the win row only
        assert hit.locator("svg.jb-worse").count() == 1 and "not read" in hit.inner_text()
        assert "older model" in hit.inner_text()
        page.click("[data-gf-deck='beta']")
        page.wait_for_function("() => document.querySelectorAll('[data-gf-run]').length === 0")
        gate = page.locator("[data-gf-base]").inner_text()
        assert "absent" in gate and "0" not in gate.replace("T5", "")
        assert page.errors == []
    finally:
        page.close()


def test_the_rnd_panel_draws_the_factory_from_the_queue(browser, viz_server, tmp_path, monkeypatch):
    """Inbox, queue, your call and the R&D log, each from `diagnostics.rnd` over a queue
    this test writes (2026-12-16). A missing section is said, not drawn empty."""
    from manamap.pilot import queue as q
    monkeypatch.setattr(q, "PATH", tmp_path / "queue.jsonl")
    monkeypatch.setattr(q, "deck_dir", lambda slug: tmp_path)
    monkeypatch.setattr(q, "last_played", lambda: {})
    q.capture("gishath", "Why does the goldfish undersell Gishath?", "log:gishath/004", by="sean")
    q.apply({"kind": "incubation", "deck": "gishath", "source": "inbox", "hypotheses": [
        {"claim": "Nothing in the 99 answers a no-board alt-win", "expected_effect": "x",
         "test": {"method": "data", "how": "oracle"}},
        {"claim": "Roaming Throne doubles what the goldfish cannot see", "expected_effect": "y",
         "test": {"method": "scenario", "how": "slice"}}]})
    for qid in ("Q002", "Q003"):
        q.apply({"kind": "challenge", "items": [{"of": qid, "verdict": "promote", "reason": "ok"}]})
    q.apply({"kind": "result", "of": "Q002", "method": "data", "verdict": "refuted", "answer": "Akroma's Will",
             "evidence": ["data-analyst"], "recommends": {"kind": "context", "text": "hold Akroma's Will"}})
    doc = dict(_board(tmp_path), rnd=diagnostics.rnd(path=q.PATH))
    page = _open(browser, viz_server, doc)
    try:
        page.wait_for_function("() => document.querySelectorAll('[data-rnd-col]').length === 4", timeout=15_000)
        assert page.locator("[data-rnd-col='inbox'] [data-rnd-id='Q001']").count() == 1
        assert page.locator("[data-rnd-col='queue'] [data-rnd-id='Q003']").count() == 1
        assert page.locator("[data-rnd-col='your-call'] [data-rnd-id='Q002']").count() == 1
        log = page.locator("[data-rnd-col='rnd-log'] [data-rnd-id='Q002']")
        assert log.count() == 1 and "hold Akroma" in log.inner_text()
        assert page.locator(".jb-finding").count() == 2, "the findings panel is unchanged"
        assert page.errors == []
    finally:
        page.close()
    (tmp_path / "second").mkdir()
    page = _open(browser, viz_server, _board(tmp_path / "second") | {"rnd": {"absent": "no queue yet"}})
    try:
        page.wait_for_function("() => document.getElementById('jbRnd').innerText.includes('no queue yet')",
                               timeout=15_000)
    finally:
        page.close()
