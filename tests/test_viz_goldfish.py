"""Browser behaviour: the goldfish page (viz/goldfish.html?deck=<slug>, local only).

The static test server has no API, so `/api/goldfish` is answered here with a document of
the shape `experiments.dashboard` returns. The page must draw what it holds, compute
nothing, and show an absent figure as absent.
"""
from __future__ import annotations
import pytest
from kit.browser import open_page

pytestmark = pytest.mark.browser


def _cell(rate, n=4000):
    return {"rate": rate, "ci95": [rate - .01, rate + .01], "n": n}


def _row(name, d, verdict, base=.5):
    return {"tier": "primary", "row": name, "champion": base, "branch": base + d, "delta": d,
            "mde": .03, "ci95_diff": [d - .02, d + .02], "verdict": verdict}


GATE, WIN, HAND = "4+ power on board by T4", "killed by T8", "mulliganed"


def _deck(slug):
    run = {"at": "2026-12-12", "branch": None, "iterations": 4000, "group": None}
    return {
        "slug": slug, "decks": ["alpha", "beta"],
        "reading": {"decklist_sha256": "a" * 64, "model_version": "m1", "iterations": 10000,
                    "stale_model": True, "stale_list": False},
        "kpis": [
            {"tier": "primary", "name": "the gate", "row": GATE, "why": "sets up the win",
             "unit": "rate", "better_is": "higher", "what": "four power out", "turn": "4",
             **_cell(.41), "curve": [{"turn": str(t), **_cell(t / 10)} for t in range(1, 11)],
             "sets_up": {"win": WIN, "cleared": _cell(.77, 2300), "missed": _cell(.30, 1700)}},
            {"tier": "secondary", "name": "the win", "row": WIN, "why": "w", "unit": "rate",
             "better_is": "higher", "what": "dead by eight", "turn": "8",
             "absent": "not in the reading on disk"},
            {"tier": "secondary", "name": "commander damage", "row": None, "why": "w",
             "absent": "no goldfish row reads it"}],
        "guardrails": [
            {"tier": "guardrail", "row": HAND, "why": "a bad keep", "unit": "rate",
             "better_is": "lower", "what": "took a mulligan", "turn": None, **_cell(.22)}],
        "stress": [
            {"label": "wipe before turn 6", "why": "wipes ended games",
             "run": dict(run, n=2, kind="stress", stale=True, landed={"landed_share": .93},
                         rows=[_row(GATE, 0.0, "noise"), _row(WIN, -.39, "worse")])},
            {"label": "counterspell on Approach", "why": "the stack", "run": None,
             "absent": "no run logged"}],
        "history": [
            {"type": "baseline", "at": "2026-12-01T10:00:00", "version": "v1.0.0", "iterations": 10000,
             "decklist_sha256": "a" * 64, "model_version": "m0",
             "rows": [{"tier": "primary", "row": GATE, **_cell(.35, 10000)}]},
            {"type": "baseline", "at": "2026-12-12T10:00:00", "version": "v1.1.0", "iterations": 10000,
             "decklist_sha256": "b" * 64, "model_version": "m1",
             "rows": [{"tier": "primary", "row": GATE, **_cell(.41, 10000)},
                      {"tier": "secondary", "row": WIN, **_cell(.57, 10000)}]}],
        "experiments": {
            "theses": [{"id": "wide", "question": "What if it went wide?", "state": "open",
                        "row": None, "why": None, "runs": 1}],
            "runs": [dict(run, n=1, kind="try", label="A -> B", thesis="wide", group="tokens",
                          stale=False, rows=[_row(GATE, .05, "better"), _row(HAND, .02, "worse")]),
                     dict(run, n=2, kind="stress", label="wipe before turn 6", thesis=None,
                          stale=True, rows=[_row(WIN, -.39, "worse")])]},
    }


def _api(args):
    slug = (args or {}).get("slug")
    if not slug:
        return {"decks": ["alpha", "beta"]}
    if slug == "beta":
        return {"slug": "beta", "decks": ["alpha", "beta"],
                "absent": "beta declares no profile"}
    return _deck(slug)


def _open(browser, viz_server, query=""):
    page = open_page(browser, viz_server, "goldfish.html" + query,
                     viewport={"width": 1440, "height": 1200}, api={"goldfish": _api})
    page.wait_for_function("() => window.GoldfishPage && GoldfishPage.data", timeout=15_000)
    return page


def test_the_page_draws_one_decks_profile_as_the_server_sent_it(browser, viz_server):
    """PROVED RED by drawing an absent KPI as a figure of zero."""
    page = _open(browser, viz_server)          # no deck named: the first profiled deck
    try:
        assert page.evaluate("() => GoldfishPage.data.slug") == "alpha"
        assert page.locator("[data-gf-kpi]").count() == 3
        gate = page.locator(f"[data-gf-kpi='{GATE}']")
        assert "41.0%" in gate.inner_text()
        assert gate.locator("svg.gf-curve").get_attribute("data-points") == "10"
        assert gate.locator("circle.gf-mark").count() == 1
        sets = gate.locator("[data-gf-sets]").inner_text()
        assert "77.0%" in sets and "30.0%" in sets and "2300 games" in sets
        assert page.locator("[data-gf-sets]").count() == 1
        win = page.locator(f"[data-gf-kpi='{WIN}']")
        assert "absent" in win.inner_text() and "%" not in win.inner_text()
        assert win.locator("svg").count() == 0
        guard = page.locator(f"[data-gf-guard='{HAND}']")
        assert "22.0%" in guard.inner_text() and "lower is better" in guard.inner_text()
        assert guard.locator("svg").count() == 0          # one figure a game: no curve
        assert page.locator("#gfStaleModel").count() == 1 and page.locator("#gfStaleList").count() == 0
        assert page.errors == []
    finally:
        page.close()


def test_hits_and_runs_are_read_on_the_gate_and_the_win_and_any_row_can_be_picked(browser, viz_server):
    """PROVED RED by ignoring the row picker."""
    page = _open(browser, viz_server, "?deck=alpha")
    try:
        hit = page.locator("[data-gf-hit='wipe before turn 6']")
        assert hit.locator("svg.gf-pair").count() == 2 and hit.locator("svg.jb-worse").count() == 1
        assert "93% of games" in hit.inner_text() and "older model" in hit.inner_text()
        assert "no run logged" in page.locator("[data-gf-hit='counterspell on Approach']").inner_text()
        tried = page.locator("[data-gf-run='1']")
        assert tried.locator("svg.jb-better").count() == 1 and "not read" in tried.inner_text()
        assert page.locator("[data-gf-thesis='wide']").count() == 1
        page.select_option("[data-gf-pick='1']", HAND)     # the second column: a guardrail
        page.wait_for_function("() => document.querySelectorAll(\"[data-gf-run='1'] svg.jb-forest\").length === 2")
        assert page.locator("[data-gf-run='1'] svg.jb-worse").count() == 1
        assert page.errors == []
    finally:
        page.close()


def test_a_deck_with_no_profile_says_so_and_the_switcher_still_works(browser, viz_server):
    page = _open(browser, viz_server, "?deck=beta")
    try:
        assert "declares no profile" in page.locator("#gfPage").inner_text()
        assert page.locator("[data-gf-kpi]").count() == 0
        assert page.locator("[data-gf-deck]").count() == 2
        page.click("[data-gf-deck='alpha']")
        page.wait_for_function("() => document.querySelectorAll('[data-gf-kpi]').length === 3")
        assert page.errors == []
    finally:
        page.close()


def test_each_snapshot_is_a_line_and_a_change_of_model_is_marked(browser, viz_server):
    """PROVED RED by drawing a row a snapshot did not hold as a figure."""
    page = _open(browser, viz_server, "?deck=alpha")
    try:
        assert page.locator("[data-gf-snap]").count() == 2
        first = page.locator("[data-gf-snap='aaaaaaaa']")
        assert "v1.0.0" in first.inner_text() and "35.0%" in first.inner_text()
        assert "not read" in first.inner_text() and first.locator("svg.gf-dot").count() == 1
        second = page.locator("[data-gf-snap='bbbbbbbb']")
        assert "model changed" in second.inner_text() and "model changed" not in first.inner_text()
        assert second.locator("svg.gf-dot").count() == 2
        assert page.errors == []
    finally:
        page.close()


def test_a_decks_own_gate_shows_each_condition_instead_of_a_curve(browser, viz_server):
    """PROVED RED by leaving the conditions out."""
    def api(args):
        d = _deck("alpha")
        d["kpis"][0] = {"tier": "primary", "name": "the gate: fodder", "row": "the deck's own gate",
                        "why": "w", "unit": "rate", "better_is": "higher", "what": "every condition",
                        "turn": None, **_cell(.58), "parts": [
                            {"label": "commander out by T5", **_cell(.86)},
                            {"label": "bodies 3+ on T5", **_cell(.67)}]}
        return d
    page = open_page(browser, viz_server, "goldfish.html?deck=alpha",
                     viewport={"width": 1440, "height": 1200}, api={"goldfish": api})
    try:
        page.wait_for_function("() => window.GoldfishPage && GoldfishPage.data", timeout=15_000)
        gate = page.locator("[data-gf-kpi=\"the deck's own gate\"]")
        assert "58.0%" in gate.inner_text() and gate.locator("svg.gf-curve").count() == 0
        parts = gate.locator("[data-gf-part]")
        assert parts.count() == 2 and "86.0%" in parts.nth(0).inner_text()
        assert "bodies 3+ on T5" in parts.nth(1).inner_text()
        assert page.errors == []
    finally:
        page.close()


def _with_read(**state):
    def api(args):
        d = _deck("alpha")
        d["read"] = {"prose": {
            "headline": "Four power is out by turn four in under half of games.",
            "headline_cites": ["G-0000000a-01"],
            "sections": [
                {"title": "What the gate buys", "body": "Those games go on to win far more often.",
                 "cites": ["G-0000000a-03"]},
                {"title": "What breaks it", "body": "A wipe costs the win most.",
                 "cites": ["G-0000000a-08"]}],
            "open_questions": [{"question": "Does it rebuild?", "settled_by": "stress",
                                "cites": ["G-0000000a-08"]}]},
            "findings": {"G-0000000a-01": "the gate: 41%", "G-0000000a-08": "wipe on the win"},
            "current": True, "reviewed": True, **state}
        return d
    return api


@pytest.mark.parametrize("state, chip", [
    ({}, None), ({"reviewed": False}, "#gfReadUnreviewed"),
    ({"current": False, "reviewed": False}, "#gfReadStale")])
def test_the_read_leads_the_page_and_says_when_it_is_old_or_unreviewed(browser, viz_server, state, chip):
    """PROVED RED by showing a read written for an older reading with no mark."""
    page = open_page(browser, viz_server, "goldfish.html?deck=alpha",
                     viewport={"width": 1440, "height": 1200}, api={"goldfish": _with_read(**state)})
    try:
        page.wait_for_function("() => window.GoldfishPage && GoldfishPage.data", timeout=15_000)
        read = page.locator("#gfRead")
        said = read.inner_text()
        assert "Four power is out by turn four" in said and "G-0000000a" not in said
        secs = read.locator("[data-gf-sec]")
        assert secs.count() == 2 and "What breaks it" in secs.nth(1).inner_text().replace("WHAT BREAKS IT", "What breaks it")
        assert "wipe on the win" in secs.nth(1).locator("span[title]").get_attribute("title")
        assert "stress" in read.locator("[data-gf-open]").inner_text()
        assert page.locator("#gfPage > *").first.get_attribute("id") == "gfRead"
        for sel in ("#gfReadUnreviewed", "#gfReadStale"):
            assert page.locator(sel).count() == (1 if sel == chip else 0)
        assert page.errors == []
    finally:
        page.close()


def test_no_read_draws_nothing_and_the_funnel_is_as_long_as_its_share_of_games(browser, viz_server):
    """PROVED RED by drawing both bars the same length."""
    page = _open(browser, viz_server, "?deck=alpha")
    try:
        assert page.locator("#gfRead").count() == 0
        bars = page.locator(f'[data-gf-kpi="{GATE}"] .gf-funnel [data-gf-fun]')
        assert bars.count() == 2
        cleared, missed = (float(bars.nth(i).get_attribute("width")) for i in range(2))
        assert cleared / missed == pytest.approx(2300 / 1700, rel=.01)   # the games on each side
        assert page.errors == []
    finally:
        page.close()
