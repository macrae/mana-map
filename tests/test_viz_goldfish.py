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
ROUTES = ["killed by T8: in combat", "killed by T8: outside combat",
          "killed by T8: a combo or own clock"]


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
                         rows=[_row(GATE, 0.0, "noise"), _row(WIN, -.39, "worse"),
                               _row(ROUTES[0], -.3, "worse", base=.45)]),
             "sweep": [{"turn": t, "n": 2 + t, "stale": False, "landed": None,
                        "rows": [_row(WIN, -t / 20, "worse")]} for t in (4, 5, 6, 7)],
             "answered": {"left": {"n": 9, "stale": False, "landed": {"answered_share": .04},
                                   "rows": [_row(WIN, -.36, "worse")]},
                          "held": None}},
            {"label": "blockers from turn 5", "why": "nothing blocks", "standard": True,
             "run": dict(run, n=3, kind="stress", stale=False, landed={"landed_share": .99},
                         rows=[_row(WIN, -.2, "worse")])},
            {"label": "counterspell on Approach", "why": "the stack", "run": None,
             "absent": "no run logged"}],
        "routes": {"rows": [{"tier": "route", "row": r, "unit": "rate", "turn": "8", **_cell(v)}
                            for r, v in zip(ROUTES, (.45, .10, .02))],
                   "alt_sources": {"approach": .02}},
        "table": {"games": 6, "on_this_list": 2, "marked": 4,
                  "gate": {"cleared": {"games": 3, "won": 2, **_cell(.6667, 3)},
                           "missed": {"games": 0}},
                  "game_turns": {"marked": 4, "happened": 4, "median": 9, "min": 7, "max": 11},
                  "wiped_turn": {"marked": 3, "happened": 2, "median": 6, "min": 5, "max": 6}},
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


def _hit(kind, label, gate_d, win_d, landed=None):
    return {"kind": kind, "label": label, "stale": False, "iterations": 10000, "landed_share": landed,
            "gate": _row(GATE, gate_d, "noise" if not gate_d else "worse"),
            "win": _row(WIN, win_d, "worse")}


def _fleet():
    """The shape `experiments.fleet` returns: two decks in B3 and one in B2; gamma's
    reading lacks the shared row's cell."""
    def deck(slug, group, gate, win, read=True):
        return {"slug": slug, "sleeved": slug != "gamma",
                "bracket": {"group": group, "basis": "target"},
                "reading": {"stale_model": slug == "gamma", "stale_list": False},
                "gate": {"tier": "primary", "name": "the gate: two goblins", "row": GATE, "unit": "rate", **_cell(gate),
                         "sets_up": {"win": WIN, "cleared": _cell(.75, 4400), "missed": _cell(.28, 5600)}},
                "win": {"tier": "secondary", "name": "the win it sets up", "row": WIN, "unit": "rate", **_cell(win)},
                "others": [], "profile_rows": [GATE, WIN] if slug == "alpha" else [GATE],
                "routes": [{"row": r, **_cell(v)} for r, v in zip(ROUTES, (win - .1, .1, 0.0))],
                "hits": [dict(_hit("wipe", "wipe before turn 6", 0.0, -.40),
                              answered={"left": {"share": .04, "stale": False, "gate": None,
                                                 "win": _row(WIN, -.36, "worse")},
                                        "held": {"share": .11, "stale": False, "gate": None,
                                                 "win": _row(WIN, -.30, "worse")}}),
                         _hit("blockers", "blockers from turn 5", 0.0, -.20),
                         _hit("counterspell", "counterspell on Approach", 0.0, -.33, .7)],
                "read": ({"headline": slug + " leads with its gate.", "current": True, "reviewed": slug != "beta",
                          "open_questions": [{"question": "What if it went wide?", "settled_by": "thesis"},
                                             {"question": "Does the model see " + slug + "?", "settled_by": "model"}]}
                         if read else {"absent": "no read written for this deck"})}
    curve = lambda top: [{"turn": str(t), "rate": top * t / 10, "ci95": None} for t in range(1, 11)]
    return {"fleet": True, "decks": ["alpha", "beta", "gamma"], "model_version": "m1",
            "rows": [deck("alpha", "B3", .44, .57), deck("beta", "B3", .36, .79),
                     deck("gamma", "B2", .41, .07, read=False)],
            "shared": [{"row": WIN, "series": "output.kill_by_turn", "turn": "8", "unit": "rate",
                        "what": "dead by eight", "better_is": "higher",
                        "cells": {"alpha": _cell(.57), "beta": _cell(.79), "gamma": _cell(.07)}},
                       {"row": HAND, "series": None, "turn": None, "unit": "rate", "what": "took a mulligan",
                        "better_is": "lower", "cells": {"alpha": _cell(.2), "beta": _cell(.1)}}],
            "series": {"output.kill_by_turn": {"alpha": curve(.6), "beta": curve(.8), "gamma": curve(.1)}}}


def _api(args):
    slug = (args or {}).get("slug")
    if not slug:
        return _fleet()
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
    page = _open(browser, viz_server, "?deck=alpha")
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


def test_how_it_wins_the_sweep_and_the_table_are_drawn_as_sent(browser, viz_server):
    """PROVED RED by drawing the sweep's declared turn unmarked."""
    page = _open(browser, viz_server, "?deck=alpha")
    try:
        assert page.locator("#gfRoutes [data-gf-route]").count() == 3
        combat = page.locator(f"[data-gf-route='{ROUTES[0]}']").inner_text()
        assert "45.0%" in combat
        assert "approach 2.0%" in page.locator("#gfRoutes").inner_text()
        hit_route = page.locator(f"[data-gf-hit='wipe before turn 6'] [data-gf-hit-route='{ROUTES[0]}']")
        assert "45.0% → 15.0%" in hit_route.inner_text()
        sweep = page.locator("[data-gf-sweep='wipe before turn 6']")
        assert sweep.locator("[data-gf-sweep-turn]").count() == 8          # four turns, gate and win
        assert sweep.locator(".gf-sweep-mark").count() == 2               # turn 6, on both rows
        assert sweep.locator(".gf-sweep-mark").first.get_attribute("data-gf-sweep-turn") == "6"
        table = page.locator("#gfTable").inner_text()
        assert "2 of 3" in table and "no game marked" in table and "turn 9 at the median" in table
        assert "2 of 3 marked games, turn 6" in table and "not marked yet" in table
        assert "77.0% and 30.0%" in table                                  # the goldfish beside it
        assert page.errors == []
    finally:
        page.close()


def test_a_deck_with_no_profile_says_so_and_the_switcher_still_works(browser, viz_server):
    page = _open(browser, viz_server, "?deck=beta")
    try:
        assert "declares no profile" in page.locator("#gfPage").inner_text()
        assert page.locator("[data-gf-kpi]").count() == 0
        assert page.locator("[data-gf-deck]").count() == 3      # all decks, then each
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


def test_with_no_deck_every_deck_is_read_side_by_side_and_a_tab_drills_in(browser, viz_server):
    """PROVED RED by sorting a lower-is-better row with the higher figure first, by drawing
    a deck the row is not read for as a zero, and by reloading the page on a tab."""
    page = _open(browser, viz_server)
    try:
        assert page.evaluate("() => GoldfishPage.data.fleet") is True
        plans = page.locator("#gfFleetPlans")
        assert [g.inner_text().split(" ")[0] for g in plans.locator(".gf-fl-group").all()] == ["B2", "B3"]
        alpha = plans.locator("[data-gf-fleet-deck='alpha']")
        assert "44.0%" in alpha.inner_text() and "57.0%" in alpha.inner_text()
        assert "killed by T8 — in combat 47.0% · outside combat 10.0% · a combo or own clock 0.0%" in \
            alpha.locator("[data-gf-routes]").inner_text()
        split = alpha.locator("[data-gf-split]").inner_text()
        assert "75.0%" in split and "4400 games" in split and "28.0%" in split and "5600 games" in split
        assert "read not reviewed" in plans.locator("[data-gf-fleet-deck='beta']").inner_text()
        assert "no read" in plans.locator("[data-gf-fleet-deck='gamma']").inner_text()
        assert plans.locator(".gf-fl-said").count() == 2
        bench = page.locator("#gfBench")
        assert bench.locator("svg.gf-ov").get_attribute("data-lines") == "3"
        order = lambda: page.eval_on_selector_all("#gfBench [data-gf-bench-deck]", "els => els.map(e => e.dataset.gfBenchDeck)")
        assert order() == ["gamma", "beta", "alpha"]          # B2, then B3 higher first
        page.select_option("#gfBenchPick", HAND)
        page.wait_for_function("() => !document.querySelector('#gfBench svg.gf-ov')")
        assert order() == ["gamma", "beta", "alpha"]           # lower is better: 10% before 20%
        assert "not in its reading" in bench.locator("[data-gf-bench-deck='gamma']").inner_text()
        assert "%" not in bench.locator("[data-gf-bench-deck='gamma']").inner_text()
        hits = page.locator("#gfFleetStress [data-gf-fleet-deck='alpha']")
        assert "50.0% → 10.0%" in hits.inner_text() and "counterspell on Approach" in hits.inner_text()
        page.click("[data-gf-on='gate']")
        page.wait_for_function("() => document.querySelector(\"#gfFleetStress [data-gf-fleet-deck='alpha']\").innerText.includes('on ' + %r)" % GATE)
        opened = page.locator("#gfFleetOpen")
        assert opened.locator("[data-gf-settled='model'] li").count() == 2
        assert opened.locator("[data-gf-settled='thesis'] li").count() == 2
        page.evaluate("() => { window.__same = 1; }")
        page.click("#gfFleetPlans [data-gf-open='alpha']")
        page.wait_for_function("() => document.querySelectorAll('[data-gf-kpi]').length === 3")
        assert page.evaluate("() => window.__same") == 1 and "deck=alpha" in page.url
        page.go_back()
        page.wait_for_function("() => GoldfishPage.data.fleet === true")
        assert page.errors == []
    finally:
        page.close()


def test_a_hit_answered_and_the_blocker_every_deck_takes_are_drawn_as_sent(browser, viz_server):
    """PROVED RED by leaving the answered runs out of the stress table."""
    page = _open(browser, viz_server, "?deck=alpha")
    try:
        ans = page.locator("[data-gf-answer='wipe before turn 6']")
        left = ans.locator("[data-gf-answered='left']").inner_text()
        assert "4.0%" in left and "-36.0 pts" in left
        assert "no run logged" in ans.inner_text()                      # held: absent, not zero
        assert page.locator("[data-gf-hit='blockers from turn 5'] [data-gf-standard]").count() == 1
        assert page.locator("[data-gf-answer]").count() == 1            # only the hit that has them
        page.goto(page.url.split("?")[0])
        page.wait_for_function("() => GoldfishPage.data && GoldfishPage.data.fleet === true")
        row = page.locator("#gfFleetStress [data-gf-fleet-deck='alpha']")
        assert row.locator("[data-gf-fleet-hit='blockers']").count() == 1
        said = row.locator("[data-gf-fleet-answered]").inner_text()
        assert "-36.0 pts" in said and "-30.0 pts" in said and "11.0%" in said
        assert page.errors == []
    finally:
        page.close()
