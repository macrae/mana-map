"""Browser behaviour: the workbench (viz/workbench.html), the fleet (2026-12-14).

One row per sleeved deck, the rest folded below as the same rows; a click opens a
drawer under the row. A test asserts what the page does with the artifacts it is
given — where a deck lands, what a figure is drawn as, what a branch becomes —
never wording or layout.
"""
from __future__ import annotations
import pytest
from kit.browser import deck_row as _deck, open_page

pytestmark = pytest.mark.browser

PAPER = {"version": 6, "release": "v1.2.0", "in_sync": True, "versions_behind": 0, "drift": None}


def _workbench(browser, viz_server, decks, infos=None, ratings=None, api=None):
    """The workbench over a made-up manifest. Every deck has an info.json (empty unless
    given); a rating only where `ratings` names one, as on the real bench."""
    files = {(d["slug"], "info.json"): (infos or {}).get(d["slug"], {}) for d in decks}
    files.update({(slug, "rating.json"): doc for slug, doc in (ratings or {}).items()})
    for slug in (ratings or {}):
        for d in decks:
            if d["slug"] == slug:
                d.setdefault("has", {})["rating"] = True
    page = open_page(browser, viz_server, "workbench.html", decks=decks, files=files, api=api)
    page.wait_for_selector("#racks .fl-fleet", timeout=20000)
    return page


SHELVES = """() => {
  const out = {};
  for (const r of document.querySelectorAll('#racks .fl-fleet, #racks details.fl-fold')) {
    const h = r.querySelector('h2, summary');
    out[h.textContent.replace(/\\s*\\d+\\s*$/, '').trim()] =
      [...r.querySelectorAll('tr.fl-row')].map(tr => tr.getAttribute('data-slug'));
  }
  return out;
}"""


def test_the_fleet_is_the_sleeved_decks_and_the_rest_fold_below(browser, viz_server):
    page = _workbench(browser, viz_server, [
        _deck("sleeved", locked=True, paper=PAPER),
        _deck("onbench"),
        _deck("dead", status=["broken-down", "BROKEN DOWN FOR PARTS", "…"]),
    ])
    try:
        assert page.evaluate(SHELVES) == {"The fleet": ["sleeved"], "On the bench": ["onbench"],
                                          "Archive": ["dead"]}
        # every deck is in exactly one place
        assert page.locator("tr.fl-row").count() == 3
        assert page.errors == []
    finally:
        page.close()


def test_a_dead_deck_is_archived_even_when_it_still_holds_a_paper_lock(browser, viz_server):
    """`deck_versions.json` is authored: a hand edit can leave a lock on a broken-down
    deck, and the fleet must not name a box of nothing. Revert `render`'s filter order
    (lock before status) and this fails."""
    page = _workbench(browser, viz_server, [
        _deck("zombie", locked=True, paper=dict(PAPER, release="v2.0.0"),
              status=["broken-down", "BROKEN DOWN FOR PARTS", "..."]),
    ])
    try:
        assert page.evaluate(SHELVES) == {"The fleet": [], "Archive": ["zombie"]}
        # the contradiction is shown, not dropped
        assert "v2.0.0" in page.text_content("tr.fl-row[data-slug=zombie] .fl-ver")
    finally:
        page.close()


def test_an_unresolvable_lock_is_not_reported_as_in_sync(browser, viz_server):
    """`in_sync` is tri-state; null (the lock names a version git lacks) must not read as fine."""
    page = _workbench(browser, viz_server, [
        _deck("ghost", locked=True, paper={"version": 9, "in_sync": None, "unresolved": True, "drift": None}),
        _deck("fine", locked=True, paper=PAPER),
    ])
    try:
        warn = page.eval_on_selector_all(
            "tr.fl-row", "rows => rows.map(r => [r.dataset.slug, !!r.querySelector('.fl-ver.is-warn')])")
        assert dict(warn) == {"ghost": True, "fine": False}, warn
    finally:
        page.close()


def test_the_gate_and_outcome_carry_their_interval_and_an_absent_one_is_never_zero(browser, viz_server):
    infos = {
        "measured": {"kpis": {
            "gate": {"name": "the gate", "row": "g", "rate": 0.4168, "ci95": [0.4072, 0.4265], "n": 10000},
            "outcome": {"name": "the win", "row": "killed by T10", "absent": "not in this reading"},
            "stale_model": True, "stale_list": False}},
        "unprofiled": {},
    }
    page = _workbench(browser, viz_server, [_deck("measured", locked=True, paper=PAPER),
                                            _deck("unprofiled", locked=True, paper=PAPER)], infos=infos)
    try:
        cells = page.eval_on_selector_all("tr.fl-row", """rows => Object.fromEntries(rows.map(r =>
            [r.dataset.slug, [...r.querySelectorAll('td')].slice(3, 5).map(td => td.textContent.trim())]))""")
        gate, outcome = cells["measured"]
        assert gate.startswith("42%") and "41" in gate and "43" in gate, gate
        assert outcome == "absent", outcome
        assert all("%" not in c for c in cells["unprofiled"]), cells["unprofiled"]
        # a reading on an older model is marked, not hidden
        assert page.locator("tr.fl-row[data-slug=measured] .fl-kpi.is-stale").count() == 1
        assert page.errors == []
    finally:
        page.close()


def test_branches_are_dots_hollow_for_open_filled_for_proposed_and_decided_ones_absent(browser, viz_server):
    info = {"branches": [
        {"name": "open-one", "state": "OPEN", "why": "a test"},
        {"name": "staged", "state": "PROPOSED as v1.3.0"},
        {"name": "done", "state": "MERGED"},
        {"name": "nope", "state": "REJECTED"},
    ]}
    page = _workbench(browser, viz_server, [_deck("alpha", locked=True, paper=PAPER)], infos={"alpha": info})
    try:
        dots = page.eval_on_selector_all(".fl-dot", """els => els.map(a =>
            [new URL(a.href).searchParams.get('branch'), a.classList.contains('is-stage')])""")
        assert dots == [["open-one", False], ["staged", True]], dots
    finally:
        page.close()


def test_a_click_opens_the_drawer_under_its_row_and_a_second_click_closes_it(browser, viz_server):
    info = {"lead": "Alpha drains the table.", "record": {"games": 3, "win": 2, "loss": 1},
            "branches": [{"name": "open-one", "state": "OPEN", "why": "faster"}]}
    page = _workbench(browser, viz_server, [_deck("alpha", locked=True, paper=PAPER),
                                            _deck("beta", locked=True, paper=PAPER)], infos={"alpha": info})
    try:
        page.click("tr.fl-row[data-slug=alpha] td:nth-child(3)")
        drawer = page.locator("tr.fl-drawer")
        assert drawer.count() == 1 and drawer.get_attribute("data-for") == "alpha"
        assert page.evaluate("document.querySelector('tr.fl-row[data-slug=alpha]').nextElementSibling"
                             ".classList.contains('fl-drawer')")
        assert "Alpha drains the table." in drawer.inner_text()
        assert drawer.locator("a[href*='branch=open-one']").count() == 1
        page.click("tr.fl-row[data-slug=alpha] td:nth-child(3)")
        assert page.locator("tr.fl-drawer").count() == 0
        # a link in the row goes where it says and does not open the drawer
        assert page.get_attribute("tr.fl-row[data-slug=beta] a.fl-name", "href") == "deck.html?deck=beta"
    finally:
        page.close()


def test_the_bracket_warns_when_the_floor_outgrew_the_target_and_an_old_ladder_rating_is_marked(browser, viz_server):
    infos = {"over": {"bracket": {"target": 3, "floor": 4, "floor_name": "High-Power", "within_target": False}},
             "fine": {"bracket": {"target": 3, "floor": 3, "floor_name": "Clash", "within_target": True}}}
    ratings = {"over": {"grade": "B", "bracket": {"key": 3, "floor_name": "Upgraded"}},
               "fine": {"grade": "A", "bracket": {"key": 3, "floor_name": "Clash"}}}
    page = _workbench(browser, viz_server, [_deck("over", locked=True, paper=PAPER),
                                            _deck("fine", locked=True, paper=PAPER)], infos=infos, ratings=ratings)
    try:
        got = page.eval_on_selector_all("tr.fl-row", """rows => Object.fromEntries(rows.map(r => [r.dataset.slug, {
            warn: !!r.querySelector('.mm-bracket.is-warn'), old: !!r.querySelector('.mm-rating.is-old')}]))""")
        assert got == {"over": {"warn": True, "old": True}, "fine": {"warn": False, "old": False}}, got
    finally:
        page.close()


def test_the_fleet_controls_are_absent_without_a_local_server(browser, viz_server):
    """Archive and Delete need `manamap serve`; on a static server they are absent, never
    present-and-broken. `viz_server` has no `/api`, the deployed shape."""
    page = _workbench(browser, viz_server, [
        _deck("alpha", locked=True, paper=PAPER, deletable=True, undeletable_because=[]),
    ])
    try:
        page.click("tr.fl-row[data-slug=alpha] td:nth-child(3)")
        page.wait_for_selector("tr.fl-drawer")
        assert page.eval_on_selector_all("[data-act]", "els => els.length") == 0
    finally:
        page.close()


def test_a_staged_branch_is_a_filled_dot_and_the_drawer_names_its_hypothesis_and_open_slot(browser, viz_server):
    info = {"branches": [
        {"name": "clash-v1", "state": "OPEN", "stage": "dev", "hypothesis": "back to Clash",
         "hypothesis_is_null": False, "open_slots": [{"out": "Displacer Kitten", "at": "2026-12-14"}]},
        {"name": "frozen", "state": "OPEN", "stage": "stage", "hypothesis_is_null": True},
    ]}
    page = _workbench(browser, viz_server, [_deck("alpha", locked=True, paper=PAPER)], infos={"alpha": info})
    try:
        dots = page.eval_on_selector_all(".fl-dot", """els => els.map(a =>
            [new URL(a.href).searchParams.get('branch'), a.classList.contains('is-stage')])""")
        assert dots == [["clash-v1", False], ["frozen", True]], dots
        page.click("tr.fl-row[data-slug=alpha] td:nth-child(3)")
        text = page.locator("tr.fl-drawer").inner_text()
        assert "back to Clash" in text and "Displacer Kitten" in text
    finally:
        page.close()
