"""Browser behaviour: the deck page (viz/deck.html), on the fixture bench.

What the page must DO with the files it is given: boot without a JS error, offer no
button that cannot work, show what an artifact holds and say when one is absent, and land
a deep link. Every deck file comes from `kit.bench` or from the test itself; no test here
opens a real deck, and none reads the page's wording.
"""
from __future__ import annotations

import copy
import json

import pytest

from kit.bench import BRANCH, SLUG, bench  # noqa: F401
from kit.browser import open_page, unfold

pytestmark = pytest.mark.browser

INFO = (SLUG, "info.json")


def _info(bench):
    return json.loads((bench / "decks" / SLUG / "info.json").read_text())


def _deck(browser, viz_server, bench, files=None, hash_=""):
    return open_page(browser, viz_server, f"deck.html?deck={SLUG}{hash_}", data=bench, files=files)


def test_with_no_local_server_the_page_offers_commands_and_no_buttons(browser, viz_server, bench):
    """A static host has no `/api`. The stages the deck lacks are still listed, each with
    the command that builds it, and nothing offers a Measure button that could not run."""
    page = _deck(browser, viz_server, bench)
    try:
        state = page.evaluate("""() => ({
            api: !!(window.Api && Api.ready),
            buttons: document.querySelectorAll('.todo-run').length,
            absent: document.querySelectorAll('.cg-row').length,
            commands: document.querySelectorAll('.todo-cmd code').length,
        })""")
        assert state["api"] is False
        assert state["absent"] > 0, "the fixture deck has every stage: nothing to check"
        assert state["buttons"] == 0
        assert state["commands"] > 0
        assert page.errors == []
    finally:
        page.close()


def test_a_brief_is_shown_and_a_deck_without_one_is_listed_as_missing_it(browser, viz_server, bench):
    """`info.brief` is drawn as its own panel, in the words it holds. With no brief there
    is no such panel, and the brief is a row among the things this deck lacks."""
    info = _info(bench)
    with_brief = copy.deepcopy(info)
    with_brief["brief"] = {"slug": SLUG, "playstyle": "Wheel early, win with what they discard."}
    page = _deck(browser, viz_server, bench, files={INFO: with_brief})
    try:
        assert page.locator("section#panel-brief").count() == 1
        assert with_brief["brief"]["playstyle"] in page.locator("section#panel-brief").text_content()
        assert page.errors == []
    finally:
        page.close()

    without = copy.deepcopy(info)
    without.pop("brief", None)
    page = _deck(browser, viz_server, bench, files={INFO: without})
    try:
        assert page.locator("section#panel-brief").count() == 0
        assert page.locator(".cg-row#panel-brief").count() == 1
    finally:
        page.close()


def test_the_branches_rack_shows_each_branch_with_its_state(browser, viz_server, bench):
    """The rack sits in the record chapter, open while a branch is in flight; an open
    branch carries its state, and decided ones go behind one fold that exists only when
    there is a decided branch."""
    page = _deck(browser, viz_server, bench)
    try:
        assert page.locator("#ch-record #panel-branches").count() == 1
        assert page.evaluate("document.querySelector('#panel-branches > details').open") is True
        assert page.locator("#panel-branches .br-state[data-state='open']").count() == 1
        assert BRANCH in page.text_content("#panel-branches .branch:not(.branch-decided) h3")
        assert page.locator("#panel-branches details.branch-decided-fold").count() == 0
    finally:
        page.close()

    info = _info(bench)
    merged = dict(info["branches"][0], name="old-v1", state="MERGED")
    info["branches"].append(merged)
    page = _deck(browser, viz_server, bench, files={INFO: info})
    try:
        assert page.locator("#panel-branches details.branch-decided-fold").count() == 1
        assert page.locator("#panel-branches details.branch-decided-fold .branch-decided").count() == 1
        assert page.locator("#panel-branches .branch:not(.branch-decided)").count() == 1
    finally:
        page.close()


def test_a_deep_link_to_the_branches_rack_scrolls_to_it(browser, viz_server, bench):
    """`deck.html?deck=…#panel-branches` is where the workbench sends a deck with several
    live branches. The panel is drawn after the page loads, so the scroll has to follow
    the render."""
    page = _deck(browser, viz_server, bench, hash_="#panel-branches")
    try:
        assert page.locator("#panel-branches").count() == 1
        assert page.evaluate("window.scrollY") > 0
    finally:
        page.close()


def _with_marks(info, marked):
    info = copy.deepcopy(info)
    record = info.setdefault("record", {})
    record.pop("marks", None)
    record["marks_n"] = 0
    if marked:
        record["marks_n"] = 3
        record["marks"] = {"first_wheel_turn": {"n": 3, "min": 0, "max": 6, "never": 1, "mean": 5.0},
                           "both_turn": {"n": 3, "min": 0, "max": 7, "never": 1, "mean": 6.0},
                           "wheel_with_commander_rate": 0.5, "kept_hand_passes_rule_rate": 0.5,
                           "commander_removed": {"n": 2, "min": 0, "max": 2, "mean": 1.0}}
    return info


def test_the_pilots_marks_are_shown_only_when_a_game_was_marked(browser, viz_server, bench):
    """`record.marks` is the pilot's own per-game count. With marked games the deck page's
    status gains one row and the branch page gains its table block; with none, neither."""
    def status_rows(info):
        page = _deck(browser, viz_server, bench, files={INFO: info})
        try:
            return page.locator("#panel-status dt").count()
        finally:
            page.close()

    def table_block(info):
        page = open_page(browser, viz_server, f"branch.html?deck={SLUG}&branch={BRANCH}",
                         data=bench, files={INFO: info})
        try:
            return page.locator("#table-marks").count(), page.locator("#table-marks li").count()
        finally:
            page.close()

    info = _info(bench)
    marked, bare = _with_marks(info, True), _with_marks(info, False)
    assert status_rows(marked) == status_rows(bare) + 1
    block, marks = table_block(marked)
    assert block == 1 and marks >= 4, "the block did not list the marks it was given"
    assert table_block(bare) == (0, 0)


def test_the_engine_panel_shows_the_readings_path_and_the_map_links_out(browser, viz_server, bench):
    """A reading's `path` is drawn step by step with each step's own cards, and its `keep`
    once. The constellation links the whole deck on the card map."""
    engine = {"_meta": {"v": 2}, "lines": [], "components": [],
              "reading": {"path": [{"step": "Make mana", "cards": ["Sol Ring"], "backups": ["Mind Stone"]},
                                   {"step": "Wheel", "cards": ["Windfall", "Wheel of Fortune"], "backups": []}],
                          "keep": "Two lands and a rock."}}
    deck_map = {"cards": [{"name": "Sol Ring", "x": 0.0, "y": 0.0, "city": 0, "hood": 0},
                          {"name": "Windfall", "x": 1.0, "y": 1.0, "city": 1, "hood": 0}],
                "regions": [], "edges": []}
    page = _deck(browser, viz_server, bench,
                 files={(SLUG, "engine.json"): engine, (SLUG, "deck_map.json"): deck_map})
    try:
        unfold(page)
        steps = page.evaluate("""() => [...document.querySelectorAll('#panel-engine .engine-path li')]
            .map(li => [...li.querySelectorAll('.chip')].map(c => c.textContent))""")
        assert steps == [["Sol Ring"], ["Windfall", "Wheel of Fortune"]]
        assert page.locator("#panel-engine .engine-keep").count() == 1
        hrefs = page.evaluate("""() => [...document.querySelectorAll('#panel-constellation a')]
            .map(a => a.getAttribute('href'))""")
        assert f"map.html?deck={SLUG}" in hrefs
        assert page.errors == []
    finally:
        page.close()
