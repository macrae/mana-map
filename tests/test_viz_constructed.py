"""A 60-card deck on the bench's pages (Area C3, 2026-10-09).

A deck with no commander is a first-class deck, not a broken Commander deck. On the
fixture bench's 60-card list (`kit.bench.SIXTY`):

- **Deck page**: every Commander-only instrument (the goldfish, the vitals, the bracket,
  the table) says ONCE that it is not measured, and never offers the command or a button
  to produce it, because there is nothing to produce.
- **Workbench**: the deck has its card, under its own art, linked to its page.
"""
from __future__ import annotations

import json

import pytest

from kit.bench import SIXTY
from kit.browser import open_page, unfold

pytestmark = pytest.mark.browser


def _entry(bench):
    doc = json.loads((bench / "decks" / "index.json").read_text(encoding="utf-8"))
    return next(d for d in doc["decks"] if d["slug"] == SIXTY)


def test_the_fixture_is_a_modern_deck_with_no_commander(bench):
    """Guard the guard: every assertion below assumes this shape."""
    cards = json.loads((bench / "decks" / SIXTY / "cards.json").read_text(encoding="utf-8"))
    entry = _entry(bench)
    assert cards["format"] == "modern"
    assert entry["format"] == "modern" and entry["commander"] is None
    assert sum(c.get("quantity", 1) for c in cards["cards"]) >= 60


def test_the_deck_page_says_not_measured_and_offers_nothing_to_run(browser, viz_server, bench):
    page = open_page(browser, viz_server, f"deck.html?deck={SIXTY}", data=bench)
    try:
        page.wait_for_selector("#panels section", timeout=15000)
        unfold(page)
        for pid in ("goldfish", "vitals", "bracket", "table"):
            assert page.locator(f"#panel-{pid} .na-line").count() == 1, f"#panel-{pid} has no n/a line"
            assert page.locator(f"#panel-{pid} .todo-cmd, #panel-{pid} .todo-run").count() == 0, (
                f"#panel-{pid} offers a command for a figure this format does not have")
        assert page.errors == []
    finally:
        page.close()


def test_the_workbench_shows_the_deck_under_its_own_art(browser, viz_server, bench):
    page = open_page(browser, viz_server, "workbench.html", data=bench)
    try:
        title = f".wb-card a.wb-title[href='deck.html?deck={SIXTY}']"
        page.wait_for_selector(title, state="attached", timeout=15000)
        art = page.evaluate("""sel => {
            const card = document.querySelector(sel).closest('.wb-card');
            return (card.querySelector('img.wb-art') || {}).src || null; }""", title)
        assert art == _entry(bench)["image"]
        assert page.errors == []
    finally:
        page.close()
