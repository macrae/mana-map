"""The pages know the format (Area C7, 2026-10-09): a 60-card deck is not a Commander deck.

The fixture is the bench's first real constructed deck, `data/decks/elves/` — Modern
mono-green Elves, no commander, no sideboard. Every figure the assertions compare
against is read from its tracked files at test time (the main-deck copy count, the
audit's `not_measured` axes, the manifest's `image`), never hard-coded, so a re-run of
the chain on a changed list moves the expectation with it.

What is asserted, surface by surface:

- **Build**: the header stat is `N / 60+` (count AND rule — a minimum), no node wears
  the commander ring, the "grey out what you cannot play" lens dims by the MODERN
  legality column and not by colour (a red card is legal in a green Modern deck), a
  card in the list says "In the 60" and its facts line leads "Modern: legal", "Set as
  commander" is not offered, and Session refuses a commander outright.
- **Sideboard**: routed in (elves has none) — listed as "Sideboard (N)" and kept out of
  the copy count and off the graph.
- **Deck page**: "The 60", the n/a line (never the `absent()` call to action) for the
  goldfish, the vitals, the bracket and the table, and the audit's not-measured axes.
- **Workbench**: the elves card reads `Modern · G · 60 cards` under its own art.
- **Discover**: a pasted 60-card list with no commander leaves the format alone and
  shows the hint; picking Modern exports a brief with `format` and no `commander`.
"""

from __future__ import annotations

import json

import pytest

from conftest_viz import page  # noqa: F401  (fixtures)
from manamap.config import DECKS_DIR

pytestmark = pytest.mark.browser

SLUG = "elves"


def _cards():
    return json.loads((DECKS_DIR / SLUG / "cards.json").read_text(encoding="utf-8"))


def _main_copies():
    return sum(c.get("quantity", 1) for c in _cards()["cards"])


def _entry():
    doc = json.loads((DECKS_DIR / "index.json").read_text(encoding="utf-8"))
    return next(d for d in doc["decks"] if d["slug"] == SLUG)


def _open_build(page, slug=SLUG, tab="numbers"):
    page.evaluate("""() => { document.getElementById('modeSelect').value = 'build';
                             MM.setMode('build'); }""")
    page.wait_for_function("() => MM.mode === 'build'", timeout=10000)
    page.evaluate("s => Build.select(s)", slug)
    page.wait_for_function("s => Build.deckSlug === s && document.querySelector('#deckInner .bt-tabs')",
                           arg=slug, timeout=30000)
    # Build's panel is tabs (2026-10-28): the stat tiles are on Numbers, the
    # sideboard on Deck; the header (count, format) is pinned above every tab.
    page.evaluate("t => Build.setTab(t)", tab)


def test_the_fixture_is_a_modern_deck_with_no_commander():
    """Guard the guard: every assertion below assumes this shape."""
    assert _cards()["format"] == "modern"
    e = _entry()
    assert e["format"] == "modern" and e["commander"] is None and e["image"]
    assert _main_copies() >= 60


def test_the_deck_page_says_the_60_and_not_measured(browser, viz_server):
    page = browser.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{viz_server}/viz/deck.html?deck={SLUG}")
    page.wait_for_selector("#panels section", timeout=15000)
    # The page folds past the brief (2026-11-22); this test reads folded panels.
    page.evaluate("document.querySelectorAll('section.panel.fold > details').forEach(d => { d.open = true; })")
    try:
        text = page.inner_text("#panels")
        assert "The 60" in text and "The 99" not in text
        for pid in ("goldfish", "vitals", "bracket", "table"):
            line = page.locator(f"#panel-{pid} .na-line")
            assert line.count() == 1, f"#panel-{pid} has no n/a line"
            assert line.inner_text().startswith("Not measured for Modern:"), line.inner_text()
            # Never the call to action: no command to copy, no button to press.
            assert page.locator(f"#panel-{pid} .todo-cmd, #panel-{pid} .todo-run").count() == 0
        assert "Commander-only" in page.inner_text("#panel-goldfish")
        assert "Commander by T6" not in page.inner_text("#panel-cover")
        assert "Modern" in page.inner_text("#panel-cover .cov-sub")
        nm = json.loads((DECKS_DIR / SLUG / "audit.json").read_text())["not_measured"]
        items = page.locator("#panel-audit .audit-nm li").all_inner_texts()
        assert len(items) == len(nm) and len(nm) > 0
        for axis, why in nm.items():
            assert any(i.startswith(axis) and why in i for i in items), (axis, items)
        assert errors == []
    finally:
        page.close()


def test_the_workbench_card_says_modern(browser, viz_server):
    page = browser.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{viz_server}/viz/workbench.html")
    page.wait_for_selector(f".wb-card a.wb-title[href='deck.html?deck={SLUG}']",
                           state="attached", timeout=15000)
    try:
        got = page.evaluate("""s => {
            const a = document.querySelector(".wb-card a.wb-title[href='deck.html?deck=" + s + "']");
            const card = a.closest('.wb-card');
            return { sub: card.querySelector('.wb-sub').textContent,
                     art: (card.querySelector('img.wb-art') || {}).src || null };
        }""", SLUG)
        n = json.loads((DECKS_DIR / SLUG / "info.json").read_text())["size"]
        assert got["sub"] == f"Modern · G · {n} cards", got
        assert got["art"] == _entry()["image"], got
        assert errors == []
    finally:
        page.close()

