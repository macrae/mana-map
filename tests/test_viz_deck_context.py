"""The deck page renders the Deck Context (PRD v2 Step 3, 2026-10-07).

Browser tests over the tracked fleet: `viz/js/context-md.js` draws CONTEXT.md as
the dossier's first panel, card links get the page's hover art, and Cards by role
filters by name, colour, type and cost. Interactions go through Playwright
locators (real hit-testing), never `el.click()` in script — the Atlas review grid
shipped unclickable because its test skipped hit-testing.
"""
import json
import re

import pytest

from manamap.config import DECKS_DIR
from conftest_viz import idle
from kit.bench import SIXTY, SLUG
from kit.browser import UNFOLD, open_page, unfold as _unfold  # noqa: F401 (UNFOLD: other files import it here)

pytestmark = pytest.mark.browser


def _manifest():
    return json.loads((DECKS_DIR / "index.json").read_text())["decks"]


def _open(browser, viz_server, bench, slug=SLUG, unfold=True):
    """A fixture deck's page (`kit.bench`), every fold open unless the test is about folds."""
    page = open_page(browser, viz_server, f"deck.html?deck={slug}", data=bench)
    page.wait_for_selector("#panels section", timeout=15000)
    if unfold:
        _unfold(page)
    return page, page.errors


def test_every_deck_page_renders_without_a_script_error(browser, viz_server):
    """One uncaught error and the dossier renders NOTHING. sharknado's page was
    blank from 2026-09-29 to 2026-10-07: `signed()` lived only in branch-view.js
    and its decision ledger was the only one that called it.

    THE ONE BROWSER TEST THAT WALKS THE REAL DECKS, on purpose: a real deck's files can
    hold a shape no fixture has. It asserts nothing about what any deck contains."""
    checked = 0
    for d in _manifest():
        page = open_page(browser, viz_server, f"deck.html?deck={d['slug']}")
        try:
            page.wait_for_selector("#panels section", timeout=15000)
            assert page.errors == [], f"{d['slug']}: {page.errors}"
            checked += 1
        finally:
            page.close()
    assert checked >= 8


def test_the_overview_leads_and_the_context_carries_card_links_and_hover_art(browser, viz_server, bench):
    page, errors = _open(browser, viz_server, bench)
    try:
        first = page.locator("#panels section").first
        assert first.get_attribute("id") == "panel-cover"
        # Cards by job folds behind its title (2026-11-22); open it to hover a card.
        page.evaluate("document.querySelector('#panel-context > details').open = true")
        refs = page.locator("#panel-context a.cardref")
        assert refs.count() >= 50
        assert refs.first.get_attribute("href").startswith("map.html?cards=")
        refs.first.hover()
        idle(page)
        pop = refs.first.locator("img.card-pop")
        assert pop.get_attribute("src"), "hovering did not promote the preview's data-src"
        assert page.locator("#panel-context [data-section='cards-by-role']").count() == 1
        assert errors == []
    finally:
        page.close()


def test_cards_by_role_filters_by_type_name_colour_and_cost(browser, viz_server, bench):
    page, _ = _open(browser, viz_server, bench)
    try:
        bar = page.locator("#panel-context .ctx-filter")
        count = bar.locator(".ctx-count")
        hidden = "document.querySelectorAll('#panel-context li[hidden], #panel-context p[hidden]').length"
        assert page.evaluate(hidden) == 0

        bar.locator("select[data-f=type]").select_option("Land")
        lands = int(count.inner_text().split()[0])
        assert lands >= 30, f"only {lands} lands matched; the role written as a paragraph was skipped"
        assert page.evaluate(hidden) > 0

        bar.locator("select[data-f=type]").select_option("")
        bar.locator("input[data-f=name]").fill("windfall")
        assert count.inner_text().startswith("1 ")
        visible = page.locator("#panel-context a.cardref:not(.ctx-dim)").evaluate_all(
            "els => els.filter(e => e.closest('[hidden]') === null).map(e => e.dataset.card)")
        assert "Windfall" in visible

        bar.locator("input[data-f=name]").fill("")
        bar.locator("select[data-f=colour]").select_option("B")       # a Jeskai deck
        assert count.inner_text().startswith("0 ")
        bar.locator("select[data-f=colour]").select_option("")
        bar.locator("select[data-f=cost]").select_option("6")
        assert int(count.inner_text().split()[0]) >= 1

        bar.locator("select[data-f=cost]").select_option("")
        assert count.inner_text() == "" and page.evaluate(hidden) == 0
    finally:
        page.close()


def test_the_renderer_escapes_everything_it_does_not_mean(browser, viz_server, bench):
    """Text is escaped before markup is added back; only an http(s) or same-site
    link survives as a link."""
    page, _ = _open(browser, viz_server, bench)
    try:
        html = page.evaluate("""ContextMD.render(
            '## Head <img src=x onerror=alert(1)>\\n\\n' +
            'A <script>alert(1)</script> [bad](javascript:alert(1)) ' +
            '[ok](https://manamap.seanmacrae.com/viz/deck.html?deck=x) **b** _i_ `c`\\n' +
            '- [Sol Ring](https://manamap.seanmacrae.com/viz/index.html?cards=Sol+Ring)', {})""")
        assert "<script" not in html and "<img src=x" not in html and "javascript:" not in html
        assert 'href="deck.html?deck=x"' in html
        assert 'data-card="Sol Ring"' in html
        assert "<strong>b</strong>" in html and "<em>i</em>" in html and "<code>c</code>" in html
    finally:
        page.close()


def test_the_decklist_shows_every_copy_in_the_standing_order(browser, viz_server, bench):
    """No copy count appeared anywhere on this page until 2026-11-02. Drives the real
    page against cards.json: every card once, its quantity, non-lands before lands,
    each alphabetical."""
    doc = json.loads((bench / "decks" / SLUG / "cards.json").read_text())
    page, errors = _open(browser, viz_server, bench)
    try:
        rows = page.locator("#panel-decklist .dl-row")
        shown = [" ".join(t.split()) for t in rows.all_inner_texts()]
        assert len(shown) == len(doc["cards"]) and shown
        got = {re.sub(r"\s*\{.*$", "", t) for t in shown}
        for c in doc["cards"]:
            assert f"{c['quantity']} {c['name']}" in got, c["name"]
        # By type is the default, and every copy sits in exactly one group.
        blocks = page.locator("#panel-decklist .dl-h").all_inner_texts()
        joined = " ".join(blocks).lower()
        assert "lands" in joined and "creatures" in joined, blocks
        assert joined.rindex("lands") > joined.index("creatures"), "lands come last"
        main = sum(c["quantity"] for c in doc["cards"] if not c.get("is_commander"))
        counted = [int(b.split()[-1]) for b in blocks if not b.lower().startswith("commander")]
        assert sum(counted) == main, blocks
        for view in ("alpha", "cost", "type"):
            page.click(f"#panel-decklist .dl-view[data-view={view}]")
            assert page.locator("#panel-decklist .dl-row").count() == len(doc["cards"]), view
        assert errors == []
    finally:
        page.close()


def test_a_missing_thing_is_said_once_with_its_id_and_the_nav_lands(browser, viz_server, bench):
    """Absences moved into one strip. They are still STATED, or a new deck reads as a
    broken one, and a deep link to a missing panel still lands."""
    page, errors = _open(browser, viz_server, bench, SIXTY)
    try:
        ids = page.locator(".cg-row").evaluate_all("els => els.map(e => e.id)")
        assert len(ids) == len(set(ids)) and "panel-goldfish" in ids
        assert page.locator("#panel-goldfish .na-line").count() == 1
        links = page.locator(".dossier-nav a").evaluate_all("els => els.map(a => a.getAttribute('href'))")
        assert "#ch-cards" in links
        for href in links:
            assert page.locator(href).count() == 1, href
        assert page.evaluate("getComputedStyle(document.querySelector('.dossier-nav')).position") == "sticky"
        assert errors == []
    finally:
        page.close()


