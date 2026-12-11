"""The branch page's four chapters and the workbench's way in (2026-11-22).

The page is the call, the cards, the instruments, the trail: the study first, everything
past the call folded. On the fixture bench's open branch (`kit.bench.BRANCH`), so nothing
here is conditional on what the pilot's decks happen to hold.
"""
import json

import pytest

from kit.bench import BRANCH, SLUG
from kit.browser import open_page

pytestmark = pytest.mark.browser


def _branch(browser, viz_server, bench, hash_=""):
    page = open_page(browser, viz_server, f"branch.html?deck={SLUG}&branch={BRANCH}{hash_}", data=bench)
    page.wait_for_selector("#ch-call:not([hidden]) #study", timeout=20000)
    page.evaluate("() => window.mmWhenIdle({timeout: 15000})")
    return page


def test_the_call_leads_and_the_instruments_follow_the_cards(browser, viz_server, bench):
    page = _branch(browser, viz_server, bench)
    try:
        chapters = page.locator(".chapter:not([hidden])").evaluate_all("els => els.map(e => e.id)")
        assert chapters[0] == "ch-call", chapters
        assert chapters.index("ch-cards") < chapters.index("ch-instruments"), chapters
        # The study is the first thing in the call, whatever order the fetches landed in.
        assert page.evaluate("document.querySelector('#ch-call .panels').firstElementChild.id") == "study"
        # The nav is the chapters, every link landing on one that is drawn.
        links = page.locator("#branchNav a").evaluate_all("els => els.map(a => a.getAttribute('href'))")
        assert links and all(page.locator(h + ":not([hidden])").count() == 1 for h in links), links
        assert page.errors == []
    finally:
        page.close()


def test_past_the_call_every_panel_folds_and_none_opens_on_its_own(browser, viz_server, bench):
    page = _branch(browser, viz_server, bench)
    try:
        assert page.locator("section.panel.fold").count() >= 4, "the trail and the instruments fold"
        opened = page.evaluate(
            "Array.from(document.querySelectorAll('section.panel.fold > details')).filter(d => d.open).length")
        assert opened == 0, "nothing past the call opens on its own"
        # The goldfish is one instrument among the folds, and it is closed.
        assert page.locator("#ch-instruments #measured").count() == 1
        assert page.evaluate("document.querySelector('#measured').open") is False
        assert page.locator("#bill").count() == 0, "no bill: the bench has no card ownership"
        assert page.errors == []
    finally:
        page.close()


def test_a_deep_link_opens_its_fold_and_no_other(browser, viz_server, bench):
    page = _branch(browser, viz_server, bench, "#definitions")
    try:
        assert page.evaluate("document.querySelector('#definitions > details').open") is True
        assert page.evaluate("document.querySelector('#trail > details').open") is False
        page.evaluate("location.hash = '#trail'")
        page.wait_for_function("document.querySelector('#trail > details').open === true", timeout=5000)
    finally:
        page.close()


def test_the_workbench_card_is_a_way_in_and_its_branch_row_carries_the_call(browser, viz_server, bench):
    """The card is not a summary: the Context's first sentence is the title's tooltip and
    no paragraph, and each open branch is one line that carries its call."""
    info = json.loads((bench / "decks" / SLUG / "info.json").read_text())
    assert info["lead"], "the fixture deck has a Context, so it has a lead"
    page = open_page(browser, viz_server, "workbench.html", data=bench)
    try:
        page.wait_for_selector(".wb-card", timeout=20000)
        card = page.locator(f".wb-card:has(a.wb-title[href='deck.html?deck={SLUG}'])").first
        assert card.locator("a.wb-title").get_attribute("title") == info["lead"]
        assert card.locator("p").count() == 0, "a paragraph is back on the card"
        # The open branches are their own rack above the cards: the bench has exactly one.
        rows = page.locator(".wb-branchlist .wb-branch-row")
        assert rows.count() == 1
        assert rows.first.locator(f"a[href*='branch={BRANCH}']").count() == 1
        assert rows.first.locator(".wb-br-call").count() == 1
        assert page.errors == []
    finally:
        page.close()
