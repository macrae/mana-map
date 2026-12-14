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
        # The scorecard leads the call (2026-12-14), then the study, whatever order the
        # fetches landed in.
        ids = page.evaluate("[...document.querySelector('#ch-call .panels').children].map(e => e.id)")
        assert ids[:2] == ["scorecard", "study"], ids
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


def test_the_workbench_row_opens_to_the_lead_and_each_open_branch(browser, viz_server, bench):
    """The row is a way in: its drawer leads with the Context's first sentence and lists
    each open branch once, linked to the branch page."""
    info = json.loads((bench / "decks" / SLUG / "info.json").read_text())
    assert info["lead"], "the fixture deck has a Context, so it has a lead"
    page = open_page(browser, viz_server, "workbench.html", data=bench)
    try:
        row = f"tr.fl-row[data-slug='{SLUG}']"
        page.wait_for_selector(row, state="attached", timeout=20000)
        page.evaluate("document.querySelectorAll('#racks details').forEach(d => d.open = true)")
        assert page.locator(f"{row} .fl-dot[href*='branch={BRANCH}']").count() == 1
        page.click(f"{row} td:nth-child(3)")
        drawer = page.locator(f"tr.fl-drawer[data-for='{SLUG}']")
        assert drawer.locator(".fl-lead").inner_text() == info["lead"]
        assert drawer.locator(f".fl-brlist a[href*='branch={BRANCH}']").count() == 1
        assert page.errors == []
    finally:
        page.close()
