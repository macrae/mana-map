"""Moxfield and DeckCheck on the pages: out by copy, a recorded link, on the fixture bench.

Moxfield has no API and refuses every server-side request (docs/integrations.md), so the
pages never talk to it. Two surfaces are tested here:

- **"Copy for Moxfield" on the deck page.** With a local server the text is `deck-export`'s
  own output, asked for through `cli`. With none, the page renders the deck's
  `decklist.txt` itself (`Decklist.parse` + `Decklist.render`), the browser's mirror of
  the Python renderer. The mirror is held to the Python function on the same text.
- **A recorded link** (`links.moxfield` / `links.deckcheck` on a manifest row) is a link on
  the deck's cover and on its workbench card, and only when it points at that service.
"""
from __future__ import annotations

import json

import pytest

from kit.bench import SIXTY, SLUG, bench  # noqa: F401
from kit.browser import open_page
from manamap.pilot import deck_export
from manamap.pilot.fetch_deck import parse_decklist

pytestmark = pytest.mark.browser

INDEX = ("index.json", "")
MOX_URL = "https://moxfield.com/decks/AbC123xyz"
DC_URL = "https://deckcheck.co/app/decklist/AbC_12-xyz"
NEW_DECK = "https://moxfield.com/decks/personal"

_STUBS = """
window.__opened = null; window.__copied = null;
window.open = function (u, t, f) { window.__opened = [u, t, f]; return null; };
Object.defineProperty(navigator, 'clipboard', {
  configurable: true,
  value: { writeText: function (t) { window.__copied = t; return Promise.resolve(); } }
});
"""


def _decklist(bench, slug):
    return (bench / "decks" / slug / "decklist.txt").read_text(encoding="utf-8")


def _python_export(text):
    return deck_export.render(parse_decklist(text), "moxfield")


def _manifest(bench, slug=SLUG, **links):
    """The bench's manifest with `links` recorded on one deck: {service: url}."""
    doc = json.loads((bench / "decks" / "index.json").read_text())
    row = next(d for d in doc["decks"] if d["slug"] == slug)
    row["links"] = {service: {"url": url, "id": url.rsplit("/", 1)[-1], "as_of": "2026-10-09"}
                    for service, url in links.items()}
    return doc


def _deck_page(browser, viz_server, bench, slug=SLUG, manifest=None, api=None):
    page = open_page(browser, viz_server, f"deck.html?deck={slug}", data=bench, api=api,
                     files={INDEX: manifest} if manifest else None,
                     before=lambda p: p.add_init_script(_STUBS))
    page.wait_for_selector('[data-act="moxfield-copy"]')
    return page


def _copy(page):
    """Press Copy for Moxfield: (what was copied, the address it opened)."""
    page.click('[data-act="moxfield-copy"]')
    page.wait_for_function("() => window.__opened !== null")
    return page.evaluate("() => window.__copied"), page.evaluate("() => window.__opened")


def _parser(browser, viz_server):
    page = browser.new_page()
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.goto(f"{viz_server}/tests/fixtures/parser_page.html")
    page.wait_for_function("() => !!window.Decklist")
    return page


# ── the browser's export is the Python export ────────────────────────────────

def test_the_browser_renders_a_list_as_the_python_export_does(browser, viz_server, bench):
    """One list in, the same text out of both renderers: a Commander list with two
    commanders, a 60 with pinned printings and no commander, and the corners neither
    has (an etched marker, a commander in the sideboard, a sideboard section)."""
    corners = ("Commander:\n1 Zur the Enchanter (CSP) 140 *F*\n\nDeck:\n"
               "1 Sol Ring (C21) 263 *E*\n2 Æther Vial\n1 Arcane Signet\n\n"
               "Sideboard:\n1 Yawgmoth, Thran Physician *CMDR*\n3 Duress (M19) 94\n")
    page = _parser(browser, viz_server)
    try:
        for text in (_decklist(bench, SLUG), _decklist(bench, SIXTY), corners):
            got = page.evaluate("t => Decklist.render(Decklist.parse(t, {printings: true}))", text)
            assert got == _python_export(text)
        # Without the option, a parse carries only the four fields every caller relies on.
        plain = page.evaluate("t => Decklist.parse(t)", corners)
        assert all(set(e) == {"name", "quantity", "is_commander", "board"} for e in plain)
        assert page.errors == []
    finally:
        page.close()


# ── the deck page ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("slug", [SLUG, SIXTY])
def test_with_no_server_copy_renders_the_list_in_the_browser(browser, viz_server, bench, slug):
    """No server and no recorded link: the button copies the deck's export and opens
    Moxfield's new-deck page."""
    page = _deck_page(browser, viz_server, bench, slug)
    try:
        assert page.locator("a.cov-moxfield").count() == 0
        copied, opened = _copy(page)
        assert copied == _python_export(_decklist(bench, slug))
        assert opened == [NEW_DECK, "_blank", "noopener"]
        assert page.errors == []
    finally:
        page.close()


def test_with_a_server_copy_asks_it_for_the_export(browser, viz_server, bench):
    """The text is the `cli` command's own output, asked for with the terminal's argv."""
    calls: list = []
    stdout = "Deck:\n1 Sol Ring\n"

    def cli(args):
        calls.append(args)
        return {"stdout": stdout, "exit": 0}

    page = _deck_page(browser, viz_server, bench,
                      api={"cli": cli, "page/state": {}, "deck/measures": {"stages": {}, "drafts": []}})
    try:
        page.wait_for_function("() => Api.ready && Api.has('cli')")
        copied, opened = _copy(page)
        assert calls == [{"argv": ["deck-export", SLUG, "--format", "moxfield"]}]
        assert copied == stdout
        assert opened[0] == NEW_DECK
        assert page.errors == []
    finally:
        page.close()


def test_a_recorded_link_is_on_the_cover_and_is_where_copy_opens(browser, viz_server, bench):
    page = _deck_page(browser, viz_server, bench, manifest=_manifest(bench, moxfield=MOX_URL))
    try:
        a = page.wait_for_selector("#panels a.cov-moxfield")
        assert a.get_attribute("href") == MOX_URL
        assert a.get_attribute("target") == "_blank"
        assert "noopener" in a.get_attribute("rel")
        assert _copy(page)[1][0] == MOX_URL
        assert page.errors == []
    finally:
        page.close()


def test_a_link_that_is_not_moxfields_is_not_drawn(browser, viz_server, bench):
    """The href is where a bad string becomes a live link, so the page checks the host
    itself, and Copy falls back to the new-deck page."""
    page = _deck_page(browser, viz_server, bench,
                      manifest=_manifest(bench, moxfield="javascript:alert(1)"))
    try:
        assert page.locator("a.cov-moxfield").count() == 0
        assert _copy(page)[1][0] == NEW_DECK
        assert page.errors == []
    finally:
        page.close()


def test_a_deckcheck_link_sits_beside_moxfields(browser, viz_server, bench):
    page = _deck_page(browser, viz_server, bench,
                      manifest=_manifest(bench, moxfield=MOX_URL, deckcheck=DC_URL))
    try:
        a = page.wait_for_selector("#panels a.cov-deckcheck")
        assert a.get_attribute("href") == DC_URL
        assert "noopener" in a.get_attribute("rel")
        assert page.locator("#panels a.cov-moxfield").count() == 1
        assert page.errors == []
    finally:
        page.close()


# ── the workbench ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("service, url", [("moxfield", MOX_URL), ("deckcheck", DC_URL)])
def test_the_workbench_card_carries_the_decks_link(browser, viz_server, bench, service, url):
    """The link is on the card of the deck that recorded it, and on no other card."""
    page = open_page(browser, viz_server, "workbench.html", data=bench,
                     files={INDEX: _manifest(bench, **{service: url})})
    title = f".wb-card a.wb-title[href='deck.html?deck={SLUG}']"
    try:
        page.wait_for_selector(title, state="attached")
        got = page.evaluate("""([title, cls]) => {
            const card = document.querySelector(title).closest('.wb-card');
            const a = card.querySelector('a.' + cls);
            const links = [...document.querySelectorAll('a.wb-moxfield, a.wb-deckcheck')];
            return { href: a && a.getAttribute('href'),
                     elsewhere: links.filter(l => !l.closest('.wb-card').querySelector(title)).length,
                     kinds: [...new Set(links.map(l => l.className.match(/wb-(moxfield|deckcheck)/)[1]))] };
        }""", [title, f"wb-{service}"])
        assert got == {"href": url, "elsewhere": 0, "kinds": [service]}, got
        assert page.errors == []
    finally:
        page.close()
