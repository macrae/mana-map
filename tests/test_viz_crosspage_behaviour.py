"""Browser behaviour: contracts across pages.

THE BEHAVIOUR CORE (2026-11-22). Split from `test_viz_behaviour.py` (272 tests) and cut
to what a page must DO: boot without a JS error, read and write the right files,
land deep links, and show exactly what the artifacts hold. Wording, layout, pixels,
timing and JS source text are not tested here — the pages change fast and those
tests broke on every change. A new test asserts a behaviour, never a phrase.
"""
from __future__ import annotations
import pytest
from kit.browser import deck_row as _deck, open_page

pytestmark = pytest.mark.browser


def test_every_card_offers_all_three_destinations_by_name(browser, viz_server):
    """Three named links, and NOTHING implicit.

    The card used to be one big invisible link to the dossier. The rule behind
    that — "a card that opens two different things depending on where you click
    is the interaction bug the atlas already fixed once" — is obeyed here by
    deleting the invisible target rather than adding a second one.

    `deck.html?deck=<slug>` and `map.html?deck=<slug>` (on to the viewer) are both inbound
    contracts other surfaces already rely on: the dossier deep-links from every
    manual, and the map reads `?deck=` on entry to land in Build with the deck
    loaded rather than on an unfiltered 34,890-card atlas.
    """
    page = open_page(browser, viz_server, "workbench.html",
                     decks=[_deck("alpha", has={"page": True})],
                     files={("alpha", "info.json"): {}})
    try:
        hrefs = page.eval_on_selector_all(
            ".wb-links a", "els => els.map(e => e.getAttribute('href'))")
        assert hrefs == ["map.html?deck=alpha", "goldfish.html?deck=alpha"], hrefs
        # The title is the deck page (PRD v2: the Deck Context leads it; it was the
        # Pilot's Manual until 2026-10-07) — a LABELLED link, not a hidden hit area.
        assert page.get_attribute(".wb-title", "href") == "deck.html?deck=alpha"
        assert page.query_selector_all(".wb-hit") == []
    finally:
        page.close()


def _shell_page(browser, viz_server, path):
    return open_page(browser, viz_server, path.replace("/viz/", "", 1),
                     viewport={"width": 1280, "height": 800})


def test_the_library_count_crosses_surfaces(browser, viz_server):
    """The count is readable with no corpus BECAUSE the library stores names.

    Had it stored row indices — the form that got the previous attempt deleted —
    a page would have to load the whole index to say "4". That is the quieter
    second argument for names, and this test is where it is asserted.
    """
    page = _shell_page(browser, viz_server, "/viz/workbench.html")
    try:
        # Seed the store and load the page against it, which is what a pilot
        # arriving from the Atlas actually does. Asserted through the rendered
        # strip rather than through whichever object holds the list, so it stays
        # a statement about the product and not about the plumbing.
        page.evaluate("""() => {
            localStorage.setItem('manamap-library', JSON.stringify({
                v: 1, corpus: null,
                cards: ['Sol Ring', 'Rhystic Study', 'Command Tower', 'Cyclonic Rift'],
            }));
            location.reload();
        }""")
        page.wait_for_function("() => document.querySelector('.shell-library')",
                               timeout=20000)
        shown = page.evaluate("() => document.querySelector('.shell-library').innerText")
        assert "4" in shown, f"shell shows {shown!r}"
        assert page.errors == []
    finally:
        page.close()
