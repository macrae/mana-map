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


def test_every_row_offers_its_destinations_by_name(browser, viz_server):
    """Named links, and the deck's name is the link to its page — no hidden hit area.
    `deck.html?deck=`, `map.html?deck=` and `goldfish.html?deck=` are inbound contracts."""
    page = open_page(browser, viz_server, "workbench.html",
                     decks=[_deck("alpha", has={"page": True})],
                     files={("alpha", "info.json"): {}})
    try:
        page.wait_for_selector("tr.fl-row", state="attached", timeout=15000)
        hrefs = page.eval_on_selector_all(
            ".fl-links a", "els => els.map(e => e.getAttribute('href'))")
        assert hrefs == ["map.html?deck=alpha", "deck.html?deck=alpha#panel-context",
                         "goldfish.html?deck=alpha"], hrefs
        assert page.get_attribute("a.fl-name", "href") == "deck.html?deck=alpha"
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
