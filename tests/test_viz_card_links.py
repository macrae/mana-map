"""Every card name on a bench page is a link to the map, added without being asked
(MAP-3, 2026-12-14): `shell.js` reads `data/card_names.json` and links exact names in
any text a page draws, now or later."""

from __future__ import annotations

import json

import pytest

from kit.browser import deck_row as _deck, open_page

pytestmark = pytest.mark.browser

NAMES = {
    "names": ["Sol Ring", "Ring of Thune", "Ponder", "Opt", "Recall", "Displacer Kitten",
              "Krenko, Mob Boss", "Tergrid, God of Fright // Tergrid's Lantern"],
    "faces": {"Tergrid, God of Fright": "Tergrid, God of Fright // Tergrid's Lantern"},
}

PROSE = ("Krenko, Mob Boss taps for Goblins. Sol Ring comes down first, and Sol Ring again "
         "is not linked twice. Recall that Opt is a word here, but Ponder is a card. "
         "Tergrid, God of Fright punishes discard. A ring is not Sol Ring's cousin.")


def _page(browser, viz_server):
    page = open_page(browser, viz_server, "workbench.html", decks=[_deck("alpha")],
                     before=lambda p: p.route("**/data/card_names.json*", lambda r: r.fulfill(
                         status=200, body=json.dumps(NAMES), content_type="application/json")))
    page.evaluate("""(text) => {
        const p = document.createElement('p'); p.id = 'prose'; p.textContent = text;
        const c = document.createElement('code'); c.id = 'code'; c.textContent = 'Sol Ring';
        document.body.appendChild(p); document.body.appendChild(c);
    }""", PROSE)
    page.wait_for_selector("#prose a.cardname", timeout=10_000)
    return page


def test_a_card_named_in_prose_drawn_after_load_becomes_one_map_link(browser, viz_server):
    page = _page(browser, viz_server)
    try:
        links = page.locator("#prose a.cardname")
        cards = [links.nth(i).get_attribute("data-card") for i in range(links.count())]
        assert cards == ["Krenko, Mob Boss", "Sol Ring", "Ponder",
                         "Tergrid, God of Fright // Tergrid's Lantern"]
        sol = page.locator("#prose a.cardname[data-card='Sol Ring']")
        assert sol.get_attribute("href") == "map.html?card=Sol%20Ring"
        assert page.locator("#code a").count() == 0, "code is never linked"
        assert page.errors == []
    finally:
        page.close()
