"""Prices as dated evidence on the two pages that quote them (Area B2, 2026-10-09).

The deck page's cover carries one Price line — the total from `prices.json` with its
source and `as_of` — and the Build card panel's deck block carries one price row per
card from the same file. Both are ROUTED IN at the URL the page fetches, like the
combos fixture, so the assertions do not move when `prices --write` re-runs against a
new day's feed; the absent case routes a 404 and asserts there is no line at all,
because a cover that printed a live figure would be the one number with no date on it.
"""
import json

import pytest

from test_viz_deck_combos import _new_page

pytestmark = pytest.mark.browser

PRICES = {
    "slug": "sharknado", "branch": None, "as_of": "2026-10-09", "source": "manapool",
    "currency": "USD", "decklist_sha256": "0" * 64,
    "cards": {
        "Arcane Signet": {"scryfall_id": "a" * 32, "printing": "(C20) 232", "nm_cents": 420,
                          "lp_cents": 380, "foil_cents": 900, "quantity": 1, "note": None,
                          "url": "https://manapool.com/card/c20/232/arcane-signet"},
        "Rhystic Study": {"scryfall_id": "b" * 32, "printing": "(J22) 114", "nm_cents": 6959,
                          "lp_cents": None, "foil_cents": None, "quantity": 1, "note": None,
                          "url": None},
    },
    "total_cents": 420 + 6959, "total_nm_cents": 420 + 6959,
    "missing": ["Island"],
}


def test_the_cover_quotes_the_total_with_its_source_and_date(browser, viz_server):
    page, errors = _new_page(browser, viz_server, "sharknado",
                             [("prices.json", json.dumps(PRICES), 200)])
    try:
        assert errors == []
        book = page.locator("#panel-cover .cov-book")
        assert book.count() == 1
        # `inner_text` is uppercased by the book's CSS; read the DOM text.
        dts = book.locator("dt").evaluate_all("els => els.map(e => e.textContent)")
        assert "Price" in dts, dts
        line = page.locator("#panel-cover .cov-price").inner_text()
        assert line.startswith("≈ $74"), line
        assert "(Manapool, 2026-10-09; 1 unpriced)" in line, line
        # Beside the deck line, in the same book.
        assert dts.index("Price") == dts.index("Deck") + 1, dts
    finally:
        page.close()


def test_no_prices_file_means_no_price_line(browser, viz_server):
    page, errors = _new_page(browser, viz_server, "sharknado",
                             [("prices.json", "", 404)])
    try:
        assert errors == []
        assert page.locator("#panel-cover .cov-price").count() == 0
        assert "Price" not in page.locator("#panel-cover .cov-book dt").evaluate_all(
            "els => els.map(e => e.textContent)")
    finally:
        page.close()
