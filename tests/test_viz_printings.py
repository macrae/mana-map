"""Drawing the printing the pilot sleeves.

`Shell.cardImageUrl` returns a `cards.json` entry's own image (its face for a
double-faced card, `art_crop` when asked, upsized in place for a larger version) and
falls back to the by-name address without one; and the deck page's hover art for a card
in the deck is that `cards.json` image, not Scryfall's default for the name. Nothing
here reaches Scryfall, and the deck is the fixture bench's.
"""

from __future__ import annotations

import json

import pytest

from conftest_viz import CARD_PNG, page, serve_card_images_locally  # noqa: F401
from kit.bench import SLUG, bench  # noqa: F401
from kit.browser import open_page

pytestmark = pytest.mark.browser


def test_card_image_url_prefers_the_entry_and_falls_back_by_name(page):
    r = page.evaluate("""() => {
      const dfc = {name: 'A // B', image: 'https://cards.scryfall.io/normal/front/x.jpg',
                   art_crop: 'https://cards.scryfall.io/art_crop/front/x.jpg',
                   card_faces: [{name: 'A', image: 'https://cards.scryfall.io/normal/front/x.jpg'},
                                {name: 'B', image: 'https://cards.scryfall.io/normal/back/x.jpg'}]};
      const split = {name: 'Fire // Ice', image: 'https://cards.scryfall.io/normal/front/s.jpg',
                     card_faces: [{name: 'Fire', image: null}, {name: 'Ice', image: null}]};
      return {
        plain: Shell.cardImageUrl('A // B', 'normal', dfc),
        art: Shell.cardImageUrl('A // B', 'art_crop', dfc),
        back: Shell.cardImageUrl('B', 'normal', dfc),
        splitFace: Shell.cardImageUrl('Ice', 'normal', split),
        bare: Shell.cardImageUrl('Sol Ring', 'small'),
        empty: Shell.cardImageUrl('Sol Ring', 'normal', {name: 'Sol Ring'}),
      };
    }""")
    assert r["plain"] == "https://cards.scryfall.io/normal/front/x.jpg"
    assert r["art"] == "https://cards.scryfall.io/art_crop/front/x.jpg"
    assert r["back"] == "https://cards.scryfall.io/normal/back/x.jpg", "a face by its name"
    assert r["splitFace"] == "https://cards.scryfall.io/normal/front/s.jpg", "a split card's one image"
    assert r["bare"] == "https://api.scryfall.com/cards/named?exact=Sol%20Ring&format=image&version=small"
    assert r["empty"] == "https://api.scryfall.com/cards/named?exact=Sol%20Ring&format=image&version=normal", (
        "an entry with no image falls back by name, never to nothing")
    assert page.js_errors == []


def test_a_larger_version_upsizes_the_sleeved_printing(page):
    """The card panel asks for `large` and the magnifier for `png` (2026-10-10). The
    entry holds Scryfall's `normal`; the version is a PATH segment on Scryfall's
    CDN, so the sleeved printing must upsize in place — not fall back to the
    by-name default printing, and not stay at `normal` under a `large` label."""
    r = page.evaluate("""() => {
      const dfc = {name: 'A // B', image: 'https://cards.scryfall.io/normal/front/x.jpg?1700',
                   card_faces: [{name: 'A', image: 'https://cards.scryfall.io/normal/front/x.jpg?1700'},
                                {name: 'B', image: 'https://cards.scryfall.io/normal/back/x.jpg?1700'}]};
      const odd = {name: 'C', image: 'https://example.org/c.jpg'};
      return {
        large: Shell.cardImageUrl('A // B', 'large', dfc),
        back: Shell.cardImageUrl('B', 'large', dfc),
        png: Shell.cardImageUrl('A // B', 'png', dfc),
        normal: Shell.cardImageUrl('A // B', 'normal', dfc),
        odd: Shell.cardImageUrl('C', 'large', odd),
        byName: Shell.cardImageUrl('Sol Ring', 'large'),
      };
    }""")
    assert r["large"] == "https://cards.scryfall.io/large/front/x.jpg?1700"
    assert r["back"] == "https://cards.scryfall.io/large/back/x.jpg?1700", "the back face upsizes too"
    assert r["png"] == "https://cards.scryfall.io/png/front/x.png?1700"
    assert r["normal"] == "https://cards.scryfall.io/normal/front/x.jpg?1700", "normal is untouched"
    assert r["odd"] == "https://example.org/c.jpg", "a non-Scryfall URL is never rewritten"
    assert r["byName"].endswith("&version=large")
    assert page.js_errors == []


def test_the_deck_page_draws_the_cards_json_image(browser, viz_server, bench):
    """Every card the Deck Context names that is in the deck pops the image `cards.json`
    holds for it (the sleeved printing), never the by-name lookup."""
    cards = json.loads((bench / "decks" / SLUG / "cards.json").read_text())["cards"]
    by_name = {c["name"]: c for c in cards}

    def local_images(pg):
        serve_card_images_locally(pg)
        pg.route("https://cards.scryfall.io/**", lambda route: route.fulfill(
            status=200, content_type="image/png", body=CARD_PNG))

    pg = open_page(browser, viz_server, f"deck.html?deck={SLUG}", data=bench, before=local_images)
    try:
        # `attached`, not visible: a pop is hidden until its link is hovered.
        pg.wait_for_selector("#panel-context a.cardref img.card-pop", state="attached")
        pops = pg.eval_on_selector_all(
            "#panel-context a.cardref",
            "els => els.map(a => { const img = a.querySelector('img.card-pop');"
            " return {name: a.getAttribute('data-card') || a.textContent.trim(),"
            " src: img && img.getAttribute('data-src')}; })")
        in_deck = [p for p in pops if p["name"] in by_name and p["src"]]
        assert len(in_deck) >= 5, f"too few deck cards with hover art to check: {len(in_deck)}"
        wrong = [p for p in in_deck if p["src"] != by_name[p["name"]]["image"]]
        assert wrong == [], wrong[:3]
        assert pg.errors == []
    finally:
        pg.close()
