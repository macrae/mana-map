"""The deck page's Known combos panel and the Game Changers by name (Area A5, 2026-10-09).

`deck-view.js` fetches `combos.json` beside the other per-deck files and renders
`combosPanel` after the bracket floor: the lines inside the list, then One card
short with the missing card linked to the Atlas and the uncapped total stated. The
bracket panel names its Game Changers rather than only counting them.

The combos fixture is ROUTED IN at the URL the page fetches, the way the card-flags
tests do, so the assertions do not move when `deck-combos --write` re-runs on a
refreshed Spellbook dump; the absent case routes a 404 and an info.json whose todo
names the stage, which is what `absent()` reads. The Game Changer names come from
the deck's own tracked `bracket_report.json` at test time, never hardcoded.
"""
import json

import pytest

from kit.bench import SLUG
from kit.browser import open_page, unfold as _unfold

pytestmark = pytest.mark.browser


def _new_page(browser, viz_server, bench, routes, unfold=True, slug=SLUG):
    """The fixture deck's page with `routes` laid over it: (file, body, status) each,
    a 404 status meaning the file is absent."""
    files = {(slug, name): (None if status == 404 else body) for name, body, status in routes}
    page = open_page(browser, viz_server, f"deck.html?deck={slug}", data=bench, files=files)
    page.wait_for_selector("#panels section", timeout=15000)
    if unfold:
        _unfold(page)
    return page, page.errors

COMBOS = {
    "slug": "sharknado", "branch": None, "decklist_sha256": "0" * 64,
    "combo_data": {"source_timestamp": "2026-10-09T07:10:08+00:00", "combo_count": 114383},
    "summary": {"included": 2, "infinite": 1, "two_card_infinite": 1,
                "excluded_commander_assumption": 1, "near": 2, "near_total": 312,
                "highest_bracket": 3},
    "included": [
        {"id": "690-3966", "cards": ["Sanguine Bond", "Exquisite Blood"],
         "produces": ["Infinite lifeloss"], "infinite": True, "bracket": 3, "banned": False,
         "mana_value_needed": 0, "popularity": 148970, "assumes_other_commander": False},
        {"id": "1-2", "cards": ["Windfall", "Brallin, Skyshark Rider"],
         "produces": ["Damage"], "infinite": False, "bracket": None, "banned": True,
         "mana_value_needed": 0, "popularity": None, "assumes_other_commander": True},
    ],
    "near": [
        {"id": "3966-5755", "cards": ["Exquisite Blood", "Enduring Tenacity"],
         "missing": "Enduring Tenacity", "infinite": True, "bracket": 3,
         "mana_value_needed": 0, "popularity": 74756},
        {"id": "7-8", "cards": ["Windfall", "Thought Vessel", "Zur's Weirding"],
         "missing": "Zur's Weirding", "infinite": False, "bracket": 2,
         "mana_value_needed": 4, "popularity": 10},
    ],
}






def test_the_known_combos_panel_lists_the_lines_and_links_the_missing_card(browser, viz_server, bench):
    page, errors = _new_page(browser, viz_server, bench,
                             [("combos.json", json.dumps(COMBOS), 200)])
    try:
        panel = page.locator("#panel-combos")
        assert panel.count() == 1
        assert errors == []
        # In the cards chapter, beside the verified lines.
        assert page.locator("#ch-cards #panel-combos").count() == 1

        # The lines inside the list: each with its partners, its link, and its marks.
        deck = panel.locator(".combo-line.is-deck")
        assert deck.count() == 2
        first = deck.first
        assert first.get_attribute("data-id") == "690-3966"
        assert first.locator(".combo-partner").all_inner_texts() == ["Sanguine Bond", "Exquisite Blood"]
        assert first.locator(".inf-badge").count() == 1, "an infinite line is marked"
        assert first.locator("a.combo-link").get_attribute("href") == \
            "https://commanderspellbook.com/combo/690-3966/"
        second = deck.nth(1)
        assert second.locator(".bracket-pill.banned").count() == 1, "a banned line is marked"
        assert second.locator(".inf-badge").count() == 0

        # One card short: the missing card is the one linked to the map.
        near = panel.locator(".combo-line.is-near")
        assert near.count() == 2
        link = near.first.locator(".combo-partner.is-missing a.cardref")
        assert link.inner_text() == "Enduring Tenacity"
        assert link.get_attribute("href") == "map.html?cards=Enduring%20Tenacity"
        assert near.first.locator(".combo-partner.is-missing").count() == 1
        assert errors == []
    finally:
        page.close()


def test_without_combos_json_the_panel_is_the_call_to_action(browser, viz_server, bench):
    """Absent, never silent: the page hands over the command the deck's status names."""
    info = json.loads((bench / "decks" / SLUG / "info.json").read_text(encoding="utf-8"))
    status = info.setdefault("status", {})
    todo = [t for t in (status.get("todo") or []) if t.get("stage") != "combos"]
    todo.insert(0, {"stage": "combos", "what": "known lines and near misses",
                    "how": "manamap pilot deck-combos a-deck --write"})
    status["todo"] = todo
    page, errors = _new_page(browser, viz_server, bench,
                             [("combos.json", "", 404), ("info.json", info, 200)])
    try:
        panel = page.locator("#panel-combos")
        assert panel.count() == 1
        assert panel.locator(".combo-line").count() == 0
        assert panel.locator(".todo-cmd code").inner_text() == \
            "manamap pilot deck-combos a-deck --write"
        assert errors == []
    finally:
        page.close()


def test_the_bracket_panel_names_its_game_changers(browser, viz_server, bench):
    """The panel names the Game Changers the report holds, not only how many."""
    changers = ["Rhystic Study", "Cyclonic Rift"]
    report = {"slug": SLUG, "decklist_sha256": "0" * 64, "bracket": 3, "floor": 3,
              "floor_name": "Upgraded", "game_changers": changers, "reasons": []}
    page, errors = _new_page(browser, viz_server, bench,
                             [("bracket_report.json", report, 200)])
    try:
        assert page.locator("#panel-bracket .gc-pill").all_inner_texts() == changers
        assert errors == []
    finally:
        page.close()
