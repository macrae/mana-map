"""`/api/card-names`: the deck page's "find a card" box (2026-12-10)."""

from manamap import serve
from manamap.pilot import card_pool

POOL = {
    "Sol Ring": {"type_line": "Artifact", "mana_cost": "{1}", "color_identity": set(), "edhrec_rank": 1},
    "Solemn Simulacrum": {"type_line": "Artifact Creature", "mana_cost": "{4}", "color_identity": set(), "edhrec_rank": 40},
    "Solitude": {"type_line": "Creature", "mana_cost": "{3}{W}{W}", "color_identity": {"W"}, "edhrec_rank": None},
    "Absolute Law": {"type_line": "Enchantment", "mana_cost": "{1}{W}", "color_identity": {"W"}, "edhrec_rank": 5},
    "Lightning Bolt": {"type_line": "Instant", "mana_cost": "{R}", "color_identity": {"R"}, "edhrec_rank": 3},
}


def test_names_that_start_with_the_text_come_first_then_by_rank(monkeypatch):
    monkeypatch.setattr(card_pool, "load_pool", lambda: POOL)
    got = serve.call("card-names", {"q": "SOL"})
    # Absolute Law contains "sol" and outranks every prefix match but one: it still comes last.
    assert [c["name"] for c in got["cards"]] == ["Sol Ring", "Solemn Simulacrum", "Solitude", "Absolute Law"]
    assert got["cards"][2] == {"name": "Solitude", "type_line": "Creature", "mana_cost": "{3}{W}{W}", "identity": ["W"]}
    assert [c["name"] for c in serve.call("card-names", {"q": "sol", "limit": 2})["cards"]] == ["Sol Ring", "Solemn Simulacrum"]


def test_one_letter_is_not_a_search_and_no_corpus_is_no_cards(monkeypatch):
    monkeypatch.setattr(card_pool, "load_pool", lambda: POOL)
    assert serve.call("card-names", {"q": "s"}) == {"q": "s", "cards": []}
    assert serve.call("card-names", {}) == {"q": "", "cards": []}
    monkeypatch.setattr(card_pool, "load_pool", lambda: None)
    assert serve.call("card-names", {"q": "sol"})["cards"] == []


def test_it_is_a_read():
    assert "card-names" in serve.GETTABLE
