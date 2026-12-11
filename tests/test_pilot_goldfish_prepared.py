"""PREPARED (2026-12-09, meren study 039): a creature that enters prepared and whose spell face
returns a creature card from the graveyard to hand -- Cheerful Osteomancer // Raise Dead. The
reader is held to a corpus of one; the behaviour is PAIRED (the same hundred on the same seeds,
the card live against the card with its prepare line blanked) and proved by removing the hook."""

import pytest
import copy

from manamap.pilot import goldfish
from manamap.pilot.goldfish_profiles import engine_profile

from conftest import requires_deck, requires_dump

OSTEO = {"name": "Cheerful Osteomancer // Raise Dead", "mana_cost": "{3}{B} // {B}",
         "type_line": "Creature — Orc Warlock // Sorcery",
         "oracle_text": "This creature enters prepared. (While it's prepared, you may cast a copy of "
                        "its spell. Doing so unprepares it.) // Return target creature card from "
                        "your graveyard to your hand."}


def test_the_raise_dead_face_is_read_and_the_other_prepare_faces_are_not():
    pr = engine_profile(OSTEO)["prepared_regrow"]
    assert pr == {"cost": 1, "pips": [frozenset({"B"})]}
    # Regrowth returns ANY card -- the yard model holds creature cards only, so it stays dark
    regrowth = dict(OSTEO, name="Emeritus of Abundance // Regrowth", mana_cost="{2}{G} // {1}{G}",
                    oracle_text="Vigilance This creature enters prepared. // Return target card "
                                "from your graveyard to your hand.")
    assert engine_profile(regrowth)["prepared_regrow"] is None
    # "becomes prepared" is a trigger, not an entry
    becomes = dict(OSTEO, oracle_text="Whenever you attack, this creature becomes prepared. // "
                                      "Return target creature card from your graveyard to your hand.")
    assert engine_profile(becomes)["prepared_regrow"] is None


def _with_osteo(live):
    from manamap.pilot import try_swap
    from manamap.pilot.common import load_deck_cards
    doc = copy.deepcopy(load_deck_cards("meren-recursion"))
    out = "Tamiyo's Safekeeping"
    assert any(c["name"] == out for c in doc["cards"]), f"{out} left the list"
    doc["cards"] = [c for c in doc["cards"] if c["name"] != out]
    card = try_swap.corpus_card("Cheerful Osteomancer")
    assert card["power"] == "4", "the body must read as the printed 4/2"
    if not live:
        card["oracle_text"] = card["oracle_text"].replace("This creature enters prepared.", "")
    doc["cards"].append(card)
    return goldfish.run("meren-recursion", doc=doc, iterations=600, seed=7, quiet=True,
                        _band=False)["metrics"]["commander_recursion"]


@pytest.mark.regression
@requires_deck
@requires_dump
def test_a_prepared_raise_dead_returns_creature_cards_and_only_the_live_card_does():
    on, off = _with_osteo(True), _with_osteo(False)
    assert on.get("mean_regrown_by_prepared", 0) > 0.02, on
    assert "mean_regrown_by_prepared" not in off, "absent means absent, never zero"
