"""Two discover blind spots (2026-12-15, the pilot: "fix the blind spots on Caparocti and Monstrous
Vortex too"): a discover on casting a big creature (Monstrous Vortex), and a discover on the card's
own attack paid by tapping two creatures (Caparocti Sunborn)."""
import copy
import json

import pytest

from manamap.pilot.goldfish_library import classify

from conftest import requires_deck

VORTEX = {"name": "Monstrous Vortex", "type_line": "Enchantment", "mana_cost": "{3}{G}", "cmc": 4,
          "oracle_text": "Whenever you cast a creature spell with power 5 or greater, discover X, "
                         "where X is that spell's mana value."}
CAPAROCTI = {"name": "Caparocti Sunborn", "type_line": "Legendary Creature — Human Soldier",
             "mana_cost": "{2}{R}{W}", "cmc": 4, "power": "4", "toughness": "4",
             "oracle_text": "Whenever Caparocti Sunborn attacks, you may tap two untapped artifacts "
                            "and/or creatures you control. If you do, discover 3."}


def _k(card):
    k = classify(card)
    return k[0] if isinstance(k, tuple) else k


def test_the_big_cast_discover_and_the_attack_discover_are_read():
    """PROVED RED by removing `_CAST_POWER_DISCOVER_RE` and `_ATTACK_DISCOVER_RE` from the readers."""
    assert _k(VORTEX)["engine"]["cast_power_discover"] == 5
    c = _k(CAPAROCTI)["combat"]
    assert (c["attack_discover"], c["attack_discover_tap"]) == (3, 2)
    # a discover on combat damage is not an attack discover
    hit = dict(CAPAROCTI, oracle_text="Whenever this creature deals combat damage to a player, "
                                      "discover 3.")
    assert _k(hit)["combat"]["attack_discover"] == 0


def _free_casts(doc):
    from manamap.pilot import goldfish
    R = goldfish.run("gishath", iterations=800, seed=5, with_results=True, quiet=True,
                     _band=False, doc=doc)["_results"]
    return sum(r["free_casts"] for r in R)


def _with(doc, card):
    d = copy.deepcopy(doc)
    c = next(c for c in d["cards"] if c["name"] == "Devil Dinosaur")
    c.update(card, card_faces=None, keywords=[])
    c.setdefault("power", None)
    c.setdefault("toughness", None)
    return d


@pytest.mark.regression
@requires_deck
@pytest.mark.parametrize("card,plain", [(VORTEX, "Enchantment."), (CAPAROCTI, "Vigilance")])
def test_on_gishath_each_discover_is_cast_free(card, plain):
    """In for Devil Dinosaur, against the same card with its text made plain, same seeds. PROVED
    RED by removing each firing site in `goldfish_turn` (the sums tie) and, for Vortex, the
    `_engine_permanent` clause (never cast)."""
    from manamap.pilot.common import deck_dir
    doc = json.loads((deck_dir("gishath") / "cards.json").read_text())
    assert _free_casts(_with(doc, card)) > _free_casts(_with(doc, dict(card, oracle_text=plain)))


PATH = {"name": "Descendants' Path", "type_line": "Enchantment", "mana_cost": "{2}{G}", "cmc": 3,
        "oracle_text": "At the beginning of your upkeep, reveal the top card of your library. If "
                       "it's a creature card that shares a creature type with a creature you "
                       "control, you may cast it without paying its mana cost. If you don't cast "
                       "it, put it on the bottom of your library."}
FAVOR = {"name": "Etali's Favor", "type_line": "Enchantment — Aura", "mana_cost": "{2}{R}",
         "cmc": 3, "oracle_text": "Enchant creature you control\nWhen this Aura enters, discover 3."
                                  "\nEnchanted creature gets +1/+1 and has trample."}


def test_the_upkeep_reveal_cast_is_read():
    """PROVED RED by removing `_UPKEEP_REVEAL_CAST_RE` from `engine_profile`."""
    assert _k(PATH)["engine"]["upkeep_reveal_cast"] is True
    assert _k(dict(PATH, oracle_text="At the beginning of your upkeep, reveal the top card of "
                                     "your library."))["engine"]["upkeep_reveal_cast"] is False


@pytest.mark.regression
@requires_deck
@pytest.mark.parametrize("card,plain", [
    (PATH, "Enchantment."),
    (FAVOR, "Enchant creature you control\nEnchanted creature gets +1/+1 and has trample.")])
def test_on_gishath_the_path_and_the_favor_are_cast_and_cast_free(card, plain):
    """PROVED RED by removing the `_engine_permanent` clause (neither is ever cast) and, for the
    Path, the upkeep firing site."""
    from manamap.pilot.common import deck_dir
    doc = json.loads((deck_dir("gishath") / "cards.json").read_text())
    assert _free_casts(_with(doc, card)) > _free_casts(_with(doc, dict(card, oracle_text=plain)))
