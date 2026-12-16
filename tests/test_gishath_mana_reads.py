"""Four mana reads the Gishath audit found missing (2026-12-15, the pilot: "ensure the goldfish is
measuring all cards correctly, especially the ones related to the gate"): Hulking Raptor's mana at
the start of the first main phase, Regal Behemoth's extra mana per land while the monarch,
Selvala's X off the board, and the creature-only rainbow lands paying a creature's pips."""
import copy

import pytest

from manamap.pilot.goldfish_library import classify
from manamap.pilot.goldfish_profiles import _land_mana_bonus, creature_wild, phase_mana, x_power_mana

from conftest import requires_deck


def _c(name, text, tl="Creature — Dinosaur"):
    return {"name": name, "type_line": tl, "oracle_text": text, "mana_cost": "{2}{G}{G}", "cmc": 4}


RAPTOR = _c("Hulking Raptor", "Ward {2}\nAt the beginning of your first main phase, add {G}{G}.")
SELVALA = _c("Selvala, Heart of the Wilds", "Whenever another creature enters, its controller may "
             "draw a card if its power is greater than each other creature's power.\n{G}, {T}: Add X "
             "mana in any combination of colors, where X is the greatest power among creatures you "
             "control.", "Legendary Creature — Elf Scout")


def test_mana_at_the_first_main_phase_is_a_producer_unless_it_is_restricted():
    """PROVED RED by removing `phase_mana` from `produces`."""
    assert phase_mana(RAPTOR) == 2
    k = classify(RAPTOR)
    k = k[0] if isinstance(k, tuple) else k
    assert (k["produces"], k["produces_gross"]) == (2, 2)
    assert phase_mana(_c("Abstract Paintmage", "At the beginning of your first main phase, add "
                         "{U}{R}. Spend this mana only to cast instant and sorcery spells.")) == 0
    assert phase_mana(_c("Karolina Dean, Runaway", "Flying\nAt the beginning of your first main "
                         "phase, add {W}{U}{B}{R}{G}. This mana can't be spent to cast spells from "
                         "your hand.")) == 0


def test_the_monarchs_land_bonus_is_read_and_x_and_the_creature_lands_are_flagged():
    """PROVED RED by dropping the monarch clause, `x_power_mana` and `creature_wild`."""
    assert _land_mana_bonus("Trample\nWhen this creature enters, you become the monarch.\n"
                            "Whenever you tap a land for mana while you're the monarch, add an "
                            "additional one mana of any color.") == 1
    assert x_power_mana(SELVALA)
    assert not x_power_mana(_c("Llanowar Elves", "{T}: Add {G}.", "Creature — Elf Druid"))
    land = "Land"
    assert creature_wild(_c("Ancient Ziggurat", "{T}: Add one mana of any color. Spend this mana "
                            "only to cast a creature spell.", land)) == "any"
    assert creature_wild(_c("Cavern of Souls", "As this land enters, choose a creature type.\n"
                            "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to "
                            "cast a creature spell of the chosen type, and that spell can't be "
                            "countered.", land)) == "chosen"
    # a nonland that says it is not a land source
    assert creature_wild(_c("Herd Heirloom", "{T}: Add one mana of any color. Spend this mana only "
                            "to cast a creature spell.", "Artifact")) is None


def _commander_turns(doc):
    from manamap.pilot import goldfish
    R = goldfish.run("gishath", iterations=800, seed=11, with_results=True, quiet=True,
                     _band=False, doc=doc)["_results"]
    return [r.get("commander_turn") or 99 for r in R]


@pytest.mark.regression
@requires_deck
def test_on_gishath_each_read_brings_the_commander_out_sooner():
    """Each read against the same list with that card's text made plain, same seeds. PROVED RED
    by reverting each read in turn (the paired sums tie)."""
    import json
    from manamap.pilot.common import deck_dir
    doc = json.loads((deck_dir("gishath") / "cards.json").read_text())
    real = sum(_commander_turns(doc))
    plain = {"Hulking Raptor": "Ward {2}",
             "Selvala, Heart of the Wilds": "{T}: Add {G}.",
             "Cavern of Souls": "{T}: Add {C}.", "Secluded Courtyard": "{T}: Add {C}.",
             "Unclaimed Territory": "{T}: Add {C}.", "Ancient Ziggurat": "{T}: Add {C}."}
    checked = 0
    for names in (("Hulking Raptor",), ("Selvala, Heart of the Wilds",),
                  ("Cavern of Souls", "Secluded Courtyard", "Unclaimed Territory", "Ancient Ziggurat")):
        d = copy.deepcopy(doc)
        for c in d["cards"]:
            if c["name"] in names:
                c["oracle_text"] = plain[c["name"]]
                checked += 1
        assert sum(_commander_turns(d)) > real, names
    assert checked >= 6


def test_a_land_aura_that_adds_mana_is_a_producer_of_its_colour():
    """PROVED RED by removing `land_aura_mana` from `produces` and `colors`."""
    from manamap.pilot.goldfish_profiles import land_aura_mana
    wild = {"name": "Wild Growth", "type_line": "Enchantment — Aura", "mana_cost": "{G}", "cmc": 1,
            "oracle_text": "Enchant land\nWhenever enchanted land is tapped for mana, its controller "
                           "adds an additional {G}."}
    k = classify(wild)
    k = k[0] if isinstance(k, tuple) else k
    assert (k["produces"], k["colors"]) == (1, frozenset({"G"}))
    sprawl = {"name": "Utopia Sprawl", "type_line": "Enchantment — Aura",
              "oracle_text": "Enchant Forest\nAs this Aura enters, choose a color.\nWhenever enchanted "
                             "Forest is tapped for mana, its controller adds an additional one mana "
                             "of the chosen color."}
    assert land_aura_mana(sprawl) == (1, frozenset("WUBRG"))
    # a variable amount is not read
    assert land_aura_mana({"name": "Elvish Guidance", "type_line": "Enchantment — Aura",
                           "oracle_text": "Enchant land\nWhenever enchanted land is tapped for "
                           "mana, its controller adds an additional {G} for each Elf on the "
                           "battlefield."})[0] == 0


@pytest.mark.regression
@requires_deck
def test_on_gishath_wild_growth_brings_the_commander_out_sooner():
    """Wild Growth in for Devil Dinosaur, against the same slot with the aura's text made
    plain. PROVED RED by removing `land_aura_mana` from `produces` (the sums tie)."""
    import json
    from manamap.pilot.common import deck_dir
    doc = json.loads((deck_dir("gishath") / "cards.json").read_text())

    def with_aura(text):
        d = copy.deepcopy(doc)
        c = next(c for c in d["cards"] if c["name"] == "Devil Dinosaur")
        c.update(name="Wild Growth", type_line="Enchantment — Aura", mana_cost="{G}", cmc=1,
                 oracle_text=text, power=None, toughness=None, colors=["G"], keywords=[],
                 card_faces=None)
        return d

    real = sum(_commander_turns(with_aura("Enchant land\nWhenever enchanted land is tapped for "
                                         "mana, its controller adds an additional {G}.")))
    plain = sum(_commander_turns(with_aura("Enchant land")))
    assert real < plain


@pytest.mark.regression
@requires_deck
def test_a_self_sacrifice_pays_its_ability_without_a_card_in_scope():
    """The creature-only wildcards were passed at an ABILITY's cost (Meren's self-sacrifice), where
    no card is being cast and `card` was unbound: every Meren goldfish raised (2026-12-15). PROVED
    RED by putting `creature_wilds=_creature_wilds(card)` back at that `spend`."""
    from manamap.pilot import goldfish
    got = goldfish.run("meren-recursion", iterations=100, seed=1, quiet=True, _band=False)
    assert got
