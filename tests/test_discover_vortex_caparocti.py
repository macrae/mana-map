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


TRIBUTE = {"name": "Tribute to the World Tree", "type_line": "Enchantment", "mana_cost": "{G}{G}{G}",
           "cmc": 3, "oracle_text": "Whenever a creature you control enters, draw a card if its "
                                    "power is 3 or greater. Otherwise, put two +1/+1 counters on it."}


def test_tribute_draws_only_off_power_three_and_grows_the_rest():
    """PROVED RED by removing `_ARRIVAL_POST_POWER_RE` (min None: it drew off a Birds), the
    same-sentence guard (an entry draw for the enchantment itself) and the else-counters read."""
    from manamap.pilot.goldfish_profiles import draw_profile
    d = draw_profile(TRIBUTE)
    assert d["arrival_draw"] == 1 and d["arrival_power_min"] == 3
    assert d["etb_draw"] == 0
    assert d["arrival_else_counters"] == 2


@pytest.mark.regression
@requires_deck
def test_on_gishath_tributes_counters_grow_the_board():
    """The counters half, against Tribute with it struck, same seeds. PROVED RED by removing the
    counters site in `goldfish_turn`'s arrival loop (the boards tie)."""
    import statistics as st
    from manamap.pilot import goldfish
    from manamap.pilot.common import deck_dir
    doc = json.loads((deck_dir("gishath") / "cards.json").read_text())

    def board(d):
        r = goldfish.run("gishath", iterations=300, seed=5, with_results=True, quiet=True,
                         _band=False, doc=d)["_results"]
        return st.mean(x["board_power_by_turn"][5] for x in r)
    plain = TRIBUTE["oracle_text"].split(" Otherwise")[0]
    assert board(_with(doc, TRIBUTE)) > board(_with(doc, dict(TRIBUTE, oracle_text=plain)))


KOGLA = {"name": "Kogla and Yidaro", "type_line": "Legendary Creature — Ape Dinosaur Turtle",
         "mana_cost": "{4}{R}{G}", "cmc": 6, "power": "7", "toughness": "7",
         "oracle_text": "When Kogla and Yidaro enters, choose one — • It gains trample and haste "
                        "until end of turn. • It fights target creature you don't control."}
CRASHER = {"name": "Quartzwood Crasher", "type_line": "Creature — Dinosaur Beast",
           "mana_cost": "{2}{R}{R}{G}", "cmc": 5, "power": "6", "toughness": "6",
           "oracle_text": "Trample\nWhenever one or more creatures you control with trample deal "
                          "combat damage to a player, create an X/X green Dinosaur Beast creature "
                          "token with trample, where X is the amount of damage those creatures "
                          "dealt to that player."}
HALFLING = {"name": "Delighted Halfling", "type_line": "Creature — Halfling Citizen",
            "mana_cost": "{G}", "cmc": 1, "power": "1", "toughness": "2",
            "oracle_text": "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to "
                           "cast a legendary spell, and that spell can't be countered."}


def test_the_cut_cards_and_halfling_are_read():
    """PROVED RED by removing `_ENTRY_MODE_HASTE_RE`, `_TRAMPLE_DAMAGE_TOKEN_RE` and
    `_LEGENDARY_WILD_RE` in turn."""
    assert _k(KOGLA)["combat"]["haste"] and _k(KOGLA)["combat"]["trample"]
    assert _k(CRASHER)["combat"]["trample_damage_token"]
    assert _k(HALFLING)["legendary_wild"]
    assert not _k(dict(KOGLA, oracle_text="When it enters, it fights target creature."))["combat"]["haste"]


@pytest.mark.regression
@requires_deck
@pytest.mark.parametrize("card,plain,row", [
    (KOGLA, "Trample", "damage"),       # trample kept, so the haste alone is tested
    (CRASHER, "Trample", "damage"),
    (HALFLING, "{T}: Add {C}.", "gate")])
def test_on_gishath_each_read_moves_its_row(card, plain, row):
    """Each card against itself with the read half struck, same seeds. PROVED RED by removing
    the Crasher site in the combat loop and the legendary wilds in `_creature_wilds`."""
    import statistics as st
    from manamap.pilot import goldfish
    from manamap.pilot.common import deck_dir
    doc = json.loads((deck_dir("gishath") / "cards.json").read_text())

    def read(d):
        r = goldfish.run("gishath", iterations=2000 if row == "gate" else 400, seed=5,
                         with_results=True, quiet=True, _band=False, doc=d)["_results"]
        if row == "gate":       # sooner is better, so the arrival turn is negated
            return -st.mean((x.get("commander_turn") or 15) for x in r)
        return st.mean(sum(x["damage_by_turn"][:10]) for x in r)
    assert read(_with(doc, card)) > read(_with(doc, dict(card, oracle_text=plain)))


@pytest.mark.regression
@requires_deck
def test_a_turns_damage_is_capped_at_lethal():
    """Crasher with Garruk's Uprising doubles the board each swing; no turn's damage may read
    past one opponent's life. PROVED RED by removing the cap in `goldfish_turn`'s result."""
    from manamap.config import GOLDFISH_OPPONENT_LIFE
    from manamap.pilot import goldfish
    from manamap.pilot.common import deck_dir
    doc = json.loads((deck_dir("gishath") / "cards.json").read_text())
    r = goldfish.run("gishath", iterations=300, seed=5, with_results=True, quiet=True,
                     _band=False, doc=_with(doc, CRASHER))["_results"]
    assert max(max(x["damage_by_turn"]) for x in r) == GOLDFISH_OPPONENT_LIFE
    assert all(max(x["total_damage_by_turn"]) <= GOLDFISH_OPPONENT_LIFE for x in r)
