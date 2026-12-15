"""A sacrifice that draws the body's power (2026-12-14, the pilot: Tom, Bert, and William "great
for card draw and works with Meren"): read off the card, and spent under Meren's declaration on
the biggest creature she can return that night."""
import pytest

from manamap.pilot.goldfish_profiles import draw_profile, power_sac_draw_profile

from conftest import requires_deck

TBW = ("{1}, Sacrifice another creature: Draw cards equal to the sacrificed creature's power, then "
       "discard a card.\nWhen Tom, Bert, and William die, if they were a creature, return them to "
       "the battlefield. They're an artifact. (They're no longer a creature.)")


def _c(name, text, tl="Legendary Creature — Troll"):
    return {"name": name, "type_line": tl, "oracle_text": text}


def test_the_power_sacrifice_is_read_and_not_named_unmodelled():
    """PROVED RED by removing `power_sac_draw_profile` (and its exemption from the unread flag)."""
    t = _c("Tom, Bert, and William", TBW)
    assert power_sac_draw_profile(t) == {"cost": 1, "pips": (), "discard": 1, "another": True,
                                         "effect": "draw"}
    assert draw_profile(t)["unmodelled"] is None
    g = _c("Greater Good", "Sacrifice a creature: Draw cards equal to the sacrificed creature's "
           "power, then discard three cards.", "Enchantment")
    assert power_sac_draw_profile(g)["discard"] == 3
    # a tapped, life-paid, gated land is not read, and stays named
    s = _c("Susur Secundi, Void Altar", "{1}{B}, {T}, Pay 2 life, Sacrifice a creature: Draw cards "
           "equal to the sacrificed creature's power. Activate only as a sorcery.", "Land — Planet")
    assert power_sac_draw_profile(s) is None


@pytest.mark.regression
@requires_deck
def test_on_left_v1_tom_bert_and_william_draw_off_meren_bodies():
    """PROVED RED by removing the policy block in the turn (no card drawn)."""
    from manamap.pilot import goldfish, try_swap
    from manamap.pilot.common import deck_dir
    # The card was staged on left-v1 (2026-12-14); before that it is swapped in for Gisa.
    staged = "Tom, Bert, and William" in (
        deck_dir("meren-recursion") / "branches" / "left-v1" / "decklist.txt").read_text()
    doc = None if staged else try_swap.apply_swaps(
        "meren-recursion", "left-v1", [("Ghoulcaller Gisa", "Tom, Bert, and William")])
    doc = doc[0] if isinstance(doc, tuple) else doc
    R = goldfish.run("meren-recursion", iterations=600, seed=3, with_results=True, quiet=True,
                     _band=False, branch="left-v1", doc=doc)["_results"]
    drawn = [r["power_sac_drawn"] for r in R]
    assert sum(1 for d in drawn if d > 0) >= 60
    assert all(d >= 0 for d in drawn)


JARAD = ("Jarad gets +1/+1 for each creature card in your graveyard.\n{1}{B}{G}, Sacrifice another "
         "creature: Each opponent loses life equal to the sacrificed creature's power.\nSacrifice a "
         "Swamp and a Forest: Return this card from your graveyard to your hand.")


def test_jarad_grows_with_the_yard_and_drains_a_body_s_power():
    """PROVED RED by removing `_POWER_YARD_CREATURES_RE` and `_POWER_SAC_DRAIN_RE`."""
    from manamap.pilot.goldfish_profiles import drain_profile, power_scales
    j = _c("Jarad, Golgari Lich Lord", JARAD, "Legendary Creature — Zombie Elf")
    assert power_scales(j) == "yard_creatures"
    got = power_sac_draw_profile(j)
    assert (got["effect"], got["cost"], got["another"]) == ("drain", 3, True)
    assert drain_profile(j)["unmodelled"] is None
    # the back face's text on a two-faced card is not the front's power
    assert power_scales(_c("Bloodsworn Squire // Bloodsworn Knight", "Bloodsworn Knight's power "
                           "and toughness are each equal to the number of creature cards in your "
                           "graveyard.", "Creature — Human Soldier")) is None


@pytest.mark.regression
@requires_deck
def test_on_left_v1_jarad_drains():
    """PROVED RED by removing the drain branch of the policy (nothing drained)."""
    from manamap.pilot import goldfish
    R = goldfish.run("meren-recursion", iterations=600, seed=3, with_results=True, quiet=True,
                     _band=False, branch="left-v1")["_results"]
    assert sum(1 for r in R if r["power_sac_drained"] > 0) >= 40
