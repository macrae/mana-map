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
    assert power_sac_draw_profile(t) == {"cost": 1, "pips": (), "discard": 1, "another": True}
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
    doc = try_swap.apply_swaps("meren-recursion", "left-v1",
                               [("Ghoulcaller Gisa", "Tom, Bert, and William")])
    doc = doc[0] if isinstance(doc, tuple) else doc
    R = goldfish.run("meren-recursion", iterations=600, seed=3, with_results=True, quiet=True,
                     _band=False, branch="left-v1", doc=doc)["_results"]
    drawn = [r["power_sac_drawn"] for r in R]
    assert sum(1 for d in drawn if d > 0) >= 60
    assert all(d >= 0 for d in drawn)
