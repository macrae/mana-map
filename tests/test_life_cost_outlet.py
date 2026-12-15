"""A sacrifice paid with life (2026-12-14, the pilot: "fix Yawgmoth"): "Pay 1 life, Sacrifice
another creature: ... draw a card" is a free outlet and a paid sacrifice that draws, and a paid
sacrifice that draws is read, so it is not named unmodelled."""
import pytest

from manamap.pilot.goldfish_profiles import costed_sac_profile, draw_profile, sac_outlet_profile

from conftest import requires_deck

YAWG = ("Protection from Humans\nPay 1 life, Sacrifice another creature: Put a -1/-1 counter on "
        "up to one target creature and draw a card.\n{B}{B}, Discard a card: Proliferate.")


def _c(name, text, tl="Legendary Creature — Human Cleric"):
    return {"name": name, "type_line": tl, "oracle_text": text}


def test_a_life_cost_is_a_free_outlet_and_a_paid_draw():
    """PROVED RED by dropping the `pay N life, ` prefix from both readers."""
    y = _c("Yawgmoth, Thran Physician", YAWG)
    assert sac_outlet_profile(y) == "free"
    got = costed_sac_profile(y)
    assert (got["cost"], got["life"], got["draw"]) == (0, 1, 1)
    # a land sacrifice is not a creature outlet
    assert sac_outlet_profile(_c("Strands of Night", "Pay 2 life, Sacrifice a Swamp: Return target "
                                 "creature card from your graveyard to the battlefield.",
                                 "Enchantment")) != "free"


def test_a_paid_sacrifice_that_draws_is_not_named_unmodelled():
    """PROVED RED by removing the costed-sacrifice clause from the draw guard."""
    for card in (_c("Yawgmoth, Thran Physician", YAWG),
                 _c("Skullport Merchant", "When this creature enters, create a Treasure token.\n"
                    "{1}{B}, Sacrifice another creature or artifact: Draw a card.", "Creature — Human")):
        assert draw_profile(card)["unmodelled"] is None, card["name"]


@pytest.mark.regression
@requires_deck
def test_on_left_v1_yawgmoth_draws_for_life():
    """PROVED RED by removing the draw on Meren's fodder sacrifice and the life tally."""
    from manamap.pilot import goldfish
    R = goldfish.run("meren-recursion", iterations=600, seed=7, with_results=True, quiet=True,
                     _band=False, branch="left-v1")["_results"]
    paid = [r["sac_life_paid"] for r in R]
    assert sum(1 for p in paid if p > 0) >= 60


def test_a_draw_paid_with_life_is_read_and_a_rewritten_draw_is_named():
    """PROVED RED by dropping the `Pay N life` cost token and `seven` from the activated draw."""
    from manamap.pilot.goldfish_profiles import draw_profile
    g = draw_profile(_c("Griselbrand", "Flying, lifelink\nPay 7 life: Draw seven cards.",
                        "Legendary Creature — Demon"))
    assert (g["activated_draw"], g["activated_draw_cost"], g["activated_draw_life"]) == (7, 0, 7)
    s = draw_profile(_c("Stirge", "Flying\nThis creature can't block.\n{1}{B}, Pay 1 life, "
                        "Sacrifice this creature: Draw a card.", "Creature — Insect"))
    assert (s["activated_draw_cost"], s["activated_draw_life"]) == (2, 1)
    b = draw_profile(_c("Yawgmoth's Bargain", "Skip your draw step.\nPay 1 life: Draw a card.",
                        "Enchantment"))
    assert b["activated_draw"] == 0 and b["unmodelled"] == "Yawgmoth's Bargain"


@pytest.mark.regression
@requires_deck
def test_a_bought_draw_fires_on_a_deck_that_declares_no_discard():
    """PROVED RED by registering bought draws back under the discard gate (Meren declares none)."""
    from manamap.pilot import goldfish, try_swap
    doc = try_swap.apply_swaps("meren-recursion", "left-v1",
                               [("Jarad, Golgari Lich Lord", "Griselbrand")])
    doc = doc[0] if isinstance(doc, tuple) else doc
    R = goldfish.run("meren-recursion", iterations=600, seed=3, with_results=True, quiet=True,
                     _band=False, branch="left-v1", doc=doc)["_results"]
    paid = [r["draw_life_paid"] for r in R]
    assert sum(1 for p in paid if p > 0) >= 30
    # the pilot's floor holds: never more than 40 - LIFE_PAID_FLOOR on draws and sacrifices
    from manamap.config import GOLDFISH_OPPONENT_LIFE, LIFE_PAID_FLOOR
    assert all(r["draw_life_paid"] + r["sac_life_paid"]
               <= GOLDFISH_OPPONENT_LIFE - LIFE_PAID_FLOOR for r in R)
