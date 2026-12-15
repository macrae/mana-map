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
