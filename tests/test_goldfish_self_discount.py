"""A spell that discounts itself off our own board (2026-11-29, Gishath chimil-v1).

"This spell costs {X} less to cast, where X is the greatest power among creatures you control"
(The Great Henge, Ghalta the Unstoppable) and "the total power" (Ghalta, Primal Hunger) were priced
at their printed mana value: Henge read as a nine-drop behind a 7/6 commander that makes it two.
"""

from manamap.pilot.goldfish_profiles import SELF_BOARD, reduced_cost, self_discount


def _c(name, text, type_line="Legendary Artifact"):
    return {"name": name, "oracle_text": text, "type_line": type_line}


HENGE = _c("The Great Henge", "This spell costs {X} less to cast, where X is the greatest power "
           "among creatures you control.\n{T}: Add {G}{G}. You gain 2 life.")
GHALTA_PH = _c("Ghalta, Primal Hunger", "This spell costs {X} less to cast, where X is the total "
               "power of creatures you control.\nTrample", "Legendary Creature — Elder Dinosaur")


def _spell(card, cmc, pips, creature=False):
    return {"cmc": cmc, "pips": [frozenset(p) for p in pips], "type_line": card["type_line"],
            "is_creature": creature, "subtypes": [], "self_discount": self_discount(card)}


def _body(power, toughness):
    # the battlefield tuple: power at [0], toughness at [6]
    return (power, 1, False, 1, False, (0, 0), toughness, False, False, None, None,
            frozenset(), None)


def test_the_discount_is_read_from_the_card():
    assert self_discount(HENGE) == ("greatest", "power")
    assert self_discount(GHALTA_PH) == ("total", "power")
    assert self_discount(_c("Blasphemous Act", "This spell costs {1} less to cast for each "
                            "creature on the battlefield.", "Sorcery")) is None


def test_greatest_power_takes_the_biggest_body_off_and_never_a_pip():
    henge = _spell(HENGE, 9, ["G", "G"])
    board = [_body(7, 6), _body(3, 3)]
    assert reduced_cost(henge, [(board, SELF_BOARD, False)]) == 2
    assert reduced_cost(henge, [([_body(5, 4)], SELF_BOARD, False)]) == 4
    assert reduced_cost(henge, [([], SELF_BOARD, False)]) == 9           # empty board: full price
    assert reduced_cost(henge, []) == 9                                  # no board marker at all


def test_total_power_sums_the_board():
    ghalta = _spell(GHALTA_PH, 12, ["G", "G"], creature=True)
    assert reduced_cost(ghalta, [([_body(5, 4), _body(3, 3)], SELF_BOARD, False)]) == 4
    assert reduced_cost(ghalta, [([_body(7, 6), _body(5, 4)], SELF_BOARD, False)]) == 2


def test_a_card_without_the_discount_is_untouched_by_the_board():
    plain = {"cmc": 6, "pips": [frozenset("G")], "type_line": "Creature", "is_creature": True,
             "subtypes": []}
    assert reduced_cost(plain, [([_body(9, 9)], SELF_BOARD, False)]) == 6


def test_henge_draws_on_every_creature_arrival_not_once_on_its_own():
    """The counter form ("put a +1/+1 counter on it and draw a card") read as ONE card when Henge
    itself entered (`etb_draw`), never as the arrival engine it is."""
    from manamap.pilot.goldfish_profiles import draw_profile
    text = HENGE["oracle_text"] + ("\nWhenever a nontoken creature you control enters, put a +1/+1 "
                                   "counter on it and draw a card.")
    d = draw_profile({**HENGE, "oracle_text": text})
    assert d["arrival_draw"] == 1
    assert not d["etb_draw"]


def test_etali_primal_conqueror_reads_its_free_cast_on_entry():
    """Etali read as a vanilla 7/7: its entry walk of every library was invisible. Our half is
    read now (the opponents' libraries are not the goldfish's to see)."""
    from manamap.pilot.goldfish_profiles import engine_profile
    etali = _c("Etali, Primal Conqueror", "Trample\nWhen Etali enters, each player exiles cards "
               "from the top of their library until they exile a nonland card. You may cast any "
               "number of spells from among the nonland cards exiled this way without paying their "
               "mana costs.\n{9}{G/P}: Transform Etali. Activate only as a sorcery.",
               "Legendary Creature — Elder Dinosaur")
    assert engine_profile(etali)["etb_exile_cast_each"]
    assert not engine_profile(HENGE)["etb_exile_cast_each"]
