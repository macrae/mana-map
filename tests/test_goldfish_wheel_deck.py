"""The wheel deck's own cards (2026-11-25, sharknado).

The pilot asked whether the goldfish measures a deck "built around wheels". Two cards on
jaws-v1 did something the model never read:

* LIBRARY OF LENG: "If an effect causes you to discard a card, discard it, but you may put it
  on top of your library instead of into your graveyard." The discard still happens -- Brallin
  is paid -- and a wheel's draw takes the hand back first, so a wheel no longer costs the hand.
* INTI, SENESCHAL OF THE SUN: a discard on every swing for a +1/+1 counter, and the top card
  exiled and playable until the next end step whenever you discard -- not a draw.

Every test compares two decks on the same seeds, one with the reading's text and one without,
and each was proved red by putting its bug back (named in the test).
"""

import pytest
import random

from manamap.pilot import goldfish

from conftest import requires_tracked

LENG = ("You have no maximum hand size.\nIf an effect causes you to discard a card, discard "
        "it, but you may put it on top of your library instead of into your graveyard.")
INTI = ("Whenever you attack, you may discard a card. When you do, put a +1/+1 counter on "
        "target attacking creature. It gains trample until end of turn.\nWhenever you discard "
        "one or more cards, exile the top card of your library. You may play that card until "
        "your next end step.")
INTI_ATTACK_ONLY = INTI.split("\n")[0]
INTI_IMPULSE_ONLY = INTI.split("\n")[1]
WHEEL = "Each player discards their hand, then draws seven cards."
PING = "Whenever you discard a card, this deals 1 damage to each opponent."


def _c(name, text, cmc, type_line, quantity=1, power=None, toughness=None):
    return {"name": name, "quantity": quantity, "oracle_text": text, "cmc": float(cmc),
            "type_line": type_line, "mana_cost": "{%d}" % cmc, "keywords": [], "colors": [],
            "color_identity": [], "power": power, "toughness": toughness,
            "is_commander": False, "layout": "normal"}


def _doc(*cards):
    cards = list(cards)
    cards.append(_c("Wastes", "({T}: Add {C}.)", 0, "Basic Land",
                    quantity=99 - sum(c["quantity"] for c in cards)))
    return {"cards": cards}


def _games(doc, iterations=400, seed=7, **flags):
    library, _ = goldfish.build_library(doc)
    rng = random.Random(seed)
    kw = dict(model_draw=True, model_discard=True, model_combat=True)
    kw.update(flags)
    return [goldfish.simulate_once(rng, library, 3, [], 10, **kw) for _ in range(iterations)]


def _mean(games, key, turn=9):
    return sum(g[key][turn] for g in games) / len(games)


# ── Library of Leng ─────────────────────────────────────────────────────────

def _leng_deck(leng_text):
    # Eight payoffs, so the wheel's hold is open in both arms almost from the start; FREE
    # wheels, so the extra wheels Leng allows cost no mana; and scarce five-drop bodies, so a
    # body a wheel throws away is one the deck does not get back. The gap is the redirect.
    return _doc(_c("Leng", leng_text, 1, "Artifact", quantity=4),
                _c("Pinger", PING, 1, "Artifact", quantity=8),
                _c("Wheel", WHEEL, 0, "Sorcery", quantity=10),
                _c("Big Body", "", 5, "Creature — Shark", quantity=8, power="5", toughness="5"))


def test_a_wheel_under_leng_keeps_the_spells_it_discards():
    """Under Leng the spells a wheel discards go on top and the seven drawn bring them back;
    without it a body held for later is thrown away. Measured on three seeds: +0.54 to +0.66
    bodies by turn ten, and 0.00 +/- 0.03 with the bug put back (`_to_yard(hand)` whatever
    `discard_to_top` says). The POLICY is tested too: putting the whole hand back, spare lands
    included, measured -0.11 -- fewer bodies than no Leng -- which is why lands go to the
    graveyard."""
    leng = _games(_leng_deck(LENG))
    blank = _games(_leng_deck("You have no maximum hand size."))
    assert _mean(leng, "bodies_by_turn") > _mean(blank, "bodies_by_turn") + 0.3


def test_a_discard_under_leng_still_pays_the_discard_payoffs():
    """The redirect is a REPLACEMENT on where the card goes, not on whether it was discarded:
    Brallin and the Pinger still see every card. Put the bug back by not counting a redirected
    discard and this reads fewer discards under Leng, not at least as many."""
    leng = _games(_leng_deck(LENG))
    blank = _games(_leng_deck("You have no maximum hand size."))
    assert _mean(leng, "discarded_by_turn") >= _mean(blank, "discarded_by_turn")


# ── Inti, Seneschal of the Sun ──────────────────────────────────────────────

def _inti_deck(inti_text, brick=False):
    filler = (_c("Brick", "", 20, "Sorcery", quantity=30) if brick else
              _c("Small Body", "", 2, "Creature — Human", quantity=30, power="2", toughness="2"))
    return _doc(_c("Inti", inti_text, 2, "Legendary Creature — Human Knight", quantity=6,
                   power="2", toughness="2"),
                _c("Pinger", PING, 1, "Artifact", quantity=4),
                _c("Wheel", WHEEL, 2, "Sorcery", quantity=8),
                filler)


def test_inti_impulse_gives_cards_to_play_and_is_not_a_draw():
    """Every discard batch exiles the top card, playable until the next end step: more bodies
    reach the board, and the draw count does not move -- Shabraz is not paid for an impulse.
    Put the bug back by sending the impulse through `draw_n` and the draw count rises."""
    with_impulse = _games(_inti_deck(INTI_IMPULSE_ONLY))
    without = _games(_inti_deck("Vigilance"))
    assert _mean(with_impulse, "bodies_by_turn") > _mean(without, "bodies_by_turn") + 0.3
    assert abs(_mean(with_impulse, "drawn_extra_by_turn")
               - _mean(without, "drawn_extra_by_turn")) < 0.5


def test_an_unplayed_impulse_card_leaves_by_the_end_step_after_next():
    """Bricks nothing can cast: an impulse brick must leave by the end step after next, so the
    hand under Inti holds only the impulses still live. Measured: +0.27 cards over the control
    by turn ten; with the bug put back -- never prune `impulse_cards` or the hand -- +1.10, every
    brick exiled all game piling up."""
    with_impulse = _games(_inti_deck(INTI_IMPULSE_ONLY, brick=True), model_hand_limit=False)
    without = _games(_inti_deck("Vigilance", brick=True), model_hand_limit=False)
    assert _mean(with_impulse, "hand_size_by_turn") - _mean(without, "hand_size_by_turn") < 0.7


def test_inti_attack_pitches_a_spare_land_for_a_counter():
    """On every swing with two or more lands in hand, a land is discarded (Brallin and the
    Pinger are paid) and the biggest attacker gets a counter. Put the bug back -- drop
    `attack_discard_counter` from the combat-engine registration -- and neither moves."""
    attack = _games(_inti_deck(INTI_ATTACK_ONLY))
    plain = _games(_inti_deck("Vigilance"))
    assert _mean(attack, "discarded_by_turn") > _mean(plain, "discarded_by_turn") + 0.5
    assert _mean(attack, "total_damage_by_turn") > _mean(plain, "total_damage_by_turn")


# ── what the wheels cost (item 4) ───────────────────────────────────────────

ONE_SIDED = "Discard your hand, then draw seven cards."


def _cost_deck(wheel_text):
    return _doc(_c("Pinger", PING, 1, "Artifact", quantity=6),
                _c("Wheel", wheel_text, 2, "Sorcery", quantity=10),
                _c("Body", "", 3, "Creature — Shark", quantity=20, power="3", toughness="3"))


def test_a_symmetric_wheel_hands_each_opponent_its_seven():
    """The cost row (2026-11-25): cards each opponent drew off our effects, beyond their own
    draw step. In a deck whose only such effect is a fixed draw-seven symmetric wheel, every
    game reads exactly seven per wheel cast. Put the bug back -- never add to
    `opponent_cards_given` -- and every game reads zero."""
    games = _games(_cost_deck(WHEEL), iterations=200)
    assert any(g["wheels_cast_by_turn"][7] for g in games)
    for g in games:
        assert g["opponent_cards_given_by_turn"][7] == 7 * g["wheels_cast_by_turn"][7], g


def test_a_wheel_of_our_hand_alone_hands_nobody_anything():
    """"Discard your hand, then draw seven" refills only us: the row stays at zero while
    the wheels still fire. Count every wheel as symmetric and this fails."""
    games = _games(_cost_deck(ONE_SIDED), iterations=200)
    assert any(g["wheels_cast_by_turn"][7] for g in games)
    assert all(g["opponent_cards_given_by_turn"][7] == 0 for g in games)


def test_the_cost_row_is_absent_where_no_wheel_is_modelled():
    """A deck without `model_discard` gets no series, so the net-change row is absent on both
    arms rather than a column of zeros that reads as "hands nothing"."""
    games = _games(_cost_deck(WHEEL), iterations=20, model_discard=False)
    assert all(g["opponent_cards_given_by_turn"] is None for g in games)
    from manamap.pilot import diagnostic
    assert diagnostic.PER_GAME[("wheels", "opponent_cards_given_by_turn", "8")](games[0]) is None


def test_an_impulse_card_is_never_cycled_or_pitched():
    """An exiled impulse card may be played, never cycled or pitched from hand. Cycling one
    crashed net-change on jaws-v1 (`list.remove`: the card was set aside, not in hand). Put the
    bug back -- cycle from `hand` rather than `_held()` -- and this raises."""
    deck = _doc(_c("Inti", INTI_IMPULSE_ONLY, 2, "Legendary Creature — Human Knight", quantity=6,
                   power="2", toughness="2"),
                _c("Pinger", PING, 1, "Artifact", quantity=4),
                _c("Wheel", WHEEL, 2, "Sorcery", quantity=8),
                _c("Cycler", "Cycling {2} ({2}, Discard this card: Draw a card.)", 9,
                   "Creature — Shark", quantity=30, power="5", toughness="5"))
    games = _games(deck, iterations=300)
    assert sum(g["discarded_by_turn"][9] for g in games) > 0


# ── the noncreature discount, Valeria's draw, Will of the Jeskai (2026-11-25) ───────────────

VALERIA = ("Noncreature spells you cast cost {1} less to cast. Whenever you cast your first "
           "noncreature spell each turn, draw a card.")
VALERIA_DISCOUNT = VALERIA.split(". ")[0] + "."
VALERIA_DRAW = VALERIA.split(". ")[1]
WILL = ("Choose one. If you control a commander as you cast this spell, you may choose both "
        "instead. • Each player may discard their hand and draw five cards. • Each "
        "instant and sorcery card in your graveyard gains flashback until end of turn. The "
        "flashback cost is equal to its mana cost.")


def test_a_noncreature_discount_is_read_and_spares_creatures():
    """Valeria Richards and Longshot, Rebel Bowman read as nothing: the reduction reader refused
    "Noncreature" as not a creature type. Read directly off the production functions."""
    from manamap.pilot.goldfish_profiles import cost_reduction, reduced_cost
    red = cost_reduction({"oracle_text": VALERIA})
    assert red == (1, ("noncreature",), False)
    spell = {"cmc": 6.0, "pips": [frozenset({"U"})], "is_creature": False,
             "type_line": "Enchantment", "subtypes": []}
    body = dict(spell, is_creature=True, type_line="Creature — Shark")
    assert reduced_cost(spell, [red]) == 5 and reduced_cost(body, [red]) == 6


def test_the_noncreature_discount_casts_expensive_spells_sooner():
    """With the discount out, six-mana wheels come down sooner and more often: +0.125 wheels by
    turn ten measured. Put the bug back -- drop the "noncreature" branch from `reduced_cost` --
    and the two arms read the same (0.00)."""
    def deck(text):
        return _doc(_c("Valeria", text, 3, "Creature — Human", quantity=6, power="2",
                       toughness="2"),
                    _c("Pinger", PING, 1, "Artifact", quantity=4),
                    _c("Big Wheel", WHEEL, 6, "Sorcery", quantity=10))
    assert _mean(_games(deck(VALERIA_DISCOUNT)), "wheels_cast_by_turn") \
        > _mean(_games(deck("Vigilance")), "wheels_cast_by_turn") + 0.06


def test_valeria_draws_on_the_first_noncreature_spell_each_turn_only():
    """Once a turn, not once a spell: +3.05 cards by turn eight on a deck of cantrips; firing on
    every noncreature cast (the bug, put back) read +12.9."""
    def deck(text):
        return _doc(_c("Valeria", text, 2, "Creature — Human", quantity=8, power="2",
                       toughness="2"),
                    _c("Cantrip", "Draw a card.", 1, "Sorcery", quantity=30))
    diff = _mean(_games(deck(VALERIA_DRAW)), "drawn_extra_by_turn", 7) \
        - _mean(_games(deck("Vigilance")), "drawn_extra_by_turn", 7)
    assert 1.0 < diff < 6.0, diff


def test_will_of_the_jeskai_is_a_wheel_and_grants_flashback_with_a_commander_out():
    """Will read as nothing: the wheel pattern wanted "discards ..., then draws" and Will says
    "may discard ... and draw". It is a symmetric five-card wheel, and with a commander out the
    wheels it discards can be cast again from the graveyard this turn: +0.61 wheels cast against
    the same card without the grant. Put the bug back -- never grant -- and the arms match."""
    from manamap.pilot.goldfish_profiles import draw_profile
    d = draw_profile({"name": "Will of the Jeskai", "oracle_text": WILL, "type_line": "Sorcery",
                      "mana_cost": "{3}{R}", "cmc": 4.0})
    assert d["wheel_draws"] == 5 and d["wheel_symmetric"] and d["grant_flashback"] == "commander"

    def deck(text):
        return _doc(_c("Will", text, 4, "Sorcery", quantity=6),
                    _c("Pinger", PING, 1, "Artifact", quantity=4),
                    _c("Wheel", WHEEL, 3, "Sorcery", quantity=10))
    plain = "Each player may discard their hand and draw five cards."
    assert _mean(_games(deck(WILL)), "wheels_cast_by_turn") \
        > _mean(_games(deck(plain)), "wheels_cast_by_turn") + 0.3


def test_the_widened_wheel_reader_refuses_the_wheels_it_must_not_read():
    """A die roll, an energy-sized draw and a vote the opponents carry are not plain wheels; the
    corpus sweep that widened the pattern found them (2026-11-25)."""
    from manamap.pilot.goldfish_profiles import _WHEEL_EXCLUDED
    assert {"Strategy, Schmategy", "Wheel of Potential", "Sail into the West"} <= _WHEEL_EXCLUDED


def test_a_class_level_reduction_is_not_the_card_s_until_paid():
    """Artist's Talent's "Noncreature spells you cast cost {1} less" sits behind "{2}{R}: Level 2":
    the widened reader applied it from the cast. Only text before the first level counts. Put the
    bug back -- drop the level cut in `cost_reduction` -- and this reads a reduction."""
    from manamap.pilot.goldfish_profiles import cost_reduction
    talent = ("(Gain the next level as a sorcery to add its ability.) Whenever you cast a "
              "noncreature spell, you may discard a card. If you do, draw a card. {2}{R}: Level 2 "
              "Noncreature spells you cast cost {1} less to cast.")
    assert cost_reduction({"oracle_text": talent}) is None


# ── Krang, the All-Powerful (2026-11-25) ────────────────────────────────────

KRANG = ("If a player drawing a card causes a triggered ability of a permanent you control to "
         "trigger, that ability triggers an additional time.")
GROWER = "Flying. Whenever you draw a card, put a +1/+1 counter on this creature and you gain 1 life."
TITHE = ("Whenever an opponent draws a card, that player may pay {2}. If the player doesn't, you "
         "create a Treasure token.")


def _krang_deck(text):
    return _doc(_c("Krang", text, 3, "Artifact Creature — Robot", quantity=8, power="3",
                   toughness="3"),
                _c("Grower", GROWER, 2, "Creature — Shark", quantity=8, power="1", toughness="1"),
                _c("Tithe", TITHE, 2, "Enchantment", quantity=4),
                _c("Wheel", WHEEL, 3, "Sorcery", quantity=10),
                _c("Cantrip", "Draw a card.", 1, "Sorcery", quantity=10))


def test_krang_doubles_the_per_draw_counter():
    """Shabraz's "whenever you draw a card, put a +1/+1 counter" is a draw-caused trigger of ours:
    under Krang it fires twice. Board power at turn six read 27.4 against 20.2. Put the bug back
    -- `_kt()` always 1 -- and the arms match."""
    a = _games(_krang_deck(KRANG), model_treasures=True)
    b = _games(_krang_deck("Vigilance"), model_treasures=True)
    assert _mean(a, "board_power_by_turn", 5) > _mean(b, "board_power_by_turn", 5) + 3


def test_krang_doubles_a_tax_on_opponent_draws_each_trigger_paid_or_not():
    """Smothering Tithe's trigger is caused by an opponent drawing: two triggers, each its own
    pay-or-not decision. Treasure at turn ten read 59 against 30 -- about double."""
    a = _games(_krang_deck(KRANG), model_treasures=True)
    b = _games(_krang_deck("Vigilance"), model_treasures=True)
    assert _mean(a, "treasures_by_turn") > 1.6 * _mean(b, "treasures_by_turn")


def test_the_draw_trigger_doubler_is_read_from_the_text():
    from manamap.pilot.goldfish_profiles import draw_trigger_doubler
    assert draw_trigger_doubler({"oracle_text": KRANG})
    assert not draw_trigger_doubler({"oracle_text": GROWER})


def test_cards_seen_counts_how_deep_the_deck_digs():
    """The row the pilot asked for ("cards drawn through turn X"): distinct cards that reached the
    hand by each turn, never fewer than the opening seven, and more in a deck that draws. Put the
    bug back -- append a constant -- and the draw deck reads no deeper than the vanilla one."""
    def deck(text):
        return _doc(_c("Spell", text, 1, "Sorcery", quantity=30))
    digs = _games(deck("Draw two cards."), iterations=200)
    flat = _games(deck("Vigilance"), iterations=200)
    assert all(g["cards_seen_by_turn"][4] >= 7 for g in digs + flat)
    assert _mean(digs, "cards_seen_by_turn", 4) > _mean(flat, "cards_seen_by_turn", 4) + 3


SMUGGLERS_SHARE = ("At the beginning of each end step, draw a card for each opponent who drew two or "
                   "more cards this turn, then create a Treasure token for each opponent who had two "
                   "or more lands enter the battlefield under their control this turn.")


def test_smugglers_share_draws_one_per_opponent_after_a_wheel():
    """Our wheel makes every opponent draw seven, so at our end step Smuggler's Share draws a card
    per opponent: extra cards by turn eight read 22.3 against 10.0. Put the bug back -- drop the
    end-step draw -- and the arms match."""
    grow = "Whenever you draw a card, put a +1/+1 counter on this creature."

    def deck(text):
        return _doc(_c("Share", text, 3, "Enchantment", quantity=6),
                    _c("Grower", grow, 2, "Creature — Shark", quantity=6, power="1",
                       toughness="1"),
                    _c("Wheel", WHEEL, 3, "Sorcery", quantity=10))
    assert _mean(_games(deck(SMUGGLERS_SHARE)), "drawn_extra_by_turn", 7) \
        > _mean(_games(deck("Hexproof")), "drawn_extra_by_turn", 7) + 5


QALA = ("Whenever Qala attacks, other attacking creatures you control get +X/+0 until end of turn, "
        "where X is the number of counters on Qala. Whenever you gain life, put a +1/+1 counter on "
        "Qala. {3}{W}: You gain 1 life.")


def test_qala_pumps_the_other_attackers_by_her_own_counters():
    """A drawer that gains a life per card grows Qala a counter per card, and when she attacks the
    OTHER attackers get +X. Damage ON turn eight read 40.1 against 26.3 with the pump struck, most
    of it past the kill; capped at lethal (2026-12-15) it reads 24.1 against 22.5, same seeds. Put
    the bug back -- never add `qala_pump` to the swing -- and the arms match."""
    drawer = ("Flying\nWhenever you draw a card, put a +1/+1 counter on this creature and you "
              "gain 1 life.")
    no_pump = QALA.split("Whenever you gain")[1]

    def deck(text):
        return _doc(_c("Qala, Ajani's Pridemate", text, 4, "Legendary Creature — Cat Warrior",
                       quantity=2, power="2", toughness="3"),
                    _c("Shark", drawer, 2, "Creature — Shark", quantity=6, power="1",
                       toughness="1"),
                    _c("Bear", "", 2, "Creature — Bear", quantity=14, power="2", toughness="2"),
                    _c("Wheel", WHEEL, 3, "Sorcery", quantity=8))
    pump = _mean(_games(deck(QALA), model_drain=True, iterations=1000), "damage_by_turn", 7)
    flat = _mean(_games(deck("Whenever you gain" + no_pump), model_drain=True, iterations=1000),
                 "damage_by_turn", 7)
    assert pump > flat + 1, (pump, flat)


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_rain_of_riches_cascades_the_first_treasure_paid_spell():
    """Rain of Riches gives the turn's first Treasure-paid spell cascade, and a pilot spends a
    Treasure on purpose to get it: about 1.4 cascades a game against none with the grant struck
    (2026-11-25). Put the bug back -- never walk the cascade on a Treasure-paid cast -- and the
    count reads zero."""
    from manamap.pilot import card_pool
    rain = card_pool.corpus_oracle()["Rain of Riches"]
    maker = "When this creature enters, create two Treasure tokens."

    def deck(text):
        return _doc(_c("Rain", text, 5, "Enchantment", quantity=6),
                    _c("Maker", maker, 2, "Creature — Human", quantity=10, power="1",
                       toughness="1"),
                    _c("Bear", "", 3, "Creature — Bear", quantity=20, power="3", toughness="3"))
    with_grant = _games(deck(rain), model_treasures=True, iterations=600)
    without = _games(deck("When this enchantment enters, create two Treasure tokens."),
                     model_treasures=True, iterations=600)
    assert sum(g["cascades"] for g in with_grant) / len(with_grant) > 0.5
    assert sum(g["cascades"] for g in without) == 0


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_iron_man_aims_his_draw_counters_at_the_commander():
    """Iron Man, Armored Avenger: "Whenever you draw a card, put a +1/+1 counter on target
    creature." The pilot aims it at Shabraz, so it joins the commander-damage clock. On sharknado's
    branch with eight Iron Men in place of eight spells, commander lethal by turn seven rises
    against the same card reading "on this creature" (2026-11-25). Put the bug back -- leave the
    counters on Iron Man -- and the two arms read the same."""
    import copy
    from manamap.pilot import card_pool, common
    iron = card_pool.corpus_oracle()["Iron Man, Armored Avenger"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost", "Chaos Warp", "Mask of Memory"}

    def lethal_by_7(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Iron Man {hit}", "oracle_text": text, "cmc": 4.0,
                          "type_line": "Artifact Creature — Human Hero", "mana_cost": "{3}{U}",
                          "power": "3", "toughness": "3"})
        assert hit == len(swap)
        m = goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                         _band=False)["metrics"]
        found = []

        def walk(x):
            if isinstance(x, dict):
                if "commander_lethal" in x:
                    found.append(x["commander_lethal"]["games_by_turn"]["7"])
                for v in x.values():
                    walk(v)
        walk(m)
        assert found, "commander_lethal not reported"
        return found[0]
    aimed = lethal_by_7(iron)
    selfish = lethal_by_7(iron.replace("on target creature", "on this creature"))
    assert aimed > selfish + 0.02, (aimed, selfish)


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_living_laser_copies_itself_per_card_discarded_this_turn(uncapped_damage):
    """Living Laser: on attack, a hasty copy per card discarded THIS turn, tapped and attacking.
    Six of them in sharknado's branch read damage by turn ten 251 against 190 for a plain hasty
    4/4 (2026-11-25). Put the bug back -- count the turn's discards from the entry already
    appended for this turn, which reads zero by combat -- and the arms match."""
    import copy
    from manamap.pilot import card_pool, common
    laser = card_pool.corpus_oracle()["Living Laser"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def damage_by_10(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Laser {hit}", "oracle_text": text, "cmc": 5.0,
                          "type_line": "Creature — Elemental Villain", "mana_cost": "{4}{R}",
                          "power": "4", "toughness": "4"})
        assert hit == len(swap)
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    assert damage_by_10(laser) > damage_by_10("Haste") + 20


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_thor_pings_for_each_noncreature_spells_mana_value(uncapped_damage):
    """Thor, God of Thunder: whenever you cast a noncreature spell, damage equal to its mana value,
    and on entry a spell back from the graveyard. Six Thors on sharknado's branch out-damage six
    Thors with the ping struck by turn ten (2026-11-25; 219 against 189 for a plain 5/5 flier).
    Put the bug back -- read the per-cast amount as the fixed field, zero for Thor -- and the arms
    match."""
    import copy
    from manamap.pilot import card_pool, common
    thor = card_pool.corpus_oracle()["Thor, God of Thunder"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def damage_by_10(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Thor {hit}", "oracle_text": text, "cmc": 5.0,
                          "type_line": "Creature — God Warrior Hero", "mana_cost": "{3}{R}{R}",
                          "power": "5", "toughness": "5"})
        assert hit == len(swap)
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    no_ping = thor.split("Whenever you cast a noncreature spell")[0]
    assert no_ping != thor
    # THE MARGIN IS NOT A PINNED FIGURE. The deck is the live branch, so a staged swap moves the gap
    # (about 30 on 2026-11-25, 9 after Magus for Valeria on 2026-11-26); with the bug back the arms
    # read identically, so any clear positive gap is the rule.
    assert damage_by_10(thor) > damage_by_10(no_ping) + 3


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_thor_hands_back_a_spell_from_the_graveyard_on_entry():
    """Thor's other half: on entry, an instant or sorcery from the graveyard to play until the end
    of next turn (a wheel first). Six Thors with only that half read more wheels cast by turn ten
    than six plain fliers (2026-11-25). Put the bug back -- never register the entry -- and the
    arms match."""
    import copy
    from manamap.pilot import card_pool, common
    thor = card_pool.corpus_oracle()["Thor, God of Thunder"]
    entry_only = thor.split("Whenever you cast a noncreature spell")[0]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def wheels_by_10(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Thor {hit}", "oracle_text": text, "cmc": 5.0,
                          "type_line": "Creature — God Warrior Hero", "mana_cost": "{3}{R}{R}",
                          "power": "5", "toughness": "5"})
        m = goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                         _band=False)["metrics"]
        found = []

        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "mean_wheels_cast_by_turn":
                        found.append(v["10"])
                    walk(v)
        walk(m)
        assert found, "wheels cast not reported"
        return found[0]
    assert wheels_by_10(entry_only) > wheels_by_10("Flying") + 0.05


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_league_guildmage_copies_a_wheel_so_it_resolves_twice():
    """League Guildmage: "{X}{R}, {T}: Copy target instant or sorcery spell you control with mana
    value X." Six Guildmages on sharknado's branch resolve more wheels by turn ten than six
    Guildmages with only the draw half (2026-11-26). Put the bug back -- never register the
    copier -- and the arms match."""
    import copy
    from manamap.pilot import card_pool, common
    gm = card_pool.corpus_oracle()["League Guildmage"]
    draw_only = gm.split(" {X}{R}")[0]
    assert draw_only != gm
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def wheels_by_10(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Guildmage {hit}", "oracle_text": text, "cmc": 2.0,
                          "type_line": "Creature — Human Wizard", "mana_cost": "{U}{R}",
                          "power": "2", "toughness": "2"})
        assert hit == 6
        m = goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                         _band=False)["metrics"]
        found = []

        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "mean_wheels_cast_by_turn":
                        found.append(v["10"])
                    walk(v)
        walk(m)
        assert found, "wheels cast not reported"
        return found[0]
    assert wheels_by_10(gm) > wheels_by_10(draw_only) + 0.05


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_professor_zei_sacrifices_to_bring_back_a_wheel():
    """Professor Zei: "{1}, {T}, Sacrifice Professor Zei: Return target instant or sorcery card
    from your graveyard to your hand." Six Zeis on sharknado's branch cast more wheels by turn ten
    than six Zeis with only the loot (2026-11-26). Put the bug back -- never register the regrower
    -- and the arms match."""
    import copy
    from manamap.pilot import card_pool, common
    zei = card_pool.corpus_oracle()["Professor Zei, Anthropologist"]
    loot_only = zei.split(" {1}, {T}, Sacrifice")[0]
    assert loot_only != zei
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def wheels_by_10(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Zei {hit}", "oracle_text": text, "cmc": 2.0,
                          "type_line": "Creature — Human Advisor Ally", "mana_cost": "{U/R}{U/R}",
                          "power": "0", "toughness": "3"})
        assert hit == 6
        m = goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                         _band=False)["metrics"]
        found = []

        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "mean_wheels_cast_by_turn":
                        found.append(v["10"])
                    walk(v)
        walk(m)
        assert found, "wheels cast not reported"
        return found[0]
    assert wheels_by_10(zei) > wheels_by_10(loot_only) + 0.05


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_search_for_glory_reads_its_whole_list_and_the_seriema_is_a_tutor():
    """The tutor reader (2026-11-26). Search for Glory's "a snow permanent card, a legendary card,
    or a Saga card" read as snow alone and never reached Jaws; The Seriema's entry and a Saga's
    first chapter were not tutors at all. Imperial Recruiter's power cap is not a filter this
    model holds, so it stays out rather than reaching everything."""
    from manamap.pilot import card_pool
    from manamap.pilot.goldfish_profiles import is_tutor, tutor_filter, tutor_reaches
    o = card_pool.corpus_oracle()

    def card(n, tl):
        return {"name": n, "oracle_text": o[n], "type_line": tl}
    sfg = card("Search for Glory", "Snow Sorcery")
    assert is_tutor(sfg)
    assert tutor_reaches(tutor_filter(sfg), "Legendary Creature — Shark")
    assert not tutor_reaches(tutor_filter(sfg), "Creature — Human Wizard")
    ser = card("The Seriema", "Legendary Artifact — Spacecraft")
    assert is_tutor(ser) and tutor_reaches(tutor_filter(ser), "Legendary Creature — Shark")
    assert is_tutor(card("War of the Last Alliance", "Enchantment — Saga"))
    assert not is_tutor(card("Imperial Recruiter", "Creature — Human Advisor"))


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_a_tutor_first_rule_changes_what_the_tutor_takes(monkeypatch, uncapped_damage):
    """`pilot_policy` verb `tutor_first` (2026-11-26, sharknado's "jaws-first"): six Search for
    Glory on jaws-v1 play differently when the policy names Jaws than under the built-in pick
    (the biggest card next turn can pay). Put the bug back -- skip the rule in `_tutor_fetch` --
    and the two arms read identically."""
    import copy
    from manamap.pilot import card_pool, common, pilot_policy
    sfg = card_pool.corpus_oracle()["Search for Glory"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}
    d = copy.deepcopy(base)
    hit = 0
    for c in d["cards"]:
        if c["name"] in swap:
            hit += 1
            c.update({"name": f"Search {hit}", "oracle_text": sfg, "cmc": 3.0,
                      "type_line": "Snow Sorcery", "mana_cost": "{2}{W}",
                      "power": None, "toughness": None})
    assert hit == 6
    real = pilot_policy.load

    def damage_by_10(first):
        def fake(slug, branch=None):
            doc = real(slug, branch)
            rules = [r for r in doc["rules"] if "tutor_first" not in r]
            if first:
                rules.append({"id": "t", "why": "test", "tutor_first": list(first)})
            return {**doc, "rules": rules}
        monkeypatch.setattr(pilot_policy, "load", fake)
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    assert abs(damage_by_10(("Jaws, Relentless Predator",)) - damage_by_10(())) > 3


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_whirlpool_warrior_redraws_your_hand_when_it_enters():
    """Whirlpool Warrior: "When this creature enters, shuffle the cards from your hand into your
    library, then draw that many cards." Every card redrawn is a draw, so six Warriors on jaws-v1
    draw more extra cards by turn eight than six with only the sacrifice (2026-11-26: +5.4). Put
    the bug back -- never fire the entry -- and the arms match."""
    import copy
    from manamap.pilot import card_pool, common
    ww = card_pool.corpus_oracle()["Whirlpool Warrior"]
    sac_only = ww.split(" {R}, Sacrifice")[1]
    sac_only = "{R}, Sacrifice" + sac_only
    assert sac_only != ww and "enters" not in sac_only
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def extra_by_8(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Warrior {hit}", "oracle_text": text, "cmc": 3.0,
                          "type_line": "Creature — Merfolk Warrior", "mana_cost": "{2}{U}",
                          "power": "2", "toughness": "2"})
        assert hit == 6
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["mean_extra_cards_drawn_by_turn"]["8"]
    assert extra_by_8(ww) > extra_by_8(sac_only) + 2


@pytest.mark.regression
@requires_tracked('heliod', branch='b3-v1', corpus=True)
def test_torrential_gearhulk_recasts_a_tutor_for_approach():
    """Torrential Gearhulk: "When this creature enters, you may cast target instant card from your
    graveyard without paying its mana cost." On heliod's b3-v1 it recasts a spent Mystical Tutor
    for Approach of the Second Sun, so six Gearhulks win by Approach more often than six flash 5/6s
    (2026-11-27: 0.489 against 0.449). Put the bug back -- never fire the entry -- and they match."""
    import copy
    from manamap.pilot import card_pool, common
    gh = card_pool.corpus_oracle()["Torrential Gearhulk"]
    base = common.load_deck_cards("heliod", branch="b3-v1")
    names = [c["name"] for c in base["cards"]
             if "Creature" in (c.get("type_line") or "") and not c.get("is_commander")][:6]
    assert len(names) == 6

    def approach_rate(text):
        d = copy.deepcopy(base)
        for i, c in enumerate(c for c in d["cards"] if c["name"] in names):
            c.update({"name": f"Gearhulk {i}", "oracle_text": text, "cmc": 6.0,
                      "type_line": "Artifact Creature — Construct", "mana_cost": "{4}{U}{U}",
                      "power": "5", "toughness": "6"})
        return goldfish.run("heliod", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["kill_by_approach_rate"]
    assert approach_rate(gh) > approach_rate("Flash") + 0.02


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_cephalid_broker_loots_two_for_the_player_it_targets():
    """Cephalid Broker: "{T}: Target player draws two cards, then discards two cards." The loot
    reader knew "draw", "each player draws" and "two target players each draw", not "target
    player draws", so the Broker read as a vanilla 2/2 (2026-11-27). Six Brokers on jaws-v1 draw
    more extra cards by turn eight than six vanilla 2/2s; put the bug back -- drop "target player"
    from the reader -- and they match."""
    import copy
    from manamap.pilot import card_pool, common
    cb = card_pool.corpus_oracle()["Cephalid Broker"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def extra_by_8(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Broker {hit}", "oracle_text": text, "cmc": 4.0,
                          "type_line": "Creature — Octopus", "mana_cost": "{3}{U}",
                          "power": "2", "toughness": "2"})
        assert hit == 6
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["mean_extra_cards_drawn_by_turn"]["8"]
    # +1.2 on 2026-11-27: the loot fires only when the hand wants it (`_loot_ok`, `_tap_for_loot`).
    assert extra_by_8(cb) > extra_by_8("") + 0.5


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_clever_impersonator_enters_as_a_copy_of_a_permanent():
    """Clever Impersonator: "You may have this creature enter as a copy of any nonland permanent
    on the battlefield." The copy reader knew Mirrormade's "any artifact or enchantment" only, and
    a creature never reached the copy at all (2026-11-27). On jaws-v1, six Impersonators copying
    Smothering Tithe hold far more Treasure at turn ten than six blank 4-drops. Put the bug back --
    no copy on a creature's entry -- and the arms match."""
    import copy
    from manamap.pilot import card_pool, common
    ci = card_pool.corpus_oracle()["Clever Impersonator"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def hoard_by_10(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Impersonator {hit}", "oracle_text": text, "cmc": 4.0,
                          "type_line": "Creature — Shapeshifter", "mana_cost": "{2}{U}{U}",
                          "power": "0", "toughness": "0"})
        assert hit == 6
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["treasure"]["mean_treasures_in_hoard_by_turn"]["10"]
    assert hoard_by_10(ci) > hoard_by_10("") + 3


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_a_lone_doubling_lands_on_the_commanders_swing(uncapped_damage):
    """Dragonclaw Strike: "Double the power and toughness of target creature you control until end
    of turn." Uncopied, a doubling counted for nothing (only a commander copy ability credited it),
    and "power and toughness" was not read at all (2026-11-27). Six doublings on jaws-v1, held for
    the commander's swing, out-damage six blank sorceries by turn ten. Put the bug back -- no
    credit when uncopied -- and the arms match."""
    import copy
    from manamap.pilot import card_pool, common
    dc = card_pool.corpus_oracle()["Dragonclaw Strike"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def damage_by_10(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Doubling {hit}", "oracle_text": text, "cmc": 3.0,
                          "type_line": "Sorcery", "mana_cost": "{2}{R}",
                          "power": None, "toughness": None})
        assert hit == 6
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    assert damage_by_10(dc) > damage_by_10("Scry 1.") + 10


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_a_two_or_colour_symbol_costs_one_coloured_mana():
    """{2/G}{2/U}{2/R} (Dragonclaw Strike) is mana value six, but a deck that makes the colours
    pays three (2026-11-27). Read as two generic each, it cost six. Put the bug back -- no
    `twobrid_saving` -- and the cost reads six."""
    from manamap.pilot import card_pool, goldfish_library as gl
    from manamap.pilot.goldfish_profiles import reduced_cost
    o, p = card_pool.corpus_oracle(), card_pool.load_pool()
    n = "Dragonclaw Strike"
    c = gl.classify({"name": n, "oracle_text": o[n], "type_line": p[n]["type_line"],
                     "mana_cost": p[n]["mana_cost"], "cmc": p[n]["cmc"], "quantity": 1})
    assert c["cmc"] == 6
    assert reduced_cost(c, []) == 3
    assert sorted("".join(sorted(x)) for x in c["pips"]) == ["G", "R", "U"]


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_call_the_spirit_dragons_wins_with_five_dragons_one_per_colour():
    """Call the Spirit Dragons: at our upkeep, five DIFFERENT Dragons, one of each colour, wins
    (2026-11-27). On ur-dragon with Call and black and white Dragons added, the win is ready in
    some games by turn ten; put the bug back -- the matching never reaches five -- and it never
    is. The matching is what makes a five-colour Dragon fill one colour, not five."""
    import re as _re
    from manamap.pilot import card_pool
    from kit import hosts
    o, P = card_pool.corpus_oracle(), card_pool.load_pool()
    d = hosts.host("dragons")[0]
    cut = [c for c in d["cards"] if c["name"] in (
        "Boros Charm", "Chaos Warp", "Deflecting Swat", "Flawless Maneuver", "Crux of Fate")]
    adds = ["Call the Spirit Dragons", "Changeling Outcast", "Mirror Entity",
            "Shadrix Silverquill", "Scion of the Ur-Dragon"]
    assert len(cut) == 5
    for c, n in zip(cut, adds):
        cols = sorted(set(_re.findall(r"[WUBRG]", P[n]["mana_cost"])))
        c.update({"name": n, "oracle_text": o[n], "type_line": P[n]["type_line"],
                  "mana_cost": P[n]["mana_cost"], "cmc": P[n]["cmc"], "colors": cols,
                  "color_identity": cols, "power": P[n].get("power"),
                  "toughness": P[n].get("toughness")})
    clock = hosts.run("dragons", d, iterations=1500)["metrics"]["clock"]
    assert clock["spirit_dragons_ready_by_turn"]["10"] > 0.01
    assert clock["kill_source_by_turn_10"].get("spirit_dragons", 0) > 0


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_a_coloured_reducer_takes_pips_off_the_spells_it_names():
    """Morophon, the Boundless: "Spells of the chosen type you cast cost {W}{U}{B}{R}{G} less to
    cast. This effect reduces only the amount of colored mana you pay." (2026-11-27). The cost
    rule was generic only. With Morophon out naming Dragon, Scion of the Ur-Dragon is free, Tiamat
    costs two, Ancient Gold Dragon keeps one white; Call the Spirit Dragons (not a Dragon) is
    unchanged. And on ur-dragon six cheap "Dragon spells cost {R}{G} less" bodies put more power
    on the board by turn six. Put the bug back -- the cast sites ignore the coloured reducer --
    and the board matches."""
    import copy
    from manamap.pilot import card_pool, common, goldfish_library as gl
    from manamap.pilot.goldfish_profiles import reduced_cost
    o, p = card_pool.corpus_oracle(), card_pool.load_pool()

    def cl(n):
        return gl.classify({"name": n, "oracle_text": o[n], "type_line": p[n]["type_line"],
                            "mana_cost": p[n]["mana_cost"], "cmc": p[n]["cmc"], "quantity": 1})
    mor = cl("Morophon, the Boundless")["reduces_pips"]
    assert mor is not None
    for n, want in (("Scion of the Ur-Dragon", 0), ("Tiamat", 2), ("Ancient Gold Dragon", 6),
                    ("Call the Spirit Dragons", 5)):
        assert reduced_cost(cl(n), [], "Dragon", [mor]) == want, n

    base = common.load_deck_cards("ur-dragon")
    names = {"Boros Charm", "Chaos Warp", "Crux of Fate", "Deflecting Swat",
             "Desolation of Smaug", "Flawless Maneuver"}

    def board_by_6(text):
        d = copy.deepcopy(base)
        for i, c in enumerate(c for c in d["cards"] if c["name"] in names):
            c.update({"name": f"Reducer {i}", "oracle_text": text, "cmc": 2.0,
                      "type_line": "Creature — Human", "mana_cost": "{1}{G}",
                      "colors": ["G"], "power": "1", "toughness": "1"})
        return goldfish.run("ur-dragon", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_board_power_by_turn"]["6"]
    red = ("Dragon spells you cast cost {R}{G} less to cast. This effect reduces only the amount "
           "of colored mana you pay.")
    assert board_by_6(red) > board_by_6("") + 0.5


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_dragon_colour_coverage_rises_with_a_black_dragon():
    """`model_dragon_colours` (2026-11-27, ur-dragon): each upkeep, how many of the five colours
    DIFFERENT Dragons we control cover. ur-dragon runs no black Dragon, so a one-mana black
    changeling (Changeling Outcast) covers all five more often by turn ten. Put the bug back --
    the cover never counts a fifth colour -- and the share is zero."""
    import copy
    from manamap.pilot import card_pool, common
    o, P = card_pool.corpus_oracle(), card_pool.load_pool()
    base = common.load_deck_cards("ur-dragon")

    def five_by_10(with_outcast):
        d = copy.deepcopy(base)
        if with_outcast:
            c = next(c for c in d["cards"] if c["name"] == "Boros Charm")
            n = "Changeling Outcast"
            c.update({"name": n, "oracle_text": o[n], "type_line": P[n]["type_line"],
                      "mana_cost": P[n]["mana_cost"], "cmc": P[n]["cmc"], "colors": ["B"],
                      "color_identity": ["B"], "power": "1", "toughness": "1"})
        return goldfish.run("ur-dragon", doc=d, iterations=2000, seed=7, quiet=True,
                            _band=False)["metrics"]["clock"]["five_colour_dragons_by_turn"]["10"]
    without, with_ = five_by_10(False), five_by_10(True)
    assert without > 0
    assert with_ > without + 0.02


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_call_the_spirit_dragons_reads_as_seen_not_invisible():
    """`model-coverage` called Call the Spirit Dragons INVISIBLE after its win was taught, so `try`
    withheld its rows (2026-11-27, the deck-doctor in ur-dragon study 004)."""
    from manamap.pilot import card_pool, goldfish_library as gl, model_coverage as mc
    o, p = card_pool.corpus_oracle(), card_pool.load_pool()
    n = "Call the Spirit Dragons"
    pr = gl.classify({"name": n, "oracle_text": o[n], "type_line": p[n]["type_line"],
                      "mana_cost": p[n]["mana_cost"], "cmc": 5, "quantity": 1})
    assert "spirit_dragons" in mc.channels_for(pr)


@pytest.mark.regression
@requires_tracked('heliod', branch='b3-v1')
def test_a_draw_the_size_of_the_hand_draws_the_hand():
    """Live Long and Prosper (pasted by the pilot 2026-11-27; not in the corpus yet): "Draw cards
    equal to the number of cards in your hand. You have no maximum hand size until your next turn."
    The draw read as unmodelled. Six on heliod's b3-v1 draw more extra cards by turn ten than six
    blank sorceries; put the bug back -- the draw resolves for nothing -- and they match."""
    import copy
    from manamap.pilot import common
    t = ("This spell can’t be countered.\nDouble your life total. Draw cards equal to the "
         "number of cards in your hand. You have no maximum hand size until your next turn.")
    base = common.load_deck_cards("heliod", branch="b3-v1")
    names = {"Psychosis Crawler", "Scrawling Crawler", "Guardian of Faith", "Faerie Mastermind",
             "Bard, King of Dale", "Loran of the Third Path"}

    def extra_by_10(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in names:
                hit += 1
                c.update({"name": f"Prosper {hit}", "oracle_text": text, "type_line": "Sorcery",
                          "mana_cost": "{5}{W}{U}", "cmc": 7.0, "colors": ["W", "U"],
                          "power": None, "toughness": None})
        assert hit == 6
        return goldfish.run("heliod", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["mean_extra_cards_drawn_by_turn"]["10"]
    assert extra_by_10(t) > extra_by_10("Scry 1.") + 2


@pytest.mark.regression
@requires_tracked('edgar-vampires', branch='threat-v1', corpus=True)
def test_mobilize_tokens_attack_and_die_into_the_drains():
    """Mobilize 2 (Bone-Cairn Butcher, 2026-11-27): two tapped and attacking 1/1 Warriors on each
    attack, sacrificed at the next end step. The keyword read as unreadable. On edgar's threat-v1
    the sacrificed tokens pay the death drains, so six Butchers drain more by turn ten than six
    vanilla 4/4s. Put the bug back -- no tokens -- and the drain matches."""
    import copy
    from manamap.pilot import card_pool, common
    bcb = card_pool.corpus_oracle()["Bone-Cairn Butcher"]
    base = common.load_deck_cards("edgar-vampires", branch="threat-v1")
    crea = [c["name"] for c in base["cards"]
            if "Creature" in (c.get("type_line") or "") and not c.get("is_commander")]
    names = set(crea[-6:])

    def drain_by_10(text):
        d = copy.deepcopy(base)
        for i, c in enumerate(c for c in d["cards"] if c["name"] in names):
            c.update({"name": f"Butcher {i}", "oracle_text": text, "type_line": "Creature — Demon",
                      "mana_cost": "{1}{R}{W}{B}", "cmc": 4.0, "colors": ["R", "W", "B"],
                      "power": "4", "toughness": "4"})
        return goldfish.run("edgar-vampires", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["clock"]["mean_noncombat_life_by_turn"]["10"]
    assert drain_by_10(bcb) > drain_by_10("") + 3


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_ocelot_pride_copies_the_turns_tokens_with_the_citys_blessing():
    """Ocelot Pride (2026-11-27): an end-step Cat on a life-gain turn, then -- with the city's
    blessing -- a copy of every token that entered this turn. Its Cat read as a body made on cast
    and the copies not at all. One Ocelot on jaws-v1 (Shabraz gains life on every draw) holds more
    Treasure at turn ten than a vanilla lifelink 1/1; put the bug back -- no copies -- and the
    hoard falls back."""
    import copy
    from manamap.pilot import card_pool, common
    op = card_pool.corpus_oracle()["Ocelot Pride"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")

    def hoard_by_10(text):
        d = copy.deepcopy(base)
        c = next(c for c in d["cards"] if c["name"] == "Willie Lumpkin, Postman")
        c.update({"name": "Ocelot", "oracle_text": text, "type_line": "Creature — Cat",
                  "mana_cost": "{W}", "cmc": 1.0, "colors": ["W"], "power": "1", "toughness": "1"})
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["treasure"]["mean_treasures_in_hoard_by_turn"]["10"]
    assert hoard_by_10(op) > hoard_by_10("First strike, lifelink") + 1


@pytest.mark.regression
@requires_tracked('gishath', corpus=True)
def test_chimil_discovers_five_at_every_end_step():
    """Chimil, the Inner Sun (2026-11-27): "At the beginning of your end step, discover 5." It read
    as a blank six-mana artifact the deck never cast. One Chimil in the dinos host discovers: the
    spells it casts free or puts in hand rise over a blank six-mana artifact's; put the bug back --
    no end-step discover -- and the arms match (neither is cast). Counted, not read off damage:
    since Quartzwood Crasher was read (2026-12-15) the host's damage is the Crasher's, and six
    mana for Chimil is a turn the Crasher did not get."""
    import copy
    from manamap.pilot import card_pool
    from kit import hosts
    ch = card_pool.corpus_oracle()["Chimil, the Inner Sun"]
    base = hosts.host("dinos")[0]

    def discovered(text):
        d = copy.deepcopy(base)
        c = next(c for c in d["cards"] if c["name"] == "Worldly Tutor")
        c.update({"name": "Chimil", "oracle_text": text, "type_line": "Legendary Artifact",
                  "mana_cost": "{6}", "cmc": 6.0, "colors": [], "power": None, "toughness": None})
        fc = hosts.run("dinos", d, iterations=3000)["metrics"].get("free_cast") or {}
        return (fc.get("mean_free_casts") or 0) + (fc.get("mean_discover_to_hand") or 0)
    on, blank = discovered(ch), discovered("")
    assert on > blank + 0.5, (on, blank)


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_chimil_reads_as_seen_not_invisible():
    """`model-coverage` called Chimil INVISIBLE after its end-step discover was taught, so `try`
    withheld its rows (2026-11-27, the deck-doctor in gishath study 001)."""
    from manamap.pilot import card_pool, goldfish_library as gl, model_coverage as mc
    o, p = card_pool.corpus_oracle(), card_pool.load_pool()
    n = "Chimil, the Inner Sun"
    pr = gl.classify({"name": n, "oracle_text": o[n], "type_line": p[n]["type_line"],
                      "mana_cost": p[n]["mana_cost"], "cmc": 6, "quantity": 1})
    assert "discover" in mc.channels_for(pr)
    assert not mc.never_cast(pr, {"model_combat": True, "model_draw": True})


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_an_inline_bullet_starts_a_ritual_mode():
    """Jeska's Will (2026-11-27): the corpus writes its modes inline ("... instead. • Add {R} for
    each card in target opponent's hand. • Exile the top three cards ..."), and the ritual reader
    wanted each bullet at the start of a line, so the card read as nothing. Now: red per card in
    the opponent's hand, and three cards exiled to play this turn."""
    from manamap.pilot import card_pool
    from manamap.pilot.goldfish_profiles import ritual_profile
    o = card_pool.corpus_oracle()
    r = ritual_profile({"name": "Jeska's Will", "oracle_text": o["Jeska's Will"],
                        "type_line": "Sorcery"})
    assert r is not None and r["kind"] == "opp_hand" and r["colors"] == frozenset({"R"})
    assert r["impulse"] == 3


@pytest.mark.regression
@requires_tracked('gishath', branch='chimil-v1')
def test_overwhelming_stampede_pumps_the_team_by_the_greatest_power(uncapped_damage):
    """Overwhelming Stampede (2026-11-27): "creatures you control gain trample and get +X/+X, where
    X is the greatest power among creatures you control." Gishath's finisher read as a blank
    five-mana sorcery. As printed it out-damages a blanked copy on gishath's chimil-v1; put the bug
    back -- no pump -- and they match."""
    import copy
    from manamap.pilot import common
    base = common.load_deck_cards("gishath", branch="chimil-v1")

    def damage_by_10(blank):
        d = copy.deepcopy(base)
        if blank:
            next(c for c in d["cards"] if c["name"] == "Overwhelming Stampede")["oracle_text"] = "Scry 1."
        return goldfish.run("gishath", doc=d, iterations=2000, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    assert damage_by_10(False) > damage_by_10(True) + 2


@pytest.mark.regression
@requires_tracked('gishath', branch='chimil-v1', corpus=True)
def test_an_extra_land_drop_casts_the_commander_sooner():
    """Wayward Swordtooth (2026-11-27): "You may play an additional land on each of your turns."
    The goldfish played one land a turn whatever was out. Six Swordtooths on gishath's chimil-v1
    cast Gishath by turn six more often than six with the land line struck; put the bug back -- one
    land a turn -- and they match."""
    import copy
    from manamap.pilot import card_pool, common
    sw = card_pool.corpus_oracle()["Wayward Swordtooth"]
    no_land = sw.replace(" You may play an additional land on each of your turns.", "")
    assert no_land != sw
    base = common.load_deck_cards("gishath", branch="chimil-v1")
    crea = [c["name"] for c in base["cards"]
            if "Creature" in (c.get("type_line") or "") and not c.get("is_commander")][:6]

    def cast_by_6(text):
        d = copy.deepcopy(base)
        for i, c in enumerate(c for c in d["cards"] if c["name"] in crea):
            c.update({"name": f"Swordtooth {i}", "oracle_text": text, "cmc": 3.0,
                      "type_line": "Creature — Dinosaur", "mana_cost": "{2}{G}", "colors": ["G"],
                      "power": "5", "toughness": "5"})
        h = goldfish.run("gishath", doc=d, iterations=2000, seed=7, quiet=True,
                         _band=False)["metrics"]["commander"]["cast_turn_histogram"]
        return sum(v for k, v in h.items() if k.isdigit() and int(k) <= 6) / 2000
    assert cast_by_6(sw) > cast_by_6(no_land) + 0.01


@pytest.mark.regression
@requires_tracked('gishath', corpus=True)
def test_an_extra_land_drop_with_no_body_is_cast():
    """Exploration, Case of the Locked Hothouse, Prismatic Undercurrents (2026-12-17, Glarb): the
    extra land drop was read on arrival, and only a creature (Swordtooth, Azusa) was ever cast --
    an enchantment carrying it sat in hand all game. Six Explorations in the dinos host put more
    mana on the table by turn eight than six blank one-drop enchantments; put the bug back -- no
    casting predicate -- and the arms match (neither is cast)."""
    import copy
    from manamap.pilot import card_pool
    from kit import hosts
    ex = card_pool.corpus_oracle()["Exploration"]
    base = hosts.host("dinos")[0]
    cut = [c["name"] for c in base["cards"] if not c.get("is_commander")
           and "Land" not in (c.get("type_line") or "")
           and "Creature" not in (c.get("type_line") or "")][:6]
    assert len(cut) == 6

    def mana_by_8(text):
        d = copy.deepcopy(base)
        for i, c in enumerate(c for c in d["cards"] if c["name"] in cut):
            c.update({"name": f"Exploration {i}", "oracle_text": text, "type_line": "Enchantment",
                      "mana_cost": "{G}", "cmc": 1.0, "colors": ["G"], "power": None, "toughness": None})
        return hosts.run("dinos", d, iterations=2000)["metrics"]["mean_available_mana_by_turn"]["8"]
    on, blank = mana_by_8(ex), mana_by_8("")
    assert on > blank + 0.2, (on, blank)


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_ominous_seas_makes_a_kraken_per_eight_cards_drawn():
    """Ominous Seas (2026-11-27): a foreshadow counter per card drawn; remove eight for an 8/8 Kraken.
    The per-draw event reader read it as an 8/8 PER CARD DRAWN (board power by turn eight doubled);
    now it is one Kraken per eight draws. Six Seas on jaws-v1 put more power on the board by turn
    eight than six cycling-only cards -- but nowhere near double. Put either bug back -- no Kraken,
    or the 8/8-per-draw read -- and one bound fails."""
    import copy
    from manamap.pilot import card_pool, common
    seas = card_pool.corpus_oracle()["Ominous Seas"]
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}

    def power_by_8(text):
        d = copy.deepcopy(base)
        hit = 0
        for c in d["cards"]:
            if c["name"] in swap:
                hit += 1
                c.update({"name": f"Seas {hit}", "oracle_text": text, "type_line": "Enchantment",
                          "mana_cost": "{1}{U}", "cmc": 2.0, "colors": ["U"],
                          "power": None, "toughness": None})
        assert hit == 6
        return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_board_power_by_turn"]["8"]
    seas_p = power_by_8(seas)
    cyc_p = power_by_8("Cycling {2} ({2}, Discard this card: Draw a card.)")
    assert cyc_p + 2 < seas_p < cyc_p * 1.5

@pytest.mark.regression
@requires_tracked('edgar-vampires', branch='threat-v1', corpus=True)
def test_belladonna_pays_life_then_a_card_then_counters_on_token_entries():
    """Belladonna Took (2026-11-27): the turn's first token entering gains a life, the second draws a
    card, the third puts a +1/+1 counter on each creature. She read as a vanilla 2/2 with an
    unmodelled draw. Six ladders on edgar's threat-v1 (eminence tokens) draw more extra cards by
    turn eight than six vanilla 2/2s; put the bug back -- no ladder -- and they match."""
    import copy
    from manamap.pilot import card_pool, common
    bt = card_pool.corpus_oracle()["Belladonna Took"]
    base = common.load_deck_cards("edgar-vampires", branch="threat-v1")
    crea = [c["name"] for c in base["cards"]
            if "Creature" in (c.get("type_line") or "") and not c.get("is_commander")][-6:]

    def extra_by_8(text):
        d = copy.deepcopy(base)
        for i, c in enumerate(c for c in d["cards"] if c["name"] in crea):
            c.update({"name": f"Belladonna {i}", "oracle_text": text, "cmc": 2.0,
                      "type_line": "Creature — Halfling Citizen", "mana_cost": "{1}{W}",
                      "colors": ["W"], "power": "2", "toughness": "2"})
        return goldfish.run("edgar-vampires", doc=d, iterations=2000, seed=7, quiet=True,
                            _band=False)["metrics"]["mean_extra_cards_drawn_by_turn"]["8"]
    assert extra_by_8(bt) > extra_by_8("") + 0.3


def _token_enchantment_board(text, cost, cmc):
    import copy
    from manamap.pilot import common
    base = common.load_deck_cards("sharknado", branch="jaws-v1")
    swap = {"Willie Lumpkin, Postman", "Brainstorm", "Shelter", "Loran's Escape",
            "Slip Out the Back", "Get Lost"}
    d = copy.deepcopy(base)
    hit = 0
    for c in d["cards"]:
        if c["name"] in swap:
            hit += 1
            c.update({"name": f"Token Enchantment {hit}", "oracle_text": text,
                      "type_line": "Enchantment", "mana_cost": cost, "cmc": cmc, "colors": ["W"],
                      "power": None, "toughness": None, "layout": "normal"})
    assert hit == 6
    return goldfish.run("sharknado", doc=d, iterations=1500, seed=7, quiet=True,
                        _band=False)["metrics"]["combat"]["mean_board_power_by_turn"]["8"]


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1')
def test_a_token_anthem_grows_the_tokens():
    """Intangible Virtue (2026-11-27): "Creature tokens you control get +1/+1". It read as nothing.
    The same card at +5/+5 (cast exactly alike) puts more power on jaws-v1's board by turn eight than
    at +1/+1; put the bug back -- the anthem never lands on a token -- and the two match."""
    plus1 = "Creature tokens you control get +1/+1 and have vigilance."
    plus5 = "Creature tokens you control get +5/+5 and have vigilance."
    assert _token_enchantment_board(plus5, "{1}{W}", 2.0) > _token_enchantment_board(plus1, "{1}{W}", 2.0) + 3


@pytest.mark.regression
@requires_tracked('sharknado', branch='jaws-v1', corpus=True)
def test_divine_visitation_replaces_the_tokens_with_angels():
    """Divine Visitation (2026-11-27): creature tokens are created as 4/4 flying Angels instead. It read
    as nothing. The card as printed puts more power on jaws-v1's board by turn eight than the same
    card making 1/1 Angels (cast exactly alike); put the bug back -- no replacement -- and they match."""
    from manamap.pilot import card_pool
    dv = card_pool.corpus_oracle()["Divine Visitation"]
    small = dv.replace("4/4", "1/1")
    assert small != dv
    # +1.8 on 2026-11-27: jaws-v1 makes few creature tokens, so the gap is small but real.
    assert _token_enchantment_board(dv, "{3}{W}{W}", 5.0) > _token_enchantment_board(small, "{3}{W}{W}", 5.0) + 1


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_legions_landing_makes_its_front_face_token():
    """Legion's Landing (2026-11-27): a transform card whose back face is a land counted ZERO bodies,
    so its entry Vampire never entered; the four Ojer gods and Aclazotz counted zero too. The front
    face now decides: one body, from the front's text only (Adanto's activation is the back)."""
    from manamap.pilot import card_pool, goldfish_library as gl
    o, p = card_pool.corpus_oracle(), card_pool.load_pool()
    for n, want in (("Legion's Landing // Adanto, the First Fort", 1),
                    ("Ojer Taq, Deepest Foundation // Temple of Civilization", 1)):
        c = gl.classify({"name": n, "oracle_text": o[n], "type_line": p[n]["type_line"],
                         "mana_cost": p[n]["mana_cost"], "cmc": p[n]["cmc"], "quantity": 1,
                         "layout": "transform", "power": p[n].get("power"),
                         "toughness": p[n].get("toughness")})
        assert c["bodies"] == want, (n, c["bodies"])


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_divine_visitations_replacement_is_not_reported_unread():
    """`try` reported Divine Visitation's replacement sentence as "engine text unread" after it was
    taught (2026-11-27, the deck-doctor in edgar study 019)."""
    from manamap.pilot import card_pool, goldfish_library as gl, model_coverage as mc
    o, p = card_pool.corpus_oracle(), card_pool.load_pool()
    n = "Divine Visitation"
    card = {"name": n, "oracle_text": o[n], "type_line": p[n]["type_line"],
            "mana_cost": p[n]["mana_cost"], "cmc": 5, "quantity": 1}
    assert mc.unread_replacement(card, gl.classify(card)) is None


@pytest.mark.regression
@requires_tracked('ur-dragon')
def test_an_open_branchs_add_does_not_strand_the_declaration():
    """2026-11-28: ur-dragon's declaration names Utvara Hellkite (utvara-v1's add) in two groups, and
    the sleeved list's whole engine reading was withheld for it. Another open branch's ADD is held;
    a card of the 99 a list does not run is still a mismatch (the treasure-branch case)."""
    from manamap.pilot import diagnostic as dg
    t = [{"label": "payoff", "required": True,
          "need": [{"any_of": ["Glorybringer", "Utvara Hellkite"]}]}]
    assert dg.declaration_fits(t, {"Glorybringer"}, in_flight={"Utvara Hellkite"}) == {}
    assert dg.declaration_fits(t, {"Utvara Hellkite"}, in_flight=set()) == {"payoff": ["Glorybringer"]}
    assert "Utvara Hellkite" in dg._open_branch_adds("ur-dragon", None)
    assert "Glorybringer" not in dg._open_branch_adds("ur-dragon", None)


def _ur_dragon_rocks(text):
    import copy
    from manamap.pilot import common
    base = common.load_deck_cards("ur-dragon")
    d = copy.deepcopy(base)
    k = 0
    for c in d["cards"]:
        tl = c.get("type_line") or ""
        if k < 6 and "Land" not in tl and "Dragon" not in tl and c["name"] != "The Ur-Dragon":
            k += 1
            c.update({"name": f"Gated Rock {k}", "oracle_text": text, "type_line": "Legendary Artifact",
                      "mana_cost": "{0}", "cmc": 0, "colors": [], "power": None, "toughness": None,
                      "layout": "normal"})
    assert k == 6
    return goldfish.run("ur-dragon", doc=d, iterations=1500, seed=7, quiet=True,
                        _band=False)["metrics"]["mean_available_mana_by_turn"]


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_mox_jasper_makes_mana_only_once_a_dragon_is_out():
    """Mox Jasper (2026-11-28): "Activate only if you control a Dragon" read as a free Arcane Signet
    from turn one. Six copies on ur-dragon now make no more on turn two than six blanks, and less
    than the same rock with no condition; put the bug back and they read as the ungated rock."""
    from manamap.pilot import card_pool
    jasper = _ur_dragon_rocks(card_pool.corpus_oracle()["Mox Jasper"])
    free = _ur_dragon_rocks("{T}: Add one mana of any color.")
    assert jasper["2"] < free["2"] - 0.3
    assert jasper["6"] > jasper["2"] + 3


def _colour_bottleneck(tutor_text):
    """ur-dragon's lands and commander around a deck where COLOUR is the bottleneck: Call the Spirit
    Dragons, five cheap mono-coloured Dragons (one per colour), twenty slots of `tutor_text`, and big
    red Dragons in every other slot -- what a "biggest the mana pays" tutor would take."""
    import copy, json
    from manamap.config import DATA_DIR
    from manamap.pilot import card_pool, common
    d = copy.deepcopy(common.load_deck_cards("ur-dragon"))
    slots = [c for c in d["cards"] if "Land" not in (c.get("type_line") or "")
             and c["name"] != "The Ur-Dragon"]
    plan = [("Call the Spirit Dragons", card_pool.corpus_oracle()["Call the Spirit Dragons"],
             "Enchantment", "{W}{U}{B}{R}{G}", 5, list("WUBRG"), None)]
    plan += [(f"Little {col} Dragon", "Flying", "Creature — Dragon", "{2}{%s}" % col, 3, [col], "2")
             for col in "WUBRG"]
    plan += [(f"Dragon Tutor {i}", tutor_text, "Sorcery", "{1}", 1, [], None) for i in range(20)]
    while len(plan) < len(slots):
        plan.append((f"Big Red {len(plan)}", "Flying", "Creature — Dragon", "{4}{R}", 5, ["R"], "5"))
    for c, (n, t, tl, mc, cmc, cols, pw) in zip(slots, plan):
        c.update({"name": n, "oracle_text": t, "type_line": tl, "mana_cost": mc, "cmc": cmc,
                  "colors": cols, "power": pw, "toughness": pw, "layout": "normal"})
    tdoc = dict(json.loads((DATA_DIR / "decks" / "ur-dragon" / "goldfish_targets.json").read_text()),
                model_dragon_colours=True)
    return goldfish.run("ur-dragon", doc=d, iterations=1500, seed=7, quiet=True, _band=False,
                        _targets_doc=tdoc)["metrics"]["clock"]["spirit_dragons_ready_by_turn"]


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_a_tutor_finds_the_missing_colour_for_call_the_spirit_dragons():
    """The pilot (2026-11-28): "if we have 3 colors on the board and call of the spirit dragon, we
    need to tutor for and find the other 2 colors". A tutor took the biggest Dragon next turn's mana
    could pay, whatever its colour. Where colour is the bottleneck, twenty Dragon tutors now ready
    Call's win by turn ten in 3.2% of games against 0.1% for blanks; with the colour rule taken out
    they reach 0.7% (2026-11-28). Rebuilt that day on a fixture: the first version read the
    spirit-v1 branch, which moved under it."""
    tutors = _colour_bottleneck("Search your library for a Dragon card, reveal it, put it into your hand, then shuffle.")
    blanks = _colour_bottleneck("Scry 1.")
    assert tutors["10"] > blanks["10"] + 0.015


def test_the_dragon_colour_rows_read_only_on_a_deck_that_declares_them():
    """2026-11-28, the pilot: "make sure the goldfish metrics are measuring the right thing too...
    distribution of dragons on the board". `try` never printed the five-colour rows. A deck with
    `model_dragon_colours` gets a `dragons` block and three rows; any other deck's family is unchanged."""
    from manamap.pilot import diagnostic as dg, net_change as nc
    rows = [{"dragon_colours_by_turn": [0] * 7 + [3, 4, 5], "spirit_ready_turn": 10},
            {"dragon_colours_by_turn": [0] * 7 + [2, 2, 2], "spirit_ready_turn": None}]
    got = dg.dragons(rows)
    assert got["five_colour_by_turn"]["10"]["rate"] == 0.5
    assert got["spirit_ready_by_turn"]["10"]["rate"] == 0.5
    assert dg.dragons([{"kill_turn": None}]) is None
    labels = {r[0] for r in nc.ROWS}
    assert {"Dragon colours @T8", "Dragons cover all five colours by T10",
            "Call the Spirit Dragons ready by T10"} <= labels
    assert dg.PER_GAME[("dragons", "five_colour_by_turn", "10")](rows[0]) == 1
    assert dg.PER_GAME[("dragons", "five_colour_by_turn", "10")]({"kill_turn": 3}) is None


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_a_land_ramp_spell_puts_a_land_onto_the_battlefield():
    """2026-11-28 (ur-dragon: Farseek, Nature's Lore, Skyshroud Claim read as nothing). Six copies of
    Rampant Growth on ur-dragon make more mana by turn five than six blanks at the same cost; put the
    bug back -- no land-ramp reader -- and they match."""
    from manamap.pilot import card_pool
    from kit import hosts

    def mana_t5(text):
        d = hosts.host("dragons")[0]
        k = 0
        for c in d["cards"]:
            tl = c.get("type_line") or ""
            if k < 6 and "Land" not in tl and "Dragon" not in tl and c["name"] != "The Ur-Dragon":
                k += 1
                c.update({"name": f"Ramp Slot {k}", "oracle_text": text, "type_line": "Sorcery",
                          "mana_cost": "{1}{G}", "cmc": 2, "colors": ["G"], "power": None,
                          "toughness": None, "layout": "normal"})
        assert k == 6
        return hosts.run("dragons", d, iterations=1500)["metrics"]["mean_available_mana_by_turn"]["5"]
    assert mana_t5(card_pool.corpus_oracle()["Rampant Growth"]) > mana_t5("Scry 1.") + 0.5


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_the_land_ramp_reader_counts_what_each_shape_fetches():
    from manamap.pilot import card_pool, goldfish_profiles as gp
    o, p = card_pool.corpus_oracle(), card_pool.load_pool()
    want = {"Rampant Growth": (1, 0, "basic"), "Cultivate": (1, 1, "basic"),
            "Explosive Vegetation": (2, 0, "basic"), "Skyshroud Claim": (2, 0, ("Forest",)),
            "Farseek": (1, 0, ("Plains", "Island", "Swamp", "Mountain")), "Nissa's Renewal": (3, 0, "basic")}
    for n, (bf, hand, kind) in want.items():
        got = gp.land_ramp({"oracle_text": o[n], "type_line": p[n]["type_line"]})
        assert (got["bf"], got["hand"], got["kind"]) == (bf, hand, kind), n
    assert gp.land_ramp({"oracle_text": o["Sol Ring"], "type_line": p["Sol Ring"]["type_line"]}) is None


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_panharmonicon_fires_each_entry_trigger_again(uncapped_damage):
    """2026-11-28 (ur-dragon): Panharmonicon read as nothing. Six copies on ur-dragon (Scourge of
    Valkas, Terror of the Peaks, Miirym) deal more damage by turn ten than six blank artifacts at
    the same cost (71.7 vs 58.3); put the bug back -- no doubler -- and they match."""
    import copy
    from manamap.pilot import card_pool, common

    def dmg(text):
        d = copy.deepcopy(common.load_deck_cards("ur-dragon"))
        k = 0
        for c in d["cards"]:
            if c["name"] == "Panharmonicon":
                c["oracle_text"] = text
        for c in d["cards"]:
            tl = c.get("type_line") or ""
            if k < 5 and "Land" not in tl and "Dragon" not in tl and c["name"] not in (
                    "The Ur-Dragon", "Panharmonicon"):
                k += 1
                c.update({"name": f"Doubler {k}", "oracle_text": text, "type_line": "Artifact",
                          "mana_cost": "{4}", "cmc": 4, "colors": [], "power": None,
                          "toughness": None, "layout": "normal"})
        assert k == 5
        return goldfish.run("ur-dragon", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    assert dmg(card_pool.corpus_oracle()["Panharmonicon"]) > dmg("Scry 1.") + 5


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_sneak_attack_puts_a_creature_it_cannot_cast_in_with_haste(uncapped_damage):
    """2026-11-28 (ur-dragon): Sneak Attack read as nothing. With six 10/10s no one can cast (mana
    value 12) in ur-dragon, Sneak Attack as printed deals more damage by turn ten than the same slot
    blank; put the bug back -- no Sneak Attack reader -- and they match. Stated policy: only a
    creature next turn's mana cannot cast, {R} held before the main phase."""
    from manamap.pilot import card_pool
    from kit import hosts

    def dmg(sneak_text):
        d = hosts.host("dragons")[0]
        k = 0
        for c in d["cards"]:
            if c["name"] == "Sneak Attack":
                c["oracle_text"] = sneak_text
        for c in d["cards"]:
            tl = c.get("type_line") or ""
            if k < 11 and "Land" not in tl and "Dragon" not in tl and c["name"] not in (
                    "The Ur-Dragon", "Sneak Attack"):
                k += 1
                if k <= 6:
                    c.update({"name": f"Huge Thing {k}", "oracle_text": "",
                              "type_line": "Creature — Giant", "mana_cost": "{12}", "cmc": 12,
                              "colors": [], "power": "10", "toughness": "10", "layout": "normal"})
                else:     # more copies of Sneak, so it is drawn; only one is ever cast
                    c.update({"name": f"Sneak Copy {k}", "oracle_text": sneak_text,
                              "type_line": "Enchantment", "mana_cost": "{3}{R}", "cmc": 4,
                              "colors": ["R"], "power": None, "toughness": None, "layout": "normal"})
        assert k == 11
        return hosts.run("dragons", d, iterations=1500)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    assert dmg(card_pool.corpus_oracle()["Sneak Attack"]) > dmg("Scry 1.") + 2


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_breaching_dragonstorm_casts_a_free_spell_on_entry(uncapped_damage):
    """2026-11-28 (ur-dragon): Breaching Dragonstorm read as nothing. Six copies deal more damage by
    turn ten than six blank enchantments (64.1 vs 61.4); put the bug back and they match."""
    from manamap.pilot import card_pool
    from kit import hosts

    def dmg(text):
        d = hosts.host("dragons")[0]
        k = 0
        for c in d["cards"]:
            if c["name"] == "Breaching Dragonstorm":
                c["oracle_text"] = text
        for c in d["cards"]:
            tl = c.get("type_line") or ""
            if k < 5 and "Land" not in tl and "Dragon" not in tl and c["name"] not in (
                    "The Ur-Dragon", "Breaching Dragonstorm", "Panharmonicon", "Sneak Attack"):
                k += 1
                c.update({"name": f"Storm {k}", "oracle_text": text, "type_line": "Enchantment",
                          "mana_cost": "{4}{R}", "cmc": 5, "colors": ["R"], "power": None,
                          "toughness": None, "layout": "normal"})
        assert k == 5
        return hosts.run("dragons", d, iterations=1500)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    assert dmg(card_pool.corpus_oracle()["Breaching Dragonstorm"]) > dmg("Scry 1.") + 1.5


@pytest.mark.regression
@requires_tracked('ur-dragon', branch='spirit-v1', corpus=True)
def test_tiamat_fetches_dragons_to_hand_when_cast(uncapped_damage):
    """2026-11-28 (ur-dragon): Tiamat's "search your library for up to five Dragon cards ... put them
    into your hand" read as a body only. Six Tiamat-shaped 7-drops on spirit-v1 deal more damage by
    turn ten with the fetch than without (133.3 vs 51.6 at 3000 games); put the bug back and they match."""
    import copy
    from manamap.pilot import card_pool, common
    # The slots by RULE, not by name: the branch is live and its cards move (Drakuseth and Old
    # Gnawbone left it in studies 015-016, and a named list silently found four slots).
    base = common.load_deck_cards("ur-dragon", branch="spirit-v1")
    slots = sorted(c["name"] for c in base["cards"]
                   if "Creature" in (c.get("type_line") or "") and (c.get("cmc") or 0) >= 5
                   and c["name"] != "Tiamat" and not c.get("is_commander"))[:6]

    def dmg(text):
        d = copy.deepcopy(base)
        k = 0
        for c in d["cards"]:
            if c["name"] in slots:
                k += 1
                c.update({"name": f"Tiamat-shaped {k}", "oracle_text": text,
                          "type_line": "Legendary Creature — Dragon God", "mana_cost": "{2}{W}{U}{B}{R}{G}",
                          "cmc": 7, "colors": list("WUBRG"), "power": "7", "toughness": "7",
                          "layout": "normal"})
        assert k == 6
        return goldfish.run("ur-dragon", branch="spirit-v1", doc=d, iterations=1500, seed=7, quiet=True,
                            _band=False)["metrics"]["combat"]["mean_damage_by_turn"]["10"]
    assert dmg(card_pool.corpus_oracle()["Tiamat"]) > dmg("Flying") + 20


def test_a_watched_card_the_list_and_the_corpus_lack_is_absent_not_a_crash(monkeypatch):
    """2026-11-29, CI's regression job: ur-dragon watches Tiamat, which the sleeved list does not
    run, so the goldfish read it from the corpus -- and `load_pool()` is None without cards.csv.
    `"Tiamat" in None` raised in seventeen ur-dragon tests. Without the card anywhere, the watched
    figure is ABSENT (a missing key) and the run completes; put the bug back and this raises."""
    from manamap.pilot import card_pool
    monkeypatch.setattr(card_pool, "load_pool", lambda *a, **k: None)
    monkeypatch.setattr(card_pool, "corpus_oracle", lambda *a, **k: {})
    commander = dict(_c("A Commander", "Flying", 5, "Legendary Creature — Dragon", power="5",
                        toughness="5"), is_commander=True)
    doc = _doc(commander, _c("Arcane Signet", "{T}: Add one mana of any color in your "
                             "commander's color identity.", 2, "Artifact"))
    clock = goldfish.run("ur-dragon", doc=doc, iterations=50, seed=7, quiet=True, _band=False,
                         _targets_doc={"targets": [], "castable_watch": "A Card Nobody Runs"}
                         )["metrics"]["clock"]
    assert "watched_card" not in clock and "watched_castable_by_turn" not in clock


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_the_watched_card_is_castable_when_the_mana_pays_it():
    """2026-11-28, the pilot: "measure the speed/turn by which tiamat becomes castable... don't worry
    about if we have tiamat or not". `castable_watch` asks each turn whether the mana pays the named
    card, held or not. A one-mana colourless card is payable by turn one in nearly every game; a
    seven-drop five-colour card later, and more often by T8 than by T4. Put the bug back -- no check
    -- and neither is ever payable."""
    import json
    from manamap.config import DATA_DIR
    doc = json.loads((DATA_DIR / "decks" / "ur-dragon" / "goldfish_targets.json").read_text())

    def by_turn(name):
        m = goldfish.run("ur-dragon", iterations=600, seed=7, quiet=True, _band=False,
                         _targets_doc=dict(doc, castable_watch=name))["metrics"]["clock"]
        assert m["watched_card"] == name
        return m["watched_castable_by_turn"]
    sol, tiamat = by_turn("Sol Ring"), by_turn("Tiamat")
    assert sol["1"] > 0.9
    assert tiamat["4"] < tiamat["8"] and tiamat["8"] > 0.5


@pytest.mark.regression
@requires_tracked('ur-dragon', corpus=True)
def test_call_the_spirit_dragons_places_a_counter_a_colour_each_upkeep():
    """The pilot (2026-12-12): "how many +1/+1 counters are placed at upkeep?" Call's win was
    modelled and its counters were not. With Call and Dragons of the missing colours added,
    counters are placed, never more than five an upkeep, and a list without Call keeps no
    such series. PROVED RED by placing none."""
    import re as _re
    from manamap.pilot import card_pool, diagnostic as dg
    from kit import hosts
    o, P = card_pool.corpus_oracle(), card_pool.load_pool()
    d = hosts.host("dragons")[0]
    plain = hosts.run("dragons", d, iterations=50, with_results=True)["_results"]
    assert "call_counters_by_turn" not in plain[0]
    assert "call_counters_by_turn" not in (dg.dragons(plain) or {})
    cut = [c for c in d["cards"] if c["name"] in (
        "Boros Charm", "Chaos Warp", "Deflecting Swat", "Flawless Maneuver", "Crux of Fate")]
    adds = ["Call the Spirit Dragons", "Changeling Outcast", "Mirror Entity",
            "Shadrix Silverquill", "Scion of the Ur-Dragon"]
    for c, n in zip(cut, adds):
        cols = sorted(set(_re.findall(r"[WUBRG]", P[n]["mana_cost"])))
        c.update({"name": n, "oracle_text": o[n], "type_line": P[n]["type_line"],
                  "mana_cost": P[n]["mana_cost"], "cmc": P[n]["cmc"], "colors": cols,
                  "color_identity": cols, "power": P[n].get("power"),
                  "toughness": P[n].get("toughness")})
    games = hosts.run("dragons", d, iterations=1500, with_results=True)["_results"]
    out = [g for g in games if g["call_out_by_turn"][-1]]
    assert len(out) >= 50
    assert sum(g["call_counters_by_turn"][-1] for g in out) / len(out) > 2
    for g in games:
        steps = [b - a for a, b in zip([0] + g["call_counters_by_turn"], g["call_counters_by_turn"])]
        assert all(0 <= s <= 5 for s in steps)
        assert all(s == 0 for s, on in zip(steps, g["call_out_by_turn"]) if not on)
    block = dg.dragons(games)
    assert block["call_counters_by_turn"]["10"]["rate"] > block["call_counters_by_turn"]["6"]["rate"]
    assert 0 < block["call_out_by_turn"]["10"]["rate"] < 1
