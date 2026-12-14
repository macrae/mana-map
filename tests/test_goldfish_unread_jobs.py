"""The jobs the 2026-12-13 goldfish reads named as unread (model release 2026-12-13).

Heliod's symmetric draw permanents were "seen" by model-coverage and drew nothing: Howling
Mine's "if this artifact is untapped" read as a condition, The Second Doctor's "each player
may draw" as a choice, Loran's "You and target opponent each draw" as no draw at all, and
Folio of Fancies' {X}{X} as an unpriceable cost.
"""

import random

from manamap.pilot import goldfish, goldfish_profiles

HOWLING = ("At the beginning of each player's draw step, if this artifact is untapped, that "
           "player draws an additional card.")
DOCTOR = ("Players have no maximum hand size.\nHow Civil of You — At the beginning of your end "
          "step, each player may draw a card. Each opponent who does can't attack you or "
          "permanents you control during their next turn.")
LORAN = ("Vigilance\nWhen Loran enters, destroy up to one target artifact or enchantment.\n"
         "{T}: You and target opponent each draw a card.")
FOLIO = ("Players have no maximum hand size.\n{X}{X}, {T}: Each player draws X cards.\n"
         "{2}{U}, {T}: Each opponent mills cards equal to the number of cards in their hand.")
#: Bruce Banner's draw, with Folio's first line so a hand of lands is not full (the channel
#: never draws into a full hand without a payoff).
BANNER = "Players have no maximum hand size.\n{X}{X}, {T}: Draw X cards. Activate only as a sorcery."


def _card(name, text, cmc, type_line, quantity=1, **kw):
    return {"name": name, "quantity": quantity, "oracle_text": text, "cmc": float(cmc),
            "type_line": type_line, "mana_cost": "{%d}" % cmc, "keywords": [], "colors": [],
            "color_identity": [], "power": None, "toughness": None,
            "is_commander": False, "layout": "normal", **kw}


def test_the_symmetric_draw_permanents_are_read_as_draws_for_every_player():
    """PROVED RED by putting back the refusals: each of the four reads as no draw."""
    mine = goldfish.draw_profile(_card("Howling Mine", HOWLING, 2, "Artifact"))
    assert (mine["recurring_draw"], mine["recurring_each_player_draw"]) == (1, 1)
    doctor = goldfish.draw_profile(_card("The Second Doctor", DOCTOR, 4, "Legendary Creature — Time Lord Doctor"))
    assert (doctor["recurring_draw"], doctor["recurring_each_player_draw"]) == (1, 1)
    loran = goldfish.draw_profile(_card("Loran", LORAN, 3, "Legendary Creature — Human Artificer"))
    assert (loran["activated_draw"], loran["activated_draw_players"], loran["activated_draw_taps"]) \
        == (1, "two", True)
    folio = goldfish.draw_profile(_card("Folio of Fancies", FOLIO, 2, "Artifact — Book"))
    assert (folio["activated_draw_x"], folio["activated_draw_players"]) == (2, "each")
    assert not folio["unmodelled"]
    # an {X} that is not the draw stays refused, and a "may" that is not every player's too
    assert goldfish.draw_profile(_card("Q", "{X}, {T}: Draw a card.", 2, "Artifact"))["unmodelled"]
    assert not goldfish.draw_profile(_card("R", "At the beginning of your upkeep, you may draw a card.",
                                           2, "Enchantment"))["recurring_draw"]


def _games(card, iterations=200):
    library, _ = goldfish.build_library({"cards": [
        card, _card("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=98)]})
    rng = random.Random(5)
    return [goldfish.simulate_once(rng, library, 99, [], 10, model_draw=True, model_discard=True)
            for _ in range(iterations)]


def test_a_howling_mine_on_the_battlefield_draws_every_turn():
    """PROVED RED by reading 'if this artifact is untapped' as a condition again."""
    games = _games(_card("Howling Mine", HOWLING, 2, "Artifact"))
    drew = [g for g in games if g["drawn_extra_by_turn"][9] > 0]
    assert len(drew) >= 20
    assert all(b - a in (0, 1) for g in drew
               for a, b in zip(g["drawn_extra_by_turn"], g["drawn_extra_by_turn"][1:]))


def test_an_x_draw_buys_the_largest_x_the_turn_left():
    """{X}{X}: X is half the untapped mana, never below two. PROVED RED by drawing the
    fixed one the profile carries instead of X."""
    # a noncreature, so the tap is not weighed against an attack (`_tap_for_loot`)
    games = _games(_card("Tome", BANNER, 3, "Artifact"))
    jumps = [b - a for g in games for a, b in zip(g["drawn_extra_by_turn"], g["drawn_extra_by_turn"][1:])
             if b > a]
    assert len(jumps) >= 20 and min(jumps) >= 2 and max(jumps) >= 3


SUPPLIER = "When this creature enters or dies, mill three cards."
WAYFINDER = ("When this creature enters, reveal the top four cards of your library. You may put "
             "a land card from among them into your hand. Put the rest into your graveyard.")
GRANT = 'Equipped creature gets +1/+1 and has "Whenever this creature attacks, surveil 2."'


def test_the_self_mill_shapes_are_read_and_another_subject_is_not():
    """PROVED RED by deleting the subject check: Liliana's "another creature" reads as hers."""
    sup = goldfish_profiles.mill_profile(_card("Stitcher's Supplier", SUPPLIER, 1, "Creature — Zombie"))
    assert sorted(m["when"] for m in sup) == ["dies", "etb"] and {m["n"] for m in sup} == {3}
    way = goldfish_profiles.mill_profile(_card("Satyr Wayfinder", WAYFINDER, 4, "Creature — Satyr"))
    assert way == [{"when": "etb", "n": 4, "surveil": False, "keep": "land"}]
    assert goldfish_profiles.mill_profile(_card("L", "Whenever another creature you control enters, mill "
                                       "two cards.", 4, "Legendary Planeswalker — Liliana")) == []
    assert goldfish_profiles.mill_profile(_card("Candlestick", GRANT, 1, "Artifact — Equipment")) == []
    assert goldfish_profiles.mill_profile(_card("Stifle", "Mill three cards.", 1, "Sorcery")) == []


def _yard(recursion, iterations=150):
    library, _ = goldfish.build_library({"cards": [
        _card("Stitcher's Supplier", SUPPLIER, 1, "Creature — Zombie", quantity=10,
              power="1", toughness="1"),
        _card("Bear", "", 2, "Creature — Bear", quantity=30, power="2", toughness="2"),
        _card("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=59)]})
    rng = random.Random(9)
    return [goldfish.simulate_once(rng, library, 99, [], 10, model_combat=True,
                                   commander_recursion=recursion)
            for _ in range(iterations)]


def test_a_self_mill_fills_the_graveyard_where_the_graveyard_is_read():
    """Under the recursion declaration the milled creature cards are in the yard by turn 3;
    the bear fixture has no other way there. PROVED RED by returning early from the mill."""
    on = _yard({"sacrifice": "one_fodder_per_turn"})
    assert sum(g["self_milled"] for g in on) >= 150
    assert sum(g["yard_creatures_by_turn"][2] for g in on) / len(on) > 0.5
    off = _yard(None)
    assert "self_milled" not in off[0]


GHAST = ("This creature can't block.\nLandfall — Whenever a land you control enters, you may "
         "return this card from your graveyard to the battlefield.")
OATH = ("This creature enters tapped.\nYou may cast this card from your graveyard if you "
        "gained life this turn.")


def _wiped(text, iterations=120):
    library, _ = goldfish.build_library({"cards": [
        _card("Ghast", text, 2, "Creature — Vampire Spirit", quantity=30, power="2",
              toughness="1"),
        _card("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=69)]})
    rng = random.Random(11)
    return [goldfish.simulate_once(rng, library, 99, [], 10, model_combat=True,
                                   stress=[{"kind": "wipe", "turn": 5}])
            for _ in range(iterations)]


def test_a_wiped_bloodghast_comes_back_on_a_land_drop():
    """Not Meren's deck, so no graveyard is read, and Bloodghast still returns. PROVED RED by
    leaving the wiped card out of the returners."""
    back = _wiped(GHAST)
    assert sum(1 for g in back if g["stress_returned"]) >= len(back) // 2
    assert not any(g["stress_returned"] for g in _wiped("This creature can't block."))


def test_oathsworn_is_read_and_waits_for_a_gain():
    """No life is gained in this fixture, so it never comes back."""
    prof = goldfish_profiles.recurring_body_profile(_card("Oathsworn Vampire", OATH, 2,
                                                          "Creature — Vampire Knight"))
    assert prof["cast_if_gained"] and not prof["return_landfall"]
    assert not any(g["stress_returned"] for g in _wiped(OATH))


OZOX = ('Ozox can\'t block.\nWhen Ozox dies, create Jumblebones, a legendary 2/1 black Skeleton '
        'creature token with "Jumblebones can\'t block" and "When Jumblebones leaves the '
        'battlefield, return target card named Ozox, the Clattering King from your graveyard to '
        'your hand."')


def _two_wipes(text, iterations=150):
    library, _ = goldfish.build_library({"cards": [
        _card("Ozox, the Clattering King", text, 3, "Legendary Creature — Skeleton",
              quantity=30, power="3", toughness="2"),
        _card("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=69)]})
    rng = random.Random(13)
    return [goldfish.simulate_once(rng, library, 99, [], 10, model_combat=True,
                                   commander_recursion={"sacrifice": "one_fodder_per_turn"},
                                   stress=[{"kind": "wipe", "turn": 5}, {"kind": "wipe", "turn": 7}])
            for _ in range(iterations)]


def test_jumblebones_brings_ozox_back_to_hand():
    """Ozox's named token is read, and when it dies the Ozox in the graveyard goes to hand.
    PROVED RED by leaving the return out of `_body_died`: the yard keeps every Ozox."""
    prof = goldfish_profiles.self_death_tokens_profile(
        _card("Ozox, the Clattering King", OZOX, 3, "Legendary Creature — Skeleton"))
    assert (prof["named"], prof["type"], prof["returns_self"]) == ("Jumblebones", "Skeleton", True)
    back = _two_wipes(OZOX)
    stay = _two_wipes(OZOX.split(" and \"When Jumblebones")[0] + '."')
    yard = lambda games: sum(g["yard_creatures_by_turn"][6] for g in games)
    assert yard(back) < yard(stay), (yard(back), yard(stay))


HULK = ("When this creature dies, search your library for any number of creature cards with total "
        "mana value 6 or less, put them onto the battlefield, then shuffle.")


def _hulk_games(text, iterations=150):
    library, _ = goldfish.build_library({"cards": [
        _card("Protean Hulk", text, 7, "Creature — Beast", quantity=12, power="6", toughness="6"),
        _card("Grizzly Bears", "", 2, "Creature — Bear", quantity=20, power="2", toughness="2"),
        _card("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=67)]})
    rng = random.Random(21)
    return [goldfish.simulate_once(rng, library, 99, [], 10, model_combat=True,
                                   stress=[{"kind": "wipe", "turn": 8}])
            for _ in range(iterations)]


def test_protean_hulks_death_puts_creatures_onto_the_battlefield():
    """Hulk's death fetches creatures with total mana value 6 or less (three 2-drops here) onto
    the battlefield, so the board after a wipe that kills it is bigger than the same wipe on a
    text-less 6/6. PROVED RED by returning None from `death_tutor_profile`."""
    assert goldfish_profiles.death_tutor_profile({"oracle_text": HULK}) == {"total_mv": 6}
    fetch = _hulk_games(HULK)
    blank = _hulk_games("")
    after = lambda games: sum(g["bodies_by_turn"][8] for g in games)
    assert after(fetch) > after(blank), (after(fetch), after(blank))


def _meren_outlet_games(text):
    library, _ = goldfish.build_library({"cards": [
        _card("Protean Hulk", text, 4, "Creature — Beast", quantity=10, power="6", toughness="6"),
        _card("Grizzly Bears", "", 2, "Creature — Bear", quantity=20, power="2", toughness="2"),
        _card("Ashnod's Altar", "Sacrifice a creature: Add {C}{C}.", 2, "Artifact", quantity=6),
        _card("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=63)]})
    rng = random.Random(5)
    return [goldfish.simulate_once(rng, library, 2, [], 10, model_combat=True, model_sacrifice=True,
                                   commander_recursion={"sacrifice": "one_fodder_per_turn"})
            for _ in range(200)]


def test_merens_outlet_fires_the_death_trigger_of_what_it_sacrifices():
    """Meren's own sacrifice sent fodder to the graveyard without the death handler, so Hulk's
    fetch (and Ozox's Jumblebones) fired only under a wipe. Same games, same sacrifices: the
    Hulk's death now leaves a bigger board. PROVED RED by dropping the `_body_died(_sac_e)` call
    in the outlet: the two boards are equal."""
    fetch, blank = _meren_outlet_games(HULK), _meren_outlet_games("")
    sacs = lambda games: sum(g["sacrifices_by_turn"][7] for g in games)
    assert sacs(fetch) == sacs(blank) > 0
    board = lambda games: sum(g["bodies_by_turn"][8] for g in games)
    assert board(fetch) > board(blank), (board(fetch), board(blank))


ROLLICK = "If you control a commander, you may cast this spell without paying its mana cost.\nExile target creature."


def _blocked_games(text, type_line="Instant"):
    library, _ = goldfish.build_library({"cards": [
        _card("Removal", text, 4, type_line, quantity=15, power="2", toughness="2"),
        _card("Hill Giant", "", 4, "Creature — Giant", quantity=20, power="3", toughness="3"),
        _card("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=64)]})
    rng = random.Random(9)
    return [goldfish.simulate_once(rng, library, 2, [], 10, model_combat=True,
                                   stress=[{"kind": "blockers", "turn": 5}])
            for _ in range(200)]


def test_removal_clears_the_chump_in_the_blocker_stress():
    """The goldfish has no opponent, so removal read as nothing. Under the blocker stress each
    removal clears one chump: a free spell at combat (Deadly Rollick with the commander out), or a
    creature whose entry removes one. PROVED RED by returning None from `removal_profile`."""
    assert goldfish_profiles.removal_profile({"oracle_text": ROLLICK, "type_line": "Instant"}) == "spell"
    assert goldfish_profiles.removal_profile(
        {"oracle_text": "When this creature enters, exile up to one target creature card from a "
                        "graveyard.", "type_line": "Creature — Zombie"}) is None
    gearhulk = ("When this creature enters, you may destroy another target creature.", "Creature — Construct")
    for text, tl in ((ROLLICK, "Instant"), gearhulk):
        rm, blank = _blocked_games(text, tl), _blocked_games("", tl)
        assert sum(g["stress_blockers_removed"] for g in rm) > 0
        assert sum(g["stress_blocks"] for g in rm) < sum(g["stress_blocks"] for g in blank)
        assert (sum(g["damage_by_turn"][9] for g in rm) > sum(g["damage_by_turn"][9] for g in blank))


def test_a_draw_that_puts_itself_back_on_top_is_not_a_free_card():
    """Sensei's Divining Top (2026-12-14): the next draw is the Top itself, so the activated
    draw is card-neutral and refused with its reason. PROVED RED by deleting the refusal
    (it priced a card every turn: about one extra card by T8 on Heliod)."""
    from manamap.pilot.goldfish_profiles import activated_draw
    top = ("{1}: Look at the top three cards of your library, then put them back in any order.\n"
           "{T}: Draw a card, then put this artifact on top of its owner's library.")
    assert activated_draw(top)[2] == "puts itself back on top (card-neutral)"
    assert activated_draw("{2}, {T}, Sacrifice this artifact: Draw a card.")[2] is None
