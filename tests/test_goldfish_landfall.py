"""Lands and landfall, counted (2026-12-17, Glarb's profile).

The goldfish records, per game, the lands on the battlefield at the end of each turn
(`lands_by_turn`), the landfall events so far (`landfalls_by_turn`: a fetch is two) and
the most landfalls in any one turn so far (`landfall_peak_by_turn`, the big turn). A deck
may write its gate on the first and a route on the last.
"""

import random

from manamap.pilot.diagnostic import mark_declared_gate
from manamap.pilot.goldfish import build_library, simulate_once

MISTY = ("{T}, Pay 1 life, Sacrifice this land: Search your library for a Forest or Island card, "
         "put it onto the battlefield, then shuffle.")


def card(name, type_line, cmc=0, oracle="", quantity=1, is_commander=False):
    return {"name": name, "type_line": type_line, "cmc": cmc, "oracle_text": oracle,
            "quantity": quantity, "is_commander": is_commander}


def deck(lands, extra=()):
    return {"cards": [
        card("Frog", "Legendary Creature — Frog", cmc=3, is_commander=True),
        *lands,
        card("Bear", "Creature — Bear", cmc=2, quantity=99 - sum(c["quantity"] for c in lands)
             - sum(c["quantity"] for c in extra)),
        *extra,
    ]}


def games(doc, n=200, max_turn=8):
    library, commanders = build_library(doc)
    rng = random.Random(3)
    return [simulate_once(rng, library, int(commanders[0]["cmc"]), [], max_turn) for _ in range(n)]


def test_a_land_played_is_a_landfall_and_a_fetch_is_two():
    basics = games(deck([card("Forest", "Basic Land — Forest", quantity=40)]))
    fetches = games(deck([card("Misty Rainforest", "Land", oracle=MISTY, quantity=40)]))
    checked = 0
    for g in basics:
        assert g["landfalls_by_turn"] == g["lands_by_turn"]
        checked += 1
    for g in fetches:
        assert g["landfalls_by_turn"] == [2 * n for n in g["lands_by_turn"]]
        checked += 1
    assert checked == 400
    # Lands only ever pile up in this deck, one a turn at most.
    assert all(b - a in (0, 1) for g in basics for a, b in zip([0] + g["lands_by_turn"], g["lands_by_turn"]))


def test_an_extra_land_drop_makes_a_bigger_turn():
    forest = card("Forest", "Basic Land — Forest", quantity=45)
    plain = games(deck([forest]))
    explore = games(deck([forest], [card("Azusa", "Creature — Human Monk", cmc=1, quantity=10,
                                         oracle="You may play two additional lands on each of your turns.")]))
    assert max(g["landfall_peak_by_turn"][-1] for g in plain) == 1
    assert sum(g["landfall_peak_by_turn"][-1] >= 2 for g in explore) > len(explore) // 2
    for g in explore:   # the peak is a running maximum of each turn's own count
        per_turn = [b - a for a, b in zip([0] + g["landfalls_by_turn"], g["landfalls_by_turn"])]
        assert g["landfall_peak_by_turn"] == [max(per_turn[:i + 1]) for i in range(len(per_turn))]


def test_a_gate_on_lands_by_turn_is_answered():
    rows = games(deck([card("Forest", "Basic Land — Forest", quantity=40)]))
    mark_declared_gate(rows, {"all": [{"series": "lands_by_turn", "turn": 4, "min": 5}]}, [])
    assert all(r["gate_declared"] == 0 for r in rows)     # one land a turn never reaches five by T4
    mark_declared_gate(rows, {"all": [{"series": "lands_by_turn", "turn": 4, "min": 3}]}, [])
    assert {r["gate_declared"] for r in rows} == {0, 1}


# ── PLAY FROM THE TOP (2026-12-17, slice 2) ──

COURSER = "Play with the top card of your library revealed. You may play lands from the top of your library."
GLARB = ("Deathtouch\nYou may look at the top card of your library any time.\nYou may play lands and cast "
         "spells with mana value 4 or greater from the top of your library.\n{T}: Surveil 2.")
CASE = ("You may play an additional land on each of your turns.\nTo solve — You control seven or more "
        "lands. (If unsolved, solve at the beginning of your end step.)\nSolved — You may look at the top "
        "card of your library any time, and you may play lands and cast creature and enchantment spells "
        "from the top of your library.")
RANGERS = ("First strike\nYou may look at the top card of your library any time.\nAs long as an opponent "
           "controls more lands than you, you may play lands from the top of your library.")


def test_what_may_be_played_off_the_top_is_read_from_the_card():
    from manamap.pilot.goldfish_profiles import top_play_profile
    assert top_play_profile(COURSER) == {"cast": None, "solve_lands": None}
    assert top_play_profile(GLARB) == {"cast": {"min_mv": 4}, "solve_lands": None}
    assert top_play_profile(CASE) == {"cast": {"types": ["Creature", "Enchantment"]}, "solve_lands": 7}
    assert top_play_profile(RANGERS) is None          # a condition the model does not track
    assert top_play_profile("Draw a card.") is None


def test_a_land_off_the_top_puts_more_lands_down():
    forest = card("Forest", "Basic Land — Forest", quantity=33)
    blank = games(deck([forest], [card("Centaur", "Creature — Centaur", cmc=1, quantity=12)]))
    top = games(deck([forest], [card("Centaur", "Creature — Centaur", cmc=1, quantity=12, oracle=COURSER)]))
    mean = lambda gs: sum(g["lands_by_turn"][7] for g in gs) / len(gs)
    assert all(g["lands_from_top"] == 0 for g in blank)
    assert sum(g["lands_from_top"] > 0 for g in top) > len(top) // 2
    assert mean(top) > mean(blank) + 0.3, (mean(top), mean(blank))


def test_the_commander_casts_a_four_drop_off_the_top():
    from manamap.pilot.goldfish_profiles import top_play_profile
    doc = deck([card("Forest", "Basic Land — Forest", quantity=38)],
               [card("Wurm", "Creature — Wurm", cmc=4, quantity=30)])
    library, commanders = build_library(doc)

    def run(tp):
        rng = random.Random(5)
        return [simulate_once(rng, library, 3, [], 8, commander_top_play=tp) for _ in range(200)]
    off, on = run(None), run(top_play_profile(GLARB))
    assert all(g["casts_from_top"] == 0 and g["lands_from_top"] == 0 for g in off)
    assert sum(g["casts_from_top"] > 0 for g in on) > len(on) // 2
    assert sum(g["lands_from_top"] > 0 for g in on) > len(on) // 2
    # Cards the library gave are counted as cards gained.
    gained = lambda gs: sum(g["cards_gained_by_turn"][-1] for g in gs)
    assert gained(on) > gained(off)


# ── THE LANDS IN THE GRAVEYARD (2026-12-17, slice 3, `model_lands`) ──

CRUCIBLE = "You may play lands from your graveyard."
LOAM = ("Return up to three target land cards from your graveyard to your hand.\nDredge 3")


def lands_games(doc, n=200, max_turn=8, **kw):
    library, commanders = build_library(doc)
    rng = random.Random(11)
    return [simulate_once(rng, library, int(commanders[0]["cmc"]), [], max_turn, **kw) for _ in range(n)]


def fetch_deck(extra):
    return deck([card("Misty Rainforest", "Land", oracle=MISTY, quantity=36)], extra)


def test_what_the_graveyard_gives_back_is_read_from_the_card():
    from manamap.pilot.goldfish_profiles import engine_profile, land_yard_profile
    assert land_yard_profile(CRUCIBLE) == {"play": True, "regrowth": 0, "tap_surveil": 0}
    assert land_yard_profile(GLARB)["tap_surveil"] == 2
    assert land_yard_profile("During your turn, you may play lands from your graveyard.")["play"] is False
    assert land_yard_profile("{2}, {T}: Surveil 1.")["tap_surveil"] == 0      # not a bare tap
    assert engine_profile({"oracle_text": LOAM, "type_line": "Sorcery"})["land_yard"]["regrowth"] == 3
    walker = engine_profile({"oracle_text": LOAM, "type_line": "Legendary Planeswalker — Wrenn"})
    assert walker["land_yard"]["regrowth"] == 0        # the regrowth step casts spells only


def test_a_fetch_comes_back_from_the_graveyard_only_on_the_declaration():
    doc = fetch_deck([card("Crucible", "Artifact", cmc=1, oracle=CRUCIBLE, quantity=10)])
    off, on = lands_games(doc), lands_games(doc, model_lands=True)
    assert all(g["lands_from_yard"] == 0 and g["lands_to_yard"] == 0 for g in off)
    assert sum(g["lands_from_yard"] > 0 for g in on) > len(on) // 2
    landfalls = lambda gs: sum(g["landfalls_by_turn"][-1] for g in gs) / len(gs)
    assert landfalls(on) > landfalls(off) + 0.5, (landfalls(on), landfalls(off))


def test_graveyard_exile_takes_the_lands_back_out():
    doc = fetch_deck([card("Crucible", "Artifact", cmc=1, oracle=CRUCIBLE, quantity=10)])
    calm = lands_games(doc, model_lands=True)
    hit = lands_games(doc, model_lands=True, stress=({"kind": "graveyard_exile", "turn": 4},))
    total = lambda gs: sum(g["lands_from_yard"] for g in gs)
    assert total(hit) < total(calm), (total(hit), total(calm))


def test_the_commanders_surveil_bins_a_land_it_can_replay():
    doc = deck([card("Forest", "Basic Land — Forest", quantity=36)],
               [card("Crucible", "Artifact", cmc=1, oracle=CRUCIBLE, quantity=10)])
    plain = lands_games(doc, model_lands=True)
    surveil = lands_games(doc, model_lands=True, commander_tap_surveil=2)
    assert all(g["lands_to_yard"] == 0 for g in plain)      # basics never reach the yard alone
    assert sum(g["lands_from_yard"] > 0 for g in surveil) > len(surveil) // 2


def test_life_from_the_loam_returns_lands_to_hand():
    blank = fetch_deck([card("Loam", "Sorcery", cmc=2, oracle="", quantity=12)])
    loam = fetch_deck([card("Loam", "Sorcery", cmc=2, oracle=LOAM, quantity=12)])
    gained = lambda gs: sum(g["cards_gained_by_turn"][-1] for g in gs)
    b, l = lands_games(blank, model_lands=True), lands_games(loam, model_lands=True)
    assert gained(l) > gained(b), (gained(l), gained(b))


def test_an_extra_land_drop_enchantment_is_cast_on_a_deck_with_no_channels():
    """The engine-permanent loop ran only under six channels, so on a deck with none of them
    Exploration sat in hand all game even though the casting predicate named it."""
    forest = card("Forest", "Basic Land — Forest", quantity=45)
    explore = games(deck([forest], [card("Exploration", "Enchantment", cmc=1, quantity=10,
                                         oracle="You may play an additional land on each of your turns.")]))
    assert sum(g["landfall_peak_by_turn"][-1] >= 2 for g in explore) > len(explore) // 2


# ── THE LANDFALL PAYOFFS (2026-12-17, slice 4, `model_lands`) ──

BALOTHS = "Trample\nLandfall — Whenever a land you control enters, create a 4/4 green Beast creature token."
OB = ("Landfall — Whenever a land you control enters, you may have target player lose 3 life. If you do, "
      "put three +1/+1 counters on Ob Nixilis.")
GREENWARDEN = ("Reach\nYou may play lands from your graveyard.\nIf a land entering causes a triggered ability "
               "of a permanent you control to trigger, that ability triggers an additional time.")
FIELD = ("This land enters tapped.\n{T}: Add {C}.\nWhenever this land or another land you control enters, if you "
         "control seven or more lands with different names, create a 2/2 black Zombie creature token.")
AVENGER = ("When this creature enters, create a 0/1 green Plant creature token for each land you control.\n"
           "Landfall — Whenever a land you control enters, you may put a +1/+1 counter on each Plant "
           "creature you control.")


def test_what_a_land_event_is_worth_is_read_from_the_card():
    from manamap.pilot.goldfish_profiles import landfall_profile
    b = landfall_profile(BALOTHS)["triggers"][0]
    assert b["on"] == "landfall" and b["token"] == {"n": 1, "power": 4, "toughness": 4, "type": "Beast"}
    o = landfall_profile(OB)["triggers"][0]
    assert (o["drain"], o["self_counters"]) == (3, 3)
    assert landfall_profile(GREENWARDEN)["doubler"] is True
    assert landfall_profile(FIELD)["triggers"][0]["names"] == 7
    a = landfall_profile(AVENGER)
    assert a["etb_per_land"]["type"] == "Plant" and a["triggers"][0]["pump"] == "Plant"
    assert landfall_profile("Whenever a land enters under an opponent's control, draw a card.") is None


def payoff_deck(oracle, type_line="Creature — Beast", cmc=2, n=40, lands=None):
    return deck(lands or [card("Forest", "Basic Land — Forest", quantity=40)],
                [card("Payoff", type_line, cmc=cmc, quantity=n, oracle=oracle)])


def test_a_landfall_token_is_made_per_land_not_once_on_arrival():
    doc = payoff_deck(BALOTHS)
    off, on = lands_games(doc), lands_games(doc, model_lands=True)
    bodies = lambda gs, t: sum(g["bodies_by_turn"][t - 1] for g in gs) / len(gs)
    assert bodies(on, 8) > bodies(off, 8) + 2, (bodies(on, 8), bodies(off, 8))
    assert all(g["landfall_paid"]["tokens"] == 0 for g in off)
    # The arrival token is struck: in a game whose Baloths never saw a land, the bodies are the
    # Baloths themselves, one each (the old reading made two).
    quiet = [g for g in on if g["landfall_paid"]["tokens"] == 0]
    loud = [g for g in off if g["bodies_by_turn"][-1]]
    assert quiet and loud
    assert max(g["bodies_by_turn"][-1] for g in quiet) < max(g["bodies_by_turn"][-1] for g in loud)


def test_ob_nixilis_drains_per_land_only_on_the_declaration():
    doc = payoff_deck(OB, "Legendary Creature — Demon", cmc=3)
    off, on = lands_games(doc), lands_games(doc, model_lands=True)
    dmg = lambda gs: sum(sum(g["event_damage_by_turn"]) for g in gs) / len(gs)
    assert dmg(off) == 0
    assert dmg(on) > 6, dmg(on)


def test_ancient_greenwarden_doubles_the_landfall_triggers():
    roil = payoff_deck("Landfall — Whenever a land you control enters, create a 2/2 green Elemental creature token.",
                       "Enchantment", cmc=1, n=10)
    both = deck([card("Forest", "Basic Land — Forest", quantity=40)],
                [card("Payoff", "Enchantment", cmc=1, quantity=10,
                      oracle="Landfall — Whenever a land you control enters, create a 2/2 green Elemental creature token."),
                 card("Warden", "Creature — Elemental", cmc=1, quantity=10, oracle=GREENWARDEN)])
    alone = deck([card("Forest", "Basic Land — Forest", quantity=40)],
                 [card("Payoff", "Enchantment", cmc=1, quantity=10,
                       oracle="Landfall — Whenever a land you control enters, create a 2/2 green Elemental creature token."),
                  card("Warden", "Creature — Elemental", cmc=1, quantity=10, oracle="Reach")])
    tok = lambda gs: sum(g["landfall_paid"]["tokens"] for g in gs)
    d, a = tok(lands_games(both, model_lands=True)), tok(lands_games(alone, model_lands=True))
    assert d > 1.4 * a, (d, a)
    assert tok(lands_games(roil, model_lands=True)) > 0


def test_field_of_the_dead_waits_for_seven_land_names():
    field = card("Field", "Land", oracle=FIELD, quantity=1)
    same = deck([card("Forest", "Basic Land — Forest", quantity=39), field])
    named = deck([card(f"Land {i}", "Land", oracle="{T}: Add {G}.", quantity=1) for i in range(39)] + [field])
    tok = lambda gs: sum(g["landfall_paid"]["tokens"] for g in gs)
    assert tok(lands_games(same, model_lands=True)) == 0
    assert tok(lands_games(named, model_lands=True)) > 0


def test_avengers_plants_count_the_lands_and_grow_on_each_one():
    doc = payoff_deck(AVENGER, "Creature — Elemental", cmc=3)
    on = lands_games(doc, model_lands=True, model_combat=True)
    blank = lands_games(payoff_deck("", "Creature — Elemental", cmc=3), model_lands=True, model_combat=True)
    power = lambda gs: sum(g["board_power_by_turn"][7] for g in gs) / len(gs)
    assert sum(g["landfall_paid"]["tokens"] for g in on) > 3 * len(on)
    assert power(on) > power(blank) + 3, (power(on), power(blank))


def test_a_landfall_maker_makes_no_token_on_arrival():
    """Zendikar's Roil was read as one 2/2 the moment it was cast. Under the declaration, a deck of
    lands and Roils has exactly as many bodies as landfall tokens: none come from the cast."""
    roil = "Landfall — Whenever a land you control enters, create a 2/2 green Elemental creature token."
    doc = deck([card("Forest", "Basic Land — Forest", quantity=40)],
               [card("Roil", "Enchantment", cmc=1, quantity=59, oracle=roil)])
    gs = lands_games(doc, model_lands=True)
    assert sum(g["landfall_paid"]["tokens"] for g in gs) > len(gs)
    assert all(g["bodies_by_turn"][-1] == g["landfall_paid"]["tokens"] for g in gs)


# ── THE BIG TURN: LANDS BACK FROM THE GRAVEYARD (2026-12-17, slice 5, `model_lands`) ──

RECLAMATION = "Return all land cards from your graveyard to the battlefield tapped."
LUMRA = ("Reach, vigilance\nLumra's power and toughness are each equal to the number of lands you control.\n"
         "When Lumra enters, mill four cards. Then return all land cards from your graveyard to the battlefield tapped.")
ANALYST = ("When this creature enters, mill three cards.\n{3}{G}, Sacrifice this creature: Return all land cards "
           "from your graveyard to the battlefield tapped.")


def test_how_lands_come_back_is_read_from_the_card():
    from manamap.pilot.goldfish_profiles import land_return_profile
    assert land_return_profile(RECLAMATION, "Sorcery") == {"when": "cast", "all": True, "mill_first": 0, "sac_cost": None}
    assert land_return_profile(LUMRA, "Legendary Creature — Elemental Bear")["mill_first"] == 4
    a = land_return_profile(ANALYST, "Creature — Elf Detective")
    assert a["when"] == "sac" and a["sac_cost"]["generic"] == 3 and a["sac_cost"]["pips"] == ["G"]
    assert land_return_profile("Whenever this creature attacks, return target land card from your graveyard to "
                               "the battlefield.", "Creature") is None


def big_turn_deck(oracle, type_line, cmc):
    return deck([card("Misty Rainforest", "Land", oracle=MISTY, quantity=36)],
                [card("Crucible", "Artifact", cmc=1, oracle=CRUCIBLE, quantity=4),
                 card("Return", type_line, cmc=cmc, quantity=8, oracle=oracle)])


def test_a_mass_return_makes_the_big_turn():
    peak = lambda gs: sum(g["landfall_peak_by_turn"][-1] for g in gs) / len(gs)
    blank = lands_games(big_turn_deck("", "Sorcery", 4), model_lands=True)
    for oracle, tl, cmc in ((RECLAMATION, "Sorcery", 4), (LUMRA, "Legendary Creature — Elemental Bear", 6),
                            (ANALYST, "Creature — Elf Detective", 2)):
        gs = lands_games(big_turn_deck(oracle, tl, cmc), model_lands=True)
        assert sum(g["lands_returned"] for g in gs) > len(gs) // 2, oracle[:30]
        assert peak(gs) > peak(blank) + 0.5, (oracle[:30], peak(gs), peak(blank))
    assert all(g["lands_returned"] == 0 for g in lands_games(big_turn_deck(RECLAMATION, "Sorcery", 4)))


def test_a_returned_fetch_cracks_again():
    """Every land in this deck is a fetch, so every land that enters -- played, replayed or returned
    -- is two landfalls: it, then what it finds. A returned fetch counted once breaks the ratio."""
    gs = lands_games(big_turn_deck(RECLAMATION, "Sorcery", 4), model_lands=True)
    assert sum(g["lands_returned"] for g in gs) > len(gs) // 2
    assert all(g["landfalls_by_turn"][-1] == 2 * g["lands_by_turn"][-1] for g in gs)


SPIRAL = "Draw a card. You may put a land card from your hand onto the battlefield."
CANTRIP = "Draw a card."


def test_a_land_from_hand_spell_puts_a_second_land_down_this_turn():
    """Growth Spiral read as a cantrip and nothing else (2026-12-18, Glarb, R&D Q104): its land
    from hand is one more land this turn. PROVED RED by returning None for the new shape in
    `land_ramp` (the two lists read the same) and by dropping the put in `goldfish_turn`."""
    forest = card("Forest", "Basic Land — Forest", quantity=40)
    spiral = games(deck([forest], [card("Growth Spiral", "Instant", cmc=2, oracle=SPIRAL, quantity=12)]))
    cantrip = games(deck([forest], [card("Opt", "Instant", cmc=2, oracle=CANTRIP, quantity=12)]))
    on_t4 = lambda gs: sum(g["lands_by_turn"][3] for g in gs) / len(gs)
    assert on_t4(spiral) > on_t4(cantrip) + 0.3, (on_t4(spiral), on_t4(cantrip))
    assert max(g["landfall_peak_by_turn"][-1] for g in cantrip) == 1
    assert sum(g["landfall_peak_by_turn"][-1] >= 2 for g in spiral) > len(spiral) // 3


def test_which_spells_put_a_land_from_hand_is_read_from_the_card():
    from manamap.pilot.goldfish_profiles import land_ramp
    spell = lambda text, tl="Sorcery": land_ramp({"type_line": tl, "oracle_text": text})
    assert spell(SPIRAL, "Instant")["from_hand"] == 1
    assert spell("You may play an additional land this turn. Draw a card.")["from_hand"] == 1
    assert spell("You may play up to three additional lands this turn.")["from_hand"] == 3
    # a target the goldfish cannot give, a mode, an adventure: not read
    assert spell("Destroy target artifact or enchantment. You may put a land card from your hand "
                 "onto the battlefield.") is None
    assert spell("Choose two — • Draw a card. • You may put a land card from your hand onto the "
                 "battlefield.") is None
    assert spell("Reach // You may play an additional land this turn.",
                 "Creature — Plant Beast // Sorcery — Adventure") is None


def test_a_land_from_hand_spell_still_draws_its_cards():
    """Cast at the ramp step it skipped the draw-spell site, and Urban Evolution drew nothing
    (2026-12-18, caught on Glarb's baseline). PROVED RED by dropping `_resolve_draw` there."""
    from manamap.pilot.goldfish import build_library, simulate_once
    forest = card("Forest", "Basic Land — Forest", quantity=40)

    def run(oracle):
        lib, _ = build_library(deck([forest], [card("Evolution", "Sorcery", cmc=5, oracle=oracle,
                                                    quantity=12)]))
        rng = random.Random(3)
        return [simulate_once(rng, lib, 3, [], 8, model_draw=True) for _ in range(300)]

    gained = lambda gs: sum(g["cards_gained_by_turn"][-1] for g in gs) / len(gs)
    both = run("Draw three cards. You may play an additional land this turn.")
    draw_only = run("Draw three cards.")
    assert gained(both) > gained(draw_only) - 0.3, (gained(both), gained(draw_only))
    assert sum(g["lands_by_turn"][5] for g in both) > sum(g["lands_by_turn"][5] for g in draw_only)
