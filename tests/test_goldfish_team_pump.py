"""The X team pumps and the trample a cast grants (2026-12-17, Glarb's Q093: "a single
multiplicative finisher keeps the kill under the one-chump-a-turn blocker stress better than
the plain army does"). Until then Craterhoof, Overwhelming Stampede and Pathbreaker Ibex were
read under Meren's declaration only, and a chump stopped an attacker whatever trample a card
had granted it: the one thing an overrun is for."""

import random

from manamap.pilot.goldfish import build_library
from manamap.pilot.goldfish_profiles import grants_team_trample
from manamap.pilot.goldfish_turn import simulate_once

OVERRUN = "Creatures you control get +3/+3 and gain trample until end of turn."
STAMPEDE = ("Until end of turn, creatures you control gain trample and get +X/+X, where X is the "
            "greatest power among creatures you control.")
HOOF = ("Haste\nWhen this creature enters, creatures you control gain trample and get +X/+X until "
        "end of turn, where X is the number of creatures you control.")
BLOCKER = [{"kind": "blockers", "turn": 3}]


def body(name, type_line, cmc, power=None, oracle="", quantity=1, is_commander=False):
    c = {"name": name, "type_line": type_line, "cmc": cmc, "oracle_text": oracle,
         "quantity": quantity, "is_commander": is_commander}
    if power is not None:
        c.update(power=str(power), toughness=str(power))
    return c


def pump_deck(name, type_line, cmc, oracle, power=None, n=12):
    return {"cards": [
        body("Frog", "Legendary Creature — Frog", 3, 2, is_commander=True),
        body("Forest", "Basic Land — Forest", 0, quantity=38),
        body("Bear", "Creature — Bear", 2, 3, quantity=99 - 38 - n),
        body(name, type_line, cmc, power, oracle, quantity=n)]}


def play(doc, n=300, **kw):
    library, commanders = build_library(doc)
    rng = random.Random(5)
    return [simulate_once(rng, library, int(commanders[0]["cmc"]), [], 8, model_combat=True,
                          **kw) for _ in range(n)]


def dealt(gs):
    return sum(sum(g["damage_by_turn"]) for g in gs) / len(gs)


def test_a_cast_that_grants_the_team_trample_is_read_from_the_card():
    assert grants_team_trample(OVERRUN, "Sorcery") and grants_team_trample(HOOF, "Creature — Beast")
    # an activated ability, an attack trigger and a modal spell are not a cast's own effect
    assert not grants_team_trample("{G}, {T}: Creatures you control gain trample until end of turn.",
                                   "Creature — Elf")
    assert not grants_team_trample("Whenever this creature attacks, creatures you control gain "
                                   "trample and get +X/+X until end of turn.", "Creature — Goat")
    assert not grants_team_trample("Choose one —\n• Creatures you control gain trample until end of "
                                   "turn.\n• Draw a card.", "Instant")


def test_granted_trample_carries_damage_over_the_chump():
    """PROVED RED by dropping `or turn_trample` from the chump: the chumps absorb as much under
    an overrun as under a blank sorcery."""
    blank = play(pump_deck("Pump", "Sorcery", 5, "Creatures you control get +3/+3 until end of turn."),
                 stress=BLOCKER)
    over = play(pump_deck("Pump", "Sorcery", 5, OVERRUN), stress=BLOCKER)
    absorbed = lambda gs: sum(g["stress_blocked_damage"] for g in gs) / len(gs)
    assert absorbed(over) < 0.8 * absorbed(blank), (absorbed(over), absorbed(blank))


def test_craterhoof_pumps_the_team_without_meren():
    """PROVED RED by restoring `if enters and commander_recursion and …`: a Craterhoof deals what a
    vanilla 5/5 haste does."""
    hoof = play(pump_deck("Hoof", "Creature — Beast", 5, HOOF, power=5))
    vanilla = play(pump_deck("Hoof", "Creature — Beast", 5, "Haste", power=5))
    assert dealt(hoof) > dealt(vanilla) + 5, (dealt(hoof), dealt(vanilla))


def test_overwhelming_stampede_pays_once():
    """Every creature here is a 3/3, so Stampede's X is three: it is Overrun, to the point. It was
    read twice (a greatest-power team pump AND an X team pump), which made it six. PROVED RED by
    dropping `and not card["combat"]["spell_pump_team_greatest"]`."""
    stampede = play(pump_deck("Pump", "Sorcery", 5, STAMPEDE))
    overrun = play(pump_deck("Pump", "Sorcery", 5, OVERRUN))
    assert dealt(stampede) == dealt(overrun)
