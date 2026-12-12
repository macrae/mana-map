"""Stress tests: one scripted hit, played on the same seeds as the clean games (2026-12-12).

The pilot: "ways to measure some aspect of counter spells, removal, interaction". A deck
declares the hits it must take (`goldfish_targets.json`'s `stress`); `manamap pilot stress`
plays each and reads its cost on the deck's own profile rows. The first hit the model can
land was a graveyard exile, then removal of the commander, then a wipe; a kind it cannot land
yet is named, never run as something less.
"""

import json
import os
import random
import subprocess
import sys

from manamap.pilot import goldfish, stress
from manamap.pilot.goldfish_turn import STRESS_RUNNABLE

from kit.bench import SLUG, bench, bench_copy  # noqa: F401 — fixtures

WHEEL = "Each player discards their hand, then draws seven cards.\nFlashback {2}"
PING = "Whenever you discard a card, this deals 1 damage to each opponent."


def _c(name, text, cmc, type_line, quantity=1):
    return {"name": name, "quantity": quantity, "oracle_text": text, "cmc": float(cmc),
            "type_line": type_line, "mana_cost": "{%d}" % cmc, "keywords": [], "colors": [],
            "color_identity": [], "power": None, "toughness": None,
            "is_commander": False, "layout": "normal"}


def _games(hits=(), iterations=400):
    """A deck whose late draws are its wheels cast again from the graveyard."""
    library, _ = goldfish.build_library({"cards": [
        _c("Echo", WHEEL, 3, "Sorcery", quantity=4),
        _c("Pinger", PING, 1, "Artifact", quantity=8),
        _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=87)]})
    rng = random.Random(7)
    return [goldfish.simulate_once(rng, library, 3, [], 10, model_draw=True,
                                   model_discard=True, model_combat=True, stress=tuple(hits))
            for _ in range(iterations)]


def _without_the_count(games):
    return [{k: v for k, v in g.items() if not k.startswith("stress_")} for g in games]


def test_a_graveyard_exile_takes_the_wheels_waiting_there():
    """PROVED RED by leaving `flashback_yard` out of the hit: the wheels are still cast
    from a graveyard that was exiled, and the draws do not fall."""
    clean = _games()
    hit = _games([{"kind": "graveyard_exile", "turn": 6}])
    assert sum(g["stress_exiled"] for g in hit) > 0
    drawn = lambda games: sum(g["drawn_extra_by_turn"][9] for g in games)   # noqa: E731
    assert drawn(hit) < drawn(clean)


def test_a_game_that_takes_no_hit_is_the_game_it_always_was():
    clean = _games()
    assert "stress_exiled" not in clean[0]
    late = _games([{"kind": "graveyard_exile", "turn": 99}])
    assert sum(g["stress_exiled"] for g in late) == 0
    assert _without_the_count(late) == clean


def test_a_kind_the_model_cannot_land_changes_no_game():
    """A counterspell is declared, not run: a kind outside STRESS_RUNNABLE leaves the game
    alone."""
    assert {"graveyard_exile", "commander_removal", "wipe"} <= STRESS_RUNNABLE
    assert "counterspell" not in STRESS_RUNNABLE
    assert _without_the_count(_games([{"kind": "counterspell", "target": "Echo"}])) == _games()


def _stress(data, *argv):
    env = dict(os.environ, MANAMAP_DATA_DIR=str(data), MANAMAP_NO_DAEMON="1",
               MANAMAP_NET_OFFLINE="1")
    proc = subprocess.run([sys.executable, "-m", "manamap.cli", "pilot", "stress", SLUG,
                           "--iterations", "300", *argv], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _declare(data, **profile):
    path = data / "decks" / SLUG / "goldfish_targets.json"
    doc = json.loads(path.read_text())
    doc.update(profile)
    path.write_text(json.dumps(doc))


def test_the_command_reads_each_hit_on_the_decks_own_rows(bench_copy):
    _declare(bench_copy,
             kpis=[{"name": "cards", "tier": "primary", "why": "w", "row": "extra cards by T8"},
                   {"name": "commander damage", "why": "w", "row": None, "gap": "no row"}],
             guardrails=[{"row": "mulliganed", "why": "w"}],
             stress=[{"kind": "graveyard_exile", "turn": 5, "why": "the wheels come back"},
                     {"kind": "counterspell", "target": "Windfall", "why": "the engine"},
                     {"kind": "wipe", "turn": 6, "why": "wide board"}])
    out = json.loads(_stress(bench_copy, "--json"))
    exile, spell, wipe = out["tests"]
    assert exile["runnable"] and exile["landed"]["max"] > 0
    assert [(r["tier"], r["row"]) for r in exile["rows"]] == [
        ("primary", "extra cards by T8"), ("guardrail", "mulliganed")]
    cards, mull = exile["rows"]
    assert round(cards["branch"] - cards["champion"], 4) == cards["delta"]   # hit minus clean
    assert mull["delta"] == 0                        # the mulligan is over before turn 5
    assert spell["runnable"] is False and spell["why"] and "rows" not in spell
    assert wipe["runnable"] and [r["row"] for r in wipe["rows"]] == [r["row"] for r in exile["rows"]]
    assert {"cards_mean", "tokens_mean", "commander_share"} <= set(wipe["landed"])
    assert out["blind"] == ["commander damage"]
    said = _stress(bench_copy)
    assert "NOT RUNNABLE" in said and "AUTHORED" in said and "BLIND" in said


def test_a_deck_that_declares_no_hit_is_told_so(bench_copy):
    out = json.loads(_stress(bench_copy, "--json"))
    assert out["tests"] == []


def test_the_label_says_when_and_what():
    assert stress.label({"kind": "graveyard_exile", "turn": 4}) == "graveyard exile before turn 4"
    assert stress.label({"kind": "counterspell", "target": "Wheel of Fortune"}) == \
        "counterspell on Wheel of Fortune"


# ── Removal of the commander ────────────────────────────────────────────────

COUNTERS = "Whenever you draw a card, put a +1/+1 counter on this creature."


def _boss_games(text="", hits=None):
    """A 3/3 commander for two in a deck of nothing but lands: it is cast on turn two and
    swings from turn three, so every turn's damage is the commander's alone."""
    doc = {"cards": [dict(_c("Boss", text, 2, "Legendary Creature — Shark"),
                          power="3", toughness="3", is_commander=True),
                     _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=99)]}
    flags = {"model_combat": True, "model_draw": True, "model_discard": True, "targets": []}
    return goldfish.run("x", iterations=40, seed=3, quiet=True, _band=False, doc=doc,
                        _targets_doc=flags, with_results=True, stress=hits)["_results"]


def _removal(turn):
    return [{"kind": "commander_removal", "turn": turn}]


def test_a_removed_commander_costs_two_more_and_misses_its_swings():
    """PROVED RED three ways: without the tax it is back on turn three; with its row left
    on the battlefield it never misses a swing; with `commander_turn` left set it is never
    recast."""
    clean, hit = _boss_games(), _boss_games(hits=_removal(3))
    for c, h in zip(clean, hit):
        assert h["stress_removed_turn"] == 3
        assert h["stress_recast_turn"] == 4          # two lands more than the first cast
        assert h["commander_turn"] == c["commander_turn"] == 2   # the FIRST cast is reported
        lost = [a - b for a, b in zip(c["total_damage_by_turn"], h["total_damage_by_turn"])]
        assert lost[2] == lost[3] == 3 and sum(lost) == 6        # turns three and four


def test_the_removal_waits_for_a_commander_that_has_been_out_a_turn():
    """Declared from turn two, it cannot land on the turn the commander is cast."""
    for h in _boss_games(hits=_removal(2)):
        assert h["commander_turn"] == 2 and h["stress_removed_turn"] == 3


def test_the_commanders_counters_leave_with_it():
    """PROVED RED by leaving its payoff registered: the counters keep growing on a
    commander that is in the command zone, and the recast registers it twice."""
    clean, hit = _boss_games(COUNTERS), _boss_games(COUNTERS, hits=_removal(6))
    for c, h in zip(clean, hit):
        assert c["commander_counters_by_turn"][5] > 0
        assert h["commander_counters_by_turn"][5] == 0           # gone on turn six
        after = h["commander_counters_by_turn"][5:]
        assert all(b - a == 1 for a, b in zip(after, after[1:]))  # one a draw, once
        assert h["total_damage_by_turn"][5] == 0                 # recast, summoning sick


def test_a_removal_that_never_lands_changes_no_game():
    assert _without_the_count(_boss_games(hits=_removal(99))) == _boss_games()


# ── A wipe ──────────────────────────────────────────────────────────────────

def _pinger_games(type_line, hits=(), iterations=200, **body):
    """Eight pingers and four wheels, and a commander nobody can afford: the event damage is
    the pingers' alone, and a 0/1 body deals none of its own."""
    library, _ = goldfish.build_library({"cards": [
        _c("Echo", WHEEL, 3, "Sorcery", quantity=4),
        dict(_c("Pinger", PING, 1, type_line, quantity=8), **body),
        _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=87)]})
    rng = random.Random(7)
    return [goldfish.simulate_once(rng, library, 99, [], 10, model_draw=True,
                                   model_discard=True, model_combat=True, stress=tuple(hits))
            for _ in range(iterations)]


WIPE = [{"kind": "wipe", "turn": 6}]


def test_a_wipe_takes_the_creatures_and_what_they_were_doing():
    """PROVED RED by leaving the ledgers in place: the bodies go and every pinger keeps
    pinging, so the hit reads as free."""
    body = {"power": "0", "toughness": "1"}
    clean = _pinger_games("Creature — Shaman", **body)
    hit = _pinger_games("Creature — Shaman", WIPE, **body)
    assert sum(g["stress_wipe_cards"] for g in hit) > 0
    for c, h in zip(clean, hit):
        assert h["event_damage_by_turn"][:5] == c["event_damage_by_turn"][:5]   # before it
    after = [sum(sum(g["event_damage_by_turn"][5:]) for g in games) for games in (clean, hit)]
    assert 0 < after[1] < after[0]            # the ones cast afterwards still ping


def test_a_wipe_leaves_what_is_not_a_creature():
    """The same deck with the pingers as artifacts: nothing dies and no game moves. PROVED
    RED by clearing every discard payoff at the wipe, whatever it sits on."""
    hit = _pinger_games("Artifact", WIPE)
    assert all(g["stress_wipe_cards"] == 0 and g["stress_wipe_tokens"] == 0 for g in hit)
    assert _without_the_count(hit) == _pinger_games("Artifact")


DIES = "Whenever this creature or another creature you control dies, each opponent loses 1 life."


def _artist_games(hits=None):
    doc = {"cards": [dict(_c("Boss", "", 9, "Legendary Creature — Shark"),
                          power="3", toughness="3", is_commander=True),
                     dict(_c("Artist", DIES, 2, "Creature — Vampire", quantity=30),
                          power="1", toughness="1"),
                     _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=69)]}
    flags = {"model_combat": True, "model_draw": True, "model_discard": True,
             "model_sacrifice": True, "model_drain": True, "targets": []}
    return goldfish.run("x", iterations=40, seed=3, quiet=True, _band=False, doc=doc,
                        _targets_doc=flags, with_results=True, stress=hits)["_results"]


def test_the_deaths_pay_before_the_engines_leave():
    """Creatures that drain when a creature dies see each other die, and the drain lands on
    the turn the wipe came before. PROVED RED two ways: by undoing the ledgers before the
    deaths are paid, and by dropping what the deaths paid at the top of the next turn."""
    clean, hit = _artist_games(), _artist_games(WIPE)
    assert all(not any(g["drain_by_turn"]) for g in clean)
    for c, g in zip(clean, hit):
        took = g["stress_wipe_cards"]
        assert took > 0 and g["board_power_by_turn"][4] == took         # each a 1/1
        assert g["drain_by_turn"][5] == took
        assert not any(g["drain_by_turn"][:5]) and not any(g["drain_by_turn"][6:])
        # THE BODIES ARE GONE (proved red by leaving the rows): the same casts, less the dead
        assert [a - b for a, b in zip(c["board_power_by_turn"][5:],
                                      g["board_power_by_turn"][5:])] == [took] * 5


def test_a_wipe_takes_the_commander_with_the_board():
    """PROVED RED by leaving the commander out of the wipe: it keeps swinging."""
    clean, hit = _boss_games(), _boss_games(hits=[{"kind": "wipe", "turn": 5}])
    for c, h in zip(clean, hit):
        assert h["stress_removed_turn"] == h["stress_recast_turn"] == 5   # four mana, five lands
        assert h["stress_wipe_cards"] == 0                                 # counted apart
        lost = [a - b for a, b in zip(c["total_damage_by_turn"], h["total_damage_by_turn"])]
        assert lost[4] == 3 and sum(lost) == 3                             # one summoning-sick turn
