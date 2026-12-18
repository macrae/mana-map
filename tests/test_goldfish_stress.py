"""Stress tests: one scripted hit, played on the same seeds as the clean games (2026-12-12).

The pilot: "ways to measure some aspect of counter spells, removal, interaction". A deck
declares the hits it must take (`goldfish_targets.json`'s `stress`); `manamap pilot stress`
plays each and reads its cost on the deck's own profile rows. The first hit the model can
land was a graveyard exile, then removal of the commander, then a wipe, then removal of one
named permanent and a counterspell on one named spell; a hit it cannot land faithfully on a
given card is named, never run as something less.
"""

import json
import os
import random
import subprocess
import sys

import pytest

from manamap.pilot import goldfish, net_change, stress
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


def test_a_counter_the_cast_site_cannot_take_is_flagged_and_changes_no_game():
    """The wheel is resolved by a site that does not ask whether it was countered: the game
    says so, and is otherwise the game it was. PROVED RED by never raising the flag."""
    assert {"graveyard_exile", "commander_removal", "wipe", "permanent_removal",
            "counterspell"} <= STRESS_RUNNABLE
    hit = _games([{"kind": "counterspell", "target": "Echo"}])
    assert any(g["stress_counter_missed"] for g in hit)
    assert all(g["stress_counter_missed"] for g in hit if g["stress_countered_turn"])
    assert _without_the_count(hit) == _games()
    assert _without_the_count(_games([{"kind": "bolt from the blue"}])) == _games()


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
    by = {t["label"]: t for t in out["tests"]}
    exile, spell, wipe = (by["graveyard exile before turn 5"], by["counterspell on Windfall"],
                          by["wipe before turn 6"])
    assert by["blockers from turn 5"]["runnable"]              # the hit every deck takes
    for m in ("left", "held"):                                 # the wipe, answered
        ans = [t for t in out["tests"] if t["hit"].get("answered") == m]
        assert len(ans) == 1 and ans[0]["hit"]["kind"] == "wipe"
    assert exile["runnable"] and exile["landed"]["max"] > 0
    # the deck's win has no row, so its kill is split by route at T8
    assert [(r["tier"], r["row"]) for r in exile["rows"]] == [
        ("primary", "extra cards by T8"), ("guardrail", "mulliganed")] + [
        ("route", r) for r in net_change.ROUTE_LABELS["8"]]
    cards, mull = exile["rows"][:2]
    assert round(cards["branch"] - cards["champion"], 4) == cards["delta"]   # hit minus clean
    assert mull["delta"] == 0                        # the mulligan is over before turn 5
    assert spell["runnable"] is False and spell["why"] and "rows" not in spell
    assert wipe["runnable"] and [r["row"] for r in wipe["rows"]] == [r["row"] for r in exile["rows"]]
    assert {"cards_mean", "tokens_mean", "commander_share"} <= set(wipe["landed"])
    assert out["blind"] == ["commander damage"]
    said = _stress(bench_copy)
    assert "NOT RUNNABLE" in said and "AUTHORED" in said and "BLIND" in said


def test_a_sweep_runs_each_hit_at_every_turn_and_the_page_reads_it_by_turn(bench_copy):
    """PROVED RED by sweeping the hit at its declared turn only."""
    _declare(bench_copy,
             kpis=[{"name": "cards", "tier": "primary", "why": "w", "row": "extra cards by T8"},
                   {"name": "win", "why": "w", "row": "killed by T10"}],
             stress=[{"kind": "graveyard_exile", "turn": 5, "why": "the wheels come back"}])
    out = json.loads(_stress(bench_copy, "--json", "--sweep", "3-6"))
    assert [t["hit"]["turn"] for t in out["tests"]
            if t["hit"]["kind"] == "graveyard_exile"] == [3, 4, 5, 6]
    assert not any(t["hit"].get("answered") for t in out["tests"])   # a sweep is unanswered
    assert [t["label"] for t in out["tests"]][0] == "graveyard exile before turn 3"
    assert [r["row"] for r in out["tests"][0]["rows"]][-3:] == net_change.ROUTE_LABELS["10"]
    env = dict(os.environ, MANAMAP_DATA_DIR=str(bench_copy), MANAMAP_NO_DAEMON="1")
    proc = subprocess.run([sys.executable, "-c", "import json; from manamap.pilot import experiments; "
                           f"print(json.dumps(experiments.dashboard({SLUG!r}, read=False)['stress']))"],
                          env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    hit, blk = json.loads(proc.stdout)
    assert blk["standard"] and [w["turn"] for w in blk["sweep"]] == [3, 4, 5, 6]
    assert [w["turn"] for w in hit["sweep"]] == [3, 4, 5, 6]
    assert hit["run"]["label"] == "graveyard exile before turn 5"     # the declared turn's run
    with pytest.raises(ValueError):
        stress.parse_turns("1-4")
    assert stress.parse_turns("4,8,6") == [4, 6, 8]


def test_a_deck_that_declares_no_hit_is_told_so(bench_copy):
    out = json.loads(_stress(bench_copy, "--json"))
    assert [t["hit"]["kind"] for t in out["tests"]] == ["blockers"]   # the standard one only


def test_the_label_says_when_and_what():
    assert stress.label({"kind": "graveyard_exile", "turn": 4}) == "graveyard exile before turn 4"
    assert stress.label({"kind": "counterspell", "target": "Wheel of Fortune"}) == \
        "counterspell on Wheel of Fortune"
    assert stress.label({"kind": "permanent_removal", "turn": 6, "target": "Altar"}) == \
        "permanent removal from turn 6 on Altar"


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


# ── Removal of one named permanent ──────────────────────────────────────────

def _named_pinger_games(hits=(), iterations=400):
    """Twelve pingers, each its own card, and four wheels: one of them can be named."""
    library, _ = goldfish.build_library({"cards": [
        _c("Echo", WHEEL, 3, "Sorcery", quantity=4),
        *[_c(f"Pinger {i}", PING, 1, "Artifact") for i in range(12)],
        _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=83)]})
    rng = random.Random(7)
    return [goldfish.simulate_once(rng, library, 99, [], 10, model_draw=True,
                                   model_discard=True, model_combat=True, stress=tuple(hits))
            for _ in range(iterations)]


def test_a_removed_permanent_stops_doing_what_it_did():
    """PROVED RED by removing the card and leaving its ledger: the artifact is gone and
    keeps pinging. A game that never cast it is the game it was."""
    hits = [{"kind": "permanent_removal", "turn": 4, "target": "Pinger 0"}]
    clean, hit = _named_pinger_games(), _named_pinger_games(hits)
    landed = fell = 0
    for c, h in zip(clean, hit):
        assert not h["stress_unbracketed"]
        at = h["stress_perm_removed_turn"]
        if at is None:
            assert _without_the_count([h]) == [c]
            continue
        landed += 1
        assert at >= 4
        assert h["event_damage_by_turn"][:at - 1] == c["event_damage_by_turn"][:at - 1]
        assert sum(h["event_damage_by_turn"]) <= sum(c["event_damage_by_turn"])
        fell += sum(h["event_damage_by_turn"]) < sum(c["event_damage_by_turn"])
    assert landed >= 20 and fell >= 20      # a game with no later discard loses nothing


def _named_artist_games(hits=None):
    doc = {"cards": [dict(_c("Boss", "", 9, "Legendary Creature — Shark"),
                          power="3", toughness="3", is_commander=True),
                     *[dict(_c(f"Artist {i}", DIES, 2, "Creature — Vampire"),
                            power="1", toughness="1") for i in range(30)],
                     _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=69)]}
    flags = {"model_combat": True, "model_draw": True, "model_discard": True,
             "model_sacrifice": True, "model_drain": True, "targets": []}
    return goldfish.run("x", iterations=200, seed=3, quiet=True, _band=False, doc=doc,
                        _targets_doc=flags, with_results=True, stress=hits)["_results"]


def test_a_removed_creature_leaves_without_dying():
    """An exile: the body goes and no death is paid. PROVED RED by leaving its row on the
    battlefield."""
    hits = [{"kind": "permanent_removal", "turn": 5, "target": "Artist 0"}]
    clean, hit = _named_artist_games(), _named_artist_games(hits)
    landed = 0
    for c, h in zip(clean, hit):
        assert not any(h["drain_by_turn"])
        at = h["stress_perm_removed_turn"]
        if at is None:
            continue
        landed += 1
        lost = [a - b for a, b in zip(c["board_power_by_turn"], h["board_power_by_turn"])]
        assert lost[:at - 1] == [0] * (at - 1) and lost[at - 1:] == [1] * (11 - at)
    assert landed >= 20


def test_a_hit_aimed_at_the_wrong_card_says_why():
    doc = {"cards": [dict(_c("Boss", "", 2, "Legendary Creature — Shark"), is_commander=True),
                     _c("Echo", WHEEL, 3, "Sorcery"), _c("Pinger", PING, 1, "Artifact"),
                     _c("Wastes", "", 0, "Basic Land")]}
    aim = lambda kind, target: stress.target_problem({"kind": kind, "target": target}, doc)  # noqa: E731
    assert aim("permanent_removal", "Pinger") is None and aim("counterspell", "Echo") is None
    assert "not in this list" in aim("permanent_removal", "Sol Ring")
    assert "commander_removal" in aim("permanent_removal", "Boss")
    assert "counterspell" in aim("permanent_removal", "Echo")
    assert "land" in aim("counterspell", "Wastes")
    assert stress.target_problem({"kind": "wipe", "turn": 5}, doc) is None


# ── A counterspell ──────────────────────────────────────────────────────────

SUN = ("If this spell was cast from your hand and you've cast another spell named Approach of "
       "the Second Sun this game, you win the game. Otherwise, put Approach of the Second Sun "
       "into its owner's library seventh from the top and you gain 7 life.")


def _sun_games(hits=(), iterations=200):
    """Thirty copies for five mana: the first is cast on turn five, the second wins on six."""
    library, _ = goldfish.build_library({"cards": [
        _c("Approach of the Second Sun", SUN, 5, "Sorcery", quantity=30),
        _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=69)]})
    rng = random.Random(7)
    return [goldfish.simulate_once(rng, library, 99, [], 10, model_approach=True,
                                   stress=tuple(hits)) for _ in range(iterations)]


def _counter(**when):
    return [dict({"kind": "counterspell", "target": "Approach of the Second Sun"}, **when)]


def test_a_countered_spell_was_still_cast():
    """The first cast is countered and counts: the second copy wins on the turn it would
    have. PROVED RED by not counting the countered cast: the win needs a third copy."""
    clean, hit = _sun_games(), _sun_games(_counter())
    wins = 0
    for c, h in zip(clean, hit):
        assert not h["stress_counter_missed"]
        assert h["stress_countered_turn"] == c["approach_first_turn"]
        if c["approach_win_turn"] is not None:
            wins += 1
            assert h["approach_win_turn"] == c["approach_win_turn"]
    assert wins >= 50


def test_a_countered_spell_does_not_resolve():
    """Held until turn six, the counter lands on the cast that would have won. PROVED RED
    by letting the site resolve it: the game is won on the countered cast."""
    clean, hit = _sun_games(), _sun_games(_counter(turn=6))
    checked = 0
    for c, h in zip(clean, hit):
        if c["approach_first_turn"] is None or c["approach_win_turn"] is None \
                or not c["approach_first_turn"] < 6 <= c["approach_win_turn"]:
            continue
        checked += 1
        assert h["stress_countered_turn"] == c["approach_win_turn"]
        assert h["approach_win_turn"] is None or h["approach_win_turn"] > c["approach_win_turn"]
    assert checked >= 50



COPY = ("Create a token that's a copy of target artifact or creature you control, except it's "
        "an artifact in addition to its other types. It gains haste until end of turn. "
        "Sacrifice it at the beginning of the next end step.")


def test_what_is_standing_is_the_board_at_the_end_of_the_turn_not_the_bodies_made():
    """The gate series a deck may write "on the table" in (2026-12-13). A one-turn copy is
    a body made and is gone by the end step. PROVED RED by appending the bodies made
    instead: every game reads the copies as still standing."""
    from manamap.pilot import diagnostic
    library, _ = goldfish.build_library({"cards": [
        dict(_c("Bear", "", 2, "Creature — Bear", quantity=10), power="2", toughness="2"),
        _c("Molten Copy", COPY, 2, "Sorcery", quantity=12),
        _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=77)]})
    rng = random.Random(7)
    games = [goldfish.simulate_once(rng, library, 99, [], 10, model_combat=True)
             for _ in range(200)]
    assert all(len(g["standing_by_turn"]) == 10 for g in games)
    fewer = sum(1 for g in games if any(s < b for s, b in zip(g["standing_by_turn"],
                                                              g["bodies_by_turn"])))
    assert fewer >= 100
    spec = {"all": [{"series": "standing_by_turn", "turn": 5, "min": 1}]}
    diagnostic.mark_declared_gate(games, spec, [])
    assert {g["gate_declared"] for g in games} == {0, 1}


# ── A blocker, and a hit answered (2026-12-13) ────────────────────────────────────

def _blockers(turn):
    return [{"kind": "blockers", "turn": turn}]


def test_a_blocker_takes_the_biggest_attackers_damage_from_its_turn_on():
    """One chump a turn on the commander, the only attacker: no damage and no commander
    damage from turn four. PROVED RED by leaving the blocked attacker's damage in the swing."""
    clean, hit = _boss_games(), _boss_games(hits=_blockers(4))
    for c, h in zip(clean, hit):
        assert h["total_damage_by_turn"][:3] == c["total_damage_by_turn"][:3]
        assert c["total_damage_by_turn"][3] == 3 and sum(h["total_damage_by_turn"][3:]) == 0
        assert h["stress_blocks"] == 7
        assert c["commander_lethal_turn"] is not None and h["commander_lethal_turn"] is None


def test_a_trampler_carries_its_damage_over_the_chump():
    """Its own trample: two of its three through a 1/1, commander damage included. PROVED
    RED by reading trample as stopped like any attacker."""
    clean, hit = _boss_games("Trample"), _boss_games("Trample", hits=_blockers(4))
    for c, h in zip(clean, hit):
        assert c["total_damage_by_turn"][3] == 3 and h["total_damage_by_turn"][3] == 2
        assert h["stress_blocked_damage"] == 7


def test_a_blocker_that_never_comes_changes_no_game():
    assert _without_the_count(_boss_games(hits=_blockers(99))) == _boss_games()


SHIELD = "Permanents you control gain hexproof and indestructible until end of turn."


def _shielded_games(hits, shield=SHIELD):
    """The 3/3 commander, and an instant that protects the board in hand from the start."""
    doc = {"cards": [dict(_c("Boss", "", 2, "Legendary Creature — Shark"),
                          power="3", toughness="3", is_commander=True),
                     _c("Shield", shield, 2, "Instant", quantity=40),
                     _c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=59)]}
    flags = {"model_combat": True, "model_draw": True, "model_discard": True, "targets": []}
    return goldfish.run("x", iterations=40, seed=3, quiet=True, _band=False, doc=doc,
                        _targets_doc=flags, with_results=True, stress=hits)["_results"]


@pytest.mark.parametrize("kind", ["commander_removal", "wipe"])
def test_an_answer_in_hand_stops_the_hit_and_is_spent(kind):
    """The removal or the wipe meets a Heroic Intervention the untapped mana pays for: the
    commander stays and swings, the answer leaves the hand, and the hit does not come back.
    PROVED RED by ignoring `answered`: every game loses its swings as unanswered."""
    hit = [{"kind": kind, "turn": 4}]
    clean, bare = _shielded_games(None), _shielded_games(hit)
    answered = _shielded_games([{**hit[0], "answered": "left"}])
    checked = 0
    for c, b, a in zip(clean, bare, answered):
        if a["stress_answered_turn"] is None:
            continue
        checked += 1
        assert a["stress_answered_by"] == "Shield"
        assert a["stress_removed_turn"] is None
        assert sum(a["total_damage_by_turn"]) > sum(b["total_damage_by_turn"])
        assert a["total_damage_by_turn"] == c["total_damage_by_turn"]
    assert checked >= 20


def test_a_team_regeneration_answers_the_wipe():
    """Golgari Charm's third mode (2026-12-17, Meren's Q102: it was never cast against the
    wipe). PROVED RED by dropping the regeneration branch from `_ANSWER_BOARD_RE`: no game
    is answered."""
    charm = ("Choose one —\n• All creatures get -1/-1 until end of turn.\n• Destroy target "
             "enchantment.\n• Regenerate each creature you control.")
    answered = _shielded_games([{"kind": "wipe", "turn": 4, "answered": "left"}], shield=charm)
    assert sum(g["stress_answered_by"] == "Shield" for g in answered) >= 20


def test_an_answered_hit_on_a_list_with_no_answer_says_why():
    doc = {"cards": [_c("Wastes", "({T}: Add {C}.)", 0, "Basic Land", quantity=99),
                     dict(_c("Plowshare", "Exile target creature.", 1, "Instant"))]}
    why = stress.answer_problem({"kind": "wipe", "answered": "held"}, doc)
    assert why and "answers a wipe" in why
    assert stress.answer_problem({"kind": "wipe", "answered": "held"},
                                 {"cards": [_c("Shield", SHIELD, 2, "Instant")]}) is None
    assert [s.get("answered") for s in stress.answered_of({"kind": "wipe", "turn": 6})] \
        == [None, "left", "held"]
    assert stress.answered_of({"kind": "graveyard_exile", "turn": 4}) \
        == [{"kind": "graveyard_exile", "turn": 4}]
