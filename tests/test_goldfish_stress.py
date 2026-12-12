"""Stress tests: one scripted hit, played on the same seeds as the clean games (2026-12-12).

The pilot: "ways to measure some aspect of counter spells, removal, interaction". A deck
declares the hits it must take (`goldfish_targets.json`'s `stress`); `manamap pilot stress`
plays each and reads its cost on the deck's own profile rows. The first hit the model can
land is a graveyard exile; a kind it cannot land yet is named, never run as something less.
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
    return [{k: v for k, v in g.items() if k != "stress_exiled"} for g in games]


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
    """A wipe is declared, not run: every kind outside STRESS_RUNNABLE leaves the game alone."""
    assert "wipe" not in STRESS_RUNNABLE
    assert _without_the_count(_games([{"kind": "wipe", "turn": 3}])) == _games()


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
                     {"kind": "wipe", "turn": 6, "why": "wide board"}])
    out = json.loads(_stress(bench_copy, "--json"))
    exile, wipe = out["tests"]
    assert exile["runnable"] and exile["landed"]["max"] > 0
    assert [(r["tier"], r["row"]) for r in exile["rows"]] == [
        ("primary", "extra cards by T8"), ("guardrail", "mulliganed")]
    cards, mull = exile["rows"]
    assert round(cards["branch"] - cards["champion"], 4) == cards["delta"]   # hit minus clean
    assert mull["delta"] == 0                        # the mulligan is over before turn 5
    assert wipe["runnable"] is False and "leaves" in wipe["why"] and "rows" not in wipe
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
