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
