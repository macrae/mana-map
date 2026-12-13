"""The gate rows (2026-12-12). The pilot: "T10 is a long time... there is a gate that we
need to clear by T4 or T5 for most decks, and it is the gate that sets up the T8 -- T10
WIN". A deck's primary KPI may name one; they are read beside the family, never in it."""

from manamap.pilot import diagnostic, net_change
from manamap.pilot.validate_goldfish_targets import _validate_kpis


def _game(commander=None, power=0, mana=(1, 2, 3, 4, 5), kill=None, lethal=None):
    return {"commander_turn": commander, "board_power_by_turn": [power] * 10,
            "mana_by_turn": list(mana) + [9] * 5, "kill_turn": kill,
            "commander_lethal_turn": lethal}


def test_a_gate_is_the_share_of_games_that_cleared_it_by_that_turn():
    """PROVED RED by reading the commander a turn late (out on five counted at four)."""
    rows = [_game(commander=4, power=4, mana=(1, 2, 3, 5, 6), lethal=8),
            _game(commander=5, power=3), _game(commander=None, power=9, lethal=9),
            _game(commander=3)]
    g = diagnostic.gate(rows)
    assert [g["commander_out_by_turn"][t]["rate"] for t in ("4", "5")] == [0.5, 0.75]
    assert g["board_four_by_turn"]["4"]["rate"] == 0.5
    assert [g["mana_ahead_by_turn"][t]["rate"] for t in ("4", "5")] == [0.25, 0.25]
    assert g["commander_lethal_by_turn"]["8"]["rate"] == 0.25
    assert all(len(c["ci95"]) == 2 and c["n"] == 4 for c in g["mana_ahead_by_turn"].values())


def test_a_series_the_deck_does_not_produce_is_absent_not_zero():
    rows = [{"commander_turn": None, "mana_by_turn": [1, 2, 3, 4, 5] + [9] * 5, "kill_turn": 7}]
    g = diagnostic.gate(rows)
    assert set(g) == {"mana_ahead_by_turn", "sets_up", "basis"}
    assert set(g["sets_up"]) == {"mana_ahead_by_turn"}
    # No commander damage in these games: that win is left out, and nobody was a mana
    # ahead on four, so the cleared side has no games and is left out too.
    four = g["sets_up"]["mana_ahead_by_turn"]["4"]
    assert set(four) == {"output.kill_by_turn@7", "output.kill_by_turn@8", "output.kill_by_turn@10"}
    assert all(set(cell) == {"missed"} and cell["missed"]["n"] == 1 for cell in four.values())

def test_the_gate_is_read_at_every_turn_and_against_the_win_it_sets_up():
    """PROVED RED by reading the win over all games on both sides."""
    won = [_game(commander=3, power=5, kill=7) for _ in range(30)]
    late = [_game(commander=3, power=5, kill=10) for _ in range(10)]
    lost = [_game(commander=6, power=1, kill=None) for _ in range(40)] \
        + [_game(commander=6, power=1, kill=8) for _ in range(20)]
    g = diagnostic.gate(won + late + lost)
    assert sorted(g["board_four_by_turn"], key=int) == [str(t) for t in range(1, 11)]
    assert [g["commander_out_by_turn"][t]["rate"] for t in ("2", "3", "6")] == [0.0, 0.4, 1.0]
    cell = g["sets_up"]["board_four_by_turn"]["4"]
    eight, ten = cell["output.kill_by_turn@8"], cell["output.kill_by_turn@10"]
    assert (eight["cleared"]["rate"], eight["cleared"]["n"]) == (0.75, 40)
    assert (eight["missed"]["rate"], eight["missed"]["n"]) == (round(20 / 60, 4), 60)
    assert ten["cleared"]["rate"] == 1.0 and len(ten["missed"]["ci95"]) == 2
    assert "gate.commander_lethal_by_turn@8" not in cell      # nobody dealt commander damage


def _reading(games):
    return {"gate": diagnostic.gate(games), "_games": diagnostic.per_game(games),
            "output": {"kill_by_turn": {"8": diagnostic._rate(
                sum(1 for g in games if g["kill_turn"] and g["kill_turn"] <= 8), len(games))}}}


def test_gate_rows_are_read_beside_the_family_and_never_in_it():
    """PROVED RED by grading the gate rows with the family's verdict left at noise."""
    slow = [_game(commander=6, power=2, kill=10) for _ in range(200)]
    fast = [_game(commander=4, power=5, kill=8) if i % 2 else _game(commander=6, power=2, kill=10)
            for i in range(200)]
    got = {r["measure"]: r for r in net_change.gate_rows(_reading(slow), _reading(fast))}
    assert got["commander out by T4"]["delta"] == 0.5
    assert got["commander out by T4"]["verdict"] == "better"
    assert got["killed by T8"]["verdict"] == "better" and got["killed by T8"]["role"] == "gate"
    assert got["a mana ahead on T5"]["verdict"] == "noise"          # nothing moved
    back = {r["measure"]: r for r in net_change.gate_rows(_reading(fast), _reading(slow))}
    assert back["4+ power on board by T4"]["verdict"] == "worse"
    family = {r[0] for r in net_change.ROWS}
    assert not family & {r[0] for r in net_change.GATE_ROWS}
    assert {r[0] for r in net_change.GATE_ROWS} == set(net_change.GATE_METRICS)
    assert not [r for r in net_change.compare_readings(_reading(slow), _reading(fast))
                if r["measure"] in got]


def _kpi(row):
    return {"kpis": [{"name": "the gate", "tier": "primary", "why": "sets up the win", "row": row}]}


def test_a_gate_row_is_a_kpi_the_deck_can_declare():
    """A reading taken before the gate rows existed cannot say; one that has the block and
    not the cell is a channel that is off. PROVED RED by refusing the older reading."""
    assert _validate_kpis(_kpi("commander out by T4")) == []
    assert _validate_kpis(_kpi("commander out by T4"), {"output": {}}) == []
    full = _reading([_game(commander=4)])
    assert _validate_kpis(_kpi("commander out by T4"), full) == []
    no_commander = _reading([{"commander_turn": None, "mana_by_turn": [1] * 10, "kill_turn": 5}])
    assert "not in this deck's goldfish reading" in _validate_kpis(
        _kpi("commander out by T4"), no_commander)[0]
    assert "not a net-change row" in _validate_kpis(_kpi("commander out by T9"))[0]


def _own(**kw):
    return {"gate": {"name": "the board", "why": "sets up the win", "all": kw.pop("all")}, **kw}


def test_a_decks_own_gate_is_every_condition_held_and_absent_when_unanswerable():
    """PROVED RED by clearing the gate when any one condition held."""
    spec = {"all": [{"series": "tokens_made_by_turn", "turn": 5, "min": 2},
                    {"commander_by": 5}, {"group": "a payoff drawn", "by": 4}]}
    targets = [{"label": "ramp drawn"}, {"label": "a payoff drawn"}]

    def game(tokens, commander, payoff, kill):
        return dict(_game(commander=commander, kill=kill),
                    tokens_made_by_turn=[0, 0, 0, 0, tokens] + [9] * 5, target_turns=[1, payoff])
    rows = [game(2, 4, 3, 7) for _ in range(30)] + [game(2, 4, 6, 9) for _ in range(20)] \
        + [game(1, 4, 3, None) for _ in range(30)] + [game(3, None, 2, 8) for _ in range(20)]
    diagnostic.mark_declared_gate(rows, spec, targets)
    g = diagnostic.gate(rows, spec)
    assert (g["declared"]["rate"], g["declared"]["n"]) == (0.3, 100)
    assert [(p["label"], p["rate"]) for p in g["declared_parts"]] == [
        ("tokens made 2+ on T5", 0.7), ("commander out by T5", 0.8), ("a payoff drawn by T4", 0.8)]
    win = g["sets_up"]["declared"]["-"]["output.kill_by_turn@8"]
    assert (win["cleared"]["rate"], win["cleared"]["n"]) == (1.0, 30)
    assert (win["missed"]["rate"], win["missed"]["n"]) == (round(20 / 70, 4), 70)
    assert diagnostic.PER_GAME[("gate", "declared", None)](rows[0]) == 1
    # A deck whose games do not produce the series, or that names no such group: the
    # gate is absent, never a deck that missed it every game.
    for bad in ({"all": [{"series": "experience_by_turn", "turn": 5, "min": 1}]},
                {"all": [{"group": "nothing by that name", "by": 4}]}):
        again = [dict(r) for r in rows]
        diagnostic.mark_declared_gate(again, bad, targets)
        assert "declared" not in diagnostic.gate(again, bad)
    assert "declared" not in diagnostic.gate([_game() for _ in range(5)])      # none declared


def test_a_declared_gate_is_early_short_and_written_in_what_the_deck_has():
    """PROVED RED by accepting a condition on turn nine."""
    from manamap.pilot.validate_goldfish_targets import _validate_gate
    good = _own(all=[{"series": "bodies_by_turn", "turn": 5, "min": 3}, {"commander_by": 5},
                     {"group": "ramp", "by": 4}], targets=[{"label": "ramp"}])
    assert _validate_gate(good) == [] and _validate_gate({}) == []
    for all_, said in (
            ([{"series": "bodies_by_turn", "turn": 9, "min": 3}], "a gate is early"),
            ([{"series": "damage_by_turn", "turn": 4, "min": 3}], "not one a gate may read"),
            ([{"series": "bodies_by_turn", "turn": 4, "min": 0}], "above zero"),
            ([{"group": "no such group", "by": 4}], "not the label of a target"),
            ([{"commander_by": 5}] * 4, "at most 3"),
            ([{"kills": 1}], "a condition names")):
        assert any(said in e for e in _validate_gate(_own(all=all_, targets=[{"label": "ramp"}]))), said
    assert any("needs a `gate`" in e for e in _validate_kpis(
        _kpi("the deck's own gate"), {"gate": {"basis": "x"}}))
    assert _validate_kpis(dict(_kpi("the deck's own gate"), **good), {"gate": {"basis": "x"}}) == []


def test_damage_outside_combat_is_all_the_damage_less_the_attack():
    """PROVED RED by reading the attack's own damage as the figure."""
    def game(total, combat):
        return dict(_game(), damage_by_turn=[total] * 10, combat_only_by_turn=[combat] * 10)
    assert diagnostic._noncombat(game(12, 9), 8) == 3
    assert diagnostic.PER_GAME[("output", "noncombat_damage_by_turn", "8")](game(12, 9)) == 3
    assert diagnostic._noncombat(_game(), 8) is None           # no split kept: absent, not 0
    rows = {r[0]: r for r in net_change.GATE_ROWS}
    assert rows["damage outside combat by T8"][1:4] == ("output", "noncombat_damage_by_turn", "8")
    assert net_change.GATE_METRICS["damage outside combat by T8"]["unit"] == "mean"
    late = [_game(commander=6, kill=7), _game(commander=7, kill=8), _game(commander=None)]
    assert [diagnostic.PER_GAME[("gate", "commander_out_by_turn", t)](late[1]) for t in ("6", "7")] == [0, 1]
    assert [diagnostic.PER_GAME[("output", "kill_by_turn", "7")](g) for g in late] == [1, 0, 0]
    diagnostic.mark_declared_gate(late, {"all": [{"commander_by": 6}]}, [])
    win = diagnostic.gate(late, {"all": [{"commander_by": 6}]})["sets_up"]["declared"]["-"]
    assert win["output.kill_by_turn@7"]["cleared"]["rate"] == 1.0
