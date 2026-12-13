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
    assert g["sets_up"]["mana_ahead_by_turn"]["4"] == {
        "output.kill_by_turn@8": {"missed": {"rate": 1.0, "ci95": g["sets_up"][
            "mana_ahead_by_turn"]["4"]["output.kill_by_turn@8"]["missed"]["ci95"], "n": 1}},
        "output.kill_by_turn@10": {"missed": g["sets_up"]["mana_ahead_by_turn"]["4"][
            "output.kill_by_turn@10"]["missed"]}}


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
    assert "not a net-change row" in _validate_kpis(_kpi("commander out by T7"))[0]
