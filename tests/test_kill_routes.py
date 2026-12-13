"""The kill split by route (2026-12-13): combat, outside combat, or a clock of its own.

The three are a partition of the kill, so each is measured wherever the kill is, and a
hit's cost on each is paired game by game like any other row."""

from manamap.pilot import diagnostic, net_change


def _game(kill_turn, kill_by, swing, other):
    """One game's record: `swing` combat damage and `other` damage dealt each turn."""
    return {"kill_turn": kill_turn, "kill_by": kill_by,
            "damage_by_turn": [swing + other] * 10, "total_damage_by_turn": [swing + other] * 10,
            "combat_only_by_turn": [swing] * 10, "window_engine": {"damage": [0] * 10}}


GAMES = ([_game(5, "life", 8, 1)] * 3          # combat kills on T5
         + [_game(7, "life", 1, 8)] * 2         # drained out on T7
         + [_game(9, "approach", 0, 0)]         # Approach on T9
         + [_game(None, None, 1, 0)] * 4)       # no kill


def _out():
    got = {"metrics": {"combat": {"kill_by_turn_rate": {"10": 0.6}}}, "_results": GAMES}
    return diagnostic.output(got)


def test_the_three_routes_add_up_to_the_kill_at_every_turn():
    out = _out()
    for t in map(str, range(1, 11)):
        parts = [out[f"kill_{r}_by_turn"][t]["rate"] for r in diagnostic.KILL_ROUTES]
        assert round(sum(parts), 6) == out["kill_by_turn"][t]["rate"], t
    assert out["kill_combat_by_turn"]["8"]["rate"] == 0.3
    assert out["kill_noncombat_by_turn"]["8"]["rate"] == 0.2
    assert out["kill_alt_by_turn"]["8"]["rate"] == 0.0
    assert out["kill_alt_by_turn"]["10"]["rate"] == 0.1
    assert out["kill_alt_sources"] == {"approach": 0.1}
    assert out["kill_combat_by_turn"]["8"]["ci95"][0] < 0.3 < out["kill_combat_by_turn"]["8"]["ci95"][1]


def test_each_route_row_reads_its_own_route_per_game_for_pairing():
    """PROVED RED by reading every life kill as combat."""
    rows = net_change.all_rows()
    want = {"8": ([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
                  [0] * 10),
            "10": ([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0, 1, 0, 0, 0, 0])}
    for turn, expect in want.items():
        for label, per_game in zip(net_change.ROUTE_LABELS[turn], expect):
            _, blk, key, t, better = rows[label]
            assert [diagnostic.PER_GAME[(blk, key, t)](g) for g in GAMES] == per_game, label
            assert better == +1 and label in net_change.GATE_METRICS
