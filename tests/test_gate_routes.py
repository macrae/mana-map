"""The flip gate and the routes it sets up (2026-12-14). The pilot: "the gate is Heliod out
and flipped by some turn.. that is what everything else hinges on. the secondary metrics
should then measure, once the gate is cleared... how likely are we to be set up to execute
against any of these other routes"."""

from manamap.pilot import diagnostic, net_change
from manamap.pilot.validate_goldfish_targets import _validate_routes

ACCESS = "Win condition access"


def _game(flip=None, power=0, reach=None, mana=7, access=None, kill=None, by=None):
    return {"heliod_flip_turn": flip, "commander_turn": (flip - 1) if flip else None,
            "board_power_by_turn": [power] * 10, "mana_by_turn": [mana] * 10,
            "window_reach_by_turn": reach or [None] * 10, "target_turns": [access],
            "kill_turn": kill, "kill_by": by}


GATE = {"name": "flipped", "why": "w", "all": [{"flipped_by": 5}]}
ROUTES = [{"name": "Approach ready", "why": "w", "win": "approach",
           "all": [{"group": ACCESS, "by": 7},
                   {"any": [{"window_reach": 6, "by": 7},
                            {"series": "mana_by_turn", "turn": 7, "min": 8}]}]},
          {"name": "board", "why": "w", "win": "life",
           "all": [{"series": "board_power_by_turn", "turn": 7, "min": 6}]}]


def _rows():
    reach6 = [None, None, None, None, 2, 6, 7, 8, 9, 9]
    return [
        _game(flip=5, reach=reach6, access=6, kill=8, by="approach"),      # Approach set up, won by it
        _game(flip=4, reach=reach6, access=None, power=7, kill=9, by="life"),  # board, no access
        _game(flip=5, mana=8, access=7),                                    # Approach set by mana, no win
        _game(flip=6, power=9, kill=6, by="life"),                          # gate missed: not counted
        _game(flip=None, kill=None),                                        # never flipped
    ]


def test_the_flip_gate_reads_the_turn_the_commander_flipped_and_is_absent_without_one():
    """PROVED RED by reading the cast turn in place of the flip."""
    rows = _rows()
    diagnostic.mark_declared_gate(rows, GATE, [{"label": ACCESS}])
    assert [r["gate_declared"] for r in rows] == [1, 1, 1, 0, 0]
    no_flip_model = [{"commander_turn": 3}]
    diagnostic.mark_declared_gate(no_flip_model, GATE, [])
    assert no_flip_model[0]["gate_declared"] is None


def test_a_route_is_read_over_the_gate_cleared_games_only_with_its_own_win():
    """PROVED RED by counting the route over every game, and by reading any kill as its win."""
    rows = _rows()
    diagnostic.mark_declared_gate(rows, GATE, [{"label": ACCESS}])
    got = diagnostic.routes(rows, ROUTES, [{"label": ACCESS}])
    assert got["cleared_n"] == 3
    ap, board = got["Approach ready"], got["board"]
    assert (ap["setup"]["rate"], ap["setup"]["n"]) == (round(2 / 3, 4), 3)
    assert ap["converts"]["rate"] == 0.5 and ap["converts"]["n"] == 2       # the Approach kill only
    assert ap["converts_not_set"]["rate"] == 0.0                            # its kill was by life
    assert board["setup"]["rate"] == round(1 / 3, 4) and board["converts"]["rate"] == 1.0
    assert got["any"]["rate"] == 1.0
    # an unanswerable game makes the whole reading absent, never a zero
    rows[0]["gate_declared"] = None
    assert diagnostic.routes(rows, ROUTES, [{"label": ACCESS}]) is None


def test_route_rows_resolve_by_name_and_are_read_on_both_lists():
    rows = net_change.all_rows()
    assert rows["route set up: board"] == ("route set up: board", "routes", "board", "setup", 1)
    assert "route wins once set up: board" in rows and "route set up: " not in rows
    cell = lambda r, n: {"rate": r, "ci95": [r - .01, r + .01], "n": n}
    a = {"routes": {"board": {"setup": cell(.12, 3000), "converts": cell(.58, 360), "conditions": ["x"], "win": "life"}}}
    b = {"routes": {"board": {"setup": cell(.28, 3000), "converts": cell(.58, 840), "conditions": ["x"], "win": "life"}}}
    got = {r["measure"]: r for r in net_change.route_rows(a, b)}
    assert got["route set up: board"]["verdict"] == "better"
    assert got["route wins once set up: board"]["verdict"] == "noise"
    assert net_change._cell(b, *rows["route set up: board"][1:4]) == b["routes"]["board"]["setup"]


def test_routes_need_a_gate_and_say_what_they_hold():
    assert _validate_routes({"gate": GATE, "targets": [{"label": ACCESS}], "routes": ROUTES}) == []
    errs = _validate_routes({"targets": [], "routes": [{"name": "any", "why": "", "win": "nope",
                                                        "all": [{"any": [{"window_reach": 6}]}]}]})
    assert any("declare a `gate`" in e for e in errs) and any("taken" in e for e in errs)
    assert any("win" in e for e in errs) and any("two or more" in e for e in errs)


def test_a_route_cell_too_small_for_any_difference_reads_noise_not_a_crash():
    """A wipe at T5 leaves a handful of games past the gate, so a route's "converts" cell can be
    two games: no difference is detectable and its MDE is None. `stress --sweep` crashed on it
    (2026-12-17). PROVED RED by restoring `max(diagnostic.mde(ca), diagnostic.mde(cb))`."""
    cell = lambda r, n: {"rate": r, "ci95": [max(0, r - .3), min(1, r + .3)], "n": n}
    a = {"routes": {"board": {"setup": cell(.40, 3000), "converts": cell(.9, 900), "conditions": ["x"], "win": "life"}}}
    b = {"routes": {"board": {"setup": cell(.05, 3000), "converts": cell(1.0, 2), "conditions": ["x"], "win": "life"}}}
    got = {r["measure"]: r for r in net_change.route_rows(a, b)}
    small = got["route wins once set up: board"]
    assert small["mde"] is None and small["verdict"] == "noise"
    assert got["route set up: board"]["verdict"] == "worse"


# ── A DECK'S SIGNS (2026-12-17, Glarb: a leading read over every game, a row a KPI or a
#    guardrail may name) ──

SIGNS = [{"name": "army by T5", "why": "w", "all": [{"series": "board_power_by_turn", "turn": 5, "min": 6}]}]


def test_a_sign_is_read_on_every_game_and_pairs_two_lists():
    """PROVED RED three ways: `signs` returning None (no block), `per_game` dropping the marks
    (the row reads unpaired), and `_Rows` not resolving the prefix (the row is unknown)."""
    a_games = [_game(power=p) for p in (0, 2, 6, 9, 4, 7, 1, 8) * 10]
    b_games = [_game(power=p + 3) for p in (0, 2, 6, 9, 4, 7, 1, 8) * 10]
    sa, sb = diagnostic.signs(a_games, SIGNS, []), diagnostic.signs(b_games, SIGNS, [])
    assert sa["army by T5"]["rate"] == 0.5 and sb["army by T5"]["rate"] == 0.625
    a = {"signs": sa, "_games": diagnostic.per_game(a_games)}
    b = {"signs": sb, "_games": diagnostic.per_game(b_games)}
    row = {r["measure"]: r for r in net_change.sign_rows(a, b)}["sign: army by T5"]
    assert row["verdict"] == "better" and row["method"].startswith("paired")
    assert net_change.all_rows()["sign: army by T5"] == ("sign: army by T5", "signs", "army by T5", None, +1)
    # a game that cannot answer makes the sign absent, never a zero
    assert diagnostic.signs([{"commander_turn": 3}], SIGNS, []) is None


def test_a_guardrail_may_name_a_sign_the_profile_declares():
    from manamap.pilot.validate_goldfish_targets import _validate_guardrails, _validate_signs
    doc = {"signs": SIGNS, "guardrails": [{"row": "sign: army by T5", "why": "w"}]}
    assert _validate_signs(doc) == [] and _validate_guardrails(doc) == []
    assert any("why is empty" in e for e in _validate_signs({"signs": [dict(SIGNS[0], why="")]}))


def test_a_sign_reads_as_a_share_on_the_goldfish_page_and_in_its_findings():
    """A sign is a rate over every game. No registry entry says so, and left unitless the
    page and the goldfish read printed Glarb's 35% as "0.4" (2026-12-18). PROVED RED by
    dropping the `signs` branch in `experiments._profile_row`."""
    from manamap.pilot import experiments, gf_read
    reading = {"slug": "x", "signs": {"army by T5": {"rate": 0.35, "ci95": [0.34, 0.36], "n": 10000}}}
    row = experiments._profile_row(reading, "secondary", "sign: army by T5")
    assert row["unit"] == "rate" and row["rate"] == 0.35
    text = gf_read._row_finding("kpi", row)["text"]
    assert "35%" in text and "34% to 36%" in text and "0.4" not in text
