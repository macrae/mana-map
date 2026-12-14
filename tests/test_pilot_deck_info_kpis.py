"""info.json's `kpis` block (2026-12-14): the fleet row's gate and outcome, read off the
goldfish page's own dashboard and printed by the workbench."""
from __future__ import annotations

from manamap.pilot import deck_info, experiments


def _dash(kpis, **reading):
    return {"kpis": kpis, "reading": reading}


GATE = {"tier": "primary", "name": "the gate", "row": "the deck's own gate", "rate": 0.42,
        "ci95": [0.41, 0.43], "n": 10000, "sets_up": {"win": "killed by T10"}}
OTHER = {"tier": "secondary", "name": "cards seen", "row": "cards seen by T5", "rate": 0.9, "ci95": [0.8, 1.0], "n": 10}
WIN = {"tier": "secondary", "name": "the win", "row": "killed by T10", "rate": None, "absent": "not read"}


def test_the_outcome_is_the_row_the_gate_sets_up_and_an_absent_one_stays_absent(monkeypatch):
    monkeypatch.setattr(experiments, "dashboard", lambda slug: _dash([GATE, OTHER, WIN], stale_model=True))
    k = deck_info._kpis("x")
    assert k["gate"]["rate"] == 0.42 and k["gate"]["ci95"] == [0.41, 0.43]
    assert k["outcome"]["row"] == "killed by T10"
    assert "rate" not in k["outcome"] and k["outcome"]["absent"] == "not read"
    assert k["stale_model"] is True and k["stale_list"] is False


def test_a_deck_with_no_declared_gate_has_no_block(monkeypatch):
    monkeypatch.setattr(experiments, "dashboard", lambda slug: _dash([OTHER]))
    assert deck_info._kpis("x") is None


def test_a_dashboard_that_fails_does_not_break_the_page(monkeypatch):
    def boom(slug):
        raise RuntimeError("no reading")
    monkeypatch.setattr(experiments, "dashboard", boom)
    assert deck_info._kpis("x") is None
