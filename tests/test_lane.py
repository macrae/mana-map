"""Lanes: the test fits the size of the change (roadmap 2.1, 2.2, 2.3, 2.5; 2026-12-09).

A change is sized before any simulation: one card is the judge's (no simulation), a
package goes through the goldfish as one unit unless it is blind or unreadable, an
overhaul waits for Forge. The study keeps the lane as a fact, and a decided call on a
change must carry one.
"""

import json

import pytest

from manamap.pilot import card_dossier, lane, study, validate_study


@pytest.fixture
def deck(tmp_path, monkeypatch):
    """A deck directory with a goldfish reading: one rate row, one mean row."""
    reading = {"output": {"kill_by_turn": {"10": {"rate": 0.40, "n": 10000}},
                          "damage_by_turn": {"10": {"rate": 100.0, "sd": 60.0, "n": 10000}}},
               "steam": {"extra_cards_by_turn": {"8": {"rate": 4.0, "sd": 3.0, "n": 10000}}}}
    (tmp_path / "diagnostic.json").write_text(json.dumps(reading))
    (tmp_path / "goldfish_targets.json").write_text("{}")
    monkeypatch.setattr(lane, "deck_dir", lambda slug, branch=None: tmp_path)

    state = {"blind": set()}

    def fake_coverage(slug, cards, branch=None):
        out = {"named": len(cards), "seen": [c for c in cards if c not in state["blind"]],
               "partial": [], "dark": [c for c in cards if c in state["blind"]],
               "invisible": [], "unknown": []}
        return out
    monkeypatch.setattr(card_dossier, "coverage", fake_coverage)
    return tmp_path, state


def test_size_boundaries():
    assert lane.size(1, 1) == "small"
    assert lane.size(1, 0) == "small"
    assert lane.size(2, 2) == "medium"
    assert lane.size(lane.PACKAGE_MAX, lane.PACKAGE_MAX) == "medium"
    assert lane.size(lane.PACKAGE_MAX + 1, 3) == "large"
    assert lane.size(2, 2, overhaul=True) == "large"


def test_p_seen_is_the_hypergeometric_chance():
    assert lane.p_seen(1, 1) == pytest.approx(7 / 99)
    assert lane.p_seen(0, 10) == 0
    assert lane.p_seen(3, 10) > lane.p_seen(1, 10) > lane.p_seen(1, 6)


def test_games_for_a_mean_shift_follow_the_normal_formula():
    # 2 (1.96 + 0.8416)^2 (sd/shift)^2 = 15.70 at shift = sd
    assert lane.games_for_mean_shift(10, 10) == 16
    assert lane.games_for_mean_shift(10, 0.01) is None          # beyond reach
    assert lane.games_for_mean_shift(10, 0) is None


def test_one_card_is_the_judges_with_no_simulation(deck):
    a = lane.assess("d", ["New"], ["Old"])
    assert (a["size"], a["lane"]) == ("small", "judgment")
    assert "no simulation" in a["reason"]


def test_a_readable_package_goes_through_the_goldfish_as_one_unit(deck):
    a = lane.assess("d", ["A", "B", "C"], ["X", "Y", "Z"])
    assert (a["size"], a["lane"]) == ("medium", "goldfish-package")
    kinds = {e["row"]: e["kind"] for e in a["estimate"]}
    assert kinds["killed by T10"] == "rate" and kinds["damage @T10"] == "mean"


def test_a_package_the_goldfish_cannot_see_is_argued_in_words(deck):
    _, state = deck
    state["blind"] = {"A", "B"}
    a = lane.assess("d", ["A", "B", "C"], ["X", "Y", "Z"])
    assert a["lane"] == "judgment"
    assert a["coverage"]["blind"] == ["A", "B"]
    assert "blind" in lane.fact_text(a)


def test_a_package_no_row_could_resolve_falls_back_to_judgment(deck, monkeypatch):
    monkeypatch.setattr(lane, "FLIP_CEILING", 1e-6)
    a = lane.assess("d", ["A", "B"], ["X", "Y"])
    assert a["lane"] == "judgment" and "noise" in a["reason"]


def test_an_overhaul_is_forge_deferred(deck):
    ins = [f"C{i}" for i in range(lane.PACKAGE_MAX + 1)]
    a = lane.assess("d", ins, ins)
    assert (a["size"], a["lane"]) == ("large", "forge-deferred")


def test_declared_kpis_replace_the_default_rows(deck):
    path, _ = deck
    (path / "goldfish_targets.json").write_text(json.dumps({"kpis": [
        {"name": "speed", "why": "w", "row": "damage @T10"},
        {"name": "commander damage", "why": "w", "row": None, "gap": "no channel"}]}))
    a = lane.assess("d", ["A", "B"], ["X", "Y"])
    assert [e["row"] for e in a["estimate"]] == ["damage @T10"]
    assert a["kpi_blind"] == ["commander damage"] and a["kpis_declared"]


def test_a_decided_branch_has_no_lane(monkeypatch):
    from manamap.pilot import deck_branch

    class Args:
        slug, branch, out, in_, overhaul, as_json = "d", "old-v1", None, None, False, False
    monkeypatch.setattr(deck_branch, "branch_state", lambda s, b: (deck_branch.MERGED, "merged"))
    with pytest.raises(SystemExit, match="decided branch"):
        lane.main(Args())


# ── the study keeps it ──────────────────────────────────────────────────────

def _decided(**kw):
    doc = {"id": "001", "slug": "d", "question": "q", "opened": validate_study.LANE_SINCE,
           "decklist_sha256": "x" * 64, "branch": None, "cards": ["Old", "New"],
           "swap": {"out": "Old", "in": "New"}, "facts": [], "contributions": [],
           "call": {"decision": "approve", "decided_by": ["pilot"], "pilot_words": "yes",
                    "reading": ""}}
    doc.update(kw)
    return doc


def _lane_errors(doc):
    errors, _ = validate_study.validate(doc, None)
    return [e for e in errors if "lane" in e]


def test_a_decided_call_on_a_change_needs_its_lane():
    assert _lane_errors(_decided())
    lane_fact = {"id": "S-00000000-01", "kind": "lane", "text": "lane judgment",
                 "tier": "data", "source": "lane.assess"}
    assert not _lane_errors(_decided(facts=[lane_fact]))


def test_the_lane_gate_spares_open_old_and_backfilled_studies():
    assert not _lane_errors(_decided(call={"decision": "open", "decided_by": [],
                                           "pilot_words": "", "reading": ""}))
    assert not _lane_errors(_decided(opened="2026-12-09"))
    assert not _lane_errors(_decided(backfilled=True))
    assert not _lane_errors(_decided(swap=None, branch=None))


def test_the_change_a_study_is_about():
    assert study._change("d", {"swap": {"out": "A", "in": "B"}}) == (["A"], ["B"])
    assert study._change("d", {"swap": None, "branch": None}) is None


def test_the_synthesis_template_names_every_step():
    doc = {"id": "001", "question": "q", "facts": [], "branch": None,
           "lane": {"lane": "judgment", "blind": ["Counterspell"]}}
    text = study.template(doc, "d")
    for head, _ in study.SYNTHESIS:
        assert head.upper() in text
    assert "Counterspell" in text and "NO LANE FACT" in text


def test_the_judge_may_decide_and_contribute():
    assert "card-judge" in study.DECIDED_BY and "card-judge" in study.AGENTS


def test_the_primary_kpi_leads_and_the_profile_names_the_guardrails(deck):
    path, _ = deck
    (path / "goldfish_targets.json").write_text(json.dumps({
        "kpis": [{"name": "cards", "why": "w", "row": "extra cards by T8"},
                 {"name": "speed", "why": "w", "row": "damage @T10", "tier": "primary"}],
        "guardrails": [{"row": "mulliganed", "why": "w"}],
        "stress": [{"kind": "wipe", "turn": 6, "why": "w"}]}))
    rows, _, declared = lane.kpi_rows("d")
    assert declared and [r for r, _ in rows] == ["damage @T10", "extra cards by T8"]
    prof = lane.profile("d")
    assert prof["primary"]["name"] == "speed"
    assert [k["name"] for k in prof["secondary"]] == ["cards"]
    assert prof["guardrails"] == ["mulliganed"] and prof["stress"][0]["kind"] == "wipe"


def test_a_deck_with_no_kpis_has_no_primary(deck):
    assert lane.profile("d")["primary"] is None


def test_a_route_row_is_sized_at_its_parts_turn(deck):
    """A declared route KPI ("route wins once set up: <name>") carries its part where a static
    row carries its turn; sizing one must not crash (heliod and meren studies, 2026-12-16)."""
    path, _ = deck
    reading = json.loads((path / "diagnostic.json").read_text())
    reading["routes"] = {"approach": {"setup": {"rate": 0.5, "n": 4000},
                                      "converts": {"rate": 0.6, "n": 2000}}}
    (path / "diagnostic.json").write_text(json.dumps(reading))
    (path / "goldfish_targets.json").write_text(json.dumps({"kpis": [
        {"name": "set up", "why": "w", "row": "route set up: approach"},
        {"name": "converts", "why": "w", "row": "route wins once set up: approach"}]}))
    a = lane.assess("d", ["A", "B"], ["X", "Y"])
    turns = {e["row"]: e.get("turn") for e in a["estimate"]}
    assert turns == {"route set up: approach": 6, "route wins once set up: approach": 10}


def test_a_study_on_a_branch_decided_before_its_call_needs_no_lane(monkeypatch):
    """A no-change call on a branch already rejected (meren 040, 2026-12-16): study._change
    sizes nothing for a decided branch, so the gate must not demand a lane it cannot have."""
    from manamap.pilot import deck_branch
    monkeypatch.setattr(study, "_branch_exists", lambda slug, b: True)
    monkeypatch.setattr(deck_branch, "branch_state", lambda s, b: (deck_branch.REJECTED, "r"))
    doc = _decided(swap=None, branch="curve-v1",
                   call={"decision": "no-change", "decided_by": ["pilot"],
                         "pilot_words": "close it", "reading": ""})
    errors, _ = validate_study.validate(doc, "d")
    assert not [e for e in errors if "lane" in e]
    monkeypatch.setattr(deck_branch, "branch_state", lambda s, b: (deck_branch.OPEN, "o"))
    monkeypatch.setattr(deck_branch, "diff", lambda s, b: {"add": ["New"], "out": ["Old"]})
    errors, _ = validate_study.validate(doc, "d")
    assert [e for e in errors if "lane" in e]
