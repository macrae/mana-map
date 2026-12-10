"""Outclassed by, validated (roadmap Epic 5, 2026-12-09).

The embedding nominates, a rules check decides: the queue is the index's pairs minus
every pair recorded, decks under construction first; a record is pass or fail, fails
are kept and never rechecked; the viewer reads only the passes.
"""

import json
from pathlib import Path

import pytest

from manamap.pilot import outclassed, validate_outclassed

ROOT = Path(__file__).resolve().parents[1]

INDEX = {
    "Old Dork": {"compare_with": [
        {"name": "Llanowar Elves", "strength": 0.8, "gains": ["costs 1 less"], "costs": []},
        {"name": "Big Ramp", "strength": 0.9, "gains": ["ramp"], "costs": ["costs 2 more"]}]},
    "Deck Card": {"compare_with": [{"name": "Better Card", "strength": 0.3, "gains": []}]},
    "Pinned Card": {"compare_with": [{"name": "Rival", "strength": 0.1}]},
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(outclassed, "RECORDS", tmp_path / "records.jsonl")
    monkeypatch.setattr(outclassed, "VALIDATED", tmp_path / "validated.json")
    return tmp_path


def _pass(card="Old Dork", by="Llanowar Elves", **kw):
    v = {"card": card, "by": by, "verdict": "pass", "kind": "same-for-less", "impact": "small",
         "reason": "both tap for G; Llanowar Elves costs one less", "rules": []}
    v.update(kw)
    return v


def test_the_queue_puts_decks_under_construction_first_then_clean_pairs():
    q = outclassed.queue(index=INDEX, records=[], tiers={"Deck Card": 2}, pins=["Pinned Card"],
                         pool={}, oracle={}, kws={})
    order = [(i["card"], i["by"]) for i in q]
    assert order[0] == ("Pinned Card", "Rival")                    # a pin leads
    assert order[1] == ("Deck Card", "Better Card")                # under construction next
    # within a tier, a pair with no listed cost beats a stronger one with a cost
    assert order.index(("Old Dork", "Llanowar Elves")) < order.index(("Old Dork", "Big Ramp"))


def test_a_recorded_pair_leaves_the_queue_for_good(store):
    outclassed.record([_pass(verdict="fail", kind=None, impact=None, reason="different jobs")],
                      checker="test")
    q = outclassed.queue(index=INDEX, tiers={}, pins=[], pool={}, oracle={}, kws={})
    assert ("Old Dork", "Llanowar Elves") not in [(i["card"], i["by"]) for i in q]
    with pytest.raises(SystemExit, match="never rechecked"):
        outclassed.record([_pass()], checker="test")


@pytest.mark.parametrize("change, says", [
    ({"verdict": "maybe"}, "pass or fail"),
    ({"kind": "cheaper"}, "a pass needs a kind"),
    ({"impact": "huge"}, "a pass needs an impact"),
    ({"reason": ""}, "no reason"),
    ({"reason": "x" * 601}, "over 600"),
])
def test_a_bad_verdict_is_refused_and_the_batch_writes_nothing(store, change, says):
    with pytest.raises(SystemExit, match=says):
        outclassed.record([_pass(card="Deck Card", by="Better Card"), _pass(**change)],
                          checker="test")
    assert outclassed.read_records() == []


def test_a_fail_keeps_no_kind_or_impact(store):
    outclassed.record([_pass(verdict="fail", reason="different jobs")], checker="test")
    rec = outclassed.read_records()[0]
    assert rec["kind"] is None and rec["impact"] is None


def test_the_viewer_reads_only_passes(store):
    outclassed.record([_pass(), _pass(card="Deck Card", by="Better Card", verdict="fail",
                                      reason="different jobs")], checker="test")
    doc = outclassed.render()
    assert list(doc["cards"]) == ["Old Dork"]
    assert doc["cards"]["Old Dork"][0]["by"] == "Llanowar Elves"
    assert doc["meta"] == {"checked": 2, "passed": 1, "rubric": "docs/outclassed-rubric.md"}


def test_the_gate_holds_the_export_to_the_records(store, monkeypatch, capsys):
    outclassed.record([_pass()], checker="test")
    errors, _ = validate_outclassed.validate()
    assert any("validated.json does not" in e for e in errors)
    outclassed.export()
    assert validate_outclassed.validate()[0] == []
    store.joinpath("validated.json").write_text(json.dumps({"cards": {}, "meta": {}}))
    assert any("not what the records render" in e for e in validate_outclassed.validate()[0])


@pytest.mark.regression          # reads the TRACKED records; the unit tier runs on an empty data dir
def test_the_tracked_export_is_what_the_tracked_records_render():
    path = ROOT / "data" / "outclassed" / "validated.json"
    if not path.exists():
        pytest.skip("no outclassed export in this checkout")
    assert json.loads(path.read_text()) == json.loads(json.dumps(outclassed.render(),
                                                                 sort_keys=True))


def test_the_checker_never_passes_on_a_guess_and_the_rubric_names_three_kinds():
    charter = (ROOT / ".claude/agents/outclassed-checker.md").read_text()
    rubric = (ROOT / "docs/outclassed-rubric.md").read_text()
    assert "Never pass on a guess" in charter and "Never write a file" in charter
    for kind in outclassed.KINDS:
        assert f"`{kind}`" in rubric and kind in charter
    for impact in outclassed.IMPACTS:
        assert f"`{impact}`" in rubric


def test_the_viewer_labels_the_index_a_nomination():
    js = (ROOT / "viz/js/mana-map.js").read_text()
    assert "outclassed/validated.json" in js
    assert "rules-checked" in js and "unchecked candidate" in js


def test_the_site_ships_the_checked_records():
    from manamap import site
    assert "outclassed/validated.json" in site.DATA_FILES


POOL = {"A": {"type_line": "Creature — Elf", "cmc": 3, "legal": True},
        "Cheap": {"type_line": "Artifact Creature — Elf", "cmc": 2, "legal": True},
        "Far": {"type_line": "Creature — Elf", "cmc": 0, "legal": True},
        "Spell": {"type_line": "Instant", "cmc": 1, "legal": True},
        "Banned": {"type_line": "Creature", "cmc": 1, "legal": False}}
KWS = {"A": {"keywords": ["Flash", "Scry"]}, "Cheap": {"keywords": ["Flash", "Flying"]},
       "Far": {"keywords": ["Flash"]}, "Spell": {"keywords": []}}


@pytest.mark.parametrize("by, extra, says", [
    ("Cheap", {}, None),                                         # an artifact creature is a creature
    ("Spell", {}, "a creature against a non-creature"),
    ("Banned", {}, "not Commander-legal"),
    ("Far", {}, "3 mana apart"),
    ("Cheap", {"costs": ["discard"]}, "lists a cost"),
    ("Cheap", {"also_differs": ["tokens"]}, "different function (tokens)"),
    ("Nobody", {}, "cannot read"),
])
def test_the_free_screen_holds_back_what_the_card_data_rules_out(by, extra, says):
    got = outclassed.screen({"card": "A", "by": by, **extra}, POOL, {}, KWS)
    assert got is None if says is None else says in got


def test_a_lost_keyword_or_uncounterable_is_screened_and_action_words_are_not():
    kws = {**KWS, "Cheap": {"keywords": ["Flying"]}}
    assert outclassed.screen({"card": "A", "by": "Cheap"}, POOL, {}, kws) == "B lacks flash"
    oracle = {"A": "This spell can't be countered."}
    kws = {**KWS, "A": {"keywords": ["Scry"]}}               # scry is not a loss that counts
    assert "uncounterable" in outclassed.screen({"card": "A", "by": "Cheap"}, POOL, oracle, kws)


def test_next_never_offers_a_screened_pair():
    q = outclassed.queue(index=INDEX, records=[], tiers={}, pins=[], pool={}, oracle={}, kws={})
    assert q and all(i["screen"] for i in q)                 # nothing readable: all held


TWIN_POOL = {
    "Cancel": {"type_line": "Instant", "cmc": 3, "mana_cost": "{1}{U}{U}", "legal": True, "color_identity": ["U"]},
    "Counterspell": {"type_line": "Instant", "cmc": 2, "mana_cost": "{U}{U}", "legal": True, "color_identity": ["U"]},
    "Shock": {"type_line": "Instant", "cmc": 1, "mana_cost": "{R}", "legal": True, "color_identity": ["R"]},
    "Lightning Bolt": {"type_line": "Instant", "cmc": 1, "mana_cost": "{R}", "legal": True, "color_identity": ["R"]},
    "Spark": {"type_line": "Instant", "cmc": 0, "mana_cost": "{0}", "legal": True, "color_identity": ["R"]},
    "Gold Counter": {"type_line": "Instant", "cmc": 1, "mana_cost": "{U}{B}", "legal": True, "color_identity": ["U", "B"]},
    "Banned Counter": {"type_line": "Instant", "cmc": 1, "mana_cost": "{U}", "legal": False, "color_identity": ["U"]},
}
TWIN_ORACLE = {
    "Cancel": "Counter target spell.", "Counterspell": "Counter target spell.",
    "Shock": "Shock deals 2 damage to any target. (Reminder text 9.)",
    "Lightning Bolt": "Lightning Bolt deals 3 damage to any target.",
    "Spark": "Spark deals 1 damage to any target.",
    "Gold Counter": "Counter target spell.", "Banned Counter": "Counter target spell.",
}


def test_text_twins_find_the_classics_the_index_never_nominated():
    got = {(a, b): s for a, b, s in outclassed.twins(TWIN_POOL, TWIN_ORACLE, {})}
    assert got[("Cancel", "Counterspell")] == "twin:exact"         # older, cheaper, same text
    assert got[("Shock", "Lightning Bolt")] == "twin:numbers"      # same cost, bigger number
    assert ("Lightning Bolt", "Shock") not in got                  # smaller is not better
    assert ("Shock", "Spark") not in got                           # cheaper AND smaller: no
    assert ("Cancel", "Gold Counter") not in got                   # outside A's colours
    assert ("Cancel", "Banned Counter") not in got                 # not Commander-legal
    assert ("Counterspell", "Cancel") not in got                   # dearer is not better


def test_twins_join_the_queue_ahead_of_the_index_within_a_tier():
    q = outclassed.queue(index={"Cancel": {"compare_with": [{"name": "Spark", "strength": 0.99}]}},
                         records=[], tiers={}, pins=[], pool=TWIN_POOL, oracle=TWIN_ORACLE, kws={})
    order = [(i["card"], i["by"], i["source"]) for i in q]
    assert order.index(("Cancel", "Counterspell", "twin:exact")) < order.index(("Cancel", "Spark", "index"))
