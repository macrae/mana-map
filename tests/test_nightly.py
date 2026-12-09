"""The nightly run and the findings feed (roadmap Epic 7, 2026-12-09): deterministic
sources, a finding is a STATE keyed stably, a source failing never sinks the run."""

import datetime
from pathlib import Path

from manamap.pilot import nightly

ROOT = Path(__file__).resolve().parents[1]
TODAY = datetime.date(2026, 12, 9)


def _set(code, when, kind="expansion", n=100, **kw):
    return {"code": code, "name": code.upper(), "released_at": when, "set_type": kind,
            "card_count": n, **kw}


def test_only_a_set_after_the_corpus_is_news():
    have = {"old": {"released_at": "2026-11-01"}}
    sets = [_set("old", "2026-11-01"),                  # held
            _set("rep", "2003-01-01"),                  # reprint-only, before the corpus
            _set("new", "2026-11-20"),                  # released since: news
            _set("pre", "2026-12-20"),                  # previewing inside the horizon
            _set("far", "2027-06-01"),                  # too far out
            _set("tok", "2026-11-21", kind="token"),    # not a card set
            _set("dig", "2026-11-22", digital=True)]
    got, note = nightly.new_sets(TODAY, fetch=lambda: sets, have=have,
                                 since=datetime.date(2026, 11, 10))
    assert note is None
    assert sorted(f["key"] for f in got) == ["set:new", "set:pre"]
    assert "previewing" in [f for f in got if f["key"] == "set:pre"][0]["text"]


def test_offline_is_a_note_never_a_crash():
    def boom():
        raise OSError("no network")
    got, note = nightly.new_sets(TODAY, fetch=boom, have={}, since=None)
    assert got == [] and "skipped" in note


def test_a_failing_source_never_sinks_the_run():
    def bad():
        raise RuntimeError("broken")
    found, notes = nightly.run(TODAY, sources={
        "bad": bad, "good": lambda: ([{"key": "k", "text": "t"}], None)})
    assert [f["key"] for f in found] == ["k"] and "bad: failed" in notes[0]


def test_a_finding_is_a_state_open_then_resolved_and_ack_holds_until_it_changes():
    f = {"key": "debrief:x", "kind": "new-games", "deck": "x", "text": "1 game", "act": "a"}
    state, fresh = nightly.merge({}, [f], "t1")
    assert fresh == ["debrief:x"] and state["debrief:x"]["status"] == "open"
    state, fresh = nightly.merge(state, [f], "t2")
    assert fresh == [] and state["debrief:x"]["first_seen"] == "t1"
    state["debrief:x"]["acked"] = True
    state, _ = nightly.merge(state, [f], "t3")
    assert nightly.open_findings(state) == []                       # acked stays hidden
    state, fresh = nightly.merge(state, [{**f, "text": "2 games"}], "t4")
    assert fresh == ["debrief:x"] and len(nightly.open_findings(state)) == 1
    state, _ = nightly.merge(state, [], "t5")
    assert state["debrief:x"]["status"] == "resolved"


def test_planned_studies_come_due_on_their_day():
    plan = [{"deck": "sharknado", "question": "does the new set change the wheel?",
             "on": "2026-12-01"}, {"deck": "edgar", "question": "later", "on": "2027-02-01"}]
    got = nightly.planned_studies(TODAY, planned=plan)
    assert [f["deck"] for f in got] == ["sharknado"] and "study sharknado new" in got[0]["act"]


def test_the_outclassed_nudge_counts_only_decks_under_construction():
    items = [{"card": "A", "tier": 2}, {"card": "B", "tier": 0}, {"card": "A", "tier": 2}]
    got = nightly.outclassed_front(items)
    assert "2 unchecked" in got[0]["text"] and "1 card" in got[0]["text"]
    assert nightly.outclassed_front([{"card": "B", "tier": 0}]) == []


def test_the_nightly_run_spends_nothing():
    src = (ROOT / "src/manamap/pilot/nightly.py").read_text()
    for banned in ("claude", "anthropic", "openai", "regen", "simulate", "train"):
        assert f"import {banned}" not in src and f'"{banned}' not in src.lower().replace('"claude-', '')
    plist = (ROOT / "tools/launchd/com.manamap.nightly.plist").read_text()
    assert "<string>nightly</string>" in plist and "__REPO__" in plist
