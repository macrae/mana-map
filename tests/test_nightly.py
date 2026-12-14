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


def test_a_commander_check_in_comes_due_until_the_list_catches_up():
    checkins = ("2027-03-08", "2027-06-21")
    assert nightly.commander_update(datetime.date(2027, 3, 7), checkins, "2026-12-14") == []
    due = nightly.commander_update(datetime.date(2027, 3, 8), checkins, "2026-12-14")
    assert [f["key"] for f in due] == ["commander-update:2027-03-08"]
    later = nightly.commander_update(datetime.date(2027, 7, 1), checkins, "2026-12-14")
    assert [f["key"] for f in later] == ["commander-update:2027-06-21"]
    assert nightly.commander_update(datetime.date(2027, 3, 9), checkins, "2027-03-08") == []


def test_the_outclassed_nudge_counts_only_decks_under_construction():
    items = [{"card": "A", "tier": 2}, {"card": "B", "tier": 0}, {"card": "A", "tier": 2}]
    got = nightly.outclassed_front(items)
    assert "2 unchecked" in got[0]["text"] and "1 card" in got[0]["text"]
    assert nightly.outclassed_front([{"card": "B", "tier": 0}]) == []


def test_the_nightly_run_runs_nothing_heavy_unless_asked_to_catch_up(monkeypatch, capsys, tmp_path):
    """The findings feed stays light: only `--catch-up` re-reads a deck (2026-12-14, the pilot:
    the fleet re-reads at night, not while a deck is being iterated). PROVED RED by calling
    `catch_up` unconditionally in `main_nightly`."""
    import argparse
    from manamap.pilot import nightly
    called = []
    monkeypatch.setattr(nightly, "catch_up", lambda **k: called.append(1) or [])
    monkeypatch.setattr(nightly, "run", lambda **k: ([], []))
    monkeypatch.setattr(nightly, "load_json", lambda p: {})
    monkeypatch.setattr(nightly, "FINDINGS", tmp_path / "findings.json")
    nightly.main_nightly(argparse.Namespace(dry_run=True, notify=False, catch_up=False))
    assert called == []
    monkeypatch.setattr(nightly, "stale_profiled", lambda: [])
    nightly.main_nightly(argparse.Namespace(dry_run=True, notify=False, catch_up=True))
    assert called == []                                   # a dry run never re-reads
    nightly.main_nightly(argparse.Namespace(dry_run=False, notify=False, catch_up=True))
    assert called == [1]


# ── the catch-up (2026-12-14) ──────────────────────────────────────────────────────────────

def _catch(stale, dirty=(), busy=(), fail_at=None, clock=None):
    from manamap.pilot import nightly
    ran, committed = [], []

    def run(argv):
        ran.append(argv)
        return (1, "boom\nit broke") if fail_at and argv[0] == fail_at else (0, "ok")
    got = nightly.catch_up(stale=stale, run=run, dirty=lambda s: s in dirty,
                           commit=lambda s, w, m: committed.append(s) or (0, ""),
                           busy=lambda: list(busy), clock=clock or (lambda: 0.0), model="abc")
    return got, ran, committed


def test_the_catch_up_rereads_each_stale_deck_in_turn_and_commits_it():
    got, ran, committed = _catch([("a", "older model"), ("b", "older list")])
    assert [r[0] for r in ran] == ["regen", "stress", "experiments"] * 2
    assert ran[0] == ["regen", "--slug", "a"] and ran[3] == ["regen", "--slug", "b"]
    assert committed == ["a", "b"]
    assert [g["state"] for g in got] == ["done", "done"]


def test_the_catch_up_never_sweeps_uncommitted_work_and_stops_on_a_failure():
    got, ran, committed = _catch([("a", "older model"), ("b", "older model")], dirty={"a"},
                                 fail_at="stress")
    assert all(r[-1] != "a" and "a" not in r for r in ran)       # the dirty deck is never run
    assert committed == []                                     # a failed deck is not committed
    assert [g["state"] for g in got] == ["skipped", "failed"]
    assert "stress" in got[1]["text"]


def test_the_catch_up_stands_down_beside_another_heavy_job_and_out_of_time():
    got, ran, _ = _catch([("a", "older model")], busy=["pytest -n 8"])
    assert ran == [] and got[0]["state"] == "deferred"
    ticks = iter([0.0, 0.0, 10 ** 6])
    got, ran, _ = _catch([("a", "older model"), ("b", "older model")], clock=lambda: next(ticks))
    assert [g["state"] for g in got] == ["done", "deferred"]


def test_only_live_profiled_decks_on_an_older_reading_are_chosen():
    from manamap.pilot import nightly
    rows = {"a": [{"stage": "goldfish", "state": "present", "older_model": {"stamp": "x"}}],
            "b": [{"stage": "goldfish", "state": "STALE"}],
            "c": [{"stage": "goldfish", "state": "present"}],
            "d": [{"stage": "goldfish", "state": "present", "older_model": {"stamp": "x"}}]}
    got = nightly.stale_profiled(decks=["a", "b", "c", "d"], status=rows.get,
                                 profiled=lambda s: s != "d")
    assert got == [("a", "older model"), ("b", "older list")]
