"""The goldfish read (2026-12-12): an agent's commentary over one deck's goldfish page. The
findings are computed from the dashboard; the prose may cite only them and quote only their
figures; a merge takes whitelisted prose and nothing else."""

import json

import pytest

from manamap.pilot import gf_read as gr


def _cell(rate, n=1000):
    return {"rate": rate, "ci95": [round(rate - .02, 4), round(rate + .02, 4)], "n": n}


def _dash():
    return {
        "reading": {"decklist_sha256": "a" * 64, "model_version": "m1", "iterations": 1000},
        "kpis": [
            {"tier": "primary", "name": "the gate", "row": "the deck's own gate", "unit": "rate",
             "better_is": "higher", **_cell(.4439),
             "parts": [{"label": "commander out by T6", **_cell(.4439)}],
             "sets_up": {"win": "killed by T7", "cleared": _cell(.75, 444), "missed": _cell(.32, 556)}},
            {"tier": "secondary", "name": "the win", "row": "killed by T7", "unit": "rate",
             "better_is": "higher", **_cell(.51),
             "curve": [{"turn": str(t), **_cell(t / 20)} for t in range(1, 11)]},
            {"tier": "secondary", "name": "blind", "row": "tokens made by T8",
             "absent": "the channel is off"}],
        "guardrails": [{"tier": "guardrail", "row": "mulliganed", "unit": "rate",
                        "better_is": "lower", **_cell(.22)}],
        "stress": [
            {"label": "wipe before turn 6", "run": {
                "kind": "stress", "label": "wipe before turn 6", "iterations": 400, "stale": False,
                "landed": {"landed_share": .9},
                "rows": [{"row": "killed by T7", "champion": .51, "branch": .08, "delta": -.43,
                          "ci95_diff": [-.46, -.40], "verdict": "worse"}]}},
            {"label": "counterspell on X", "run": None, "absent": "X is not in this list"}],
        "experiments": {"runs": []},
    }


def _doc(prose=None):
    fs = [{"id": f"G-0000000a-{i:02d}", **f} for i, f in enumerate(gr.findings(_dash()), 1)]
    doc = {"slug": "x", "findings": fs, "findings_sha256": "f" * 64}
    if prose:
        doc.update(prose=prose, written_for={"findings_sha256": "f" * 64})
    return doc


def _prose(**over):
    return {"headline": "The gate is cleared in under half of games, and those are the games that win early.",
            "headline_cites": ["G-0000000a-01"],
            "sections": [
                {"title": "What the gate buys",
                 "body": "Cleared, the deck kills by turn seven 75% of the time against 32%.",
                 "cites": ["G-0000000a-03"]},
                {"title": "What breaks it",
                 "body": "A wipe takes the kill from 51% to 8%.", "cites": ["G-0000000a-09"]}],
            "open_questions": [{"question": "Does the deck rebuild after the wipe?",
                                "settled_by": "stress", "cites": ["G-0000000a-09"]}],
            **over}


def _sec(body, cites=("G-0000000a-01",), title="A thought"):
    return [{"title": title, "body": body, "cites": list(cites)},
            {"title": "Another", "body": "Nothing with a figure.", "cites": ["G-0000000a-01"]}]


def test_the_page_becomes_findings_and_an_absent_figure_stays_absent():
    """PROVED RED by giving the unread row a rate of zero."""
    by_kind = {}
    for f in gr.findings(_dash()):
        by_kind.setdefault(f["kind"], []).append(f)
    assert [f["row"] for f in by_kind["kpi"]] == ["the deck's own gate", "killed by T7",
                                                  "tokens made by T8"]
    blind = by_kind["kpi"][2]
    assert "rate" not in blind and blind["absent"] == "the channel is off"
    (su,) = by_kind["sets_up"]
    assert (su["cleared"]["rate"], su["missed"]["rate"], su["gap"]) == (.75, .32, .43)
    assert by_kind["curve"][0]["by_turn"]["7"] == .35
    (did,) = by_kind["stress_did"]                    # what the hit did is a finding too
    assert did["did"] == {"landed_share": .9} and did["label"] == "wipe before turn 6"
    (hit,) = by_kind["stress"]
    assert (hit["clean"], hit["changed"], hit["delta"], hit["landed_share"]) == (.51, .08, -.43, .9)
    assert by_kind["stress_absent"][0]["absent"] == "X is not in this list"
    assert all(f["text"] for kind in by_kind.values() for f in kind)


def test_prose_that_holds_to_its_findings_passes():
    assert gr.validate(_doc(_prose())) == []
    assert gr.validate(_doc()) == []                       # no prose yet is not an error


@pytest.mark.parametrize("change", [
    {"sections": _sec("The gate is cleared in 61% of games.")},                 # not the finding's
    {"sections": _sec("The kill falls to 8%.")},                                # another finding's
    {"sections": _sec("Cleared in 44%.", cites=["G-0000000a-99"])},             # no such finding
    {"sections": _sec("It reads 44%, between 42% and 46%, over 1000 games.")},  # a recital
    {"sections": _sec("Cleared in 44% of games (G-0000000a-01).")},             # an id in the sentence
    {"sections": _sec("Fine.", title="The 44% gate")},                          # a figure in a title
    {"sections": _sec("Fine.")[:1]},                                            # one thought is not a read
    {"sections": _sec(" ".join(["word"] * 120))},
    {"headline": "It wins 44% of 1000 games in 51% of them.", "headline_cites": ["G-0000000a-01", "G-0000000a-04"]},
    {"open_questions": [{"question": "Why?", "settled_by": "vibes", "cites": ["G-0000000a-01"]}]},
    {"verdict": "cut the wipe"},
])
def test_prose_that_leaves_its_findings_is_refused(change):
    """PROVED RED by letting a number through when any finding carries it, cited or not."""
    assert gr.validate(_doc(_prose(**change)))


def test_a_thousands_comma_is_one_figure():
    prose = _prose(headline="Over 1,000 games the gate is cleared in 44%.")
    assert gr.validate(_doc(prose)) == []


def test_a_merge_takes_the_prose_alone_and_new_prose_is_unreviewed(tmp_path, monkeypatch):
    """PROVED RED by keeping the old review beside new prose."""
    skel = {"slug": "x", "stamp": {"decklist_sha256": "a" * 64, "model_version": "m1",
                                   "iterations": 1000},
            "findings": _doc()["findings"], "findings_sha256": "f" * 64}
    monkeypatch.setattr(gr, "deck_dir", lambda slug: tmp_path)
    monkeypatch.setattr(gr, "skeleton", lambda slug, dash=None: dict(skel))
    out = tmp_path / ".agent-out"
    out.mkdir()
    (out / gr.AGENT_FILE).write_text(json.dumps(
        {"prose": _prose(), "findings": [{"id": "G-invented", "text": "made up"}]}))
    _, doc = gr.merge("x")
    assert [f["id"] for f in doc["findings"]] == [f["id"] for f in skel["findings"]]
    assert gr.current(doc) and not gr.reviewed(doc)
    (out / gr.SKEPTIC_FILE).write_text(json.dumps({"verdict": "pass", "objections": [], "rounds": 2}))
    _, doc = gr.merge("x", verifier=True)
    assert gr.reviewed(doc)
    # The reading moves: the prose is kept, and is no longer current or reviewed.
    moved = gr.with_prose({**skel, "findings_sha256": "e" * 64}, doc)
    assert moved["prose"] == doc["prose"] and not gr.current(moved) and not gr.reviewed(moved)
    # New prose drops the old verdict; prose that leaves the findings writes nothing.
    _, doc = gr.merge("x")
    assert "review" not in doc and not gr.reviewed(doc)
    before = (tmp_path / gr.ARTIFACT).read_text()
    (out / gr.AGENT_FILE).write_text(json.dumps({"prose": _prose(headline="It wins 99%.")}))
    with pytest.raises(SystemExit):
        gr.merge("x")
    assert (tmp_path / gr.ARTIFACT).read_text() == before
    # Prose in the shape before sections is not carried forward: it cannot be shown.
    old = {"prose": {"headline": "h", "read": "r"}, "written_for": {"findings_sha256": "f" * 64}}
    assert "prose" not in gr.with_prose(skel, old)
    with pytest.raises(SystemExit):                       # a review of prose for another reading
        monkeypatch.setattr(gr, "skeleton", lambda slug, dash=None: {**skel, "findings_sha256": "e" * 64})
        gr.merge("x", verifier=True)


def test_a_mean_under_one_is_not_read_as_a_share():
    """PROVED RED by taking the unit from the size of the figure: a hoard of 0.84 Treasures
    was printed as 84%."""
    run = {"kind": "stress", "label": "a hit", "rows": [
        {"row": "hoard @T6", "champion": .84, "branch": .39, "delta": -.45, "verdict": "worse"},
        {"row": "killed by T8", "champion": .57, "branch": .17, "delta": -.40, "verdict": "worse"}]}
    hoard, kill = gr._run_findings(run)
    assert (hoard["unit"], kill["unit"]) == ("mean", "rate")
