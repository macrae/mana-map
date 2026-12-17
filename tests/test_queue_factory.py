"""THE R&D FACTORY (2026-12-16): capture → vet → rank → research → log →
iterate / merge / close, on the hypothesis queue (`data/queue.jsonl`).

Sean: "hypothesis are formed, they are vetted and prioritized and then queued for
research and investigation... and the R&D results get logged! then the results are
either picked up and iterated on, merged (if they contain recommendations), or
closed". Unit tests on a temporary queue; decks faked as in test_queue.py.
"""
import datetime

import pytest

from manamap import diagnostics
from manamap.pilot import deck_context, queue as q, validate_queue


@pytest.fixture
def qfile(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "PATH", tmp_path / "queue.jsonl")
    monkeypatch.setattr(q, "deck_dir", lambda slug: tmp_path if slug in ("gishath", "meren-recursion")
                        else tmp_path / "nope")
    monkeypatch.setattr(q, "last_played", lambda: {"gishath": datetime.date(2026, 12, 15),
                                                   "meren-recursion": datetime.date(2026, 12, 15)})
    # A queue line refreshes that deck's CONTEXT.md: never the real deck's from a test.
    monkeypatch.setattr(deck_context, "path", lambda slug: tmp_path / "contexts" / slug / "CONTEXT.md")
    return tmp_path / "queue.jsonl"


def hyp(method="data", frm=None, claim="Nothing in the 99 answers a no-board alt-win"):
    h = {"claim": claim, "expected_effect": "names the answer or says none",
         "test": {"method": method, "how": "read the 99's oracle text"}}
    if frm:
        h["from"] = frm
    return h


def vet(deck="gishath", source="context:gishath", **kw):
    return q.apply({"kind": "incubation", "deck": deck, "source": source, "hypotheses": [hyp(**kw)]})


def promote(qid):
    q.apply({"kind": "challenge", "items": [{"of": qid, "verdict": "promote", "reason": "testable"}]})


def result(qid, **extra):
    return q.apply({"kind": "result", "of": qid, "method": "data", "verdict": "supported",
                    "answer": "none in the 99", "evidence": ["data-analyst: card-search --oracle"], **extra})


def st(qid, today=None):
    return q.state_of(qid, q.read(), today)


# ── capture ───────────────────────────────────────────────────────────────────

def test_a_captured_idea_sits_in_the_inbox_and_never_expires(qfile):
    e = q.capture("gishath", "Why does the goldfish undersell Gishath?", "log:gishath/004", by="sean")
    assert e["id"] == "Q001" and st("Q001") == "INBOX"
    far = datetime.date.today() + datetime.timedelta(days=q.EXPIRE_DAYS * 3)
    assert st("Q001", far) == "INBOX", "an idea waits for the vet; it is never expired out of sight"
    assert [i["id"] for i in q.inbox(q.read())] == ["Q001"]
    assert q.items(q.read()) == {}, "an idea is not a hypothesis until the pod makes it one"


def test_ideas_and_hypotheses_share_one_id_space(qfile):
    q.capture("gishath", "a", "sean")
    vet()
    assert sorted(e["id"] for e in q.read() if e.get("id")) == ["Q001", "Q002"]


def test_a_capture_is_held_to_its_fields_and_writes_nothing_when_refused(qfile):
    for bad in (dict(text=" "), dict(source=""), dict(deck="no-such-deck")):
        kw = dict(deck="gishath", text="t", source="sean") | bad
        with pytest.raises(SystemExit):
            q.capture(**kw)
    assert q.read() == []


# ── vet ───────────────────────────────────────────────────────────────────────

def test_a_hypothesis_made_from_an_idea_takes_it_out_of_the_inbox(qfile):
    q.capture("gishath", "Can the deck stand a no-board alt-win?", "context:gishath")
    vet(frm=["Q001"])
    assert st("Q001") == "TAKEN" and st("Q002") == "INCUBATING"
    assert q.inbox(q.read()) == []


def test_from_must_name_a_live_idea(qfile):
    with pytest.raises(SystemExit, match="names no idea"):
        vet(frm=["Q009"])
    q.capture("gishath", "x", "sean")
    q.apply({"kind": "triage", "items": [{"of": "Q001", "reason": "duplicate of an answered question"}]})
    assert st("Q001") == "DROPPED"
    with pytest.raises(SystemExit, match="closed"):
        vet(frm=["Q001"])


def test_an_idea_takes_only_a_drop_or_a_kill(qfile):
    q.capture("gishath", "x", "sean")
    with pytest.raises(SystemExit, match="takes a drop or a kill"):
        q.apply({"kind": "challenge", "items": [{"of": "Q001", "verdict": "promote", "reason": "r"}]})
    with pytest.raises(SystemExit, match="needs a reason"):
        q.apply({"kind": "triage", "items": [{"of": "Q001"}]})


# ── rank ──────────────────────────────────────────────────────────────────────

def test_priority_puts_the_pilots_cheap_question_above_an_agents_costly_one(qfile):
    vet(source="incubation", method="scenario")            # Q001: agent, scenario
    q.capture("gishath", "his question", "log:gishath/004", by="sean")
    vet(frm=["Q002"], method="rules")                       # Q003: from his idea, rules
    a, b = q.current("Q001", q.read()), q.current("Q003", q.read())
    assert q.priority(b, q.read())[0] > q.priority(a, q.read())[0]
    assert q.priority(b, q.read())[1] == {"weight": 2, "method": "rules", "cost": 2}
    assert q.ordered(q.read()) == ["Q003", "Q001"]
    q.append([{"kind": "rank", "by": "sean", "order": ["Q001"]}])
    assert q.ordered(q.read())[0] == "Q001", "Sean's rank outranks the score"


# ── research ──────────────────────────────────────────────────────────────────

def test_a_result_must_carry_its_evidence(qfile):
    vet()
    promote("Q001")
    with pytest.raises(SystemExit, match="evidence"):
        q.apply({"kind": "result", "of": "Q001", "method": "data", "verdict": "supported", "answer": "a"})
    assert st("Q001") == "PROMOTED"


def test_a_recommendation_is_checked_for_its_shape(qfile):
    vet()
    promote("Q001")
    for bad, why in (({"kind": "vibes"}, "recommends.kind"), ({"kind": "swap", "out": "A"}, "names `out` and `in`"),
                     ({"kind": "context"}, "needs its `text`")):
        with pytest.raises(SystemExit, match=why):
            result("Q001", recommends=bad)
    result("Q001", recommends={"kind": "swap", "out": "Path of Ancestry", "in": "Kenrith's Transformation"})
    assert st("Q001") == "TESTED"


def test_the_rnd_log_lists_results_newest_first_with_the_call(qfile):
    vet()
    vet(claim="the goldfish cannot see Roaming Throne")
    for qid in ("Q001", "Q002"):
        promote(qid)
        result(qid)
    q.decide("Q001", "close", note="nothing to do")
    rows = q.log(q.read())
    assert [r["id"] for r in rows] == ["Q002", "Q001"]
    assert rows[1]["decision"]["decision"] == "close" and rows[0]["decision"] is None
    assert rows[0]["evidence"] == ["data-analyst: card-search --oracle"]


# ── outcomes ──────────────────────────────────────────────────────────────────

def test_iterate_sends_it_back_and_captures_the_next_question(qfile):
    vet()
    promote("Q001")
    result("Q001")
    with pytest.raises(SystemExit, match="iterate needs `next`"):
        q.decide("Q001", "iterate")
    q.decide("Q001", "iterate", next_text="Would Teferi's Protection have saved game 004?")
    assert st("Q001") == "PROMOTED", "iterate is `more`: tested again"
    child = q.ideas(q.read())["Q002"]
    assert child["parent"] == "Q001" and st("Q002") == "INBOX"


def test_merge_needs_a_recommendation(qfile):
    vet()
    promote("Q001")
    result("Q001")
    with pytest.raises(SystemExit, match="recommends nothing"):
        q.decide("Q001", "merge")
    q.decide("Q001", "close")
    assert st("Q001") == "DECIDED"


def test_merging_a_swap_opens_a_study_linked_both_ways(qfile, monkeypatch):
    vet()
    promote("Q001")
    result("Q001", recommends={"kind": "swap", "out": "A", "in": "B", "branch": "b1"})
    opened = {}

    def fake_new(slug, question, **kw):
        opened.update(slug=slug, question=question, **kw)
        return {"id": "015"}
    monkeypatch.setattr("manamap.pilot.study.new", fake_new)
    monkeypatch.setattr("manamap.pilot.study.write", lambda slug, doc: None)
    q.main(type("A", (), {"verb": "decide", "rest": ["Q001", "merge"], "note": None, "next": None,
                          "deck": None})())
    assert opened["queue"] == "Q001" and (opened["out_"] if "out_" in opened else opened["out"]) == "A"
    assert opened["branch"] == "b1" and opened["question"].startswith("Q001:")
    dec = [e for e in q.read() if e["kind"] == "decide"][-1]
    assert dec["decision"] == "merge" and dec["study"] == "gishath/015"


def test_the_old_decisions_still_read(qfile):
    vet()
    promote("Q001")
    result("Q001")
    q.append([{"kind": "decide", "of": "Q001", "by": "sean", "decision": "stage"}])
    assert st("Q001") == "DECIDED"
    assert validate_queue.validate(q.read()) == []


# ── intake from the Deck Context ──────────────────────────────────────────────

CTX = """# Gishath

## Open questions

<!-- ctx:gen queue -->
- **Q001** promoted — a generated line, never captured
<!-- /ctx:gen queue -->

- **Does the Throne earn it?** Open.
- Is the land count right?
  It was 35 at the last check.
"""


def test_a_keeper_pass_captures_only_the_questions_it_added(qfile):
    after = CTX.replace("- **Does the Throne earn it?** Open.",
                        "- **Does the Throne earn it?** Answered by 004: it doubled every trigger.") \
        + "- **Can the deck stand a no-board alt-win?** Ryan won from nothing.\n"
    assert deck_context.new_questions(CTX, after) == [
        "**Can the deck stand a no-board alt-win?** Ryan won from nothing."], (
        "a rewritten answer under an old question is not a new question; a generated line is never one")
    got = deck_context.capture_questions("gishath", CTX, after, note="pilot log 004")
    assert [e["id"] for e in got] == ["Q001"] and st("Q001") == "INBOX"
    assert got[0]["source"].startswith("context:gishath")
    assert deck_context.question_bullets(CTX)[1] == "Is the land count right? It was 35 at the last check."


def test_a_reworded_question_tagged_with_its_queue_id_is_not_captured_again(qfile):
    q.capture("gishath", "Arcane Denial: does it stay?", "context:gishath")
    after = CTX + ("- Arcane Denial is the one card sensitive to early blue. Does it stay? (Q001)\n"
                   "- Does a counter that names Q999 belong here?\n")
    got = deck_context.capture_questions("gishath", CTX, after)
    assert [e["text"] for e in got] == ["Does a counter that names Q999 belong here?"], (
        "a bullet naming an item the queue holds is that item; an unknown id is still new")
    assert [e["id"] for e in q.read() if e["kind"] == "idea"] == ["Q001", "Q002"]


# ── the board ─────────────────────────────────────────────────────────────────

def test_the_rnd_panel_reads_the_factory_from_the_file(qfile):
    q.capture("meren-recursion", "Toph wants its own ramp", "context:meren-recursion")
    vet(method="rules")
    promote("Q002")
    vet(claim="the goldfish cannot see Roaming Throne")
    promote("Q003")
    result("Q003")
    doc = diagnostics.rnd(path=qfile)
    assert [e["id"] for e in doc["inbox"]] == ["Q001"] and doc["inbox_by_deck"] == {"meren-recursion": 1}
    assert [r["id"] for r in doc["queue"]] == ["Q002"] and doc["queue"][0]["priority_parts"]["cost"] == 2
    assert [r["id"] for r in doc["waiting"]] == ["Q003"]
    assert [r["id"] for r in doc["results"]] == ["Q003"]
    assert "absent" in diagnostics.rnd(path=qfile.parent / "none.jsonl")
