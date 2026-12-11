"""A Jarvis loop end to end with no model (2026-12-10).

Every piece of the loop had its own tests; nothing ran them as one chain. These do: the
pilot's words, the route, a saved agent reply (`tests/fixtures/agents/`), the real check
on that reply, and the record, on the fixture bench. `kit.agents.Loop` plays the agent
and drives everything else for real. No tracked deck, no corpus, no model.
"""
import pytest

from kit.agents import Loop, Refused, reply
from kit.bench import SLUG

OUT, IN = "Arcane Signet", "Mind Stone"


@pytest.fixture
def loop(bench_copy, monkeypatch):
    """The bench's open branch already holds a study, so every count is from `loop.before`."""
    loop = Loop(bench_copy, monkeypatch, corpus={IN, "Wheel of Misfortune"})
    loop.before = len(loop.studies())
    return loop


def test_a_swap_question_goes_from_his_words_to_a_recorded_call(loop):
    plan = loop.ask(f"should I swap {OUT} for {IN} on {SLUG}?")
    assert plan["route"] == "swap" and plan["deck"] == SLUG
    assert "card-judge" in plan["agents"]

    verdicts = loop.judge(reply("card-judge.sound"))
    study = loop.study(plan["question"], out=OUT, in_=IN)
    loop.record(study, "card-judge", verdicts)
    kept = loop.call(study, "approve", ["pilot"], "do it")

    assert kept["swap"] == {"out": OUT, "in": IN}
    assert kept["call"]["decision"] == "approve" and kept["call"]["decided_by"] == ["pilot"]
    assert [c["agent"] for c in kept["contributions"]] == ["card-judge"]
    assert kept["facts"], "the study carries the facts it was decided on"
    assert len(loop.studies()) == loop.before + 1


def test_a_reply_that_is_not_a_judgment_is_refused_and_nothing_is_kept(loop):
    with pytest.raises(Refused):
        loop.judge(reply("card-judge.not-json"))
    assert len(loop.studies()) == loop.before


def test_a_judgment_that_beats_one_of_his_keeps_is_refused(loop):
    """The same reply passes on a deck with no keep list and is refused the moment the
    pilot protects the card it would cut: the check reads HIS list, not the reply."""
    loop.judge(reply("card-judge.beats-a-keep"))
    loop.keep("Windfall")
    with pytest.raises(Refused) as refused:
        loop.judge(reply("card-judge.beats-a-keep"))
    assert len(refused.value.problems) == 1


def test_the_goldfish_alone_can_never_make_the_call(loop):
    study = loop.study("is the Signet worth its slot?", out=OUT, in_=IN)
    loop.record(study, "card-judge", loop.judge(reply("card-judge.sound")))
    with pytest.raises(Refused):
        loop.call(study, "approve", ["goldfish"], "the numbers say so")
    assert len(loop.studies()) == loop.before, "a refused call writes no study"
    loop.call(study, "approve", ["pilot"], "my call")
    assert len(loop.studies()) == loop.before + 1


def test_a_hunt_is_scored_on_breadth_and_hands_the_judge_an_unranked_pool(loop):
    plan = loop.ask(f"find me more wheels for {SLUG}")
    assert plan["route"] == "card-search" and plan["deck"] == SLUG
    assert plan["agents"].index("card-scout") < plan["agents"].index("card-judge")

    narrow = loop.hunt(reply("card-scout.type-only"), name="sharks")
    assert narrow["verdict"] == "NARROW" and narrow["reasons"]

    broad = loop.hunt(reply("card-scout.broad"), name="wheels")
    assert broad["verdict"] == "BROAD", broad["reasons"]
    assert broad["candidates"] == 5
    names = [c["name"] if isinstance(c, dict) else c for c in broad["pool"]]
    assert names == sorted(names), "the hunter never ranks"
    assert "Shark Typhoon" not in names, "one hunt's pool holds only its own searches"
