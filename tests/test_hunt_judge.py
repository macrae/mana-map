"""The hunter and the judge (roadmap 1.2, 1.3, 2026-12-09).

The hunter is scored on breadth and never ranks; the judge compares a candidate with
the card it would replace and cites one of the pilot's rules. These pin the scoring,
the judgment's form, and the regression the split exists for: a type-only Dragon hunt
missed Sarkhan, Soul Aflame (2026-11-28); a hunt by what cards DO finds it.
"""

import re
from pathlib import Path

import pytest

from manamap.pilot import card_search, hunt, judgment

from conftest import requires_data

ROOT = Path(__file__).resolve().parents[1]


def _row(oracle=(), seeds=(), types=(), names=(), results=(), met=True, name="h"):
    return {"hunt": name, "query": {"oracle": list(oracle), "type": list(types),
                                    "name": list(names)},
            "seeds": list(seeds), "quota": {"met": met},
            "results": [{"name": n, "popularity": p} for n, p in results]}


# ── the hunt ────────────────────────────────────────────────────────────────

def test_a_type_only_hunt_is_narrow_and_says_why():
    s = hunt.score([_row(types=["Dragon"], results=[("A", "popular"), ("B", "off-path")])])
    assert s["verdict"] == "NARROW"
    assert any("finds what cards ARE" in r for r in s["reasons"])
    assert any("phrasing" in r for r in s["reasons"])


def test_a_wide_hunt_is_broad():
    s = hunt.score([_row(oracle=["x", "y"], seeds=["Seed"],
                         results=[("A", "popular"), ("B", "off-path"), ("C", "off-path")])])
    assert s["verdict"] == "BROAD", s["reasons"]
    assert s["phrasings"] == 3 and s["candidates"] == 3


def test_a_popular_only_pool_is_narrow():
    s = hunt.score([_row(oracle=["x", "y"],
                         results=[("A", "popular"), ("B", "popular"), ("C", "off-path")])])
    assert s["verdict"] == "NARROW"
    assert any("off-path" in r for r in s["reasons"])


def test_a_missed_quota_is_narrow():
    s = hunt.score([_row(oracle=["x", "y"], met=False,
                         results=[("A", "off-path")])])
    assert any("quota" in r for r in s["reasons"])


def test_the_score_never_orders_the_pool():
    """The hunter never ranks: the pool comes back alphabetical, whatever order the
    searches returned it in."""
    s = hunt.score([_row(oracle=["x", "y"], results=[("Zed", "off-path"), ("Abe", "off-path")])])
    assert s["pool"] == ["Abe", "Zed"]


def test_entries_takes_the_latest_named_hunt_and_reads_old_rows():
    rows = [_row(oracle=["a"], name="one"), _row(oracle=["b"], name="two")]
    assert [r["query"]["oracle"] for r in hunt.entries(rows)] == [["b"]]
    assert [r["query"]["oracle"] for r in hunt.entries(rows, "one")] == [["a"]]
    legacy = {"query": {"oracle": ["x"]}, "results": ["A", "B"]}   # names only, pre-hunt
    s = hunt.score(hunt.entries([legacy]))
    assert s["candidates"] == 2 and s["tagged"] == 0


def test_log_search_records_the_hunt_and_each_results_tag(tmp_path, monkeypatch):
    monkeypatch.setattr(card_search, "deck_dir", lambda slug: tmp_path)
    doc = {"query": {"oracle": ["x"]}, "seeds": [], "meta": {"matched": 1, "returned": 1},
           "results": [{"name": "A", "popularity": "off-path"}]}
    card_search.log_search("d", doc, hunt="dragon-cost")
    monkeypatch.setattr(hunt, "deck_dir", lambda slug: tmp_path)
    rows = hunt.read_log("d")
    assert rows[0]["hunt"] == "dragon-cost"
    assert rows[0]["results"] == [{"name": "A", "popularity": "off-path", "via": "text"}]


# ── the judgment ────────────────────────────────────────────────────────────

DECK = {"Incumbent", "Keep Me"}
CORPUS = DECK | {"Candidate", "Other"}
RULES = judgment.rule_ids()


def _doc(**v):
    verdict = {"candidate": "Candidate", "incumbent": "Incumbent", "verdict": "better",
               "rule": "rot:engine-first", "why": "feeds the engine"}
    verdict.update(v)
    return {"deck": "d", "slot_job": "cost reduction", "verdicts": [verdict]}


def _check(doc):
    return judgment.validate(doc, "d", deck=DECK, corpus=CORPUS, rules=RULES,
                             keeps=["Keep Me"])


def test_a_sound_judgment_passes():
    assert _check(_doc()) == []


@pytest.mark.parametrize("change, says", [
    ({"verdict": "best"}, "not one of"),
    ({"rule": "rot:made-up"}, "not in docs/rules-of-thumb.md"),
    ({"incumbent": "Other"}, "incumbent is not in the deck"),
    ({"candidate": "Incumbent"}, "already in the deck"),
    ({"candidate": "Nonsense Card"}, "not a card in the corpus"),
    ({"incumbent": "Keep Me"}, "keep list"),
    ({"why": ""}, "no why"),
    ({"why": "x" * 401}, "characters"),
])
def test_a_bad_verdict_is_refused(change, says):
    problems = _check(_doc(**change))
    assert any(says in p for p in problems), problems


def test_a_keep_may_be_judged_better_than_a_candidate():
    """The keep rule refuses a candidate BEATING a keep, not a verdict that keeps it."""
    assert _check(_doc(incumbent="Keep Me", verdict="worse",
                       rule="rot:keeps-are-kept")) == []


def test_a_judgment_without_a_job_or_for_another_deck_is_refused():
    doc = _doc()
    doc["slot_job"], doc["deck"] = "", "other"
    problems = _check(doc)
    assert any("slot_job" in p for p in problems) and any("not 'd'" in p for p in problems)


def test_every_rule_the_judge_charter_names_exists():
    text = (ROOT / ".claude/agents/card-judge.md").read_text()
    cited = set(re.findall(r"rot:[a-z0-9-]+", text)) - {"rot:..."}
    assert len(cited) >= 6
    assert cited <= RULES, cited - RULES


def test_the_hunter_charter_never_asks_for_a_ranking():
    text = (ROOT / ".claude/agents/card-scout.md").read_text()
    assert "never rank" in text.lower()
    assert "best first" not in text.lower() and "ranked list" not in text.lower()


# ── the regression the split exists for ─────────────────────────────────────

class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@requires_data
def test_a_hunt_by_what_cards_do_finds_what_the_type_hunt_missed():
    """2026-11-28: a `--type Dragon` sweep for ur-dragon missed Sarkhan, Soul Aflame (a
    Human, whose text is all about Dragons). The oracle hunt finds it, and the hunt score
    tells the two apart."""
    if not (ROOT / "data/decks/ur-dragon/cards.json").exists():
        pytest.skip("ur-dragon is not on this bench")
    old = card_search.analyze(Args(deck="ur-dragon", type=["Dragon"], limit=200))
    new = card_search.analyze(Args(deck="ur-dragon", limit=40,
                                   oracle=[r"Dragon spells? you cast cost",
                                           r"whenever (a|another) Dragon you control"]))
    target = "Sarkhan, Soul Aflame"
    assert target not in {r["name"] for r in old["results"]}
    assert target in {r["name"] for r in new["results"]}

    def as_row(doc):
        return {"query": doc["query"], "seeds": doc["seeds"], "quota": doc["meta"].get("quota"),
                "results": [{"name": r["name"], "popularity": r.get("popularity")}
                            for r in doc["results"]]}
    assert hunt.score([as_row(old)])["verdict"] == "NARROW"
    assert hunt.score([as_row(new)])["verdict"] == "BROAD"
