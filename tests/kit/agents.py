"""Run a Jarvis loop with no model: his words in, a canned agent reply, the real checks.

A sub-agent is the one part of a loop a test cannot run. Everything around it is code:
the route picked for the pilot's words, the check each reply must pass before anything
is kept, and the record. So the harness plays the agent's part with a saved reply
(`tests/fixtures/agents/`) and drives the rest for real, on the fixture bench:

    loop = Loop(bench_copy, monkeypatch)                  # a bench this test may write to
    plan = loop.ask("should I swap A for B on fixture-wheels?")   # routes.explain
    verdicts = loop.judge(reply("card-judge.sound"))             # Refused if the check fails
    study = loop.study(plan["question"], out="A", in_="B")
    loop.record(study, "card-judge", verdicts)
    loop.call(study, "approve", ["pilot"], "do it")              # Refused if the gate fails

`Refused` carries the checker's own problems. Nothing a refused reply said is kept.
"""
from __future__ import annotations

import json
from pathlib import Path

from kit.bench import SLUG

REPLIES = Path(__file__).resolve().parent.parent / "fixtures" / "agents"


class Refused(Exception):
    """A reply or a call the real check turned away; `.problems` is what it said."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def reply(name: str) -> str:
    """The saved reply `name` (without its extension), as the text an agent returned."""
    hits = sorted(REPLIES.glob(name + ".*"))
    assert len(hits) == 1, f"{name}: {len(hits)} saved replies"
    return hits[0].read_text(encoding="utf-8")


class Loop:
    def __init__(self, bench, monkeypatch, slug=SLUG, corpus=()):
        """`bench` is a bench this test owns (`bench_copy`). `corpus` is the cards that
        exist beyond the deck's own (the real 35,000-card corpus is never read)."""
        from manamap.pilot import common

        self.slug, self.root = slug, Path(bench)
        monkeypatch.setattr("manamap.config.DECKS_DIR", self.root / "decks")
        self.deck = {c["name"] for c in common.load_deck_cards(slug)["cards"]}
        self.corpus = self.deck | set(corpus)
        monkeypatch.setattr("manamap.pilot.card_pool.corpus_names", lambda: set(self.corpus))

    # ── the pilot's side ────────────────────────────────────────────────────
    def ask(self, words):
        """The route Jarvis takes for his words: {route, deck, plan, agents, never, ...}."""
        from manamap.jarvis import routes
        return routes.explain(words)

    def keep(self, *names):
        """The pilot's keep list, written the way he writes it."""
        (self.root / "decks" / self.slug / "protected.json").write_text(json.dumps(
            {"cards": [{"name": n, "why": "the pilot's keep", "at": "2026-12-10"} for n in names]}))

    # ── the agents' side ────────────────────────────────────────────────────
    def judge(self, text, rule=None):
        """The card-judge's reply through `validate-judgment`. `rule` fills the fixture's
        RULE placeholder with a real rule id, so the fixtures do not pin one."""
        from manamap.pilot import judgment
        try:
            doc = json.loads(text.replace('"RULE"', json.dumps(rule or sorted(judgment.rule_ids())[0])))
        except ValueError as exc:
            raise Refused([f"the judgment is not JSON: {exc}"])
        problems = judgment.validate(doc, self.slug)
        if problems:
            raise Refused(problems)
        return doc

    def hunt(self, text, name="hunt"):
        """The card-scout's searches, logged the way `card-search --log --hunt` logs them,
        then scored by `manamap pilot hunt`. Returns the score (verdict, pool, reasons)."""
        from manamap.pilot import card_search, hunt
        for search in json.loads(text):
            card_search.log_search(self.slug, search, hunt=name)
        return hunt.score(hunt.entries(hunt.read_log(self.slug), name))

    # ── the record ──────────────────────────────────────────────────────────
    def study(self, question, out=None, in_=None):
        from manamap.pilot import study
        return study.new(self.slug, question, out=out, in_=in_)

    def record(self, doc, agent, said):
        from manamap.pilot import study
        study.add_contribution(doc, agent, said if isinstance(said, str) else json.dumps(said))

    def call(self, doc, decision, decided_by, pilot_words):
        """Make the call, pass the gate, write the study. Refused (and nothing written)
        when `validate-study` turns it away."""
        from manamap.pilot import study, validate_study
        study.set_call(doc, decision, decided_by, pilot_words)
        errors, _notes = validate_study.validate(doc, self.slug)
        if errors:
            raise Refused(errors)
        study.write(self.slug, doc)
        return study.read(self.slug, doc["id"])

    def studies(self):
        from manamap.pilot import study
        return study.list_studies(self.slug)
