"""Jarvis's routing table as code (roadmap 3.2, 3.4): the audit's failure cases, asked as
Sean asked them, must take the route that would have avoided the failure, and that route's
plan must not hold the step that caused it.

The cases are `docs/audit-2026-12-09.md` §4, numbered as there. Case 17 (stay in Jarvis
until he exits) is the launcher's acceptance test, not a routing case.
"""

import re

import pytest

from manamap.jarvis import routes

ROOT = routes.ROOT

#: (audit case, his words, the route, words that must NOT appear in that route's plan)
AUDIT = [
    (1, "should I swap Morbid Opportunist in for Bloodline Keeper on edgar?", "swap", ["try <slug>"]),
    (2, "is Rhystic Study an auto-include in sharknado?", "strategy", ["try", "simulate"]),
    (3, "find me more dinos for gishath", "card-search", ["--type"]),
    (4, "anything better than Herald's Horn for ur-dragon?", "card-search", ["--type"]),
    (5, "find me more ways to get experience counters on meren", "card-search", ["coverage"]),
    (6, "what should be meren's third game changer?", "strategy", ["study <slug> new"]),
    (7, "how does the gishath branch look?", "branch", ["net-change <slug>"]),
    (8, "what's the weakest card in edgar?", "cut", ["try"]),
    (9, "stage the draw package on edgar", "edit", ["simulate", "experiment"]),
    (10, "what can come out of gishath for more wipe protection?", "cut", ["try"]),
    (11, "what do I cut from meren for more ramp?", "cut", ["try"]),
    (12, "I never needed Flawless Maneuver last night, cut it?", "cut", ["try"]),
    (13, "does adding Thassa's Oracle push sharknado out of bracket 3?", "bracket", ["ask Sean"]),
    (14, "go ahead with the new tag", "go-ahead", ["train", "regen", "prepush"]),
    (15, "save that as a version", "edit", ["regen --fleet", "make artifacts", "make prepush"]),
    (16, "are my decks rated right compared to deckcheck?", "rating", ["simulate", "experiment"]),
]


@pytest.mark.parametrize("case,words,want,absent", AUDIT, ids=[f"case{c[0]}" for c in AUDIT])
def test_each_audit_failure_takes_the_route_that_avoids_it(case, words, want, absent):
    route, matched = routes.classify(words)
    assert route.key == want, f"case {case}: {words!r} routed to {route.key} on {matched!r}"
    plan = " ".join(route.plan)
    for token in absent:
        assert token not in plan, f"case {case}: the {want} plan holds {token!r}"


def test_the_audit_cases_are_all_here():
    assert sorted(c[0] for c in AUDIT) == list(range(1, 17))


def test_each_route_recognises_its_own_examples():
    """The quoted words in a route's 'Sean says' cell route back to it: the table
    promises those words, so the classifier has to keep the promise."""
    checked = 0
    for key, route in routes.ROUTES.items():
        for words in re.findall(r'"([^"]+)"', route.says):
            assert routes.classify(words)[0].key == key, (key, words)
            checked += 1
    assert checked >= 25


def test_a_decision_route_opens_a_study_before_any_instrument():
    """Swap and cut are studies: the goldfish is at most a later, labelled fact."""
    for key in ("swap", "cut"):
        plan = routes.ROUTES[key].plan
        assert plan[0].startswith("study "), (key, plan[0])
        assert not any(step.startswith(("try", "net-change", "simulate")) for step in plan)


def test_words_nothing_recognises_are_a_deck_question():
    route, matched = routes.classify("how's ur-dragon doing on mana?")
    assert (route.key, matched) == ("deck-question", None)


def test_every_route_is_tried_and_listed_once():
    keys = set(routes.ROUTES)
    assert set(routes.ORDER) == keys and len(routes.ORDER) == len(keys)
    assert set(routes.PRIORITY) == keys - {routes.DEFAULT}
    assert len(routes.PRIORITY) == len(set(routes.PRIORITY))
    assert all(r.tier in routes.TIERS for r in routes.ROUTES.values())


def test_every_agent_a_route_spawns_has_a_charter():
    agents = {a for r in routes.ROUTES.values() for a in r.agents}
    assert len(agents) >= 8
    missing = [a for a in agents if not (ROOT / ".claude" / "agents" / f"{a}.md").exists()]
    assert not missing, missing


def test_the_skill_table_is_the_rendered_table():
    """SKILL.md's intent table is rendered from ROUTES; edit routes.py, then
    `manamap pilot route --write`."""
    on_disk = routes.skill_table()
    assert on_disk is not None, "the skill lost its routes markers"
    assert on_disk == routes.render_table(), "SKILL.md is stale: run `manamap pilot route --write`"


def test_write_skill_renders_between_the_markers(tmp_path, monkeypatch):
    skill = tmp_path / "SKILL.md"
    skill.write_text(f"head\n{routes.BEGIN}\nold table\n{routes.END}\ntail\n")
    monkeypatch.setattr(routes, "SKILL", skill)
    assert routes.write_skill() is True
    text = skill.read_text()
    assert text.startswith("head\n") and text.endswith("tail\n")
    assert routes.skill_table(text) == routes.render_table()
    assert routes.write_skill() is False


def test_the_deck_is_found_by_slug_or_commander(monkeypatch):
    monkeypatch.setattr(routes, "_deck_words", lambda: {
        "edgar-vampires": "edgar-vampires", "edgar": "edgar-vampires",
        "ur-dragon": "ur-dragon", "ur": "ur-dragon"})
    assert routes.deck_in("should I swap A for B on Edgar?") == "edgar-vampires"
    assert routes.deck_in("anything better for ur-dragon?") == "ur-dragon"
    assert routes.deck_in("rank my decks") is None


def test_the_launcher_appends_jarvis_to_the_default_prompt():
    """`tools/jarvis` keeps a session in Jarvis (audit case 17). It must APPEND the mode
    to Claude Code's prompt: `--agent` or `--system-prompt` would replace the default
    prompt, tool guidance and safety rules included."""
    launcher = ROOT / "tools" / "jarvis"
    text = launcher.read_text()
    assert launcher.stat().st_mode & 0o111, "tools/jarvis is not executable"
    command = [line for line in text.splitlines() if line.startswith("exec claude")]
    assert command, "tools/jarvis no longer execs claude"
    assert "--append-system-prompt" in command[0]
    assert "--agent" not in command[0] and "--system-prompt " not in command[0]
    mode = (ROOT / ".claude" / "jarvis-mode.md").read_text()
    assert ".claude/skills/jarvis/SKILL.md" in mode and "manamap pilot route" in mode
