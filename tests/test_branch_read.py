"""The branch read (2026-12-14): a branch's net-change as a scorecard of findings — the
hypothesis's claims, the deck's KPIs and guardrails, the bracket, the pile — and the agent
prose over them, under the goldfish read's contract. Driven through the real CLI on the
fixture bench."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from kit.bench import BRANCH, SLUG, bench, bench_copy  # noqa: F401 — fixtures
from manamap.pilot import branch_read, deck_branch


def _cli(data, *argv, ok=True):
    env = dict(os.environ, MANAMAP_DATA_DIR=str(data), MANAMAP_NO_DAEMON="1", MANAMAP_NET_OFFLINE="1")
    proc = subprocess.run([sys.executable, "-m", "manamap.cli", "pilot", *argv],
                          env=env, capture_output=True, text=True)
    if ok:
        assert proc.returncode == 0, proc.stderr + proc.stdout
    return proc


def _home(data):
    return data / "decks" / SLUG / "branches" / BRANCH


def _read(data):
    return json.loads((_home(data) / "branch_read.json").read_text())


def _nc(data):
    return json.loads((_home(data) / "net_change.json").read_text())


@pytest.mark.parametrize("expect, verdict, read", [
    ("better", "better", "as expected"), ("better", "worse", "against"), ("better", "noise", "no call"),
    ("hold", "noise", "as expected"), ("hold", "better", "as expected"), ("hold", "worse", "against"),
    ("cost", "worse", "as expected"), ("cost", "better", "against"), ("cost", "noise", "no call"),
])
def test_a_claim_is_read_against_what_it_expects_of_its_row(expect, verdict, read):
    assert branch_read.claim_read(expect, verdict) == read


def test_a_claim_names_a_real_row_and_an_expectation_it_can_be_read_against():
    got = deck_branch.parse_claim("the combat kill=killed by T8: in combat:better")
    assert got == {"name": "the combat kill", "row": "killed by T8: in combat", "expect": "better"}
    for bad in ("no row here", "x=a row that does not exist:better", "x=killed by T10:maybe"):
        with pytest.raises(SystemExit):
            deck_branch.parse_claim(bad)


def test_the_measurement_writes_a_scorecard_with_each_claim_read_off_its_row(bench_copy):
    _cli(bench_copy, "deck-branch", SLUG, "hypothesis", BRANCH,
         "--claim", "it kills sooner=killed by T10:better",
         "--claim", "the hand still acts=hand can act by T3:hold")
    _cli(bench_copy, "branch-read", SLUG, "--branch", BRANCH, "--write")
    doc, nc = _read(bench_copy), _nc(bench_copy)
    rows = {r["measure"]: r for r in nc["table"] + nc["gates"]}
    claims = [f for f in doc["findings"] if f["kind"] == "claim"]
    assert [c["name"] for c in claims] == ["it kills sooner", "the hand still acts"]
    for c in claims:
        assert c["read"] == branch_read.claim_read(c["expect"], rows[c["row"]]["verdict"])
        assert (c["champion"], c["branch"]) == (rows[c["row"]]["champion"], rows[c["row"]]["branch"])
    # a per-turn row carries its series, and the measurement holds it on both lists
    kill = claims[0]
    series = nc["curves"][kill["series"]]
    assert kill["turn"] == 10 and len(series["champion"]) == len(series["branch"]) > 1
    assert "series" not in claims[1]                     # a flat row has none
    assert doc["state"] == "no prose"
    _cli(bench_copy, "validate-branch-read", SLUG, "--branch", BRANCH)


def _hand_off(data, name, body):
    out = data / "decks" / SLUG / ".agent-out"
    out.mkdir(exist_ok=True)
    (out / name).write_text(json.dumps(body))


def test_prose_quotes_only_its_cited_findings_and_its_state_follows_the_findings(bench_copy):
    _cli(bench_copy, "deck-branch", SLUG, "hypothesis", BRANCH, "--claim", "it kills sooner=killed by T10:better")
    _cli(bench_copy, "branch-read", SLUG, "--branch", BRANCH, "--write")
    claim = next(f for f in _read(bench_copy)["findings"] if f["kind"] == "claim")
    other = next(f for f in _read(bench_copy)["findings"] if f["kind"] != "claim")
    real = f"{claim['branch'] * 100:.1f}%"
    prose = {"headline": f"The kill reads {real} on the branch.", "headline_cites": [claim["id"]],
             "sections": [{"title": "The kill", "body": "It is the claim's row.", "cites": [claim["id"]]},
                          {"title": "The rest", "body": "Read as a whole profile.", "cites": [other["id"]]}],
             "open_questions": []}
    # a figure no cited finding carries is refused, and nothing is written
    _hand_off(bench_copy, "branch-read.json", {"prose": {**prose, "headline": "The kill reads 97.3% now."}})
    refused = _cli(bench_copy, "merge-branch-read", SLUG, "--branch", BRANCH, ok=False)
    assert refused.returncode != 0 and "97.3" in refused.stderr + refused.stdout
    assert "prose" not in _read(bench_copy)
    _hand_off(bench_copy, "branch-read.json", {"prose": prose})
    _cli(bench_copy, "merge-branch-read", SLUG, "--branch", BRANCH)
    assert _read(bench_copy)["state"] == "current, not reviewed"
    _hand_off(bench_copy, "branch-read-skeptic.json", {"verdict": "pass", "objections": [], "rounds": 1})
    _cli(bench_copy, "merge-branch-read", SLUG, "--branch", BRANCH, "--verifier")
    assert _read(bench_copy)["state"] == "reviewed"
    # the findings move (a new claim): the prose is kept and marked, never dropped
    _cli(bench_copy, "deck-branch", SLUG, "hypothesis", BRANCH, "--claim", "it draws=extra cards by T8:better")
    _cli(bench_copy, "branch-read", SLUG, "--branch", BRANCH, "--write")
    doc = _read(bench_copy)
    assert doc["prose"]["headline"] == prose["headline"]
    assert doc["state"] == "written for an older reading"
