"""The branch record (2026-12-14, E-BR-1 and E-BR-4): a hypothesis, a stage, open slots,
a pile, and the pilot's overrides — driven through the real CLI on the fixture bench."""
from __future__ import annotations

import json
import os
import subprocess
import sys

from kit.bench import SLUG, bench, bench_copy  # noqa: F401 — fixtures
from manamap.pilot import deck_branch, validate_branch

OUT = "Banishing Light"          # a card in the fixture list, not the commander
IN = "Mind Stone"                # a card the bench already resolves (its own branch staged it)


def _cli(data, *argv, ok=True):
    env = dict(os.environ, MANAMAP_DATA_DIR=str(data), MANAMAP_NO_DAEMON="1", MANAMAP_NET_OFFLINE="1")
    proc = subprocess.run([sys.executable, "-m", "manamap.cli", "pilot", "deck-branch", SLUG, *argv],
                          env=env, capture_output=True, text=True)
    if ok:
        assert proc.returncode == 0, proc.stderr + proc.stdout
    return proc


def _doc(data, name):
    return json.loads((data / "decks" / SLUG / "branches" / name / "branch.json").read_text())


def _list(data, name):
    return (data / "decks" / SLUG / "branches" / name / "decklist.txt").read_text()


def test_a_branch_opens_at_dev_with_its_hypothesis_and_an_open_slot(bench_copy):
    _cli(bench_copy, "new", "clash-v1", "--hypothesis", "faster without it", "--cut", OUT)
    doc = _doc(bench_copy, "clash-v1")
    rec = deck_branch.record(doc)
    assert rec["stage"] == "dev" and rec["hypothesis"] == "faster without it"
    assert not rec["hypothesis_is_null"]
    assert [s["out"] for s in rec["open_slots"]] == [OUT]
    # the list keeps the card until a swap fills the slot: still a legal, measurable 100
    assert f"1 {OUT}" in _list(bench_copy, "clash-v1")
    assert not [e for e in validate_branch.validate(doc, SLUG, "clash-v1")
                if "hypothesis" in e or "open_slots" in e or "stage" in e]


def test_a_branch_with_an_open_slot_cannot_be_proposed_and_a_swap_fills_it(bench_copy):
    _cli(bench_copy, "new", "clash-v1", "--cut", OUT)
    refused = _cli(bench_copy, "propose", "clash-v1", "--as", "v9.9.9", "--study", "001", ok=False)
    assert refused.returncode != 0 and OUT in (refused.stderr + refused.stdout)
    _cli(bench_copy, "stage", "clash-v1", "--out", OUT, "--in", IN)
    doc = _doc(bench_copy, "clash-v1")
    assert doc["open_slots"] == []
    assert [(s["out"], s["filled_by"]) for s in doc["filled_slots"]] == [(OUT, IN)]


def test_an_override_needs_the_pilots_words_and_an_accept_fills_the_one_open_slot(bench_copy):
    _cli(bench_copy, "new", "clash-v1", "--cut", OUT)
    _cli(bench_copy, "pile", "clash-v1", "--card", IN, "--card", IN, "--source", "map pile")
    assert [e["name"] for e in _doc(bench_copy, "clash-v1")["pile"]] == [IN]
    bare = _cli(bench_copy, "override", "clash-v1", "--card", IN, "--accept", ok=False)
    assert bare.returncode != 0 and "--why" in (bare.stderr + bare.stdout)
    _cli(bench_copy, "override", "clash-v1", "--card", IN, "--accept", "--why", "it draws")
    doc = _doc(bench_copy, "clash-v1")
    assert doc["overrides"][0] == {**doc["overrides"][0], "card": IN, "call": "accept",
                                   "why": "it draws", "out": OUT}
    assert doc["open_slots"] == [] and doc["pile"][0].get("accepted")
    assert f"1 {IN}" in _list(bench_copy, "clash-v1")


def test_a_branch_written_before_the_record_reads_the_null_at_its_derived_stage():
    old = {"slug": SLUG, "branch": "old", "opened": "2026-11-01"}
    rec = deck_branch.record(old)
    assert rec["hypothesis"] == deck_branch.NULL_HYPOTHESIS and rec["hypothesis_is_null"]
    assert rec["stage"] == "dev" and rec["pile"] == [] and rec["open_slots"] == []
    assert deck_branch.record(dict(old, proposal={"as_version": "v2"}))["stage"] == "stage"
    assert deck_branch.record(dict(old, merged={"at": "2026-11-02"}))["stage"] == "merged"


def test_a_staged_branch_refuses_dev_edits(bench_copy):
    _cli(bench_copy, "new", "clash-v1")
    path = bench_copy / "decks" / SLUG / "branches" / "clash-v1" / "branch.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), stage="stage")))
    refused = _cli(bench_copy, "hypothesis", "clash-v1", "--hypothesis", "x", ok=False)
    assert refused.returncode != 0 and "dev branch only" in (refused.stderr + refused.stdout)


def test_the_gate_refuses_a_malformed_record():
    doc = {"slug": SLUG, "branch": "b", "opened": "2026-12-14", "hypothesis": " ", "stage": "prod",
           "overrides": [{"card": "X", "call": "maybe", "why": "w", "at": "2026-12-14"}],
           "open_slots": [{"why": "no card"}]}
    errors = " | ".join(validate_branch.validate(doc, SLUG, "b"))
    for want in ("hypothesis is empty", "stage is 'prod'", "call 'maybe'", "open_slots[0]: no out"):
        assert want in errors, errors


MAP_CSV = ('name,mana_cost,type_line,set\r\n'
           f'{IN},{{2}},Artifact,10E\r\n'
           '"Not, A Card",,,\r\n'
           f'{IN},{{2}},Artifact,10E\r\n')


def test_the_maps_csv_goes_into_the_pile_by_name_once(bench_copy, tmp_path):
    csv = tmp_path / "mana-map-list-2026-12-14.csv"
    csv.write_text(MAP_CSV)
    _cli(bench_copy, "new", "clash-v1")
    _cli(bench_copy, "pile", "clash-v1", "--csv", str(csv))
    pile = _doc(bench_copy, "clash-v1")["pile"]
    assert [e["name"] for e in pile] == [IN, "Not, A Card"]       # no corpus on the bench: none refused
    assert {e["source"] for e in pile} == {f"csv {csv.name}"}


def test_a_name_the_corpus_does_not_hold_is_left_out(tmp_path, monkeypatch):
    from manamap.pilot import card_pool
    monkeypatch.setattr(card_pool, "corpus_names", lambda: {IN})
    csv = tmp_path / "list.csv"
    csv.write_text(MAP_CSV)
    assert deck_branch.read_card_csv(csv) == ([IN], ["Not, A Card"])


def test_a_csv_with_no_header_is_read_by_its_first_column(tmp_path):
    csv = tmp_path / "list.csv"
    csv.write_text("Sol Ring\nArcane Signet,extra\n\n")
    names, unknown = deck_branch.read_card_csv(csv)
    assert names + unknown == ["Sol Ring", "Arcane Signet"]


def test_a_hunts_result_lands_in_the_pile_with_its_reason_and_the_judges_call(bench_copy, tmp_path):
    hunt = tmp_path / "pile.json"
    hunt.write_text(json.dumps({"pile": [
        {"name": IN, "why": "draws when it leaves", "angle": "card flow", "slot": OUT,
         "verdict": "better", "against": OUT},
        {"name": "Sol Ring", "why": "fast", "angle": "ramp"}]}))
    _cli(bench_copy, "new", "clash-v1", "--cut", OUT)
    _cli(bench_copy, "pile", "clash-v1", "--pile-json", str(hunt), "--source", "hunt:clash-1")
    doc = _doc(bench_copy, "clash-v1")
    first = doc["pile"][0]
    assert (first["name"], first["verdict"], first["against"], first["angle"], first["source"]) == (
        IN, "better", OUT, "card flow", "hunt:clash-1")
    assert doc["verdicts"] == {IN: {"verdict": "better", "against": OUT, "why": "draws when it leaves"}}
    assert "verdict" not in doc["pile"][1]


def test_a_verdict_the_judge_does_not_give_is_refused(bench_copy, tmp_path):
    hunt = tmp_path / "pile.json"
    hunt.write_text(json.dumps([{"name": IN, "verdict": "amazing"}]))
    _cli(bench_copy, "new", "clash-v1")
    refused = _cli(bench_copy, "pile", "clash-v1", "--pile-json", str(hunt), ok=False)
    assert refused.returncode != 0 and "amazing" in (refused.stderr + refused.stdout)
    assert _doc(bench_copy, "clash-v1")["pile"] == []


def test_a_card_judged_again_takes_the_new_call_and_keeps_the_old(bench_copy, tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    first.write_text(json.dumps([{"name": IN, "verdict": "situational", "against": OUT, "why": "first"}]))
    second.write_text(json.dumps([{"name": IN, "verdict": "better", "against": OUT, "why": "second"}]))
    _cli(bench_copy, "new", "clash-v1")
    _cli(bench_copy, "pile", "clash-v1", "--pile-json", str(first), "--source", "hunt:one")
    _cli(bench_copy, "pile", "clash-v1", "--pile-json", str(second), "--source", "hunt:two")
    doc = _doc(bench_copy, "clash-v1")
    (entry,) = doc["pile"]
    assert (entry["source"], entry["verdict"], entry["why"]) == ("hunt:one", "better", "second")
    assert [r["verdict"] for r in entry["rejudged"]] == ["situational"]
    assert doc["verdicts"][IN]["verdict"] == "better"
