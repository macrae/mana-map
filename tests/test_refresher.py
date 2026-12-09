"""New since you last played it (roadmap Epic 10, 2026-12-09): the last logged game's
list against today's, in copies, lands last; found by content, absent with a reason."""

import hashlib
import json
from pathlib import Path

import pytest

from manamap.pilot import card_pool, refresher

ROOT = Path(__file__).resolve().parents[1]
THEN = "1 Sol Ring\n1 Old Card\n2 Forest\n1 Commander Guy\n"
NOW = "1 Sol Ring\n1 New Card\n1 Forest\n1 Island\n1 Commander Guy\n"


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


@pytest.fixture
def deck(tmp_path, monkeypatch):
    (tmp_path / "decklist.txt").write_text(NOW)
    (tmp_path / "combos.json").write_text(json.dumps({"included": [
        {"cards": ["New Card", "Sol Ring"], "produces": ["Infinite mana"]},
        {"cards": ["Sol Ring", "Old Card"], "produces": ["x"]}]}))
    monkeypatch.setattr(refresher, "deck_dir", lambda slug: tmp_path)
    monkeypatch.setattr(card_pool, "load_pool", lambda: {
        "Forest": {"type_line": "Basic Land — Forest"}, "Island": {"type_line": "Basic Land — Island"},
        "New Card": {"type_line": "Creature"}, "Old Card": {"type_line": "Sorcery"}})
    return tmp_path


def _game(t, at="2026-11-12T20:00:00", gid="009"):
    return {"id": gid, "at": at, "decklist_sha256": sha(t), "result": "loss"}


def test_the_last_games_list_is_found_in_history_and_diffed_in_copies_lands_last(deck):
    versions = [{"decklist_sha256s": [sha(THEN)], "first_sha": "abc"}]
    r = refresher.compute("d", log=[_game(NOW, at="2026-10-01T00:00", gid="001"), _game(THEN)],
                          versions=versions, blob_at=lambda slug, v: THEN)
    assert r["last_game"] == "009" and r["same_list"] is False
    assert r["in"] == ["New Card", "Island"]            # non-lands, then lands
    assert r["out"] == ["Old Card", "Forest"] and r["out_copies"] == 2
    assert [l["new"] for l in r["new_lines"]] == [["New Card"]]


def test_the_same_list_says_so(deck):
    r = refresher.compute("d", log=[_game(NOW)], versions=[])
    assert r["same_list"] is True and r["in"] == [] and r["new_lines"] == []


def test_a_list_git_never_saw_is_absent_never_no_change(deck):
    r = refresher.compute("d", log=[_game("1 Something Else\n")], versions=[])
    assert "not in the deck's history" in r["absent"] and "same_list" not in r


def test_no_game_is_absent(deck):
    assert refresher.compute("d", log=[], versions=[]) == {"absent": "no game logged yet"}


def test_the_tracked_info_json_carries_the_refresher():
    path = ROOT / "data/decks/heliod/info.json"
    if not path.exists():
        pytest.skip("no tracked deck in this checkout")
    assert "refresher" in json.loads(path.read_text())


def test_the_deck_page_draws_it_first_in_play_it():
    js = (ROOT / "viz/js/deck-view.js").read_text()
    assert "play: [refresherPanel(d), mulliganPanel(d)" in js
