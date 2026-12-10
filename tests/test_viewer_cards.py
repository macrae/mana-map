"""The public viewer's card file (`manamap viewer-cards`, step 14b)."""

import json

import pytest

from manamap import config
from manamap.export import spread, viewer_cards


def _projection():
    return [
        {"x": 1.0, "y": 2.0, "n": "Blood Artist", "t": "Creature — Vampire", "mc": "{1}{B}",
         "o": "Whenever a creature dies…", "c": "B", "er": 120, "k": "x", "f": "commander", "p": "0"},
        {"x": 3.0, "y": 4.0, "n": "Forest", "t": "Basic Land — Forest", "mc": None,
         "o": None, "c": "Colorless", "er": None, "r": "common"},
    ]


def test_the_file_is_the_viewers_fields_row_for_row():
    doc = viewer_cards.build(_projection())
    assert set(doc) == {"meta", *viewer_cards.FIELDS}, "a field the viewer does not draw shipped"
    assert doc["n"] == ["Blood Artist", "Forest"]
    assert doc["t"][1] == "Basic Land — Forest" and doc["c"] == ["B", "Colorless"]
    assert all(len(doc[key]) == 2 for key in viewer_cards.FIELDS)
    assert doc["meta"]["n"] == 2


def test_missing_text_is_empty_and_a_missing_rank_stays_missing():
    doc = viewer_cards.build(_projection())
    assert doc["mc"][1] == "" and doc["o"][1] == ""      # the page never tests a string for null
    assert doc["er"] == [120, None]                       # unranked is absent, never rank zero


def test_the_stamp_is_the_skys_stamp_for_the_same_projection():
    """The viewer joins cards to positions by row; one stamp says they share a source."""
    projection = _projection()
    assert viewer_cards.build(projection)["meta"]["source_sha256"] == spread.source_sha256(projection)
    moved = [dict(projection[1]), dict(projection[0])]
    assert viewer_cards.build(moved)["meta"]["source_sha256"] != spread.source_sha256(projection)


@pytest.mark.regression
def test_the_tracked_file_is_what_the_tracked_projection_renders():
    for path in (config.VIEWER_CARDS_PATH, config.ABILITY_PROJECTION_PATH, config.SKY_PATH):
        if not path.exists():
            pytest.skip(f"{path.name} not generated (run `manamap viewer-cards`)")
    projection = json.loads(config.ABILITY_PROJECTION_PATH.read_text(encoding="utf-8"))
    tracked = config.VIEWER_CARDS_PATH.read_text(encoding="utf-8")
    # A bool, not the two strings: pytest would spend minutes diffing 8 MB to explain a failure.
    fresh = viewer_cards.render(viewer_cards.build(projection)) == tracked
    assert fresh, "viewer_cards.json is stale — run `manamap viewer-cards`"
    sky = json.loads(config.SKY_PATH.read_text(encoding="utf-8"))
    assert json.loads(tracked)["meta"]["source_sha256"] == sky["meta"]["source_sha256"], (
        "the viewer's cards and its sky were built from different projections")
