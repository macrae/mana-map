"""The public viewer's card file (`manamap viewer-cards`, step 14b)."""

import json

import pytest

from manamap import config
from manamap.export import spread, viewer_cards


def _projection():
    return [
        {"x": 1.0, "y": 2.0, "n": "Blood Artist", "t": "Creature — Vampire", "mc": "{1}{B}",
         "o": "Whenever a creature dies…", "c": "B", "m": 2.0, "er": 120, "k": "x", "f": "commander", "p": "0"},
        {"x": 3.0, "y": 4.0, "n": "Forest", "t": "Basic Land — Forest", "mc": None,
         "o": None, "c": "Colorless", "er": None, "r": "common"},
    ]


IMAGES = ["front/a/4/a471b306-4941-4e46-a0cb-d92895c16f8a.jpg?1783907750", ""]


def test_the_file_is_the_viewers_fields_row_for_row():
    doc = viewer_cards.build(_projection(), IMAGES)
    assert set(doc) == {"meta", *viewer_cards.FIELDS}, "a field the viewer does not draw shipped"
    assert doc["n"] == ["Blood Artist", "Forest"]
    assert doc["t"][1] == "Basic Land — Forest" and doc["c"] == ["B", "Colorless"]
    assert all(len(doc[key]) == 2 for key in viewer_cards.FIELDS)
    assert doc["meta"]["n"] == 2


def test_missing_text_is_empty_and_a_missing_rank_stays_missing():
    doc = viewer_cards.build(_projection(), IMAGES)
    assert doc["im"] == IMAGES
    assert doc["mc"][1] == "" and doc["o"][1] == ""      # the page never tests a string for null
    assert doc["er"] == [120, None]
    assert doc["m"] == [2.0, None]                       # unranked is absent, never rank zero


def test_the_stamp_is_the_skys_stamp_for_the_same_projection():
    """The viewer joins cards to positions by row; one stamp says they share a source."""
    projection = _projection()
    assert viewer_cards.build(projection, IMAGES)["meta"]["source_sha256"] == spread.source_sha256(projection)
    moved = [dict(projection[1]), dict(projection[0])]
    assert viewer_cards.build(moved, IMAGES)["meta"]["source_sha256"] != spread.source_sha256(projection)
    with pytest.raises(ValueError, match="out of step"):
        viewer_cards.build(projection, IMAGES[:1])


def test_a_picture_is_the_dumps_own_address_and_a_two_faced_card_shows_its_front():
    url = "https://cards.scryfall.io/normal/"
    dump = [
        {"oracle_id": "a", "name": "One", "image_uris": {"normal": url + IMAGES[0]}},
        {"oracle_id": "b", "name": "Two", "card_faces": [
            {"image_uris": {"normal": url + "front/0/1/00000000-0000-0000-0000-000000000001.jpg?5"}},
            {"image_uris": {"normal": url + "back/0/1/00000000-0000-0000-0000-000000000001.jpg?5"}}]},
        {"oracle_id": "c", "name": "No picture"},
    ]
    tails = viewer_cards.image_tails(["b", "a", "c", "missing"], dump)
    assert tails == ["front/0/1/00000000-0000-0000-0000-000000000001.jpg?5", IMAGES[0], "", ""]


@pytest.mark.parametrize("address", [
    "https://api.scryfall.com/cards/named?exact=One&format=image",      # the rate-limited API
    "https://cards.scryfall.io/normal/front/a/4/not-a-card-id.jpg?1",
    "https://example.com/normal/" + IMAGES[0],
])
def test_an_address_the_page_could_not_build_is_refused_not_blanked(address):
    with pytest.raises(SystemExit, match="cannot build"):
        viewer_cards.image_tails(["a"], [{"oracle_id": "a", "name": "One", "image_uris": {"normal": address}}])


@pytest.mark.regression
def test_the_tracked_file_is_what_the_tracked_projection_renders():
    for path in (config.VIEWER_CARDS_PATH, config.ABILITY_PROJECTION_PATH, config.SKY_PATH):
        if not path.exists():
            pytest.skip(f"{path.name} not generated (run `manamap viewer-cards`)")
    projection = json.loads(config.ABILITY_PROJECTION_PATH.read_text(encoding="utf-8"))
    tracked = config.VIEWER_CARDS_PATH.read_text(encoding="utf-8")
    doc = json.loads(tracked)
    # The pictures come from the Scryfall dump, which is not tracked: with it, they are
    # rebuilt too; without it, the tracked ones are checked for form and carried over.
    images = (viewer_cards.load_images(projection) if config.RAW_JSON_PATH.exists()
              else doc["im"])
    # A bool, not the two strings: pytest would spend minutes diffing 10 MB to explain a failure.
    fresh = viewer_cards.render(viewer_cards.build(projection, images)) == tracked
    assert fresh, "viewer_cards.json is stale — run `manamap viewer-cards`"
    shaped = sum(1 for im in doc["im"] if viewer_cards.IMAGE_TAIL.match(im))
    assert shaped + doc["im"].count("") == len(doc["im"]), "a picture address of another shape"
    assert shaped >= 0.99 * len(doc["im"]), "more than 1% of cards have no picture"
    sky = json.loads(config.SKY_PATH.read_text(encoding="utf-8"))
    assert doc["meta"]["source_sha256"] == sky["meta"]["source_sha256"], (
        "the viewer's cards and its sky were built from different projections")
