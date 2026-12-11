"""The model stamp, and the staleness nothing could see.

Regenerating the fleet after the mana-rock and colour fixes left 39 figures
quoted in authored prose describing a model that no longer runs — and
`validate-diagnosis`, `validate-strategic-frame` and `validate-tutor-guide` all
passed, because the decklist sha had not moved and no artifact recorded which
MODEL produced a number.
"""

import json

import pytest

from conftest import is_retired, requires_data, requires_deck
from manamap.pilot import goldfish, model_staleness
from manamap.config import DECKS_DIR


def test_the_stamp_is_derived_not_hand_kept():
    """A version somebody has to remember to bump is one that will not be."""
    a = goldfish.model_version()
    assert a == goldfish.model_version(), "not deterministic"
    assert len(a) == 12 and all(c in "0123456789abcdef" for c in a)


def test_the_stamp_moves_when_the_simulator_moves(tmp_path, monkeypatch):
    """Coarse ON PURPOSE — a sha over the file, not a curated list of
    'model-facing' lines. The curated version is the judgement call that goes
    wrong silently; the cost of the coarse one is a regeneration nobody needed
    after a comment edit, which is the cheaper mistake."""
    import pathlib

    # THE SIMULATOR IS FOUR FILES since 2026-09-13, so a fake tree needs all
    # four. This copied `goldfish.py` alone into tmp and pointed `__file__` at
    # it; after the split that directory is missing three siblings and the stamp
    # cannot be computed at all.
    here = pathlib.Path(goldfish.__file__).parent
    fake_dir = tmp_path / "sim"
    fake_dir.mkdir()
    for name in goldfish._MODEL_FILES:
        (fake_dir / name).write_bytes((here / name).read_bytes())

    # `_hash_sources`, not `model_version`: since 2026-10-05 the version is
    # stamped ONCE at import (a long-lived worker must report the code it
    # loaded, not the disk now — tests/test_pilot_try_cache_honesty.py), so the
    # property "the hash covers the simulator" lives in the function it stamps.
    before = goldfish._hash_sources()
    assert before == goldfish.model_version()
    monkeypatch.setattr(goldfish, "__file__", str(fake_dir / "goldfish.py"))
    assert goldfish._hash_sources() == before, (
        "a byte-identical copy of the simulator must stamp identically")

    (fake_dir / "goldfish_profiles.py").write_bytes(
        (here / "goldfish_profiles.py").read_bytes() + b"\n# a comment\n")
    assert goldfish._hash_sources() != before, (
        "editing a CARD READER did not move the version — the stamp is not "
        "derived from what it claims to describe, and after the split that is "
        "two thirds of the simulator")


def test_an_unknown_deck_is_not_a_staleness_verdict():
    """`stamp_of` runs inside three validators. `deck_dir` raises on a missing
    directory, and letting that through turns an absent deck into a crash in a
    gate about something else."""
    assert model_staleness.stamp_of("no-such-deck-here") is None
    assert model_staleness.note("no-such-deck-here", {}) == ''


@pytest.mark.regression
@requires_deck
def test_every_tracked_goldfish_carries_the_stamp():
    stamped = 0
    for path in sorted(DECKS_DIR.glob("*/goldfish_metrics.json")):
        meta = json.loads(path.read_text())["meta"]
        assert "model_version" in meta, path
        stamped += 1
    assert stamped >= 8, f"only {stamped} artifacts checked"


@pytest.mark.regen
@requires_data
@requires_deck
def test_the_fleet_is_stamped_with_the_model_that_is_running():
    """If this fails the fleet needs regenerating — which is the whole point of
    having the stamp, and was undecidable before it.

    MARKED `regen` SINCE 2026-10-21, so it runs with `make regression` and
    `prepush-full` and never with `make prepush`: a model edit in the pilot's
    loop no longer reds the python area and forces a fleet rebuild. Locally an
    older stamp is a STATE `deck-status` and the workbench report; the fleet
    catches up with `regen --fleet` at a release or on his word.
    """
    current = goldfish.model_version()
    checked, stale = 0, []
    for path in sorted(DECKS_DIR.glob("*/goldfish_metrics.json")):
        if is_retired(path.parent):
            continue
        checked += 1
        if json.loads(path.read_text())["meta"].get("model_version") != current:
            stale.append(path.parent.name)
    assert checked >= 5, "no live deck was checked; the glob or the skip is wrong"
    assert not stale, (
        f"{len(stale)} deck(s) were measured by an older simulator: {stale}. "
        f"Re-run `manamap pilot goldfish <slug>` for each.")


@pytest.mark.regression
@requires_data
@requires_deck
def test_prose_written_against_an_older_model_is_REPORTED_not_failed(monkeypatch):
    """The three states, and only one of them is evidence.

    A document with no stamp predates stamping — unknown, not stale — and
    saying otherwise would redden every agent artifact in the repo on day one.
    """
    current = goldfish.model_version()
    # THE DOC'S THREE STATES, with the deck's own figures held current: since
    # 2026-10-21 the fleet is routinely behind the running model between
    # releases (lazy builds), and that is the FIGURES' note, tested below.
    monkeypatch.setattr(model_staleness, "stamp_of", lambda slug, branch=None: current)
    assert model_staleness.note("heliod", {"model_version": current}) == ""
    assert model_staleness.note("heliod", {}) == "", "an unstamped doc is not stale"
    note = model_staleness.note("heliod", {"model_version": "0" * 12})
    assert "OLDER MODEL" in note
    assert "Do NOT hand-edit" in note, (
        "the note must say what NOT to do — hand-patching prose to green a "
        "gate puts a fresh claim under an old byline")
