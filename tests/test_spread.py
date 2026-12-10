"""The sky: the function map spread for the public viewer (`manamap spread`, step 12b).

Two promises are tested by driving `export.spread`: the sky fills, and a card's
neighbours stay beside it. The tracked `sky_ability.json` is then held to the tracked
projection it was computed from, and to the neighbour table the viewer draws lines from.
"""

import json

import numpy as np
import pytest

from manamap import config
from manamap.export import spread as sky


def _islands(n=3000, seed=3):
    """Five tight islands in a mostly empty plane: PaCMAP's shape in miniature."""
    rng = np.random.default_rng(seed)
    centres = np.array([[-18, 9], [14, 12], [0, -2], [-9, -14], [17, -10]], dtype=float)
    return centres[rng.integers(0, len(centres), n)] + rng.normal(0, 1.1, (n, 2))


def _nearest(points, k=8):
    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1)[:, :k]


def _neighbour_distance(points, neighbours):
    """Median distance from a card to its neighbours, as a share of the layout's width."""
    width = np.ptp(points[:, 0])
    return float(np.median(np.linalg.norm(points[:, None, :] - points[neighbours], axis=2)) / width)


def test_the_sky_fills_and_neighbours_stay_beside_their_card():
    before = _islands()
    after = sky.spread(before)
    assert sky.occupancy(after) > 2 * sky.occupancy(before)
    near = _nearest(before)
    strangers = np.random.default_rng(0).integers(0, len(before), near.shape)
    # What was next door is still close; a random other card is an order of magnitude further.
    assert _neighbour_distance(after, near) < 0.05
    assert _neighbour_distance(after, strangers) > 5 * _neighbour_distance(after, near)


def test_the_layout_is_row_for_row_with_its_input():
    """projection[i] == cards.csv[i]: shuffling the cards shuffles the sky the same way."""
    before = _islands()
    order = np.random.default_rng(1).permutation(len(before))
    assert np.allclose(sky.spread(before[order]), sky.spread(before)[order], atol=1e-6)


def test_the_same_input_gives_the_same_sky():
    before = _islands()
    assert np.array_equal(sky.spread(before), sky.spread(before))


def test_blend_runs_from_the_inputs_own_shape_to_an_even_sky():
    before = _islands()
    untouched = sky.spread(before, blend=0.0)
    # Blend 0 is the input, only centred and rescaled.
    assert np.corrcoef(untouched[:, 0], before[:, 0])[0, 1] > 0.999999
    assert np.corrcoef(untouched[:, 1], before[:, 1])[0, 1] > 0.999999
    filled = [sky.occupancy(sky.spread(before, blend=b)) for b in (0.0, 0.5, 1.0)]
    assert filled[0] < filled[1] < filled[2]
    with pytest.raises(ValueError):
        sky.spread(before, blend=1.5)


def test_all_but_the_outermost_cards_sit_inside_the_stated_height():
    after = sky.spread(_islands(), half_height=10.0)
    assert np.mean(np.abs(after[:, 1]) <= 10.0 + 1e-9) == pytest.approx(0.995, abs=0.002)
    assert np.allclose(after.mean(0), 0, atol=1e-9)


def test_a_region_is_centred_among_its_own_members():
    xy = np.array([[0, 0], [2, 0], [4, 6], [100, 100], [-50, 7]], dtype=float)
    centres = sky.region_centres(xy, {"membership": {"l0": [0, 0, 0, -1, 1]}})
    assert centres == {"l0_0": [2.0, 0.0], "l0_1": [-50.0, 7.0]}     # -1 belongs nowhere
    with pytest.raises(ValueError, match="out of step"):
        sky.region_centres(xy, {"membership": {"l0": [0, 0]}})


# ── the tracked artifact ────────────────────────────────────────────────


def _tracked():
    for path in (config.SKY_PATH, config.ABILITY_PROJECTION_PATH, config.REGIONS_ABILITY_PATH):
        if not path.exists():
            pytest.skip(f"{path.name} not generated (run `manamap spread`)")
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))      # noqa: E731
    return (load(config.SKY_PATH), load(config.ABILITY_PROJECTION_PATH),
            load(config.REGIONS_ABILITY_PATH))


@pytest.mark.regression
def test_the_tracked_sky_is_what_the_tracked_projection_renders():
    doc, projection, regions_doc = _tracked()
    fresh = sky.build(projection, regions_doc)
    assert doc["meta"] == fresh["meta"], "sky_ability.json is stale — run `manamap spread`"
    assert len(doc["xy"]) == 2 * len(projection)
    # A thousandth of a unit of slack: the last digit may round differently across machines.
    assert np.abs(np.array(doc["xy"]) - np.array(fresh["xy"])).max() <= 0.002
    assert doc["regions"].keys() == fresh["regions"].keys()
    assert {r["id"] for r in regions_doc["regions"]} <= doc["regions"].keys()


@pytest.mark.regression
def test_the_tracked_sky_keeps_reads_alike_neighbours_next_door():
    """The viewer draws a line from a card to each neighbour; held to the shipped table."""
    doc, _, _ = _tracked()
    if not config.NEIGHBOURS_BIN_PATH.exists():
        pytest.skip("neighbours.bin not generated (run `manamap viz-index`)")
    buf = config.NEIGHBOURS_BIN_PATH.read_bytes()
    n = int.from_bytes(buf[8:12], "little")
    k = int.from_bytes(buf[12:14], "little")
    similar = np.frombuffer(buf, dtype="<u2", count=n * k, offset=64).reshape(n, k)
    xy = np.array(doc["xy"]).reshape(-1, 2)
    assert len(xy) == n, "the sky and the neighbour table disagree on the card count"
    has = similar != 0xFFFF
    assert has.sum() > 10 * n
    dist = np.linalg.norm(xy[:, None, :] - xy[np.where(has, similar, 0)], axis=2)[has]
    width = np.ptp(xy[:, 0])
    assert np.median(dist) / width < 0.03
    assert np.percentile(dist, 90) / width < 0.10
    assert doc["meta"]["occupancy"]["after"] >= 0.5 > doc["meta"]["occupancy"]["before"]
