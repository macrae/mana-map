"""Step 12b: Spread the function map into an even sky -> the layout the public viewer draws.

PaCMAP packs the cards into tight islands with most of the plane empty (about a sixth of
it holds a card). The viewer wants a sky that is lit all over, with the clusters still
readable as denser continents. This step slides the tracked projection toward an even,
wide ellipse by SLICED OPTIMAL TRANSPORT — pick a direction, sort the cards along it, move
each to the matching rank of the target, repeat — and stops part-way (`SKY_BLEND`). Each
slide is monotone along its direction, so what sat beside a card still sits beside it.

Reads `projection_2d_ability.json` and `regions_ability.json`; writes `sky_ability.json`:
the new coordinates in corpus order (`xy`, flat) and every region's centre among its own
members (`regions`). It never touches the projection or the regions: membership is the
clustering's, only the positions are redrawn. Deterministic (`SKY_SEED`), about a second.

Only the function space gets a sky, because the viewer's neighbour lines are drawn from
that space and a map in any other space sends them across the whole screen.
"""

import hashlib
import json

import numpy as np

from manamap.config import (
    ABILITY_PROJECTION_PATH,
    REGIONS_ABILITY_PATH,
    SKY_ASPECT,
    SKY_BLEND,
    SKY_HALF_HEIGHT,
    SKY_ITERS,
    SKY_PATH,
    SKY_SEED,
)

VERSION = 1
#: The grid `occupancy` counts cells on. A figure for the reader, never a gate on its own.
OCCUPANCY_GRID = 60


def _slide(points, target, iters, rng):
    """`points` slid onto `target`'s distribution, one random direction at a time."""
    p = points.copy()
    for _ in range(iters):
        theta = rng.random() * np.pi
        c, s = np.cos(theta), np.sin(theta)
        along = p[:, 0] * c + p[:, 1] * s
        # A stable sort, so two cards at one spot keep corpus order on every machine.
        order = np.argsort(along, kind="stable")
        move = np.empty(len(p))
        move[order] = np.sort(target[:, 0] * c + target[:, 1] * s) - along[order]
        p[:, 0] += move * c
        p[:, 1] += move * s
    return p


def spread(points, blend=SKY_BLEND, aspect=SKY_ASPECT, iters=SKY_ITERS, seed=SKY_SEED,
           half_height=SKY_HALF_HEIGHT):
    """The spread layout for an (n, 2) array, row for row.

    `blend` 0 is the input's own shape and 1 is the even ellipse; between them the two are
    mixed on one scale. The result is centred, and scaled so all but the outermost half
    percent of cards sit within `half_height` of the horizontal axis.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"spread wants an (n, 2) array, got {points.shape}")
    if not 0.0 <= blend <= 1.0:
        raise ValueError(f"blend must be within 0..1, got {blend}")
    rng = np.random.default_rng(seed)
    unit = (points - points.mean(0)) / points.std()
    radius = np.sqrt(rng.random(len(points)))
    angle = rng.random(len(points)) * 2 * np.pi
    target = np.c_[aspect * radius * np.cos(angle), radius * np.sin(angle)] * 2.0
    even = _slide(unit, target, iters, rng)
    out = blend * even + (1.0 - blend) * unit * (even.std() / unit.std())
    out -= out.mean(0)
    return out * (half_height / np.percentile(np.abs(out[:, 1]), 99.5))


def occupancy(points, grid=OCCUPANCY_GRID):
    """The share of a `grid` x `grid` lattice over the layout that holds at least one card."""
    p = np.asarray(points, dtype=np.float64)
    p = p - p.mean(0)
    span = np.percentile(np.abs(p), 99.5, axis=0) * 2
    cell = np.floor((p / span + 0.5) * grid).astype(int)
    inside = ((cell >= 0) & (cell < grid)).all(1)
    return len({(int(a), int(b)) for a, b in cell[inside]}) / (grid * grid)


def region_centres(xy, regions_doc):
    """`{region id: [cx, cy]}`: the median position of each region's own members."""
    centres = {}
    for level, rows in sorted(regions_doc.get("membership", {}).items()):
        rows = np.asarray(rows)
        if len(rows) != len(xy):
            raise ValueError(
                f"membership {level} has {len(rows)} rows for {len(xy)} cards — the "
                f"regions and the projection are out of step; run `manamap cluster-regions`")
        for cluster in np.unique(rows[rows >= 0]):
            cx, cy = np.median(xy[rows == cluster], axis=0)
            centres[f"{level}_{int(cluster)}"] = [round(float(cx), 3), round(float(cy), 3)]
    return centres


def source_sha256(projection):
    """What the sky was computed from: every card's name and position, in corpus order."""
    h = hashlib.sha256()
    for d in projection:
        h.update(f"{d['n']}\t{d['x']}\t{d['y']}\n".encode("utf-8"))
    return h.hexdigest()


def build(projection, regions_doc):
    """The whole `sky_ability.json` document for a projection and its regions."""
    raw = np.array([[d["x"], d["y"]] for d in projection], dtype=np.float64)
    xy = np.round(spread(raw), 3)
    return {
        "meta": {
            "version": VERSION,
            "space": "function",
            "n": len(projection),
            "source_sha256": source_sha256(projection),
            "method": "sliced optimal transport toward an even ellipse, blended part-way",
            "blend": SKY_BLEND, "aspect": SKY_ASPECT, "iters": SKY_ITERS, "seed": SKY_SEED,
            "half_height": SKY_HALF_HEIGHT,
            "occupancy": {"grid": OCCUPANCY_GRID,
                          "before": round(occupancy(raw), 3),
                          "after": round(occupancy(xy), 3)},
        },
        "xy": [float(v) for v in xy.ravel()],
        "regions": region_centres(xy, regions_doc),
    }


def render(doc):
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n"


def main():
    for path, step in ((ABILITY_PROJECTION_PATH, "reduce"),
                       (REGIONS_ABILITY_PATH, "cluster-regions")):
        if not path.exists():
            raise SystemExit(f"{path} not found — run `manamap {step}` first")
    projection = json.loads(ABILITY_PROJECTION_PATH.read_text(encoding="utf-8"))
    regions_doc = json.loads(REGIONS_ABILITY_PATH.read_text(encoding="utf-8"))
    doc = build(projection, regions_doc)
    SKY_PATH.write_text(render(doc), encoding="utf-8")
    occ = doc["meta"]["occupancy"]
    print(f"  {doc['meta']['n']:,} cards spread (blend {SKY_BLEND}): the sky in use went "
          f"{occ['before']:.0%} -> {occ['after']:.0%}; {len(doc['regions'])} region centres")
    print(f"  Wrote {SKY_PATH.name} ({SKY_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
