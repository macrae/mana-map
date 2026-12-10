"""Step 14b: The public viewer's card file -> only the fields the viewer draws.

The public viewer (`viz/viewer/`) shows a card's name, type line, mana cost, rules text
and colour, and sizes its star by EDHREC rank. The tracked projection carries those and a
dozen fields the viewer never reads, in a record per card (13.7 MB). This step writes
`viewer_cards.json`: the six fields as six parallel lists in corpus order (about 8 MB,
under 2 MB compressed on the wire), so a visitor downloads what the page uses.

Reads `projection_2d_ability.json` — the same file the sky (step 12b) is spread from — and
stamps the same `source_sha256`, so the viewer's cards and its positions can be held to one
projection. Positions are not copied here: `sky_ability.json` owns them.
"""

import json

from manamap.config import ABILITY_PROJECTION_PATH, VIEWER_CARDS_PATH
from manamap.export.spread import source_sha256

VERSION = 1
#: Viewer field -> what it is. The order is the file's key order.
FIELDS = {
    "n": "name",
    "t": "type line",
    "mc": "mana cost, braces kept",
    "o": "rules text",
    "c": "colour: W U B R G, Multicolor or Colorless",
    "er": "EDHREC rank, lower is better known; null when unranked",
}
#: Text fields are never null in the file: a missing one is the empty string.
TEXT = ("n", "t", "mc", "o", "c")


def build(projection):
    """The whole `viewer_cards.json` document for a projection."""
    doc = {"meta": {"version": VERSION, "n": len(projection),
                    "source_sha256": source_sha256(projection), "fields": FIELDS}}
    for key in FIELDS:
        doc[key] = [(d.get(key) or "") if key in TEXT else d.get(key) for d in projection]
    return doc


def render(doc):
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n"


def main():
    if not ABILITY_PROJECTION_PATH.exists():
        raise SystemExit(f"{ABILITY_PROJECTION_PATH} not found — run `manamap reduce` first")
    projection = json.loads(ABILITY_PROJECTION_PATH.read_text(encoding="utf-8"))
    VIEWER_CARDS_PATH.write_text(render(build(projection)), encoding="utf-8")
    print(f"  {len(projection):,} cards, {len(FIELDS)} fields each")
    print(f"  Wrote {VIEWER_CARDS_PATH.name} ({VIEWER_CARDS_PATH.stat().st_size / 1e6:.1f} MB; "
          f"the projection is {ABILITY_PROJECTION_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
