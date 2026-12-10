"""Step 14b: The public viewer's card file -> only the fields the viewer draws.

The public viewer (`viz/viewer/`) shows a card's name, type line, mana cost, rules text,
colour and picture, filters by mana value, and sizes its star by EDHREC rank. The tracked projection carries a
dozen fields the viewer never reads, in a record per card (13.7 MB). This step writes
`viewer_cards.json`: eight fields as parallel lists in corpus order (about 10 MB, near
2 MB compressed on the wire), so a visitor downloads what the page uses.

Reads `projection_2d_ability.json` — the same file the sky (step 12b) is spread from — and
stamps the same `source_sha256`, so the viewer's cards and its positions can be held to one
projection. Positions are not copied here: `sky_ability.json` owns them.

CARD PICTURES ARE LINKS TO SCRYFALL'S IMAGE FILES, TAKEN FROM THE BULK DUMP (`im`).
Scryfall's API limits `/cards/named` to two requests a second and says a site that
resolves many card images must use the bulk data; its file host (`cards.scryfall.io`)
has no limit (scryfall.com/docs/api/rate-limits, read 2026-12-09). So each card carries
the tail of its picture's address as the dump gives it, and the page asks the file host
directly. The dump is not tracked: without it this step refuses, and the freshness test
checks `im` for form only.
"""

import gzip
import json
import re

import pandas as pd

from manamap.config import (
    ABILITY_PROJECTION_PATH,
    OUTPUT_CSV_PATH,
    RAW_JSON_PATH,
    VIEWER_CARDS_PATH,
)
from manamap.export.spread import source_sha256

VERSION = 3
#: Where Scryfall serves card pictures, and the shape of an address under it. The page
#: builds `IMAGE_HOST + <size> + "/" + im[i]`, size being `small` or `normal`.
IMAGE_HOST = "https://cards.scryfall.io/"
IMAGE_URL = re.compile(r"^https://cards\.scryfall\.io/normal/(.+)$")
IMAGE_TAIL = re.compile(r"^(front|back)/[0-9a-f]/[0-9a-f]/[0-9a-f-]{36}\.jpg\?\d+$")
#: Viewer field -> what it is. The order is the file's key order.
FIELDS = {
    "n": "name",
    "t": "type line",
    "mc": "mana cost, braces kept",
    "o": "rules text",
    "c": "colour: W U B R G, Multicolor or Colorless",
    "m": "mana value",
    "er": "EDHREC rank, lower is better known; null when unranked",
    "im": "picture: the address under cards.scryfall.io/<size>/; empty when there is none",
}
#: Text fields are never null in the file: a missing one is the empty string.
TEXT = ("n", "t", "mc", "o", "c", "im")


def image_tails(oracle_ids, dump_cards):
    """One picture tail per corpus row, from the bulk dump's own `image_uris`.

    A two-faced card keeps its pictures on its faces; the front is the card's picture.
    An address that is not under the image host in the expected shape is an error here,
    not a silent blank: the page would otherwise build a link to nowhere.
    """
    by_id = {c["oracle_id"]: c for c in dump_cards if "oracle_id" in c}
    tails = []
    for oracle_id in oracle_ids:
        card = by_id.get(oracle_id) or {}
        uris = card.get("image_uris") or ((card.get("card_faces") or [{}])[0].get("image_uris"))
        if not uris or not uris.get("normal"):
            tails.append("")
            continue
        found = IMAGE_URL.match(uris["normal"])
        if not found or not IMAGE_TAIL.match(found.group(1)):
            raise SystemExit(f"{card.get('name')}: a picture address the viewer cannot build "
                             f"({uris['normal']}) — Scryfall's layout changed; read IMAGE_TAIL")
        tails.append(found.group(1))
    return tails


def build(projection, images):
    """The whole `viewer_cards.json` document: a projection and one picture tail per row."""
    if len(images) != len(projection):
        raise ValueError(f"{len(images)} pictures for {len(projection)} cards — out of step")
    doc = {"meta": {"version": VERSION, "n": len(projection),
                    "source_sha256": source_sha256(projection),
                    "image_host": IMAGE_HOST, "fields": FIELDS}}
    rows = [dict(d, im=im) for d, im in zip(projection, images)]
    for key in FIELDS:
        doc[key] = [(d.get(key) or "") if key in TEXT else d.get(key) for d in rows]
    return doc


def load_images(projection):
    """The picture tails for `projection`, row for row, from cards.csv and the dump."""
    cards = pd.read_csv(OUTPUT_CSV_PATH, usecols=["oracle_id", "name"], low_memory=False)
    if list(cards["name"]) != [d["n"] for d in projection]:
        raise SystemExit("cards.csv and the projection name different cards row for row — "
                         "re-run the pipeline from the step that changed")
    with gzip.open(RAW_JSON_PATH, "rt", encoding="utf-8") as fh:
        dump = [json.loads(line) for line in fh if line.strip()]
    return image_tails(cards["oracle_id"], dump)


def render(doc):
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n"


def main():
    if not ABILITY_PROJECTION_PATH.exists():
        raise SystemExit(f"{ABILITY_PROJECTION_PATH} not found — run `manamap reduce` first")
    if not RAW_JSON_PATH.exists():
        raise SystemExit(f"{RAW_JSON_PATH.name} not found — the card pictures come from the "
                         f"Scryfall dump; run `manamap download` first")
    projection = json.loads(ABILITY_PROJECTION_PATH.read_text(encoding="utf-8"))
    images = load_images(projection)
    VIEWER_CARDS_PATH.write_text(render(build(projection, images)), encoding="utf-8")
    print(f"  {len(projection):,} cards, {len(FIELDS)} fields each; "
          f"{sum(1 for im in images if im):,} with a picture")
    print(f"  Wrote {VIEWER_CARDS_PATH.name} ({VIEWER_CARDS_PATH.stat().st_size / 1e6:.1f} MB; "
          f"the projection is {ABILITY_PROJECTION_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
