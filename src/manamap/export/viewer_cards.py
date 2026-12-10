"""Step 14b: The public viewer's card file -> only the fields the viewer draws.

The public viewer (`viz/viewer/`) shows a card's name, type line, mana cost, rules text,
colour and picture, filters by mana value, and sizes its star by EDHREC rank. The tracked projection carries a
dozen fields the viewer never reads, in a record per card (13.7 MB). This step writes
`viewer_cards.json`: eleven fields as parallel lists in corpus order (about 10 MB, near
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
from manamap.analysis.common import parse_tag_set
from manamap.config import SYNERGY_RULES
from manamap.export.spread import source_sha256

#: Every tag a synergy rule names, in first-appearance order: the bit positions of field `g`.
SYNERGY_TAGS = tuple(dict.fromkeys(tag for a, b, _ in SYNERGY_RULES for tag in (a, b)))
assert len(SYNERGY_TAGS) <= 31, "field `g` is one signed 32-bit integer in the page"

VERSION = 5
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
    "s": "set code of the LISTED printing (Scryfall's pick, usually the latest); not the first",
    "nw": "1 when the listed printing is the card's first printing, so the card is new in that set",
    "g": "which synergy tags the card has: bit i is meta.synergy.tags[i]",
}
#: Text fields are never null in the file: a missing one is the empty string.
TEXT = ("n", "t", "mc", "o", "c", "im", "s")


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


def build(projection, images, printings):
    """The whole `viewer_cards.json` document: a projection, and per row one picture tail
    and one printing. `printings` is `{"s": [...], "nw": [...], "sets": {code: [name, date]}}`.

    WHAT A SET MEANS HERE. `s` is the set of the printing Scryfall lists for the card, which
    is usually its latest. So a set's cards are those LISTED in it: every card new in a
    recent release, and whichever older cards were last reprinted there. `nw` marks the new
    ones. A card's first set is not known to the corpus (only its first date is), so an old
    set cannot be listed whole from this file.
    """
    if len(images) != len(projection):
        raise ValueError(f"{len(images)} pictures for {len(projection)} cards — out of step")
    if len(printings["s"]) != len(projection) or len(printings["nw"]) != len(projection):
        raise ValueError(f"{len(printings['s'])} printings for {len(projection)} cards — out of step")
    if len(printings["g"]) != len(projection):
        raise ValueError(f"{len(printings['g'])} tag sets for {len(projection)} cards — out of step")
    missing = sorted({code for code in printings["s"] if code} - set(printings["sets"]))
    if missing:
        raise ValueError(f"cards are listed in sets with no name: {missing[:5]}")
    doc = {"meta": {"version": VERSION, "n": len(projection),
                    "source_sha256": source_sha256(projection),
                    "image_host": IMAGE_HOST, "fields": FIELDS,
                    "sets": {code: printings["sets"][code] for code in sorted(printings["sets"])},
                    # "Plays with" is a rule over tags (analysis/synergy.py): a pair scores one
                    # for each rule whose two tags they hold between them, in either order. The
                    # page carries the tags and the rules so it can score any pair in any set.
                    "synergy": {"tags": list(SYNERGY_TAGS),
                                "rules": [[SYNERGY_TAGS.index(a), SYNERGY_TAGS.index(b), label]
                                          for a, b, label in SYNERGY_RULES]}}}
    rows = [dict(d, im=im, s=s, nw=nw, g=g)
            for d, im, s, nw, g in zip(projection, images, printings["s"], printings["nw"], printings["g"])]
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


def tag_bits(tags):
    """A card's synergy tags as one integer: bit i set when it has `SYNERGY_TAGS[i]`."""
    return sum(1 << i for i, tag in enumerate(SYNERGY_TAGS) if tag in tags)


def pair_score(a_bits, b_bits):
    """How many (rule, direction) hits two cards make: `synergy.build_synergy_graph`'s score."""
    score = 0
    for a, b, _ in SYNERGY_RULES:
        ia, ib = SYNERGY_TAGS.index(a), SYNERGY_TAGS.index(b)
        score += (a_bits >> ia & 1) & (b_bits >> ib & 1)
        score += (a_bits >> ib & 1) & (b_bits >> ia & 1)
    return score


def load_printings(projection):
    """Each row's listed set, whether that printing is its first, and its synergy tags, from cards.csv."""
    cards = pd.read_csv(OUTPUT_CSV_PATH, low_memory=False, keep_default_na=False, dtype=str,
                        usecols=["name", "set_code", "set_name", "released_at", "first_released_at",
                                 "mechanical_tags"])
    if list(cards["name"]) != [d["n"] for d in projection]:
        raise SystemExit("cards.csv and the projection name different cards row for row — "
                         "re-run the pipeline from the step that changed")
    sets = {}
    for code, name, date in zip(cards["set_code"], cards["set_name"], cards["released_at"]):
        if code and (code not in sets or date < sets[code][1]):
            sets[code] = [name, date]                  # a set's date is its earliest card's
    new = [int(bool(a) and a == b) for a, b in zip(cards["released_at"], cards["first_released_at"])]
    return {"s": list(cards["set_code"]), "nw": new, "sets": sets,
            "g": [tag_bits(parse_tag_set(tags)) for tags in cards["mechanical_tags"]]}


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
    printings = load_printings(projection)
    VIEWER_CARDS_PATH.write_text(render(build(projection, images, printings)), encoding="utf-8")
    print(f"  {len(projection):,} cards, {len(FIELDS)} fields each; "
          f"{sum(1 for im in images if im):,} with a picture; {len(printings['sets'])} sets, "
          f"{sum(printings['nw']):,} cards new in the set they are listed in")
    print(f"  Wrote {VIEWER_CARDS_PATH.name} ({VIEWER_CARDS_PATH.stat().st_size / 1e6:.1f} MB; "
          f"the projection is {ABILITY_PROJECTION_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
