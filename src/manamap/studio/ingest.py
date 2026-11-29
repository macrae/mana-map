"""A designer's CSV -> `set.json`: one normalised record per card, plus what is missing.

The CSV stays the source of truth (`private/<set>/cards.csv`, edited in place);
`set.json` is derived from it and rewritten on every ingest.
"""
from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

from manamap.studio import sandbox

# CSV header -> record key. Unknown headers are kept under `extra`.
COLUMNS = {
    "#": "num", "Card name": "name", "Group": "group",
    "Plays as (real card)": "plays_as", "Family tie": "tie", "Deck job": "job",
    "Mana cost": "mana_cost", "Mana value": "mv", "Colors": "colors",
    "Color identity": "identity", "Supertype": "supertype", "Card type": "card_type",
    "Subtype": "subtype", "Rarity": "rarity", "P/T": "pt", "Oracle text": "oracle",
    "Abilities (plain English)": "plain", "Flavor text": "flavor",
    "Art direction": "art_direction", "Inspired by (cards and art)": "inspired_by",
    "Game Changer": "game_changer", "Text source": "text_source",
    "Design notes": "notes",
}
SYMBOL = re.compile(r"\{([^}]+)\}")


def parse_cost(cost: str) -> list[str]:
    """'{2}{W}{U/P}' -> ['2', 'W', 'U/P']. Text outside braces is an error upstream."""
    return SYMBOL.findall(cost or "")


def mana_value(symbols: list[str]) -> int:
    total = 0
    for s in symbols:
        if s.isdigit():
            total += int(s)
        elif s in ("X", "Y", "Z"):
            continue
        else:
            total += 1                       # a coloured, hybrid or Phyrexian pip
    return total


BASIC_TYPES = {"Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G"}


def rules_identity(mana_cost: str, oracle: str, subtype: str = "") -> str:
    """Colour identity by the rules (CR 903.4): every coloured mana symbol in the
    cost and the rules text (reminder text excluded), plus the colour of each basic
    land type, whose mana ability is intrinsic (CR 305.6) — Hallowed Fountain is WU,
    Command Tower is colourless. WUBRG order; '' = colourless."""
    text = re.sub(r"\([^)]*\)", "", oracle or "")
    found = {BASIC_TYPES[t] for t in (subtype or "").split() if t in BASIC_TYPES}
    for sym in SYMBOL.findall((mana_cost or "") + " " + text):
        found.update(ch for ch in sym.upper() if ch in "WUBRG")
    return "".join(c for c in "WUBRG" if c in found)


def type_line(rec: dict) -> str:
    left = " ".join(x for x in (rec["supertype"], rec["card_type"]) if x)
    return f"{left} — {rec['subtype']}" if rec["subtype"] else left


def issues(rec: dict) -> list[str]:
    out = []
    basic = rec["supertype"] == "Basic"
    if not rec["oracle"] and not basic:
        out.append("no oracle text")
    if not rec["art_direction"]:
        out.append("no art direction")
    if rec["card_type"] != "Land" and rec["mana_cost"]:
        stray = SYMBOL.sub("", rec["mana_cost"]).strip()
        if stray:
            out.append(f"mana cost has text outside braces: {stray!r}")
        if rec["mv"] != "" and str(mana_value(rec["symbols"])) != rec["mv"]:
            out.append(f"mana value {rec['mv']} but the cost reads "
                       f"{mana_value(rec['symbols'])}")
    if "Creature" in rec["card_type"] and not rec["pt"]:
        out.append("creature with no P/T")
    if rec["group"] == "White-label" and not rec["plays_as"]:
        out.append("white-label with no real card named")
    said = rec["identity"].upper() if re.fullmatch(r"[WUBRG]+", rec["identity"].upper()) else ""
    ruled = rules_identity(rec["mana_cost"], rec["oracle"], rec["subtype"])
    if rec["identity"] and set(said) != set(ruled):     # a blank column claims nothing
        out.append(f"colour identity column says {said or 'colourless'}, "
                   f"the card's symbols make it {ruled or 'colourless'}")
    if "name open" in rec["name"].lower():
        out.append("name still open")
    return out


def record(row: dict) -> dict:
    rec = {key: (row.get(col) or "").strip() for col, key in COLUMNS.items()}
    rec["extra"] = {k: v for k, v in row.items() if k not in COLUMNS and v}
    rec["num"] = int(rec["num"]) if rec["num"].isdigit() else rec["num"]
    rec["symbols"] = parse_cost(rec["mana_cost"])
    rec["type_line"] = type_line(rec)
    rec["game_changer"] = rec["game_changer"].lower() == "yes"
    rec["issues"] = issues(rec)
    return rec


def read_csv(src: Path) -> list[dict]:
    with open(src, encoding="utf-8-sig", newline="") as fh:
        return [record(row) for row in csv.DictReader(fh)]


def ingest(slug: str, src: Path | None = None) -> dict:
    """Copy `src` in as the set's CSV (when given) and rewrite `set.json` from it."""
    dest = sandbox.path(slug, "cards.csv")
    if src is not None and Path(src).resolve() != dest.resolve():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    cards = read_csv(dest)
    names = [c["name"] for c in cards]
    dupes = sorted({n for n in names if names.count(n) > 1})
    payload = {"slug": slug, "count": len(cards), "duplicate_names": dupes,
               "cards": cards}
    sandbox.write_json(slug, "set.json", payload)
    return payload


def main(args) -> int:
    payload = ingest(args.slug, Path(args.src) if args.src else None)
    flagged = [c for c in payload["cards"] if c["issues"]]
    print(f"{args.slug}: {payload['count']} cards -> "
          f"{sandbox.path(args.slug, 'set.json')}")
    if payload["duplicate_names"]:
        print(f"  DUPLICATE NAMES: {', '.join(payload['duplicate_names'])}")
    for c in flagged:
        print(f"  #{c['num']:>3} {c['name']}: {'; '.join(c['issues'])}")
    print(f"  {len(flagged)} card(s) flagged")
    return 0
