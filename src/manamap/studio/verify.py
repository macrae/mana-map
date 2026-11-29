"""A reskinned card's text against the real card it plays as.

Reads the corpus read-only through `card_pool` (the one reader of cards.csv). The
custom card's name and the real card's name are both folded to CARDNAME before
comparing, so a correct reskin reads as a match; a mismatch carries the real text
with the custom names substituted in, as the proposed fix. Nothing is written to
the CSV — a fix lands only on the designer's word.
"""
from __future__ import annotations

import json
import re

from manamap.pilot import card_pool
from manamap.studio import sandbox

NAME = "CARDNAME"


def short(name: str) -> str:
    """'Sisay, Weatherlight Captain' -> 'Sisay' (how oracle text refers to a legend)."""
    return name.split(",")[0].strip()


def fold(text: str, *names: str) -> str:
    out = text or ""
    for n in sorted({x for x in names if x}, key=len, reverse=True):
        out = out.replace(n, NAME)
    # Current Oracle says "this land" / "this creature" where older text (and most
    # designers) write the card's name; both are the same reference.
    out = re.sub(r"\b[Tt]his (creature|land|artifact|enchantment|card|spell|"
                 r"permanent|Equipment|Vehicle)\b", NAME, out)
    out = out.replace("—", "-").replace("−", "-")
    out = re.sub(r"\([^)]*\)", "", out)          # reminder text is not rules text
    # An ability word ("Vivid -", "Channel -") is flavour, not rules: drop the label.
    out = re.sub(r"(^|\n|\. )[A-Z][a-z]+( [a-z]+)* - ", r"\1", out)
    return re.sub(r"\s+", " ", out).strip().lower()


def rename(text: str, real: str, custom: str) -> str:
    out = text.replace(real, custom)
    if short(real) != real:
        out = out.replace(short(real), short(custom))
    return out


def check(card: dict, oracle: dict, pool: dict) -> dict:
    real = card["plays_as"]
    row = {"num": card["num"], "name": card["name"], "plays_as": real}
    if real not in oracle:
        row["status"] = "not in corpus"
        return row
    want = oracle[real]
    names = (real, short(real), card["name"], short(card["name"]))
    same = fold(card["oracle"], *names) == fold(want, *names)
    # A reskin the designer changed on purpose says so in its text source ("Modified: …");
    # it still shows the real text beside it, but it is not a mismatch to fix.
    on_purpose = (card.get("text_source") or "").lower().startswith("modified")
    row["status"] = "match" if same else ("modified by design" if on_purpose else "differs")
    if not same:
        row["csv"] = card["oracle"]
        row["proposed"] = rename(want, real, card["name"])
    info = (pool or {}).get(real) or {}
    if info:
        if info.get("mana_cost", "") != card["mana_cost"] and card["card_type"] != "Land":
            row["cost"] = {"csv": card["mana_cost"], "real": info["mana_cost"]}
        if bool(info.get("game_changer")) != card["game_changer"]:
            row["game_changer"] = {"csv": card["game_changer"],
                                   "real": bool(info.get("game_changer"))}
    return row


def scryfall_oracle(names) -> dict:
    """{name: oracle text WITH its line breaks} for `names`, from the Scryfall bulk
    (cards.csv flattens the breaks, and a printed card needs them). A double-faced
    card joins its faces' text. Empty when the bulk is absent."""
    import gzip

    from manamap.config import RAW_JSON_PATH
    if not RAW_JSON_PATH.exists():
        return {}
    want, out = set(names), {}
    with gzip.open(RAW_JSON_PATH, "rt", encoding="utf-8") as fh:
        for line in fh:                               # the bulk is JSONL since 2026-08
            line = line.strip().rstrip(",")
            if not line or line in "[]" or not any(n in line for n in want):
                continue
            card = json.loads(line)
            if card.get("name") in want:
                text = card.get("oracle_text")
                if text is None and card.get("card_faces"):
                    text = "\n".join(f.get("oracle_text", "") for f in card["card_faces"])
                out[card["name"]] = text or ""
    return out


def verify(slug: str) -> dict:
    data = sandbox.load_set(slug)
    oracle, pool = dict(card_pool.corpus_oracle()), card_pool.load_pool() or {}
    oracle.update(scryfall_oracle({c["plays_as"] for c in data["cards"] if c["plays_as"]}))
    rows = [check(c, oracle, pool) for c in data["cards"] if c["plays_as"]]
    payload = {"slug": slug, "checked": len(rows), "rows": rows}
    sandbox.write_json(slug, "verify.json", payload)
    return payload


def main(args) -> int:
    payload = verify(args.slug)
    rows = payload["rows"]
    OK = ("match", "modified by design")
    bad = [r for r in rows if r["status"] not in OK or "cost" in r or "game_changer" in r]
    print(f"{args.slug}: {payload['checked']} reskins checked against the corpus; "
          f"{len(rows) - len(bad)} clean, {len(bad)} to look at"
          + (f" ({sum(r['status'] == 'modified by design' for r in rows)} modified by design)"
             if any(r['status'] == 'modified by design' for r in rows) else ""))
    for r in bad:
        bits = [r["status"]]
        if "cost" in r:
            bits.append(f"cost {r['cost']['csv']} vs real {r['cost']['real']}")
        if "game_changer" in r:
            bits.append(f"Game Changer csv={r['game_changer']['csv']} "
                        f"real={r['game_changer']['real']}")
        print(f"  #{r['num']:>3} {r['name']} ({r['plays_as']}): {'; '.join(bits)}")
        if args.full and "proposed" in r:
            print(f"        csv:  {r['csv']}")
            print(f"        real: {r['proposed']}")
    print(f"  -> {sandbox.path(args.slug, 'verify.json')}")
    return 0
