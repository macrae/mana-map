"""Edit a private set's CSV: the one writer of private/<set>/cards.csv.

Every edit rewrites the CSV (same columns, same quoting), re-derives set.json, and —
when the set folder is its own git repo — commits with the reason, so any change can
be read back or undone (`git -C private/<set> log -p`).
"""
from __future__ import annotations

import csv
import io
import subprocess

from manamap.studio import ingest, sandbox

# record key -> CSV header (the inverse of ingest.COLUMNS)
HEADER_OF = {v: k for k, v in ingest.COLUMNS.items()}
EDITABLE = {"name", "group", "plays_as", "tie", "job", "mana_cost", "mv", "colors",
            "identity", "supertype", "card_type", "subtype", "rarity", "pt", "oracle",
            "plain", "flavor", "art_direction", "inspired_by", "game_changer",
            "text_source", "notes"}


def read_rows(slug: str) -> tuple[list[str], list[dict]]:
    with open(sandbox.path(slug, "cards.csv"), encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def write_rows(slug: str, header: list[str], rows: list[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=header, quoting=csv.QUOTE_ALL, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    sandbox.path(slug, "cards.csv").write_text(buf.getvalue(), encoding="utf-8-sig")


def commit(slug: str, message: str) -> str | None:
    d = sandbox.set_dir(slug)
    if not (d / ".git").exists():
        return None
    subprocess.run(["git", "add", "-A"], cwd=d, check=True, capture_output=True)
    done = subprocess.run(["git", "commit", "-q", "-m", message], cwd=d, capture_output=True)
    if done.returncode != 0:
        return None                                   # nothing changed
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=d,
                          capture_output=True, text=True).stdout.strip()


def update(slug: str, changes: dict, reason: str) -> dict:
    """changes: {num: {record_key: value}}. Returns {"changed": [...], "commit": sha}."""
    header, rows = read_rows(slug)
    by_num = {r["#"]: r for r in rows}
    changed = []
    for num, fields in changes.items():
        row = by_num.get(str(num))
        if row is None:
            raise ValueError(f"no card #{num}")
        for key, value in fields.items():
            if key not in EDITABLE:
                raise ValueError(f"not an editable field: {key}")
            col = HEADER_OF[key]
            if key == "game_changer" and isinstance(value, bool):
                value = "Yes" if value else ""
            value = str(value).replace("\r\n", "\n").strip()
            if row.get(col, "") != value:
                row[col] = value
                changed.append({"num": int(num), "field": key})
    if changed:
        write_rows(slug, header, rows)
        ingest.ingest(slug)
    sha = commit(slug, reason) if changed else None
    return {"changed": changed, "commit": sha}
