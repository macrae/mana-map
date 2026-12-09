"""NEW SINCE YOU LAST PLAYED IT (roadmap Epic 10, 2026-12-09).

Before a game night the pilot wants one answer: what is different about this deck since
the last time it was on a table? The captain's log stamps every game with the sha of the
list as it stood, so the answer is a diff between that list and today's, in copies, plus
the combo lines the new cards opened.

`compute(slug)` is folded into `info.json` by `deck-info`, so it is gated the way
`info.json` is: by recomputation. It is CONTENT-ONLY on purpose: the list the game was
played on is found by its bytes (today's file first, then every committed blob), and no
version number or commit appears in it, so writing it before or after a commit gives the
same bytes. A list the log stamped and git never saw is ABSENT with its reason, never
"no change".
"""

import hashlib

from manamap.pilot.common import deck_dir, load_json, sha_matches


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fmt(rows):
    return [f"{c}x {n}" if c > 1 else n for n, c in rows]


def played_list(slug, stamped, current_text, versions=None, blob_at=None):
    """The decklist text a game was played on, or None when no copy of it exists."""
    if not stamped:
        return None
    if sha_matches(stamped, _sha(current_text)):
        return current_text
    from manamap.pilot import deck_versions
    versions = deck_versions.versions(slug) if versions is None else versions
    blob_at = blob_at or deck_versions.blob_at
    for v in versions:
        if any(sha_matches(stamped, s) for s in v.get("decklist_sha256s") or []):
            return blob_at(slug, v)
    return None


def _land_last(rows, pool):
    """NON-LANDS, THEN LANDS, each alphabetical: the pilot's standing order for a list."""
    def is_land(name):
        row = (pool or {}).get(name) or (pool or {}).get(name.split(" // ")[0]) or {}
        return "Land" in str(row.get("type_line") or "").split("//")[0]
    return sorted(rows, key=lambda r: (is_land(r[0]), r[0]))


def diff(then_text, now_text):
    from manamap.pilot import deck_history as dh
    then, now = dh._entries(then_text), dh._entries(now_text)
    out_, in_ = [], []
    for n in sorted(set(then) | set(now)):
        d = then.get(n, 0) - now.get(n, 0)
        if d > 0:
            out_.append((n, d))
        elif d < 0:
            in_.append((n, -d))
    return in_, out_


def compute(slug, log=None, versions=None, blob_at=None):
    base = deck_dir(slug)
    if log is None:
        from manamap.pilot import deck_notes
        log = deck_notes.read_log(slug)
    games = [e for e in log or [] if e.get("at")]
    if not games:
        return {"absent": "no game logged yet"}
    last = max(games, key=lambda e: e["at"])
    now_text = (base / "decklist.txt").read_text(encoding="utf-8")
    head = {"last_game": last.get("id"), "last_played": last["at"][:10],
            "result": last.get("result")}
    then_text = played_list(slug, last.get("decklist_sha256"), now_text, versions, blob_at)
    if then_text is None:
        return {**head, "absent": "the list this game was played on is not in the deck's "
                                  "history (logged against an edit never committed)"}
    in_, out_ = diff(then_text, now_text)
    from manamap.pilot import card_pool
    pool = card_pool.load_pool()
    in_, out_ = _land_last(in_, pool), _land_last(out_, pool)
    added = {n for n, _ in in_}
    combos = load_json(base / "combos.json") or {}
    lines = [{"cards": l.get("cards") or [], "produces": (l.get("produces") or [])[:3],
              "new": sorted(added & set(l.get("cards") or []))}
             for l in combos.get("included") or []
             if added & set(l.get("cards") or []) and not l.get("assumes_other_commander")]
    return {**head, "same_list": not in_ and not out_,
            "in": _fmt(in_), "out": _fmt(out_),
            "in_copies": sum(c for _, c in in_), "out_copies": sum(c for _, c in out_),
            "new_lines": lines}


def text(r):
    if r.get("absent") and not r.get("last_game"):
        return f"NEW SINCE LAST PLAYED — {r['absent']}"
    hdr = f"NEW SINCE LAST PLAYED — game {r['last_game']} on {r['last_played']}"
    if r.get("absent"):
        return f"{hdr}: {r['absent']}"
    if r.get("same_list"):
        return f"{hdr}: the same list"
    rows = [hdr, f"  in  ({r['in_copies']}): {', '.join(r['in']) or '—'}",
            f"  out ({r['out_copies']}): {', '.join(r['out']) or '—'}"]
    for l in r.get("new_lines") or []:
        rows.append(f"  new line via {', '.join(l['new'])}: {' + '.join(l['cards'])}"
                    + (f" ({', '.join(l['produces'])})" if l["produces"] else ""))
    return "\n".join(rows)


def main(args):
    import json
    r = compute(args.slug)
    print(json.dumps(r, indent=1) if getattr(args, "as_json", False) else text(r))
