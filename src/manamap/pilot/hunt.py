"""THE HUNT, SCORED ON BREADTH, NEVER RANKED (roadmap 1.2, 2026-12-09).

The backlog's complaint: one scout both found the candidates and ranked them, so it
went one way, found what everyone plays and stopped. The hunt is now its own job:
`card-scout` hunts, `card-judge` decides. A hunter is scored on how WIDE it looked,
never on what it picked, so it has nothing to gain by narrowing.

A hunt is the card-searches logged under one name (`card-search --deck S --log --hunt
NAME`, appended to the gitignored `data/decks/<slug>/search_log.jsonl`). This reads them
back and asks four things:
- **phrasings:** how many distinct oracle patterns, plus seeds into the function space;
- **type alone:** a query that filtered by type or name with no oracle text and no seed
  finds what cards ARE, not what they DO (the dinosaur and Sarkhan failures);
- **off-path:** the share of distinct candidates that are off-path for this commander;
- **quota:** whether every capped result held its off-path share.

BROAD when all four pass. NARROW names each reason, and the hunter widens once before it
hands the pool to the judge. Nothing here ranks a card.
"""

import json

from manamap.pilot.card_search import EXPLORE_SHARE, SEARCH_LOG
from manamap.pilot.common import deck_dir

#: The fewest distinct phrasings (oracle patterns plus seeds) a broad hunt has.
MIN_PHRASINGS = 2


def read_log(slug):
    path = deck_dir(slug) / SEARCH_LOG
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def entries(rows, hunt=None):
    """The log rows of one hunt: the named one, else the latest named hunt, else the
    whole log (searches logged before hunts had names)."""
    if hunt:
        return [r for r in rows if r.get("hunt") == hunt]
    named = [r.get("hunt") for r in rows if r.get("hunt")]
    if named:
        return [r for r in rows if r.get("hunt") == named[-1]]
    return rows


def _results(row):
    """[{name, popularity}] whatever shape the row was logged in (names only, before
    2026-12-09: their popularity is unknown)."""
    out = []
    for r in row.get("results") or []:
        out.append(r if isinstance(r, dict) else {"name": r, "popularity": None})
    return out


def score(rows, share=EXPLORE_SHARE):
    """The breadth of one hunt's rows, and BROAD or NARROW with the reasons."""
    patterns, seeds, type_only = set(), set(), []
    candidates = {}
    quota_missed = 0
    for row in rows:
        q = row.get("query") or {}
        oracle = q.get("oracle") or []
        row_seeds = row.get("seeds") or []
        patterns.update(oracle)
        seeds.update(row_seeds)
        if not oracle and not row_seeds and (q.get("type") or q.get("name")):
            type_only.append(" ".join(f"--type {t}" for t in q.get("type") or [])
                             or " ".join(f"--name {n}" for n in q.get("name") or []))
        if (row.get("quota") or {}).get("met") is False:
            quota_missed += 1
        for r in _results(row):
            candidates.setdefault(r["name"], r.get("popularity"))
    known = [p for p in candidates.values() if p in ("popular", "off-path")]
    off = sum(1 for p in known if p == "off-path")
    off_share = off / len(known) if known else None
    phrasings = len(patterns) + len(seeds)

    reasons = []
    if not rows:
        reasons.append("no searches logged for this hunt (`card-search --log --hunt NAME`)")
    if rows and phrasings < MIN_PHRASINGS:
        reasons.append(f"{phrasings} phrasing(s): phrase the job at least {MIN_PHRASINGS} ways "
                       "(--oracle patterns, or --seed the deck's best card for the job)")
    if type_only:
        reasons.append("a type or name filter as the whole query (" + "; ".join(type_only)
                       + "): it finds what cards ARE, not what they DO")
    if off_share is not None and off_share < share:
        reasons.append(f"off-path {off_share:.0%} of the candidates, under {share:.0%}: "
                       "widen to the less-played cards")
    if quota_missed:
        reasons.append(f"{quota_missed} capped search(es) short of their off-path quota")
    return {"searches": len(rows), "phrasings": phrasings, "oracle_patterns": sorted(patterns),
            "seeds": sorted(seeds), "type_only": type_only, "candidates": len(candidates),
            "off_path": off, "tagged": len(known), "off_path_share": off_share,
            "share_wanted": share, "quota_missed": quota_missed,
            "verdict": "NARROW" if reasons else "BROAD", "reasons": reasons,
            "pool": sorted(candidates)}


def main(args):
    rows = entries(read_log(args.slug), getattr(args, "hunt", None))
    s = score(rows)
    s["deck"], s["hunt"] = args.slug, (rows[-1].get("hunt") if rows else getattr(args, "hunt", None))
    if getattr(args, "as_json", False):
        print(json.dumps(s, indent=2, sort_keys=True, ensure_ascii=False))
        return
    share = "n/a" if s["off_path_share"] is None else f"{s['off_path_share']:.0%}"
    print(f"HUNT — {args.slug}{' · ' + s['hunt'] if s['hunt'] else ''}: {s['verdict']}")
    print(f"  {s['searches']} search(es) · {s['phrasings']} phrasing(s) · "
          f"{s['candidates']} candidate(s) · off-path {share} "
          f"(of {s['tagged']} tagged; wanted {s['share_wanted']:.0%})")
    for reason in s["reasons"]:
        print(f"  NARROW: {reason}")
    if s["verdict"] == "NARROW" and s["searches"]:
        print("  → widen once, then hand the pool to card-judge. The hunter never ranks.")
