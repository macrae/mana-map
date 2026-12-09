"""THE CHANGE LOG, ONE ENTRY PER MERGE (roadmap 4.10, 2026-12-09).

`data/decks/<slug>/CHANGELOG.md` records, for every merged branch: where it started (its
kind and intent, or the log entry it came from), what changed and why each swap was
made, the research (every study on the branch and how it was called), what was tested
and what happened, a null result included, the mana tune, and the proposal.

NOT `HISTORY.md`. Four decks keep a legacy, hand-written `HISTORY.md` (one line per
decklist change, superseded by `deck-version`); it is the pilot's record and this never
touches it. (The first cut of this module wrote over those four; git had them back.)

RENDERED, NEVER HAND-WRITTEN. Every line is read from tracked files: the branch's
`branch.json` (the staged swaps with the pilot's whys, the proposal, the merge), its
`net_change.json`, and the deck's studies. So the file can be rebuilt from scratch
(`history <slug> --write`), every past merge is in it, and `validate-history` checks
it equals a fresh render. `deck-branch merge --write` re-renders it.
"""

from manamap.pilot.common import deck_dir, load_json

ARTIFACT = "CHANGELOG.md"


def _branches(slug):
    root = deck_dir(slug) / "branches"
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.iterdir()):
        doc = load_json(p / "branch.json") if (p / "branch.json").is_file() else None
        if doc and doc.get("merged"):
            out.append((p.name, doc))
    out.sort(key=lambda x: (str(x[1]["merged"].get("at") or ""), x[0]))
    return out


def net_swaps(staged):
    """The NET swaps from the staging log, as pairs: A→B then B→C is A→C; A→B then B→A
    is nothing. A basic comes in copies, so a basic is never netted away. Each pair keeps
    the latest why."""
    from manamap.pilot.check_in import _is_basic
    pairs = []
    for s in staged or []:
        o, i = s.get("out"), s.get("in")
        why = " ".join(str(s.get("why") or "").split())
        chained = next((p for p in pairs if o and p["in"] == o and not _is_basic(o)), None)
        if chained is None:
            chained = next((p for p in pairs if i and p["out"] == i and not _is_basic(i)), None)
            if chained is not None:
                chained["out"] = o
        else:
            chained["in"] = i
        if chained is None:
            pairs.append({"out": o, "in": i, "why": why})
        else:
            chained["why"] = why or chained["why"]
            if chained["out"] == chained["in"]:
                pairs.remove(chained)
    return pairs


def _studies(slug, branch):
    try:
        from manamap.pilot import study as st
        return [d for d in st.list_studies(slug) if d.get("branch") == branch]
    except Exception:                                   # noqa: BLE001 — no studies here
        return []


def _clip(text, n=240):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def entry(slug, branch, doc):
    m = doc["merged"]
    prop = doc.get("proposal") or {}
    version = prop.get("as_version") or "unversioned"
    lines = [f"## {version} · {branch} · merged {m.get('at')}", ""]
    start = doc.get("intent") or doc.get("why")
    lines.append(f"- **Kind:** {doc.get('kind') or 'not stated'} · **opened** {doc.get('opened')}"
                 + (f" from V{doc['base_version']}" if doc.get("base_version") is not None else ""))
    lines.append(f"- **Started from:** {_clip(start) if start else 'no intent recorded'}"
                 + (f" (captain's log {doc['from_log']})" if doc.get("from_log") else ""))
    pairs = net_swaps(doc.get("staged"))
    if pairs:
        lines.append(f"- **The change:** {len(pairs)} swap(s)")
        for p in pairs:
            lines.append(f"  - {p['out'] or '—'} → **{p['in'] or '—'}**"
                         + (f": {_clip(p['why'], 200)}" if p["why"] else ""))
    else:
        lines.append("- **The change:** no staged swaps recorded (a whole list, or cardboard first)")
    studies = _studies(slug, branch)
    if studies:
        for s in studies:
            call = s.get("call") or {}
            lane = (s.get("lane") or {}).get("lane")
            lines.append(f"- **Research:** study {s.get('id')} — {_clip(s.get('question'), 140)} → "
                         f"{str(call.get('decision') or 'open').upper()}"
                         + (f" ({', '.join(call.get('decided_by') or [])})" if call.get("decided_by") else "")
                         + (f", lane {lane}" if lane else "")
                         + (f": “{_clip(call.get('pilot_words'), 160)}”" if call.get("pilot_words") else ""))
    else:
        lines.append("- **Research:** no study on this branch")
    nc = load_json(deck_dir(slug) / "branches" / branch / "net_change.json")
    if nc:
        rec = nc.get("recommendation") or {}
        harness = nc.get("harness") if isinstance(nc.get("harness"), dict) else {}
        games = harness.get("iterations")
        rose, fell, nocall = (len(rec.get(k) or []) for k in ("rose", "fell", "no_call"))
        verdict = ("no resolvable change on any row — a null result, recorded" if not (rose or fell)
                   else f"{rose} row(s) better, {fell} worse, {nocall} no call")
        lines.append("- **Tested:** the goldfish (no opponent, no interaction)"
                     + (f", {games} paired games" if games else "") + f": {verdict}")
    else:
        lines.append("- **Tested:** never measured by the goldfish — the merge records a list")
    tune = doc.get("mana_tune")
    if tune:
        short = tune.get("short") or {}
        lines.append("- **Mana tune:** " + ("no shortfall" if not short else
                     "short " + ", ".join(f"{c} {n}" for c, n in short.items())
                     + (f", kept: {_clip(tune.get('why'), 160)}" if tune.get("why") else ""))
                     + f" ({tune.get('at')})")
    else:
        lines.append("- **Mana tune:** none recorded (before the gate of 2026-12-09)")
    if prop.get("why"):
        lines.append(f"- **Proposed:** {_clip(prop['why'])}")
    lines.append("")
    return "\n".join(lines)


def render(slug):
    merged = _branches(slug)
    head = [f"# {slug} — the change log", "",
            "Rendered by `manamap pilot history " + slug + " --write` from the branches, their "
            "studies and their measurements; one entry per merge, oldest first. Edit nothing here.",
            ""]
    if not merged:
        head.append("No branch has been merged yet.")
        head.append("")
    return "\n".join(head + [entry(slug, b, d) for b, d in merged]).rstrip() + "\n"


def write(slug):
    path = deck_dir(slug) / ARTIFACT
    text = render(slug)
    path.write_text(text, encoding="utf-8")
    return path


def main(args):
    if getattr(args, "write", False):
        print(f"wrote {write(args.slug)}")
        return
    print(render(args.slug), end="")
