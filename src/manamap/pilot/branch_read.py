"""THE BRANCH READ (2026-12-14): a branch's net-change as a scorecard with commentary.

The pilot asked for the net-change to have "a page, with stats cards etc visualized and
reported with commentary". The split is `gf_read`'s: a SKELETON of findings is computed
from the branch's `net_change.json`, its hypothesis CLAIMS (`deck-branch hypothesis
--claim`), the deck's declared KPIs and guardrails, the two bracket reports and the pile;
each finding has an id and its figures. The `branch-reader` agent writes PROSE that may
cite only those ids and quote only their figures; `branch-read-skeptic` argues with it;
`merge` recomputes the skeleton and takes the prose alone, under `gf_read.validate`'s
contract. The page draws the findings as the scorecard and shows the prose above them
with its state.

A claim's READ ("as the claim expects", "against it", "no call") is the goldfish's
reading of one row, never a ruling: the instrument reports, a study decides.
"""

import datetime
import hashlib
import json

from manamap.pilot import deck_branch, gf_read, lane
from manamap.pilot.common import canonical_json, deck_dir, load_json

ARTIFACT = "branch_read.json"
AGENT_FILE = "branch-read.json"
SKEPTIC_FILE = "branch-read-skeptic.json"
STATES = ("no prose", "reviewed", "current, not reviewed", "written for an older reading")


def _fmt(v, unit):
    if v is None:
        return "–"
    return f"{v * 100:.1f}%" if unit == "rate" else f"{v:.2f}"


def _dfmt(v, unit):
    if v is None:
        return "–"
    return f"{v * 100:+.1f} pts" if unit == "rate" else f"{v:+.2f}"


def _rows(nc):
    return {r.get("measure"): r for r in (nc.get("table") or []) + (nc.get("gates") or [])
            if isinstance(r, dict) and r.get("measure")}


def _row_fields(r):
    unit = r.get("unit") or "mean"
    f = {"row": r["measure"], "unit": unit, "better_is": r.get("better_is"),
         "champion": r.get("champion"), "branch": r.get("branch"), "delta": r.get("delta"),
         "ci95": r.get("ci95_diff"), "mde": r.get("mde"), "verdict": r.get("verdict")}
    if r.get("series"):
        f["series"], f["turn"] = r["series"], r.get("turn")
    ci = r.get("ci95_diff") or [None, None]
    f["say"] = (f"{r['measure']}: {_fmt(r.get('champion'), unit)} -> {_fmt(r.get('branch'), unit)}, "
                f"a change of {_dfmt(r.get('delta'), unit)} (95% interval on the change "
                f"{_dfmt(ci[0], unit)} to {_dfmt(ci[1], unit)}; {r.get('better_is')} is better)")
    return f


def claim_read(expect, verdict):
    """What the goldfish read of one claim's row: `as expected`, `against`, or `no call`."""
    if expect == "better":
        return {"better": "as expected", "worse": "against"}.get(verdict, "no call")
    if expect == "hold":
        return "against" if verdict == "worse" else "as expected" if verdict == "noise" \
            else "as expected" if verdict == "better" else "no call"
    if expect == "cost":
        return "as expected" if verdict == "worse" else "no call" if verdict == "noise" else "against"
    return "no call"


def findings(slug, branch, nc, meta):
    """The branch's measurement as a flat list of citable findings, in page order."""
    rows = _rows(nc)
    out, used = [], set()
    for c in meta.get("claims") or []:
        r = rows.get(c.get("row"))
        f = {"kind": "claim", "name": c["name"], "expect": c.get("expect")}
        if not r or r.get("delta") is None:
            out.append({**f, "row": c.get("row"), "absent": "not in this measurement",
                        "text": f"claim '{c['name']}' ({c.get('row')}): not in this measurement"})
            continue
        rf = _row_fields(r)
        read = claim_read(c.get("expect"), r.get("verdict"))
        used.add(r["measure"])
        out.append({**f, **rf, "read": read,
                    "text": f"claim '{c['name']}' (expects {c.get('expect')}): {rf['say']}; the "
                            f"goldfish read it {r.get('verdict')}, {read}"})
    prof = lane.profile(slug)
    kpis = ([prof["primary"]] if prof.get("primary") else []) + list(prof.get("secondary") or [])
    for k in kpis:
        tier = "primary" if k is prof.get("primary") else "secondary"
        r = rows.get(k.get("row"))
        f = {"kind": "kpi", "tier": tier, "name": k.get("name")}
        if not k.get("row"):
            out.append({**f, "absent": "a declared blind spot: no goldfish row",
                        "text": f"{tier} KPI '{k.get('name')}': no goldfish row, argued in words"})
            continue
        if not r or r.get("delta") is None:
            out.append({**f, "row": k["row"], "absent": "not in this measurement",
                        "text": f"{tier} KPI '{k.get('name')}' ({k['row']}): not in this measurement"})
            continue
        rf = _row_fields(r)
        used.add(r["measure"])
        out.append({**f, **rf, "text": f"{tier} KPI '{k.get('name')}': {rf['say']}; read "
                                       f"{r.get('verdict')}"})
    for g in prof.get("guardrails") or []:
        r = rows.get(g)
        if not r or r.get("delta") is None:
            out.append({"kind": "guardrail", "row": g, "absent": "not in this measurement",
                        "text": f"guardrail {g}: not in this measurement"})
            continue
        rf = _row_fields(r)
        held = "fell" if r.get("verdict") == "worse" else "held"
        used.add(g)
        out.append({"kind": "guardrail", **rf, "held": held,
                    "text": f"guardrail {rf['say']}; {held}"})
    for r in nc.get("table") or []:
        if r.get("measure") in used or r.get("delta") is None:
            continue
        if r.get("verdict") in ("better", "worse"):
            rf = _row_fields(r)
            out.append({"kind": "row", **rf, "text": f"{rf['say']}; read {r['verdict']}"})
    quiet = [r["measure"] for r in nc.get("table") or []
             if r.get("measure") not in used and r.get("verdict") not in ("better", "worse")]
    if quiet:
        out.append({"kind": "no_call", "rows": quiet,
                    "text": "smaller than this run can resolve (not the same as no change): "
                            + ", ".join(quiet)})
    def _turn(k):
        return int(k.rsplit("@", 1)[-1]) if k.rsplit("@", 1)[-1].isdigit() else 99
    for win in sorted(nc.get("sets_up") or {}, key=_turn):
        pair = nc["sets_up"][win]
        ch, br = pair["champion"], pair["branch"]
        label = f"killed by T{_turn(win)}" if "kill_by_turn" in win else win
        out.append({"kind": "sets_up", "win": label, "turn": _turn(win), "champion": ch, "branch": br,
                    "text": (f"the deck's gate and {label}: "
                             f"when cleared {_fmt(ch['cleared']['rate'], 'rate')} -> "
                             f"{_fmt(br['cleared']['rate'], 'rate')}, when missed "
                             f"{_fmt(ch['missed']['rate'], 'rate')} -> "
                             f"{_fmt(br['missed']['rate'], 'rate')}; games that cleared it "
                             f"{ch['cleared']['n']} -> {br['cleared']['n']} of "
                             f"{ch['cleared']['n'] + ch['missed']['n']}. Two kinds of game, "
                             f"not an effect")})
    cov = nc.get("coverage") or {}
    if cov.get("available"):
        seen = len(cov.get("seen") or []) + len(cov.get("partial") or [])
        out.append({"kind": "coverage", "named": cov.get("named"),
                    "seen": seen, "dark": cov.get("dark") or [],
                    "invisible": cov.get("invisible") or [], "partial": cov.get("partial") or [],
                    "text": f"the goldfish sees {seen} of {cov.get('named')} cards that moved "
                            f"(partly: {', '.join(cov.get('partial') or []) or 'none'}); dark (a channel is off): "
                            f"{', '.join(cov.get('dark') or []) or 'none'}; invisible: "
                            f"{', '.join(cov.get('invisible') or []) or 'none'}"})
    for b in nc.get("blind_spots") or []:
        out.append({"kind": "blind_spot", "cards": b.get("cards") or [], "class": b.get("class"),
                    "text": f"{', '.join(b.get('cards') or [])}: {b.get('why')}"})
    deck_b = load_json(deck_dir(slug) / "bracket_report.json") or {}
    br_b = load_json(deck_dir(slug, branch) / "bracket_report.json") or {}
    if br_b.get("floor") is not None:
        out.append({"kind": "bracket", "deck_floor": deck_b.get("floor"),
                    "deck_floor_name": deck_b.get("floor_name"), "floor": br_b["floor"],
                    "floor_name": br_b.get("floor_name"), "target": br_b.get("target"),
                    "game_changers": br_b.get("game_changers") or [],
                    "two_card_infinites": len(br_b.get("two_card_infinites") or []),
                    "list_sha256": br_b.get("decklist_sha256"),
                    "text": f"bracket floor {deck_b.get('floor')} ({deck_b.get('floor_name')}) -> "
                            f"{br_b['floor']} ({br_b.get('floor_name')}), target "
                            f"{br_b.get('target')}; Game Changers: "
                            f"{', '.join(br_b.get('game_changers') or []) or 'none'}"})
    ch = nc.get("changes") or {}
    swaps = [s for s in (ch.get("spells") or []) + (ch.get("lands") or []) if isinstance(s, dict)]
    if swaps:
        pairs = [f"{s.get('out')} -> {s.get('in')}" for s in swaps if s.get("out") or s.get("in")]
        out.append({"kind": "swaps", "count": len(pairs), "pairs": pairs,
                    "text": f"{len(pairs)} swaps: " + "; ".join(pairs)})
    rec = deck_branch.record(meta)
    if rec["pile"]:
        by = {}
        for p in rec["pile"]:
            by[p.get("verdict") or "unjudged"] = by.get(p.get("verdict") or "unjudged", 0) + 1
        out.append({"kind": "pile", "size": len(rec["pile"]), "by_verdict": by,
                    "text": f"the pile: {len(rec['pile'])} cards ("
                            + ", ".join(f"{n} {v}" for v, n in sorted(by.items())) + ")"})
    return out


def stamp(nc, meta):
    h = nc.get("harness") or {}
    return {"decklist_sha256": nc.get("decklist_sha256"), "model_version": h.get("model_version"),
            "iterations": h.get("iterations"),
            "claims_sha256": hashlib.sha256(canonical_json(meta.get("claims") or []).encode()).hexdigest()}


def skeleton(slug, branch):
    """The computed half; `absent` with the reason when the branch has no measurement."""
    meta = deck_branch.meta(slug, branch)
    if not meta:
        return {"slug": slug, "branch": branch, "absent": "no such branch", "findings": []}
    nc = load_json(deck_dir(slug, branch) / "net_change.json")
    if not nc:
        return {"slug": slug, "branch": branch, "findings": [],
                "absent": f"not measured: `manamap pilot net-change {slug} --branch {branch} --write`"}
    st = stamp(nc, meta)
    tag = hashlib.sha256(f"{st['decklist_sha256']}:{st['model_version']}".encode()).hexdigest()[:8]
    fs = [{"id": f"N-{tag}-{i:02d}", **f} for i, f in enumerate(findings(slug, branch, nc, meta), 1)]
    return {"slug": slug, "branch": branch, "hypothesis": deck_branch.record(meta)["hypothesis"],
            "claims": meta.get("claims") or [], "stamp": st, "findings": fs,
            "findings_sha256": hashlib.sha256(canonical_json(fs).encode()).hexdigest()}


def path(slug, branch):
    return deck_dir(slug, branch) / ARTIFACT


def read(slug, branch):
    return load_json(path(slug, branch))


def state(doc):
    if not doc.get("prose"):
        return STATES[0]
    if gf_read.reviewed(doc):
        return STATES[1]
    return STATES[2] if gf_read.current(doc) else STATES[3]


def refresh(slug, branch):
    """The skeleton, recomputed, carrying the tracked prose and review untouched, with its
    derived `state` (the page is static and cannot hash the prose itself)."""
    old = read(slug, branch)
    doc = gf_read.with_prose(skeleton(slug, branch), old)
    if doc.get("prose") and (old or {}).get("prose_findings"):
        doc["prose_findings"] = old["prose_findings"]
    if not doc.get("absent"):
        doc["state"] = state(doc)
    return doc


def write(slug, branch, doc):
    p = path(slug, branch)
    p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def validate(doc, slug=None, branch=None):
    """The prose contract (`gf_read.validate`), plus the stored state is the derived one and,
    given a slug, the findings are the measurement's as it stands."""
    # PROSE WRITTEN FOR AN OLDER READING is held to the findings it was written for
    # (`prose_findings`, kept at merge): a re-measure makes it older, never wrong.
    if doc.get("prose") and not gf_read.current(doc):
        if not doc.get("prose_findings"):
            errors = ["prose for an older reading with no `prose_findings`: what was it written for?"]
        else:
            errors = gf_read.validate({**doc, "findings": doc["prose_findings"]})
        errors += gf_read.validate({k: v for k, v in doc.items()
                                    if k not in ("prose", "written_for", "review")})
    else:
        errors = gf_read.validate(doc)
    if doc.get("findings") is not None and doc.get("state") != state(doc):
        errors.append(f"state is {doc.get('state')!r}; the prose and review say {state(doc)!r}")
    if slug and branch:
        live = skeleton(slug, branch)
        if not live.get("absent") and live.get("findings_sha256") != doc.get("findings_sha256"):
            errors.append("the findings are not the measurement's as it stands: "
                          f"`manamap pilot branch-read {slug} --branch {branch} --write`")
    return errors


def merge(slug, branch, verifier=False):
    """Recompute the skeleton; take the writer's prose (or, with `verifier`, the skeptic's
    verdict on the prose already merged). Refuses before writing when the prose does not
    hold to the findings."""
    doc = refresh(slug, branch)
    if doc.get("absent"):
        raise SystemExit(f"{slug}@{branch}: nothing to read: {doc['absent']}")
    name = SKEPTIC_FILE if verifier else AGENT_FILE
    out = deck_dir(slug) / ".agent-out" / name
    handoff = load_json(out)
    if handoff is None:
        raise SystemExit(f"no {out}: spawn the agent first; it writes there and returns the path")
    if verifier:
        if not gf_read.current(doc):
            raise SystemExit(f"{slug}@{branch}: the merged prose is not for the current findings")
        doc["review"] = {"verdict": handoff.get("verdict"),
                         "prose_sha256": gf_read.prose_sha(doc["prose"]),
                         "objections": handoff.get("objections") or [],
                         "rounds": handoff.get("rounds"), "at": datetime.date.today().isoformat()}
    else:
        prose = handoff.get("prose") or {}
        doc["prose"] = {k: prose[k] for k in gf_read.PROSE_KEYS if k in prose}
        doc["written_for"] = {**doc["stamp"], "findings_sha256": doc["findings_sha256"]}
        doc["prose_findings"] = doc["findings"]
        doc.pop("review", None)
    doc["state"] = state(doc)
    errors = validate(doc)
    if errors:
        raise SystemExit("refusing to merge: the prose does not hold to the reading:\n  - "
                         + "\n  - ".join(errors))
    return write(slug, branch, doc), doc


def text(doc):
    out = [f"BRANCH READ: {doc['slug']}@{doc['branch']}"]
    if doc.get("absent"):
        return "\n".join(out + [f"  nothing to read: {doc['absent']}"])
    st = doc["stamp"]
    out.append(f"  measured: list {(st['decklist_sha256'] or '')[:8]}, model "
               f"{st['model_version']}, {st['iterations']} games; {len(doc['findings'])} findings")
    out.append(f"  hypothesis: {doc.get('hypothesis')}")
    if doc.get("prose"):
        out += ["", f"  THE READ ({doc.get('state')})", f"    {doc['prose'].get('headline')}"]
        for sec in doc["prose"].get("sections") or []:
            out += ["", f"    {sec.get('title', '').upper()}", f"    {sec.get('body')}"]
        out.append("")
        out += [f"    ? {q['question']}  [{q['settled_by']}]"
                for q in doc["prose"].get("open_questions") or []]
    else:
        out += ["", "  no read written (`/branch-read`)"]
    out += ["", "  FINDINGS"] + [f"    {f['id']}  {f['text']}" for f in doc["findings"]]
    return "\n".join(out)


def main(args):
    branch = getattr(args, "branch", None)
    if not branch:
        raise SystemExit("a branch read lives on a branch: `--branch <name>`")
    doc = refresh(args.slug, branch)
    if getattr(args, "write", False) and not doc.get("absent"):
        errors = validate(doc)
        if errors:
            raise SystemExit("refusing to write:\n  - " + "\n  - ".join(errors))
        print(f"wrote {write(args.slug, branch, doc)}")
    elif getattr(args, "as_json", False):
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(text(doc))
