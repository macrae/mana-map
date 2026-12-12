"""THE BRANCH LOOP'S RECORD AND ITS STOPPING RULE (roadmap 4.2, 4.3, 4.6, 4.8; 2026-12-09).

The `/branch-loop` skill carries a staged branch round by round: hunt, judge, size,
pitch, stage on the pilot's yes, re-measure. This module is the deterministic half:
after each re-measure, `deck-branch <slug> round <name>` records the branch's KPI rows
(the deck's declared KPIs, else the default rows `lane` reads) from its CURRENT
`net_change.json`, and says where the branch stands:

- **FIX** — a KPI fell against the sleeved list: find what fixes it before merge (4.2);
- **CLEAR WIN** — every KPI flat or better and one better (4.2); keep exploring (4.3);
- **FLAT** — nothing resolvable yet.

THE STOPPING RULE (4.8): stop after ROUND_CAP rounds, or when the KPIs have not moved
for FLAT_ROUNDS rounds running, where MOVED means some KPI's delta changed by at least
its row's MDE (the minimum effect the run could resolve, so the loop never chases
noise). Stopped with no KPI better, it says so: "needs a larger overhaul", or, on an
overhaul, "not achievable in this style". THE LOOP NEVER MERGES: the merge is the
pilot's word, after a mana tune and a proposal on a study.
"""

import datetime
import json

from manamap.pilot.common import deck_dir, load_json

ROUND_CAP = 6
FLAT_ROUNDS = 2


def _kpi_labels(slug):
    from manamap.pilot import lane
    rows, blind, declared = lane.kpi_rows(slug)
    return [r for r, _ in rows], blind, declared


def reading(slug, branch, sha):
    """The KPI rows of the branch's current net-change, or a SystemExit saying why not."""
    nc = load_json(deck_dir(slug, branch) / "net_change.json")
    if not nc:
        raise SystemExit(f"{slug}/{branch}: not measured — `manamap pilot net-change {slug} "
                         f"--branch {branch} --write` first")
    if nc.get("decklist_sha256") != sha:
        raise SystemExit(f"{slug}/{branch}: the net-change read an earlier list — re-measure "
                         f"(`net-change {slug} --branch {branch} --write`), then record the round")
    labels, blind, declared = _kpi_labels(slug)
    table = {r.get("measure"): r for r in nc.get("table") or [] if isinstance(r, dict)}
    kpis = {}
    for label in labels:
        r = table.get(label)
        kpis[label] = ({"delta": r.get("delta"), "mde": r.get("mde"), "verdict": r.get("verdict")}
                       if r else None)
    profile = {v: sum(1 for r in table.values() if r.get("verdict") == v)
               for v in ("better", "worse", "noise")}
    from manamap.pilot import lane
    rails = lane.profile(slug)["guardrails"] if declared else []
    fell = sorted(g for g in rails if (table.get(g) or {}).get("verdict") == "worse")
    return {"kpis": kpis, "kpi_blind": blind, "kpis_declared": declared, "profile": profile,
            "guardrails_fell": fell}


def moved(prev, cur):
    """True when some KPI's delta changed by at least its MDE between two rounds."""
    for label, c in (cur.get("kpis") or {}).items():
        p = (prev.get("kpis") or {}).get(label)
        if not c or not p or c.get("delta") is None or p.get("delta") is None:
            continue
        mde = c.get("mde") or p.get("mde")
        if mde and abs(c["delta"] - p["delta"]) >= mde:
            return True
    return False


def assess(rounds, kind=None, cap=ROUND_CAP, flat_rounds=FLAT_ROUNDS):
    """Where the branch stands after its latest round, and whether the loop stops."""
    if not rounds:
        return {"status": "UNMEASURED", "stop": False, "why": "no round recorded yet"}
    last = rounds[-1]
    kpis = {k: v for k, v in (last.get("kpis") or {}).items() if v}
    fell = sorted(k for k, v in kpis.items() if v.get("verdict") == "worse")
    rose = sorted(k for k, v in kpis.items() if v.get("verdict") == "better")
    rails = sorted(last.get("guardrails_fell") or [])
    if fell:
        status, why = "FIX", "fell against the sleeved list: " + ", ".join(fell)
    elif rails:
        status, why = "FIX", "a guardrail fell against the sleeved list: " + ", ".join(rails)
    elif rose:
        status, why = "CLEAR WIN", "every KPI flat or better; better: " + ", ".join(rose)
    else:
        status, why = "FLAT", "no KPI resolvably moved against the sleeved list"
    streak = 0
    for prev, cur in zip(reversed(rounds[:-1]), reversed(rounds)):
        if moved(prev, cur):
            break
        streak += 1
    stop, reason = False, None
    if len(rounds) >= cap:
        stop, reason = True, f"{len(rounds)} rounds, the cap"
    elif streak >= flat_rounds:
        stop, reason = True, f"the KPIs have not moved by their MDE for {streak} round(s)"
    out = {"status": status, "why": why, "fell": fell, "rose": rose, "rounds": len(rounds),
           "flat_streak": streak, "stop": stop, "stop_reason": reason}
    if stop:
        if rose and not fell:
            out["recommendation"] = ("stop exploring: the branch is a clear win on its KPIs — "
                                     "the call is the pilot's (mana tune, study, propose)")
        elif kind == "overhaul":
            out["recommendation"] = ("not achievable in this style: an overhaul that does not "
                                     "move its KPIs is the deck's ceiling, not the branch's")
        else:
            out["recommendation"] = ("needs a larger overhaul: changes of this size do not "
                                     "move the KPIs")
    return out


def record(slug, branch, note=None):
    """Append one round to the branch and return (round, assessment)."""
    from manamap.pilot import deck_branch
    if deck_branch.is_decided(slug, branch):
        raise SystemExit(f"{slug}/{branch} is decided — a round belongs to an open branch")
    doc = deck_branch.meta(slug, branch) or {"slug": slug, "branch": branch, "v": 2}
    sha = deck_branch._sha_of_list(slug, branch)
    rounds = doc.setdefault("rounds", [])
    if rounds and rounds[-1].get("decklist_sha256") == sha:
        raise SystemExit(f"{slug}/{branch}: round {rounds[-1]['n']} already read this list — "
                         "stage a change first")
    r = reading(slug, branch, sha)
    entry = {"n": len(rounds) + 1, "at": datetime.date.today().isoformat(),
             "decklist_sha256": sha, "staged": len(doc.get("staged") or []),
             "kpis": r["kpis"], "profile": r["profile"],
             "guardrails_fell": r.get("guardrails_fell") or [], "note": (note or "").strip()}
    rounds.append(entry)
    a = assess(rounds, kind=doc.get("kind"))
    entry["status"] = a["status"]
    deck_branch._write_meta(slug, branch, doc)
    return entry, a, r


def format_round(entry, a, r=None):
    lines = [f"ROUND {entry['n']} — {a['status']}: {a['why']}"]
    for label, k in entry["kpis"].items():
        if not k:
            lines.append(f"  {label:<28} not in this deck's reading")
            continue
        lines.append(f"  {label:<28} {k['delta']:+.3f} (MDE {k['mde']}) {k['verdict']}")
    for b in (r or {}).get("kpi_blind") or []:
        lines.append(f"  {b:<28} no goldfish row — argued in words")
    p = entry["profile"]
    lines.append(f"  whole profile: {p['better']} better, {p['worse']} worse, {p['noise']} noise "
                 "(directional: no opponent, no interaction)")
    if a["stop"]:
        lines.append(f"  STOP — {a['stop_reason']}. {a['recommendation']}")
    else:
        lines.append(f"  continue — round {a['rounds']} of at most {ROUND_CAP}; flat for "
                     f"{a['flat_streak']} of {FLAT_ROUNDS}" + (" · hunt fixes for what fell"
                                                              if a["status"] == "FIX" else ""))
    lines.append("  the loop never merges")
    return "\n".join(lines)


def show(slug, branch, as_json=False):
    from manamap.pilot import deck_branch
    doc = deck_branch.meta(slug, branch) or {}
    rounds = doc.get("rounds") or []
    a = assess(rounds, kind=doc.get("kind"))
    if as_json:
        print(json.dumps({"rounds": rounds, "assessment": a}, indent=2, sort_keys=True))
        return
    print(f"ROUNDS — {slug}/{branch} · kind {doc.get('kind') or 'not stated'} · "
          f"intent: {doc.get('intent') or doc.get('why') or '—'}")
    for e in rounds:
        print(f"  {e['n']}. {e['at']} [{e['decklist_sha256'][:10]}] {e.get('status', '?'):<9} "
              f"{e['staged']} staged" + (f" — {e['note']}" if e.get("note") else ""))
    print(f"  now: {a['status']} — {a.get('why')}"
          + (f"; STOP: {a['stop_reason']} — {a['recommendation']}" if a.get("stop") else ""))
