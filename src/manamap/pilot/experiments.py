"""`manamap pilot experiments <slug>` and `thesis` — the goldfish experiment log (2026-12-12).

The pilot: "logs that house the goldfish experiments ... where we have estimates for the
current pinned version ... and then can look at estimates of lift/impact by experiment
(individual, group, thesis)".

ONE APPEND-ONLY FILE per deck, `goldfish_log.jsonl`. A line is a THESIS event or a RUN.

A THESIS is an idea about how the deck is built or operates (the pilot: "what if this deck
functioned differently ... what if Call the Spirit Dragons was a wincon"), never a hunt for
a better card inside the plan it has. It is opened with a question and, optionally, the row
it expects to move, which may not be one of the deck's own KPI rows; it is closed `kept` or
`dropped` with the pilot's reason. State is computed from the lines, never stored.

A RUN is one paired goldfish comparison that some command made (`stress` today): what was
changed, on which list, model and seed, and each profile row's clean figure, changed figure,
difference, interval and what the run could resolve. A run may name a thesis and a group
(a named set of changes under it). Lifts of separate runs do not add; a group's lift is a
run that made the group's changes together, or it is not stated.

An instrument's log: it reports, it never rules.
"""
from __future__ import annotations

import datetime
import json
import re

from manamap.pilot.common import deck_dir, load_json

ARTIFACT = "goldfish_log.jsonl"
STATES = ("kept", "dropped")
ROW_KEYS = ("tier", "row", "champion", "branch", "delta", "ci95_diff", "mde", "verdict")


def _path(slug):
    return deck_dir(slug) / ARTIFACT


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:48]


def lines(slug):
    path = _path(slug)
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _append(slug, line):
    with _path(slug).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
    return line


def theses(slug, log=None):
    """{id: {question, row, state, why, opened, closed}} computed from the events."""
    out = {}
    for ln in lines(slug) if log is None else log:
        if ln.get("type") != "thesis":
            continue
        if ln.get("event") == "open":
            out[ln["id"]] = {"id": ln["id"], "question": ln.get("question"), "row": ln.get("row"),
                             "state": "open", "why": None, "opened": ln.get("at"), "closed": None}
        elif ln.get("event") == "close" and ln.get("id") in out:
            out[ln["id"]].update(state=ln.get("state"), why=ln.get("why"), closed=ln.get("at"))
    return out


def open_thesis(slug, question, name=None, row=None):
    from manamap.pilot.net_change import all_rows
    question = str(question or "").strip()
    if not question:
        raise ValueError("a thesis is a question: say what would be different about the deck")
    tid = slugify(name or question)
    if not tid:
        raise ValueError("the thesis needs a name with a letter or a digit in it")
    if tid in theses(slug):
        raise ValueError(f"thesis {tid!r} already exists on {slug}")
    if row is not None and row not in all_rows():
        raise ValueError(f"{row!r} is not a goldfish row — `manamap pilot experiments {slug} "
                         f"--rows` lists them")
    return _append(slug, {"type": "thesis", "event": "open", "id": tid, "question": question,
                          "row": row, "at": _now()})


def close_thesis(slug, tid, state, why):
    known = theses(slug)
    if tid not in known:
        raise ValueError(f"no thesis {tid!r} on {slug} — open: {', '.join(known) or 'none'}")
    if known[tid]["state"] != "open":
        raise ValueError(f"thesis {tid!r} is already {known[tid]['state']}")
    if state not in STATES:
        raise ValueError(f"state must be one of {', '.join(STATES)}")
    if not str(why or "").strip():
        raise ValueError("say why, in the pilot's words")
    return _append(slug, {"type": "thesis", "event": "close", "id": tid, "state": state,
                          "why": str(why).strip(), "at": _now()})


def record(slug, kind, label, change, rows, reading, branch=None, thesis=None, group=None,
           landed=None):
    """Append one run. `rows` are the report's own row dicts; `reading` is the clean
    reading the run compared against (its harness, model stamp and list)."""
    if thesis is not None:
        known = theses(slug)
        if thesis not in known:
            raise ValueError(f"no thesis {thesis!r} on {slug} — `manamap pilot thesis {slug} "
                             f"open \"<question>\"` first")
        if known[thesis]["state"] != "open":
            raise ValueError(f"thesis {thesis!r} is {known[thesis]['state']}: a closed thesis "
                             f"takes no new runs")
    if group is not None and thesis is None:
        raise ValueError("a group is a set of changes under a thesis: name the thesis too")
    n = 1 + sum(1 for ln in lines(slug) if ln.get("type") == "run")
    harness = reading.get("harness") or {}
    return _append(slug, {
        "type": "run", "n": n, "at": _now(), "kind": kind, "label": label, "change": change,
        "branch": branch, "thesis": thesis, "group": group,
        "iterations": harness.get("iterations"), "seed": harness.get("seed"),
        "model_version": reading.get("model_version"),
        "decklist_sha256": reading.get("decklist_sha256"),
        **({"landed": landed} if landed else {}),
        "rows": [{k: r.get(k) for k in ROW_KEYS if k in r} for r in rows]})


def profile_rows_of(slug, table, thesis=None):
    """The deck's profile rows (and the thesis's own row beside them) read off one run's
    rows, `{measure: row}`: what a logged run keeps. A row the run did not read is absent."""
    from manamap.pilot import stress
    rows, _blind, _declared = stress.profile_rows(slug)
    own = (theses(slug).get(thesis) or {}).get("row") if thesis else None
    if own and own not in [row for _, row in rows]:
        rows = rows + [("thesis", own)]
    return [{"tier": tier, "row": row,
             **({k: table[row][k] for k in ("champion", "branch", "delta", "mde", "ci95_diff",
                                            "verdict")} if row in table else {"absent": True})}
            for tier, row in rows]


def baseline(slug):
    """The pinned list's own figure on each profile row, from the reading on disk. A row
    the reading does not hold is absent with the reason, never a zero."""
    from manamap.pilot import lane
    from manamap.pilot.net_change import _cell, all_rows
    reading = load_json(deck_dir(slug) / "diagnostic.json") or {}
    spec = all_rows()
    prof = lane.profile(slug)
    kpis = ([prof["primary"]] if prof["primary"] else []) + prof["secondary"]
    out = []
    for i, k in enumerate(kpis):
        row = k.get("row")
        item = {"tier": "primary" if i == 0 else "secondary", "name": k.get("name"), "row": row}
        if not row:
            item["absent"] = "no goldfish row reads it (a declared blind spot)"
        else:
            _, blk, key, turn, _ = spec[row]
            cell = _cell(reading, blk, key, turn) if reading else None
            if cell:
                item.update(rate=cell["rate"], ci95=cell.get("ci95"), n=cell.get("n"))
            else:
                item["absent"] = ("not in the reading on disk — refresh it with "
                                  f"`manamap pilot regen --slug {slug}`" if reading
                                  else "the deck has no goldfish reading")
        out.append(item)
    return {"rows": out, "model_version": reading.get("model_version"),
            "decklist_sha256": reading.get("decklist_sha256"),
            "iterations": (reading.get("harness") or {}).get("iterations")}


def _lift(run, row):
    return next((r for r in run.get("rows") or [] if r.get("row") == row
                 and r.get("delta") is not None), None)


def summary(slug):
    """The baseline, then every run under its thesis and group, then the runs with none."""
    log = lines(slug)
    base = baseline(slug)
    runs = [ln for ln in log if ln.get("type") == "run"]
    for r in runs:
        r["stale"] = bool(base["model_version"] and r.get("model_version")
                          and r["model_version"] != base["model_version"])
    out_theses = []
    for tid, t in theses(slug, log).items():
        mine = [r for r in runs if r.get("thesis") == tid]
        groups = {}
        for r in mine:
            groups.setdefault(r.get("group"), []).append(r)
        out_theses.append({**t, "runs": len(mine),
                           "groups": [{"name": g, "runs": rs} for g, rs in groups.items()]})
    return {"slug": slug, "baseline": base, "theses": out_theses,
            "untagged": [r for r in runs if not r.get("thesis")], "runs": len(runs)}


def _fig(v):
    return "—" if v is None else f"{v:.3f}"


def _run_line(run, rows):
    cells = []
    for row in rows:
        r = _lift(run, row)
        cells.append(f"{row}: not read" if r is None else
                     f"{row} {r['delta']:+.3f} ({r.get('verdict')}, resolves {r.get('mde')})")
    stale = "  [older model]" if run.get("stale") else ""
    return f"      #{run['n']} {run['kind']}: {run['label']}{stale}\n        " + " · ".join(cells)


def text(out):
    lines_ = [f"GOLDFISH EXPERIMENTS — {out['slug']}: one instrument's log; a study decides",
              "", "  THE PINNED LIST (the reading on disk)"]
    for b in out["baseline"]["rows"]:
        if b.get("absent"):
            lines_.append(f"    {b['tier']:<10} {b['row'] or b['name']:<34} absent — {b['absent']}")
        else:
            lo, hi = b["ci95"] or (None, None)
            lines_.append(f"    {b['tier']:<10} {b['row']:<34} {_fig(b['rate'])}  "
                          f"[{_fig(lo)}, {_fig(hi)}]  n={b.get('n')}")
    kpi_rows = [b["row"] for b in out["baseline"]["rows"] if b.get("row")][:2]
    if not out["runs"]:
        lines_ += ["", "  no runs logged yet — `manamap pilot stress <slug>` writes one per hit"]
    for t in out["theses"]:
        lines_ += ["", f"  THESIS {t['id']} ({t['state']}): {t['question']}"]
        if t.get("why"):
            lines_.append(f"    why {t['state']}: {t['why']}")
        rows = ([t["row"]] if t.get("row") else []) + [r for r in kpi_rows if r != t.get("row")]
        if t.get("row"):
            lines_.append(f"    its own row: {t['row']}")
        if not t["runs"]:
            lines_.append("    no runs yet")
        for g in t["groups"]:
            if g["name"]:
                lines_.append(f"    GROUP {g['name']} — {len(g['runs'])} run(s); separate "
                              f"runs' lifts do not add")
            for r in g["runs"]:
                lines_.append(_run_line(r, rows))
    if out["untagged"]:
        lines_ += ["", "  NO THESIS (the deck as it is: hits taken, cards tried)"]
        for r in out["untagged"]:
            lines_.append(_run_line(r, kpi_rows))
    return "\n".join(lines_)


def main(args):
    if getattr(args, "rows", False):
        from manamap.pilot.net_change import all_rows
        print("\n".join(all_rows()))
        return
    out = summary(args.slug)
    print(json.dumps(out, indent=1) if getattr(args, "as_json", False) else text(out))


def thesis_main(args):
    try:
        if args.action == "open":
            ln = open_thesis(args.slug, args.text, name=getattr(args, "name", None),
                             row=getattr(args, "row", None))
            print(f"Opened thesis {ln['id']} on {args.slug}: {ln['question']}")
        elif args.action == "close":
            ln = close_thesis(args.slug, args.text, getattr(args, "state", None),
                              getattr(args, "why", None))
            print(f"Thesis {ln['id']} is {ln['state']}: {ln['why']}")
        else:
            for t in theses(args.slug).values():
                print(f"{t['id']:<32} {t['state']:<8} {t['question']}")
    except ValueError as exc:
        raise SystemExit(f"thesis: {exc}")
