"""THE DIAGNOSTICS BOARD'S ONE READ (roadmap Epic 8, 2026-12-09).

`viz/jarvis.html` is local only: `manamap serve` answers it at `/api/diagnostics`, and the
site build ships only the card viewer (`site.plan`), so it never ships. This assembles, from files already on disk:

- jobs: the live `.progress/` job tree the band draws (running, finished, failed, and a
  heartbeat that stopped), with each job's children nested under its `parent`;
- routes: Jarvis's routing table (`jarvis.routes`) as a graph, route -> agent, each route
  with its size tier and response target;
- sla: per agent, runs against its `sla_s` target (`sla_report.summary`);
- latency: Jarvis's first-response times (`sla_report.latency`);
- findings: what the nightly run left open (`data/findings.json`).

Deterministic, no model call, writes nothing. A missing source is ABSENT with a reason,
never an empty list that reads as "nothing happened".
"""

import json
import time

from manamap import progress
from manamap.jarvis import routes as jroutes
from manamap.pilot import sla_report

#: A running job whose heartbeat is older than this has stopped writing: a dead
#: process or a machine that slept. The band's own threshold.
STALE_S = 30


def _job_files(directory):
    out = []
    for p in sorted(directory.glob("*.json")):
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError):
            continue                          # a file caught mid-write is not a job
        if not isinstance(doc, dict):
            continue
        doc.setdefault("id", p.stem)
        out.append(doc)
    return out


def jobs(directory=None, now=None):
    """The job forest: roots, each with `children`, newest first. A running job whose
    heartbeat stopped reads `stale`, which is the warning the band exists to give."""
    directory = directory or progress.DIR
    now = time.time() if now is None else now
    if not directory.exists():
        return {"absent": f"no {directory.name}/ yet: no job has run on this machine"}
    docs = _job_files(directory)
    by_id = {}
    for d in docs:
        state = d.get("state") or "running"
        updated = d.get("updated_at") or d.get("started_at") or 0
        if state == "running" and now - updated > STALE_S:
            state = "stale"
        by_id[d["id"]] = {
            "id": d["id"], "label": d.get("label") or d["id"], "state": state,
            "done": d.get("done"), "total": d.get("total"), "unit": d.get("unit") or "",
            "failed": d.get("failed"), "detail": d.get("detail"),
            "started_at": d.get("started_at"), "updated_at": updated,
            "elapsed_s": round(max(0.0, updated - (d.get("started_at") or updated)), 1),
            "parent": d.get("parent"), "feeds": list(d.get("feeds") or []), "children": [],
        }
    roots = []
    for j in by_id.values():
        parent = by_id.get(j["parent"]) if j["parent"] else None
        (parent["children"] if parent else roots).append(j)
    order = lambda j: -(j["started_at"] or 0)                      # noqa: E731
    for j in by_id.values():
        j["children"].sort(key=order)
    roots.sort(key=order)
    counts = {}
    for j in by_id.values():
        counts[j["state"]] = counts.get(j["state"], 0) + 1
    return {"roots": roots, "counts": counts, "n": len(by_id)}


def route_graph():
    """Routes and the agents they may spawn, as nodes and edges. Order is Jarvis's
    PRIORITY (the order `classify` tries them) with the default last, since that is
    where a question no rule recognises lands — the drawing reads top to bottom the
    way a question falls through."""
    nodes, edges, agents = [], [], {}
    keys = list(jroutes.PRIORITY) + [k for k in (jroutes.DEFAULT,) if k not in jroutes.PRIORITY]
    for i, key in enumerate(keys):
        r = jroutes.ROUTES[key]
        nodes.append({"id": f"route:{key}", "kind": "route", "key": key, "tier": r.tier,
                      "target_s": r.target_s, "steps": len(r.plan), "order": i,
                      "default": key == jroutes.DEFAULT})
        for a in r.agents:
            agents.setdefault(a, 0)
            agents[a] += 1
            edges.append({"from": f"route:{key}", "to": f"agent:{a}"})
    for a in sorted(agents):
        nodes.append({"id": f"agent:{a}", "kind": "agent", "key": a, "routes": agents[a]})
    return {"nodes": nodes, "edges": edges, "tiers": dict(jroutes.TIERS)}


def findings(path=None):
    from manamap.pilot import nightly
    path = path or nightly.FINDINGS
    if not path.exists():
        return {"absent": "the nightly run has not written data/findings.json yet "
                          "(manamap pilot nightly)"}
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        return {"absent": "data/findings.json is unreadable"}
    items = nightly.open_findings(state)
    return {"open": len(items),
            "items": sorted(({"key": v["key"], "deck": v.get("deck"), "text": v.get("text"),
                              "act": v.get("act"), "kind": v.get("kind")} for v in items),
                            key=lambda v: (v["kind"] or "", v["deck"] or "", v["key"]))}


def goldfish(slugs=None):
    """THE GOLDFISH PANEL (2026-12-12): per deck with a declared profile, the pinned
    list's figure on each profile row and every logged run with its paired lift
    (`pilot/experiments.py`). One instrument's log; nothing here ranks or decides."""
    from manamap.pilot import experiments
    decks = []
    for slug in experiments.profiled(slugs):
        out = experiments.summary(slug)
        runs = [dict(r, thesis_state=t["state"]) for t in out["theses"]
                for g in t["groups"] for r in g["runs"]] + out["untagged"]
        decks.append({
            "slug": slug, "baseline": out["baseline"]["rows"],
            "theses": [{k: t.get(k) for k in ("id", "question", "state", "row", "why", "runs")}
                       for t in out["theses"]],
            "runs": [{k: r.get(k) for k in ("n", "at", "kind", "label", "thesis", "group",
                                            "branch", "iterations", "stale", "rows")}
                     for r in sorted(runs, key=lambda r: r["n"])]})
    if not decks:
        return {"absent": "no deck declares a profile (kpis in goldfish_targets.json)"}
    return {"decks": decks}


def rnd(path=None, today=None):
    """THE R&D PANEL (2026-12-16): the factory from one file — the inbox waiting to
    be vetted, the ranked queue with each item's priority parts, the R&D log's last
    results, and what waits for Sean's call. A read of `data/queue.jsonl`; it decides
    nothing."""
    from manamap.pilot import queue
    p = path or queue.PATH
    if not p.exists():
        return {"absent": "no data/queue.jsonl yet — `manamap pilot queue capture` starts it"}
    lines = queue.read(p)
    box = queue.inbox(lines)
    by_deck = {}
    for e in box:
        by_deck[e["deck"]] = by_deck.get(e["deck"], 0) + 1
    live = queue.rows(lines, today=today)
    results = queue.log(lines)[:10]
    return {
        "inbox": [{k: e.get(k) for k in ("id", "deck", "text", "source", "at")} for e in box],
        "inbox_by_deck": by_deck,
        "queue": [{k: r.get(k) for k in ("id", "deck", "state", "claim", "method", "priority",
                                          "priority_parts", "last")}
                  for r in live if r["state"] != "TESTED"],
        "waiting": [{k: r.get(k) for k in ("id", "deck", "claim", "result")}
                    for r in live if r["state"] == "TESTED"],
        "results": [{k: r.get(k) for k in ("id", "deck", "at", "claim", "method", "verdict", "answer",
                                            "recommends", "decision", "state")} for r in results],
        "cheap": list(queue.CHEAP),
    }


def board(now=None):
    runs = sla_report.rows()
    sla = sla_report.summary(runs) if runs else {"absent": "no agent with an sla_s target "
                                                           "has finished a timed run yet"}
    lat = sla_report.latency()
    return {
        "at": time.time() if now is None else now,
        "jobs": jobs(now=now),
        "routes": route_graph(),
        "sla": sla,
        "latency": lat if lat else {"absent": "no first-response times logged yet"},
        "findings": findings(),
        "goldfish": goldfish(),
        "rnd": rnd(),
    }
