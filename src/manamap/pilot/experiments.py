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


def profiled(slugs=None):
    """Every live deck that declares a profile, sorted."""
    from manamap.pilot import fleet_analytics, lane
    from manamap.pilot.common import deck_is_apart
    if slugs is None:
        slugs = [s for s in fleet_analytics.live_slugs() if not deck_is_apart(s)]
    return [s for s in slugs if lane.profile(s)["primary"]]


def _profile_row(reading, tier, row, name=None, why=None):
    """One profile row for the page: its definition and direction from the registry, the
    cell at its own turn (absent with the reason, never a zero), and the same row at
    every turn the reading holds."""
    from manamap.pilot.net_change import GATE_METRICS, METRICS, _cell, all_rows
    item = {"tier": tier, "name": name or row, "row": row, "why": why}
    if not row:
        item["absent"] = "no goldfish row reads it (a declared blind spot)"
        return item
    _, blk, key, turn, want = all_rows()[row]
    meta = METRICS.get(row) or GATE_METRICS.get(row) or {}
    if blk == "routes":
        # A ROUTE ROW (2026-12-14): a share of the gate-cleared games, with its win once set up.
        meta = {"unit": "rate", "what": "Among the games that cleared the gate: " + (
            "the share set up by this route's conditions" if turn == "setup"
            else "the route's win by T10 once it was set up")}
    elif blk == "signs":
        # A SIGN (2026-12-17) is a share over every game, and no registry entry says so:
        # left unitless it printed as 0.4 where the stress rows read the same baseline 35%.
        meta = {"unit": "rate", "what": "Over every game: the share in which all of the "
                                        "sign's conditions held"}
    item.update(unit=meta.get("unit"), what=meta.get("what"), turn=turn,
                better_is="higher" if want > 0 else "lower")
    cell = _cell(reading, blk, key, turn) if reading else None
    if not cell:
        item["absent"] = ("not in the reading on disk — refresh it with `manamap pilot regen "
                          f"--slug {reading.get('slug') or '<slug>'}`" if reading
                          else "the deck has no goldfish reading")
        return item
    item.update(rate=cell["rate"], ci95=cell.get("ci95"), n=cell.get("n"))
    if blk == "routes":
        rt = (reading.get("routes") or {}).get(key) or {}
        item["conditions"] = rt.get("conditions")
        if turn == "setup" and rt.get("converts") and rt.get("converts_not_set"):
            item["converts"] = {"win": rt.get("win"), "set": rt["converts"],
                                "not_set": rt["converts_not_set"]}
        return item
    by_turn = (reading.get(blk) or {}).get(key) if turn is not None and str(turn).isdigit() else None
    if isinstance(by_turn, dict):
        curve = [{"turn": t, "rate": c["rate"], "ci95": c.get("ci95")}
                 for t, c in sorted(by_turn.items(), key=lambda kv: int(kv[0]))
                 if isinstance(c, dict) and "rate" in c]
        if len(curve) > 1:
            item["curve"] = curve
    return item


def _sweep(runs, st):
    """A declared hit's runs at other turns (`stress --sweep`), the latest per turn, in
    turn order: [{turn, n, stale, landed, rows}]. None under two turns."""
    same = {k: v for k, v in st.items() if k != "turn"}
    per = {}
    for r in runs:
        ch = r.get("change") or {}
        if r.get("kind") == "stress" and isinstance(ch.get("turn"), int) \
                and {k: v for k, v in ch.items() if k != "turn"} == same:
            per[ch["turn"]] = r
    if len(per) < 2:
        return None
    return [{"turn": t, "n": r["n"], "stale": r.get("stale"), "landed": r.get("landed"),
             "rows": r.get("rows")} for t, r in sorted(per.items())]


def _table(slug, sha=None):
    """THE GOLDFISH AGAINST THE TABLE (2026-12-13): the pilot's own marks on his logged
    games (`deck-notes … --mark gate_cleared=1 --mark game_turns=9 --mark wiped_turn=6`)
    set beside the goldfish's figures. Wins when the gate was cleared and when it was
    missed, each on its own count with its interval; the turn the game ended; how often
    and when a wipe or a commander removal came. A handful of games is a handful: n rides
    on every figure, and nothing here is compared for significance."""
    from manamap.pilot import deck_notes
    from manamap.pilot.diagnostic import _rate
    entries = [e for e in deck_notes.read_log(slug) if e.get("result")]
    side = deck_notes.marks(slug)
    mk = lambda e: (side.get(e["id"]) or {}).get("marks") or {}
    out = {"games": len(entries),
           "on_this_list": sum(1 for e in entries if sha and e.get("decklist_sha256") == sha),
           "marked": sum(1 for e in entries if mk(e))}
    gated = [e for e in entries if isinstance(mk(e).get("gate_cleared"), int)]
    if gated:
        split = {}
        for side_, v in (("cleared", 1), ("missed", 0)):
            g = [e for e in gated if mk(e)["gate_cleared"] == v]
            split[side_] = ({"games": len(g), "won": sum(1 for e in g if e["result"] == "win"),
                             **_rate(sum(1 for e in g if e["result"] == "win"), len(g))}
                            if g else {"games": 0})
        out["gate"] = split
    for key in ("game_turns", "wiped_turn", "commander_removed_turn"):
        vals = sorted(mk(e)[key] for e in entries if isinstance(mk(e).get(key), int))
        if not vals:
            continue
        hit = [v for v in vals if v > 0] if key != "game_turns" else vals
        out[key] = {"marked": len(vals), "happened": len(hit),
                    **({"median": hit[len(hit) // 2], "min": hit[0], "max": hit[-1]} if hit else {})}
    return out


def _routes(reading, slug, prof):
    from manamap.pilot import stress
    rows = [_profile_row(reading, "route", r) for r in stress.route_rows(slug, prof)]
    if all(r.get("absent") for r in rows):
        return {"absent": rows[0]["absent"], "rows": []}
    return {"rows": rows,
            "alt_sources": (reading.get("output") or {}).get("kill_alt_sources") or {}}


def dashboard(slug=None, read=True):
    """THE GOLDFISH PAGE'S ONE READ (2026-12-12): a deck's declared profile joined to the
    reading on disk and to its log. KPIs and guardrails with their figure, interval,
    direction, definition and by-turn curve; each declared hit with its latest logged
    run; the theses and every run. With no slug: the decks that declare a profile."""
    from manamap.pilot import goldfish, lane, stress
    decks = profiled()
    if not slug:
        return fleet(decks)
    prof = lane.profile(slug)
    if not prof["primary"]:
        return {"slug": slug, "decks": decks,
                "absent": f"{slug} declares no profile (kpis in goldfish_targets.json)"}
    reading = load_json(deck_dir(slug) / "diagnostic.json") or {}
    cards = load_json(deck_dir(slug) / "cards.json") or {}
    out = summary(slug)
    runs = sorted([r for t in out["theses"] for g in t["groups"] for r in g["runs"]]
                  + out["untagged"], key=lambda r: r["n"])
    keep = ("n", "at", "kind", "label", "thesis", "group", "branch", "iterations", "stale",
            "landed", "rows")
    hits = []
    for st in stress.hits_of(prof):
        item = {"label": stress.label(st), "kind": st.get("kind"), "why": st.get("why"),
                "source": st.get("source"), "standard": bool(st.get("standard"))}
        mine = [r for r in runs if r.get("kind") == "stress" and r.get("change") == st]
        problem = stress.target_problem(st, cards)
        sweep = _sweep(runs, st)
        if sweep:
            item["sweep"] = sweep
        # THE SAME HIT, ANSWERED (2026-12-13): from what the turn left, and held up.
        ans = {m: [r for r in runs if r.get("kind") == "stress"
                   and r.get("change") == {**st, "answered": m}] for m in stress.ANSWER_MODES}
        if any(ans.values()):
            item["answered"] = {m: ({k: rs[-1].get(k) for k in keep} if rs else None)
                                for m, rs in ans.items()}
        if mine:
            item["run"] = {k: mine[-1].get(k) for k in keep}
        else:
            item.update(run=None, absent=(f"not runnable: {problem}" if problem else
                                          "no run logged — `manamap pilot stress "
                                          f"{slug}` writes one"))
        hits.append(item)
    kpis = [prof["primary"]] + prof["secondary"]
    rows = [_profile_row(reading, "primary" if i == 0 else "secondary", k.get("row"),
                         k.get("name"), k.get("why")) for i, k in enumerate(kpis)]
    _attach_sets_up(reading, rows)
    if rows[0].get("row") == "the deck's own gate":
        # The declared gate has no single turn to draw by; its conditions are shown instead.
        rows[0]["parts"] = (reading.get("gate") or {}).get("declared_parts")
    doc = {
        "slug": slug, "decks": decks,
        "reading": {
            "decklist_sha256": reading.get("decklist_sha256"),
            "model_version": reading.get("model_version"),
            "iterations": (reading.get("harness") or {}).get("iterations"),
            "stale_model": bool(reading) and reading.get("model_version") != goldfish.model_version(),
            "stale_list": bool(reading) and bool(cards.get("decklist_sha256"))
                          and reading.get("decklist_sha256") != cards.get("decklist_sha256")},
        "kpis": rows,
        "guardrails": [_profile_row(reading, "guardrail", row, why=why)
                       for row, why in _guard_whys(slug, prof["guardrails"])],
        # How the win is reached (2026-12-13): the kill at the win's turn, by route.
        "routes": _routes(reading, slug, prof),
        "stress": hits,
        "table": _table(slug, reading.get("decklist_sha256")),
        "history": [ln for ln in lines(slug) if ln.get("type") == "baseline"],
        "experiments": {
            "theses": [{k: t.get(k) for k in ("id", "question", "state", "row", "why", "runs")}
                       for t in out["theses"]],
            "runs": [{k: r.get(k) for k in keep} for r in runs]},
    }
    if read:
        # THE READ (2026-12-12): the agent's commentary over these same figures, with
        # whether it was written for them and whether the skeptic passed it.
        from manamap.pilot import gf_read
        doc["read"] = gf_read.page_block(slug, doc)
    return doc


#: The figures a deck's row in the all-decks view keeps of each KPI.
_KPI_KEYS = ("tier", "name", "row", "unit", "turn", "better_is", "rate", "ci95", "n", "absent",
             "sets_up", "parts")


def _hit_cell(run, row):
    """A logged hit's paired row, or None when the run did not read it."""
    return next((r for r in (run or {}).get("rows") or []
                 if r.get("row") == row and r.get("delta") is not None), None)


def fleet(decks=None):
    """THE ALL-DECKS VIEW (2026-12-13): every profiled deck side by side, read from the
    same files as each deck's page. Per deck: its bracket, whether it is sleeved, its own
    gate and win with the gate's cleared/missed split, every declared hit read on that
    gate and win, and its read's headline and open questions. Then every goldfish row two
    or more decks hold, each deck's cell and by-turn series, for reading one row across
    the decks. Nothing is summed, scored or ranked: each figure is the deck's own, with
    its interval, and an absent one says why."""
    from manamap.pilot import fleet_analytics, goldfish, gf_read, regen
    from manamap.pilot.net_change import GATE_METRICS, METRICS, _cell, all_rows
    decks = profiled() if decks is None else decks
    model = goldfish.model_version()
    rows_meta = all_rows()
    out, readings = [], {}
    for slug in decks:
        d = dashboard(slug, read=False)
        if d.get("absent"):
            out.append({"slug": slug, "absent": d["absent"]})
            continue
        readings[slug] = load_json(deck_dir(slug) / "diagnostic.json") or {}
        br = load_json(deck_dir(slug) / "bracket_report.json") or {}
        group, basis = fleet_analytics._group({"target": br.get("target"), "floor": br.get("floor")})
        kpis = [{k: v for k, v in k.items() if k in _KPI_KEYS} for k in d["kpis"]]
        gate_row = kpis[0].get("row")
        win_row = kpis[1].get("row") if len(kpis) > 1 else None
        hits = []
        for h in d["stress"]:
            run = h.get("run")
            item = {"kind": h["kind"], "label": h["label"]}
            if not run:
                item["absent"] = h.get("absent")
            else:
                item.update(stale=run.get("stale"), iterations=run.get("iterations"),
                            landed_share=(run.get("landed") or {}).get("landed_share"),
                            sweep=[{"turn": w["turn"], "stale": w.get("stale"),
                                    "gate": _hit_cell(w, gate_row), "win": _hit_cell(w, win_row)}
                                   for w in h.get("sweep") or []] or None,
                            gate=_hit_cell(run, gate_row), win=_hit_cell(run, win_row),
                            routes={r["row"]: c for r in d["routes"]["rows"]
                                    if (c := _hit_cell(run, r["row"]))},
                            answered={m: {"share": (a.get("landed") or {}).get("answered_share"),
                                          "stale": a.get("stale"),
                                          "gate": _hit_cell(a, gate_row),
                                          "win": _hit_cell(a, win_row)}
                                      for m, a in (h.get("answered") or {}).items() if a} or None)
            hits.append(item)
        read = gf_read.page_block(slug, d)
        out.append({
            "slug": slug, "sleeved": bool(regen.is_pinned(slug)),
            "bracket": {"group": group, "basis": basis, "target": br.get("target"),
                        "floor": br.get("floor")},
            "reading": d["reading"], "gate": kpis[0], "win": kpis[1] if len(kpis) > 1 else None,
            "others": kpis[2:],
            "routes": [{k: r.get(k) for k in ("row", "rate", "ci95", "n", "absent")}
                       for r in d["routes"]["rows"]],
            "profile_rows": [k.get("row") for k in d["kpis"] + d["guardrails"]
                                                 if k.get("row")],
            "hits": hits,
            "read": ({"absent": read["absent"]} if read.get("absent") else
                     {"headline": read["prose"].get("headline"), "current": read["current"],
                      "reviewed": read["reviewed"],
                      "open_questions": [{k: q.get(k) for k in ("question", "settled_by")}
                                         for q in read["prose"].get("open_questions") or []]})})
    # Every row two or more decks hold: the cell at its own turn, and the series it is a
    # turn of, once per series.
    shared, series = [], {}
    for name, (_, blk, key, turn, want) in rows_meta.items():
        if blk == "gate" and key == "declared":
            continue                                   # each deck's own gate is its own
        cells = {s: c for s in readings if (c := _cell(readings[s], blk, key, turn))}
        if len(cells) < 2:
            continue
        meta = METRICS.get(name) or GATE_METRICS.get(name) or {}
        sid = f"{blk}.{key}"
        shared.append({"row": name, "series": sid if turn is not None else None, "turn": turn,
                       "unit": meta.get("unit"), "what": meta.get("what"),
                       "better_is": "higher" if want > 0 else "lower",
                       "cells": {s: {k: c.get(k) for k in ("rate", "ci95", "n")}
                                 for s, c in cells.items()}})
        if turn is not None and str(turn).isdigit() and sid not in series:
            per = {}
            for s, rd in readings.items():
                by = (rd.get(blk) or {}).get(key)
                if isinstance(by, dict):
                    pts = [{"turn": t, "rate": c["rate"], "ci95": c.get("ci95")}
                           for t, c in sorted(by.items(), key=lambda kv: int(kv[0]))
                           if isinstance(c, dict) and "rate" in c]
                    if len(pts) > 1:
                        per[s] = pts
            series[sid] = per
    return {"fleet": True, "decks": decks, "model_version": model, "rows": out,
            "shared": shared, "series": series}


def snapshot(slug):
    """Append the pinned list's profile figures as a `baseline` line: the reading on disk,
    its list, its model, the version that list is. Skipped (None) when the same list on
    the same model is already there, so asking twice writes once. This is the only
    record of these figures across versions; it starts the day it is first asked for."""
    reading = load_json(deck_dir(slug) / "diagnostic.json") or {}
    if not reading:
        raise ValueError(f"{slug} has no goldfish reading to snapshot")
    key = (reading.get("decklist_sha256"), reading.get("model_version"))
    if any(ln.get("type") == "baseline"
           and (ln.get("decklist_sha256"), ln.get("model_version")) == key for ln in lines(slug)):
        return None
    d = dashboard(slug)
    if d.get("absent"):
        raise ValueError(d["absent"])
    version = None
    try:
        from manamap.pilot import deck_versions
        version = next((v.get("version") for v in deck_versions.versions(slug)
                        if v.get("decklist_sha256") == key[0] and v.get("version")), None)
    except (Exception, SystemExit):              # noqa: BLE001 - a deck with no versions
        pass
    return _append(slug, {
        "type": "baseline", "at": _now(), "decklist_sha256": key[0], "model_version": key[1],
        "iterations": d["reading"]["iterations"], "version": version,
        "rows": [{k: r.get(k) for k in ("tier", "row", "rate", "ci95", "n")}
                 for r in d["kpis"] + d["guardrails"] if r.get("row") and "rate" in r]})


def _attach_sets_up(reading, rows):
    """THE GATE SETS UP THE WIN: on the primary row, the next KPI's rate among the games
    that cleared the gate and among those that missed it (`diagnostic.gate`'s `sets_up`).
    Present only when the primary is a gate series and the next KPI is a win it is read
    against; otherwise nothing is attached."""
    from manamap.pilot.net_change import all_rows
    if len(rows) < 2 or not rows[0].get("row") or not rows[1].get("row"):
        return
    _, gblk, gkey, gturn, _ = all_rows()[rows[0]["row"]]
    _, wblk, wkey, wturn, _ = all_rows()[rows[1]["row"]]
    cell = ((((reading.get("gate") or {}).get("sets_up") or {}).get(gkey) or {}).get(
        gturn if gturn is not None else "-") or {}).get(f"{wblk}.{wkey}@{wturn}") if gblk == "gate" else None
    if cell and cell.get("cleared") and cell.get("missed"):
        rows[0]["sets_up"] = {"win": rows[1]["row"], **cell}


def _guard_whys(slug, rows):
    doc = load_json(deck_dir(slug) / "goldfish_targets.json") or {}
    why = {g.get("row"): g.get("why") for g in doc.get("guardrails") or [] if isinstance(g, dict)}
    return [(row, why.get(row)) for row in rows]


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
    if getattr(args, "snapshot", False):
        try:
            line = snapshot(args.slug)
        except ValueError as exc:
            raise SystemExit(f"experiments: {exc}")
        print(f"snapshot: {len(line['rows'])} row(s) of {args.slug} at list "
              f"{str(line['decklist_sha256'])[:8]}, model {line['model_version']}" if line else
              "snapshot: this list on this model is already in the log; nothing written")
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
