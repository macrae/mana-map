"""THE GOLDFISH READ (2026-12-12): an agent's commentary over one deck's goldfish page.

The pilot asked for commentary on the analytics page, "agent-written and only of the
highest quality". The split is `sim_findings`'s: a SKELETON of findings is computed from
the same dashboard the page draws (`experiments.dashboard`), each with an id and its
figures; the `goldfish-reader` agent writes PROSE that may cite only those ids and quote
only their figures; the `goldfish-read-skeptic` argues with it; `merge` recomputes the
skeleton and takes the prose alone. The prose is stamped with the findings it was written
for, so the page can say when the reading under it has moved.

It is commentary on one instrument. It never says what to do to the list.
"""

import hashlib
import json
import re

from manamap.pilot import experiments
from manamap.pilot.common import canonical_json, deck_dir, load_json

ARTIFACT = "goldfish_read.json"
AGENT_FILE = "goldfish-read.json"
SKEPTIC_FILE = "goldfish-read-skeptic.json"
PROSE_KEYS = ("headline", "headline_cites", "sections", "open_questions")
#: Where an open question goes. `thesis`: open one and run a `try`; `stress`: declare a
#: hit; `model`: the goldfish cannot read it, fix the blind spot; `games`: only the table
#: can say; `study`: a decision record; `unsettled`: nothing here can.
SETTLED_BY = ("thesis", "stress", "model", "games", "study", "unsettled")
MAX_WORDS = {"headline": 25, "title": 6, "section": 90, "question": 35}
#: A NUMBER BUDGET (2026-12-12, the pilot on the first read: "reciting stats... dry af").
#: The figures are on the page under the read; the read is the argument over them.
MAX_NUMBERS = {"headline": 2, "section": 3, "question": 1}
MIN_SECTIONS, MAX_SECTIONS, MAX_QUESTIONS = 2, 4, 3
VERDICTS = ("pass", "revise")

_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)%?(?![\w.])")
_FID = re.compile(r"\b[GN]-[0-9a-f]{8}-\d{2}\b")   # G: a goldfish read, N: a branch read
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def _pct(x):
    return f"{x * 100:.0f}%"


def _fig(cell, unit):
    return _pct(cell["rate"]) if unit == "rate" else f"{cell['rate']:.1f}"


def _row_finding(kind, r):
    f = {"kind": kind, "row": r["row"], "name": r.get("name"), "tier": r.get("tier"),
         "unit": r.get("unit"), "better_is": r.get("better_is")}
    if r.get("absent"):
        return {**f, "absent": r["absent"],
                "text": f"{r['row']}: not read ({r['absent']})"}
    f.update(rate=r["rate"], ci95=r["ci95"], n=r["n"])
    lo, hi = ((_pct(v) for v in r["ci95"]) if r.get("unit") == "rate"
              else (f"{v:.1f}" for v in r["ci95"]))
    return {**f, "text": f"{r['row']}: {_fig(r, r.get('unit'))} (95% interval {lo} to {hi}, "
                         f"{r['n']} games; {r.get('better_is')} is better)"}


def _landed_text(rec):
    """What the hit actually did, as the run recorded it: whatever keys that kind keeps."""
    said = []
    for key, label in (("landed_share", "landed in {} of games"), ("empty_share", "took nothing, the commander aside, in {} of games"),
                       ("commander_share", "took the commander in {} of games"),
                       ("recast_share", "the commander was recast in {} of the games it was removed"),
                       ("unfaithful_share", "could not be played faithfully in {} of games")):
        if rec.get(key) is not None:
            said.append(label.format(_pct(rec[key])))
    if rec.get("median") is not None:
        said.append(f"{rec.get('what', 'taken')}"
                    + (", not counting the commander" if "commander_share" in rec else "")
                    + f": median {rec['median']}, mean {rec.get('mean')}, most {rec.get('max')}")
    if isinstance(rec.get("turn"), dict):
        said.append(f"on turn {rec['turn'].get('median')} at the median")
    return "; ".join(said)


def _unit_of(name, row):
    """A row's unit from the registry that defines it: a mean under one (a hoard of 0.84
    Treasures) is not a share. Only a row the registry does not know falls back to its size."""
    from manamap.pilot import net_change
    meta = net_change.METRICS.get(name) or net_change.GATE_METRICS.get(name) or {}
    if meta.get("unit"):
        return "rate" if meta["unit"] == "rate" else "mean"
    return "rate" if abs(row.get("champion") or 0) <= 1 and abs(row.get("branch") or 0) <= 1 \
        else "mean"


def _run_findings(run):
    out = []
    rec = run.get("landed") or {}
    landed = rec.get("landed_share")
    if rec:
        # WHAT THE HIT DID (2026-12-12): a review found a read explaining a wipe's cost with
        # no finding saying what the wipe destroyed. The run records it; it is a finding.
        out.append({"kind": f"{run['kind']}_did", "label": run["label"], "did": rec,
                    "stale": bool(run.get("stale")),
                    "text": f"{run['kind']} '{run['label']}', what it did: {_landed_text(rec)}"})
    for row in run.get("rows") or []:
        if row.get("delta") is None:
            continue
        unit = _unit_of(row["row"], row)
        show = (lambda v: _pct(v)) if unit == "rate" else (lambda v: f"{v:.1f}")
        out.append({
            "kind": run["kind"], "label": run["label"], "row": row["row"], "unit": unit,
            "clean": row["champion"], "changed": row["branch"], "delta": row["delta"],
            "ci95_diff": row.get("ci95_diff"), "verdict": row.get("verdict"),
            "iterations": run.get("iterations"), "stale": bool(run.get("stale")),
            **({"landed_share": landed} if landed is not None else {}),
            "text": (f"{run['kind']} '{run['label']}' on {row['row']}: {show(row['champion'])} "
                     f"to {show(row['branch'])}, paired, reads {row.get('verdict')}"
                     + (f"; it landed in {_pct(landed)} of games" if landed is not None else "")
                     + ("; run on an older model or list" if run.get("stale") else ""))})
    return out


def findings(dash):
    """The dashboard as a flat list of citable findings, in page order, without ids."""
    out = []
    for r in dash.get("kpis") or []:
        out.append(_row_finding("kpi", r))
        for p in r.get("parts") or []:
            out.append({"kind": "gate_part", "row": r["row"], "condition": p["label"],
                        "rate": p["rate"], "ci95": p["ci95"], "n": p["n"],
                        "text": f"gate condition '{p['label']}' alone: {_pct(p['rate'])}"})
        su = r.get("sets_up")
        if su and su.get("cleared") and su.get("missed"):
            gap = round(su["cleared"]["rate"] - su["missed"]["rate"], 4)
            out.append({"kind": "sets_up", "gate": r["row"], "win": su["win"],
                        "cleared": su["cleared"], "missed": su["missed"], "gap": gap,
                        "text": (f"{su['win']} when {r['row']} was cleared: "
                                 f"{_pct(su['cleared']['rate'])} of {su['cleared']['n']} games; "
                                 f"when missed: {_pct(su['missed']['rate'])} of "
                                 f"{su['missed']['n']}; {gap * 100:.0f} points apart. A "
                                 f"difference between two kinds of game, not an effect.")})
        if r.get("curve"):
            out.append({"kind": "curve", "row": r["row"],
                        "by_turn": {c["turn"]: c["rate"] for c in r["curve"]},
                        "text": f"{r['row']}, the same series at every turn: " + ", ".join(
                            f"T{c['turn']} {_fig(c, r.get('unit'))}" for c in r["curve"])})
    for r in dash.get("guardrails") or []:
        out.append(_row_finding("guardrail", r))
    routes = dash.get("routes") or {}
    for r in routes.get("rows") or []:
        out.append(_row_finding("route", r))
    if routes.get("alt_sources"):
        out.append({"kind": "route_alt", "sources": routes["alt_sources"],
                    "text": "the third route by T10, by clock, as shares of all games: " + ", ".join(
                        f"{k} {_pct(v)}" for k, v in routes["alt_sources"].items())})
    for s in dash.get("stress") or []:
        if not s.get("run"):
            out.append({"kind": "stress_absent", "label": s["label"],
                        "absent": s.get("absent") or "declared, not run",
                        "text": f"stress '{s['label']}': no reading "
                                f"({s.get('absent') or 'declared, not run'})"})
            continue
        out.extend(_run_findings(s["run"]))
    latest = {}
    for run in (dash.get("experiments") or {}).get("runs") or []:
        if run.get("kind") != "stress":
            latest[(run["kind"], run["label"])] = run
    for run in latest.values():
        out.extend(_run_findings(run))
    return out


def stamp(dash):
    r = dash.get("reading") or {}
    return {"decklist_sha256": r.get("decklist_sha256"), "model_version": r.get("model_version"),
            "iterations": r.get("iterations")}


def skeleton(slug, dash=None):
    """The computed half: the stamp and the findings with their ids; `absent` with the
    reason when the deck declares no profile or has no reading."""
    dash = dash or experiments.dashboard(slug, read=False)
    if dash.get("absent"):
        return {"slug": slug, "absent": dash["absent"], "findings": []}
    st = stamp(dash)
    tag = hashlib.sha256(f"{st['decklist_sha256']}:{st['model_version']}".encode()).hexdigest()[:8]
    fs = [{"id": f"G-{tag}-{i:02d}", **f} for i, f in enumerate(findings(dash), 1)]
    return {"slug": slug, "stamp": st, "findings": fs,
            "findings_sha256": hashlib.sha256(canonical_json(fs).encode()).hexdigest()}


def read(slug):
    return load_json(deck_dir(slug) / ARTIFACT)


def with_prose(skel, old):
    """The fresh skeleton carrying the tracked file's prose and review, untouched. Whether
    that prose is still CURRENT is derived (`current`), never stored."""
    doc = dict(skel)
    # Prose in an older shape (before sections, 2026-12-12) is not carried: it cannot be shown.
    if old and old.get("prose") and set(old["prose"]) <= set(PROSE_KEYS):
        for k in ("prose", "written_for", "review"):
            if old.get(k):
                doc[k] = old[k]
    return doc


def current(doc):
    """Was the prose written for exactly these findings?"""
    return bool(doc.get("prose")) and \
        (doc.get("written_for") or {}).get("findings_sha256") == doc.get("findings_sha256")


def reviewed(doc):
    """Did the skeptic pass exactly this prose?"""
    rv = doc.get("review") or {}
    return current(doc) and rv.get("verdict") == "pass" and \
        rv.get("prose_sha256") == prose_sha(doc.get("prose"))


def prose_sha(prose):
    return hashlib.sha256(canonical_json(prose or {}).encode()).hexdigest()


def write(slug, doc):
    path = deck_dir(slug) / ARTIFACT
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def page_block(slug, dash=None):
    """What the goldfish page shows: the tracked prose and whether it is current and
    reviewed. Absent when nobody has written one."""
    doc = read(slug)
    live = with_prose(skeleton(slug, dash), doc) if doc else {}
    if not live.get("prose"):
        return {"absent": "no read written for this deck (`/goldfish-read`)"}
    return {"prose": live["prose"], "current": current(live), "reviewed": reviewed(live),
            "findings": {f["id"]: f["text"] for f in doc.get("findings") or []}}


# ── the contract ─────────────────────────────────────────────────────────────

def numbers_in(finding):
    """Every number a finding carries, in the forms prose might quote: as it stands, as a
    percent, as a magnitude (a drop of 0.11 is "11 points"), rounded the ways a person
    rounds."""
    vals = set()

    def take(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            for v in (float(x), abs(float(x))):
                vals.update((round(v, 4), round(v, 2), round(v, 1), float(round(v)),
                             round(v * 100, 1), float(round(v * 100))))
        elif isinstance(x, dict):
            for v in x.values():
                take(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                take(v)
        elif isinstance(x, str):
            for m in _NUM.finditer(_THOUSANDS.sub("", x)):
                vals.add(round(float(m.group(1)), 4))
    for k, v in finding.items():
        if k not in ("id", "kind"):
            take(v)
    return vals


def _words(s):
    return len((s or "").split())


def validate(doc):
    """Errors in a goldfish_read document: the prose against the findings beside it."""
    errors = []
    if not isinstance(doc, dict) or "findings" not in doc:
        return ["not a goldfish_read document"]
    fs = {}
    for f in doc["findings"]:
        for k in ("id", "kind", "text"):
            if k not in f:
                errors.append(f"a finding with no {k!r}")
        if f.get("id") in fs:
            errors.append(f"finding id {f.get('id')} twice")
        fs[f.get("id")] = f
    prose = doc.get("prose")
    if not prose:
        if doc.get("review") or doc.get("written_for"):
            errors.append("a review or a `written_for` with no prose")
        return errors
    unknown = set(prose) - set(PROSE_KEYS)
    if unknown:
        errors.append(f"prose carries {sorted(unknown)}; only {PROSE_KEYS}")
    if not (prose.get("headline") or "").strip():
        errors.append("prose.headline is required")
    secs = prose.get("sections") or []
    if not MIN_SECTIONS <= len(secs) <= MAX_SECTIONS:
        errors.append(f"{len(secs)} sections; {MIN_SECTIONS} to {MAX_SECTIONS}, each one "
                      f"thought with a title")
    if len(prose.get("open_questions") or []) > MAX_QUESTIONS:
        errors.append(f"{len(prose['open_questions'])} open questions; at most {MAX_QUESTIONS}")
    # (label, text, cites, word limit, number budget)
    items = [("headline", prose.get("headline") or "", prose.get("headline_cites") or [],
              MAX_WORDS["headline"], MAX_NUMBERS["headline"])]
    for i, sec in enumerate(secs):
        if not (sec.get("title") or "").strip() or not (sec.get("body") or "").strip():
            errors.append(f"sections[{i}] needs a title and a body")
        items.append((f"sections[{i}].title", sec.get("title") or "", sec.get("cites") or [],
                      MAX_WORDS["title"], 0))
        items.append((f"sections[{i}]", sec.get("body") or "", sec.get("cites") or [],
                      MAX_WORDS["section"], MAX_NUMBERS["section"]))
    for i, q in enumerate(prose.get("open_questions") or []):
        if q.get("settled_by") not in SETTLED_BY:
            errors.append(f"open_questions[{i}].settled_by {q.get('settled_by')!r} is not one "
                          f"of {SETTLED_BY}")
        items.append((f"open_questions[{i}]", q.get("question") or "", q.get("cites") or [],
                      MAX_WORDS["question"], MAX_NUMBERS["question"]))
    if not any(c for _, _, c, _, _ in items):
        errors.append("the read cites no finding at all")
    for label, text, cites, words, budget in items:
        if _words(text) > words:
            errors.append(f"{label} is {_words(text)} words; at most {words}")
        if _FID.search(text):
            errors.append(f"{label}: a finding id inside the sentence; ids go in `cites`, the "
                          f"prose is for reading")
        cited = set(cites or [])
        missing = sorted(c for c in cited if c not in fs)
        if missing:
            errors.append(f"{label}: cites {missing}, not a finding of this reading")
        allowed = set()
        for c in cited:
            if c in fs:
                allowed |= numbers_in(fs[c])
        nums = list(_NUM.finditer(_THOUSANDS.sub("", text)))
        if len(nums) > budget:
            errors.append(f"{label} quotes {len(nums)} figures; at most {budget}. The figures "
                          f"are on the page; the read says what they mean")
        for m in nums:
            if round(float(m.group(1)), 4) not in allowed:
                errors.append(f"{label}: the number {m.group(0)} is not in any finding it "
                              f"cites; every figure in the prose is the reading's")
    wf = doc.get("written_for") or {}
    if not wf.get("findings_sha256"):
        errors.append("prose with no `written_for.findings_sha256`: which reading was it for?")
    rv = doc.get("review")
    if rv is not None:
        if rv.get("verdict") not in VERDICTS:
            errors.append(f"review.verdict {rv.get('verdict')!r} is not one of {VERDICTS}")
        if not rv.get("prose_sha256"):
            errors.append("review with no `prose_sha256`: which prose did the skeptic read?")
    return errors


# ── merge ────────────────────────────────────────────────────────────────────

def merge(slug, verifier=False):
    """Recompute the skeleton; take the writer's prose (or, with `verifier`, the skeptic's
    verdict on the prose already merged). Refuses before writing when the prose does not
    hold to the findings."""
    base = deck_dir(slug)
    skel = skeleton(slug)
    if skel.get("absent"):
        raise SystemExit(f"{slug}: nothing to read: {skel['absent']}")
    doc = with_prose(skel, read(slug))
    name = SKEPTIC_FILE if verifier else AGENT_FILE
    handoff = load_json(base / ".agent-out" / name)
    if handoff is None:
        raise SystemExit(f"no {base / '.agent-out' / name}: spawn the agent first; it writes "
                         f"there and returns the path")
    if verifier:
        if not current(doc):
            raise SystemExit(f"{slug}: the merged prose is not for the current findings; "
                             f"a review of it would be a review of something else")
        doc["review"] = {"verdict": handoff.get("verdict"), "prose_sha256": prose_sha(doc["prose"]),
                         "objections": handoff.get("objections") or [],
                         "rounds": handoff.get("rounds")}
    else:
        prose = handoff.get("prose") or {}
        doc["prose"] = {k: prose[k] for k in PROSE_KEYS if k in prose}
        doc["written_for"] = {**skel["stamp"], "findings_sha256": skel["findings_sha256"]}
        doc.pop("review", None)          # new prose is unreviewed prose
    errors = validate(doc)
    if errors:
        raise SystemExit("refusing to merge: the prose does not hold to the reading:\n  - "
                         + "\n  - ".join(errors))
    return write(slug, doc), doc


def text(doc):
    out = [f"GOLDFISH READ: {doc['slug']}"]
    if doc.get("absent"):
        return "\n".join(out + [f"  nothing to read: {doc['absent']}"])
    st = doc["stamp"]
    out.append(f"  reading: list {(st['decklist_sha256'] or '')[:8]}, model "
               f"{st['model_version']}, {st['iterations']} games; {len(doc['findings'])} findings")
    if doc.get("prose"):
        state = "reviewed" if reviewed(doc) else "current, NOT REVIEWED" if current(doc) \
            else "WRITTEN FOR AN OLDER READING"
        out += ["", f"  THE READ ({state})", f"    {doc['prose'].get('headline')}"]
        for sec in doc["prose"].get("sections") or []:
            out += ["", f"    {sec.get('title', '').upper()}", f"    {sec.get('body')}"]
        out.append("")
        out += [f"    ? {q['question']}  [{q['settled_by']}]"
                for q in doc["prose"].get("open_questions") or []]
    else:
        out += ["", "  no read written (`/goldfish-read`)"]
    out += ["", "  FINDINGS"] + [f"    {f['id']}  {f['text']}" for f in doc["findings"]]
    return "\n".join(out)


def main(args):
    doc = with_prose(skeleton(args.slug), read(args.slug))
    if getattr(args, "write", False) and not doc.get("absent"):
        errors = validate(doc)
        if errors:
            raise SystemExit("refusing to write:\n  - " + "\n  - ".join(errors))
        print(f"wrote {write(args.slug, doc)}")
    elif getattr(args, "as_json", False):
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(text(doc))
