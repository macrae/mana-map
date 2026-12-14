"""THE NIGHTLY RUN AND THE FINDINGS FEED (roadmap Epic 7, 2026-12-09).

`manamap pilot nightly` looks around the bench and writes what it found to
`data/findings.json`; `manamap pilot findings` reads it. It is DETERMINISTIC and makes
no LLM call: it never spends a token, never opens a branch, never runs a heavy job. What
it finds is a nudge naming the command or skill that would act on it, which runs on
Sean's word.

Sources, each a function returning findings (`{key, kind, deck, text, act}`):

- `new_sets`: a Scryfall set released (or previewing within PREVIEW_DAYS) that the
  corpus does not hold → `/refresh-corpus`. The ONE network call, to Scryfall's public
  `/sets`, with the project's generic User-Agent; offline, the source is skipped and
  said so.
- `undebriefed`: a live deck's logged games no debrief has read (`info.json`) →
  `/debrief`, then `/incubate`.
- `queue_waiting`: queue items tested and waiting for a call, or expired → `queue`.
- `outclassed_front`: unchecked outclassed-by pairs on cards in decks under
  construction → `/outclassed-drain`.
- `commander_update`: a scheduled Commander check-in (`config.COMMANDER_CHECKINS`) has come
  and the published Game Changers list (`config.GAME_CHANGERS_AS_OF`) is older than it →
  read the announcement, update the list and the ladder in `config.py`.
- `planned_studies`: a study pre-registered in `data/studies_planned.json`
  (`[{deck, question, on: "YYYY-MM-DD", why}]`) whose day has come → `study new`.

**A finding is a state, not an event.** Each has a stable key; a run marks every key it
raised `open` (keeping `first_seen`), and a key it no longer raises `resolved`. `findings
ack <key>` hides one until it changes its text. Nothing is appended forever.
"""

import datetime
import json
import subprocess
import urllib.request

from manamap.config import (COMMANDER_CHECKINS, DATA_DIR, GAME_CHANGERS_AS_OF, SETS_PATH,
                             USER_AGENT)
from manamap.pilot.common import load_json

FINDINGS = DATA_DIR / "findings.json"
PLANNED = DATA_DIR / "studies_planned.json"
SCRYFALL_SETS = "https://api.scryfall.com/sets"
#: Set types that carry new Commander-relevant cards (not tokens, promos, art series).
SET_TYPES = ("core", "expansion", "masters", "commander", "draft_innovation", "funny",
             "alchemy_never", "starter", "box", "duel_deck")
PREVIEW_DAYS = 21


def _live_decks():
    idx = load_json(DATA_DIR / "decks" / "index.json") or {}
    return [d for d in idx.get("decks") or [] if d.get("slug") and not d.get("status")]


def corpus_date(have=None):
    """The day the corpus was built: the newest released set it holds that is not a
    preview (a set dated after the build is still previewing). A set released after
    this day is one the corpus may be missing; one released before it and absent from
    `sets.json` is a reprint-only set the oracle corpus never lists, never a finding."""
    have = (load_json(SETS_PATH) or {}) if have is None else have
    built = datetime.date.fromtimestamp(SETS_PATH.stat().st_mtime) if SETS_PATH.exists() else None
    days = [datetime.date.fromisoformat(s["released_at"]) for s in have.values()
            if s.get("released_at") and (s.get("count") or 0) >= 20]
    if built:
        days = [d for d in days if d <= built]
    return max(days) if days else None


def new_sets(today, fetch=None, have=None, since=None):
    have = (load_json(SETS_PATH) or {}) if have is None else have
    since = corpus_date(have) if since is None else since
    if fetch is None:
        def fetch():
            req = urllib.request.Request(SCRYFALL_SETS, headers={"User-Agent": USER_AGENT,
                                                                 "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r).get("data") or []
    try:
        sets = fetch()
    except Exception as exc:                            # noqa: BLE001 — offline is a state
        return [], f"new sets: skipped ({type(exc).__name__}: offline or Scryfall down)"
    horizon = today + datetime.timedelta(days=PREVIEW_DAYS)
    out = []
    for s in sets:
        code, when = s.get("code"), s.get("released_at")
        if not code or not when or s.get("set_type") not in SET_TYPES or code in have:
            continue
        if s.get("digital") or (s.get("card_count") or 0) == 0:
            continue
        day = datetime.date.fromisoformat(when)
        if day > horizon or (since and day <= since):
            continue
        state = "released" if day <= today else f"previewing, out {when}"
        out.append({"key": f"set:{code}", "kind": "new-set", "deck": None,
                    "text": f"{s.get('name')} ({code.upper()}, {s.get('card_count')} cards) "
                            f"{state} — not in the corpus",
                    "act": "/refresh-corpus (heavy: ~1 h with both retrains; announce first)"})
    return out, None


def undebriefed(decks=None):
    out = []
    for d in _live_decks() if decks is None else decks:
        info = load_json(DATA_DIR / "decks" / d["slug"] / "info.json") or {}
        ids = ((info.get("record") or {}).get("undebriefed")) or []
        if ids:
            out.append({"key": f"debrief:{d['slug']}", "kind": "new-games", "deck": d["slug"],
                        "text": f"{len(ids)} logged game(s) no debrief has read: {', '.join(ids)}",
                        "act": f"/debrief {d['slug']}, then /incubate {d['slug']}"})
    return out


def queue_waiting(lines=None, today=None):
    from manamap.pilot import queue
    lines = queue.read() if lines is None else lines
    out, expired = [], {}
    its = queue.items(lines)
    for qid, state, claim in queue.waiting(lines, today=today):
        deck = its[qid].get("deck")
        if state == "EXPIRED":                          # one line per deck: a pile, not news
            expired.setdefault(deck, []).append(qid)
            continue
        out.append({"key": f"queue:{qid}:{state}", "kind": "queue", "deck": deck,
                    "text": f"{qid} {state.lower()}, waiting for your call: {claim[:120]}",
                    "act": f"manamap pilot queue show {qid}"})
    for deck, ids in sorted(expired.items(), key=lambda kv: str(kv[0])):
        out.append({"key": f"queue-expired:{deck}", "kind": "queue", "deck": deck,
                    "text": f"{len(ids)} queue item(s) expired untouched: {', '.join(ids)}",
                    "act": f"manamap pilot queue waiting --deck {deck} (kill or revive each)"})
    return out


def outclassed_front(items=None):
    from manamap.pilot import outclassed
    items = outclassed.queue() if items is None else items
    front = [i for i in items if i["tier"] >= 2 and not i.get("screen")]
    if not front:
        return []
    cards = sorted({i["card"] for i in front})
    return [{"key": "outclassed:front", "kind": "outclassed", "deck": None,
             "text": f"{len(front)} unchecked outclassed-by pair(s) on {len(cards)} card(s) in "
                     f"decks under construction (e.g. {', '.join(cards[:3])})",
             "act": "/outclassed-drain (spends tokens: one checker per five pairs)"}]


def planned_studies(today, planned=None):
    planned = (load_json(PLANNED) or []) if planned is None else planned
    out = []
    for p in planned:
        on = p.get("on")
        if not on or datetime.date.fromisoformat(on) > today:
            continue
        out.append({"key": f"planned:{p.get('deck')}:{on}:{p.get('question', '')[:40]}",
                    "kind": "planned-study", "deck": p.get("deck"),
                    "text": f"pre-registered for {on}: {p.get('question')}"
                            + (f" ({p['why']})" if p.get("why") else ""),
                    "act": f"manamap pilot study {p.get('deck')} new \"{p.get('question')}\""})
    return out


def commander_update(today, checkins=COMMANDER_CHECKINS, as_of=GAME_CHANGERS_AS_OF):
    """The latest scheduled Commander check-in on or before today, if the bench's
    Game Changers list and bracket ladder predate it."""
    due = [d for d in checkins if as_of < d <= today.isoformat()]
    if not due:
        return []
    on = max(due)
    return [{"key": f"commander-update:{on}", "kind": "commander-update", "deck": None,
             "text": f"WotC's Commander check-in of {on} has come; the Game Changers list and the "
                     f"bracket ladder in config.py are as of {as_of}",
             "act": "read the announcement, update config.GAME_CHANGER_CATEGORIES / BRACKETS, "
                    "then bracket-check each live deck"}]


def run(today=None, sources=None):
    """Every source's findings and the notes of any source that was skipped."""
    today = today or datetime.date.today()
    sources = sources or {
        "new_sets": lambda: new_sets(today),
        "undebriefed": lambda: (undebriefed(), None),
        "queue_waiting": lambda: (queue_waiting(today=today), None),
        "outclassed_front": lambda: (outclassed_front(), None),
        "planned_studies": lambda: (planned_studies(today), None),
        "commander_update": lambda: (commander_update(today), None),
    }
    found, notes = [], []
    for name, fn in sources.items():
        try:
            got, note = fn()
        except Exception as exc:                        # noqa: BLE001 — one source never sinks the run
            got, note = [], f"{name}: failed ({type(exc).__name__}: {exc})"
        found += got
        if note:
            notes.append(note)
    return found, notes


# ── THE CATCH-UP (2026-12-14): the fleet re-read at night, one deck at a time ─────────────
#
# A model change stales every deck's stamp (a state, not a rebuild). While iterating, the pilot
# re-reads only the deck in hand (`regen --slug`); the rest of the fleet catches up here, at
# night, so nothing competes with the day's work. `nightly --catch-up` takes each live deck
# with a goldfish profile whose reading is on an older model or an older list, one at a time:
# `regen --slug`, then `stress` (each hit logged), then `experiments --snapshot`, then a commit
# of that deck's own paths. A deck whose paths were already dirty is skipped (the day's
# uncommitted work is never swept into a night commit); another heavy job running stands the
# whole run down. Nothing is pushed.

#: Stop STARTING decks after this long; the one running finishes.
CATCH_UP_HOURS = 5
CATCH_UP_STEPS = (("regen", ["regen", "--slug", "{slug}"]),
                  ("stress", ["stress", "{slug}"]),
                  ("snapshot", ["experiments", "{slug}", "--snapshot"]))


def _profiled(slug):
    t = load_json(DATA_DIR / "decks" / slug / "goldfish_targets.json") or {}
    return bool(t.get("kpis"))


def stale_profiled(decks=None, status=None, profiled=None):
    """`[(slug, why)]`: the live profiled decks whose goldfish reading is on an older model or
    an older list. Both readers are injectable for a test."""
    from manamap.pilot import deck_status
    status = status or (lambda s: deck_status.status(s, validate=False))
    profiled = profiled or _profiled
    out = []
    for d in (decks if decks is not None else _live_decks()):
        slug = d["slug"] if isinstance(d, dict) else d
        if not profiled(slug):
            continue
        row = next((r for r in status(slug) if r.get("stage") == "goldfish"), None)
        if row is None:
            continue
        if row.get("state") == "STALE":
            out.append((slug, "older list"))
        elif row.get("older_model"):
            out.append((slug, "older model"))
    return out


def _sh(argv):
    import os
    from manamap.config import _REPO_ROOT as PROJECT_ROOT
    env = dict(os.environ, MANAMAP_NO_DAEMON="1")
    got = subprocess.run(argv, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    return got.returncode, (got.stdout + got.stderr)[-2000:]


def _dirty(slug):
    code, out = _sh(["git", "status", "--porcelain", "--", f"data/decks/{slug}"])
    return code != 0 or bool(out.strip())


def _commit(slug, why, model):
    path = f"data/decks/{slug}"
    _sh(["git", "add", "--", path])
    return _sh(["git", "commit", "-q", "--only", path, "-m",
                f"nightly: {slug} re-read ({why}) on model {model[:12]}\n\n"
                "manamap pilot nightly --catch-up: regen --slug, stress, experiments --snapshot."])


def _busy():
    from manamap import jobs
    return [r["command"][:80] for r in jobs._running_jobs(jobs.processes())]


def catch_up(stale=None, run=None, dirty=None, commit=None, busy=None, clock=None, model=None):
    """Re-read each stale profiled deck in turn. Returns findings (`{key, kind, deck, text,
    act}`): one per deck re-read, skipped or failed. Every effect is injectable."""
    import time
    from manamap.config import _REPO_ROOT as PROJECT_ROOT
    exe = str(PROJECT_ROOT / ".venv" / "bin" / "manamap")
    run = run or (lambda argv: _sh([exe, "pilot", *argv]))
    dirty, commit, busy = dirty or _dirty, commit or _commit, busy or _busy
    clock = clock or time.monotonic
    if model is None:
        from manamap.pilot import goldfish
        model = goldfish.model_version()
    stale = stale_profiled() if stale is None else stale
    start, found = clock(), []
    for slug, why in stale:
        def note(state, text, act):
            found.append({"key": f"catch_up:{slug}", "kind": "catch_up", "deck": slug,
                          "text": text, "act": act, "state": state})
        if clock() - start > CATCH_UP_HOURS * 3600:
            note("deferred", f"not re-read tonight ({why}): out of time",
                 f"manamap pilot regen --slug {slug}")
            continue
        jobs_running = busy()
        if jobs_running:
            note("deferred", f"not re-read ({why}): another heavy job was running "
                             f"({jobs_running[0]})", f"manamap pilot regen --slug {slug}")
            continue
        if dirty(slug):
            note("skipped", f"not re-read ({why}): its files have uncommitted changes",
                 f"commit or discard them, then manamap pilot regen --slug {slug}")
            continue
        failed = None
        for name, argv in CATCH_UP_STEPS:
            code, out = run([a.format(slug=slug) for a in argv])
            if code != 0:
                failed = (name, out.strip().splitlines()[-1:] or [""])
                break
        if failed:
            note("failed", f"the night re-read failed at {failed[0]}: {failed[1][0][:120]}",
                 f"manamap pilot {failed[0] if failed[0] != 'snapshot' else 'experiments'} {slug}")
            continue
        code, out = commit(slug, why, model)
        if code != 0:
            note("failed", f"re-read, but the commit failed: {out.strip()[-120:]}",
                 f"git status -- data/decks/{slug}")
            continue
        note("done", f"re-read on the current model ({why}): stress logged, pinned, committed",
             f"manamap pilot experiments {slug}")
    return found


def merge(state, found, now):
    """Fold one run into the state: raised keys open, the rest resolved. Returns the
    keys that are NEW or CHANGED this run (what a notification would say)."""
    state = dict(state or {})
    fresh = []
    raised = set()
    for f in found:
        k = f["key"]
        raised.add(k)
        old = state.get(k)
        if not old or old.get("status") == "resolved" or old.get("text") != f["text"]:
            fresh.append(k)
        state[k] = {**f, "status": "open",
                    "first_seen": (old or {}).get("first_seen") if old and old.get("status") != "resolved" else now,
                    "last_seen": now,
                    "acked": bool(old and old.get("acked") and old.get("text") == f["text"])}
    for k, v in state.items():
        if k not in raised and v.get("status") == "open":
            state[k] = {**v, "status": "resolved", "resolved_at": now}
    return state, fresh


def notify(text):
    """A macOS notification; silent anywhere osascript is missing."""
    safe = text.replace("\\", "").replace('"', "'")[:220]
    try:
        subprocess.run(["osascript", "-e", f'display notification "{safe}" with title "Mana Map"'],
                       check=False, capture_output=True, timeout=10)
    except Exception:                                   # noqa: BLE001
        pass


def open_findings(state):
    return [v for v in (state or {}).values() if v.get("status") == "open" and not v.get("acked")]


def _print(items):
    if not items:
        print("FINDINGS — nothing open")
        return
    print(f"FINDINGS — {len(items)} open")
    for v in sorted(items, key=lambda v: (v.get("kind"), v.get("deck") or "", v["key"])):
        deck = f"[{v['deck']}] " if v.get("deck") else ""
        print(f"  {deck}{v['text']}\n      → {v['act']}   (since {str(v['first_seen'])[:10]}; ack: {v['key']})")


def main_nightly(args):
    now = datetime.datetime.now().isoformat(timespec="seconds")
    caught = []
    if getattr(args, "catch_up", False) and not getattr(args, "dry_run", False):
        caught = catch_up()
        for c in caught:
            print(f"  catch-up [{c['deck']}] {c['state']}: {c['text']}")
    elif getattr(args, "catch_up", False):
        for slug, why in stale_profiled():
            print(f"  catch-up would re-read {slug} ({why})")
    found, notes = run()
    # a deck re-read tonight is news for the morning; the rest stay findings until acted on
    found += [{k: v for k, v in c.items() if k != "state"} for c in caught]
    state, fresh = merge(load_json(FINDINGS) or {}, found, now)
    if not getattr(args, "dry_run", False):
        FINDINGS.parent.mkdir(parents=True, exist_ok=True)
        FINDINGS.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for n in notes:
        print(f"  note: {n}")
    print(f"nightly: {len(found)} finding(s), {len(fresh)} new or changed"
          + (" (dry run, nothing written)" if getattr(args, "dry_run", False) else ""))
    _print(open_findings(state))
    if fresh and getattr(args, "notify", False):
        notify(f"{len(fresh)} new: " + "; ".join(state[k]["text"] for k in fresh[:2]))


def main_findings(args):
    state = load_json(FINDINGS) or {}
    action = getattr(args, "action", None) or "list"
    if action == "ack":
        key = getattr(args, "key", None)
        if key not in state:
            raise SystemExit(f"no finding {key!r}")
        state[key]["acked"] = True
        FINDINGS.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"acked {key} (it returns if its text changes)")
        return
    if getattr(args, "as_json", False):
        print(json.dumps(open_findings(state), indent=1))
        return
    _print(open_findings(state))


main = main_nightly
