"""Pilot: the workbench view — one deck, one screen, and what to do next.

MAP OF THIS FILE (in order):
  _goldfish_block / _goldfish  the goldfish as a model block, intervals attached.
  _binding_axes / _open_questions / _branches  the audit's binding axes, open
                    questions, and each open branch's state and study.
  ── The engine, said in one word ──  ENGINE_HEALTH_BANDS, `engine_health`: the
                    cover sheet's word, or None with a reason.
  _handbook         which list each authored prose block (mulligan, procedures,
                    tutor guide, the captain's-log read) was written for, and
                    which lessons name a card that has since left the list.
  compose           PUBLIC ENTRY: the whole view as one dict; `verify=True` runs
                    the validators (off means unknown, never clean).
  _simulation / _stale_words  the latest Forge run and whether it measured THIS
                    list ("measured on V3; deck is V5").
  _decisions / _engine_casts / _piloting / _experiments  the ledger, did the AI
                    cast the engine, was it holding the deck, the A/B records.
  _gates / _next    the next rung's gates, and the derived NEXT suggestions.
  STATE_* / deck_state  sleeved / on the bench / retired, with a reason.
  drift_lines       what to move from the sleeved list to the one on disk.
  _print            the human screen.
  fetchable / main  `--write` saves `fetchable(info)` as `info.json` (verified,
                    no version block); `--json`, or the screen.

WHY THIS EXISTS. Seven commands each answer a piece of "where is this deck":
`deck-status` (is it finished, is it stale), `deck-version` (which list is this),
`deck-notes` (what happened at the table), `prescribe --list` (what was asked and
answered), `deck-audit` (is it any good), `goldfish` (how fast), `bracket-check`
(how strong). A pilot sitting down to tinker ran four of them and held the join in
their head. This is the join, composed from those modules and the tracked
artifacts — it computes nothing new, so it can never disagree with the command
that owns each figure.

THE `next` BLOCK IS THE POINT. A dashboard tells you the state; a workbench tells
you the move. Every suggestion here is DERIVED from a condition that is true right
now (un-debriefed games → `/debrief`; an uncommitted working list → commit it so
the log can stamp a version; a stale stage → the command that regenerates it; no
games logged → play it), and each names the command. None of it is judgment about
the deck — that is the doctor's, behind `/prescribe`.

Read-only and computed on demand. `--json` is the shape a future UI reads; the human
print is the same dict laid out.

`--write` puts that shape on disk as `info.json` so the deck page can fetch it, and
that artifact IS committed — unlike `deck-facts`, which stays uncommitted because
nothing reads it but an agent standing right there. Two consequences, both handled:
it is staleness-gated like `mana_analysis.json` (regenerate after a decklist change or
the test fails), and it OMITS the version block. Versions are derived from a git walk,
so a committed copy is one commit behind forever — the deck page gets them from a
deploy-time `versions.json` instead, which CI can build because `deck_versions` needs
only git while `deck_audit` needs the gitignored corpus.
"""

import json

from manamap.pilot import deck_facts as facts_mod
from manamap.pilot import deck_model as dm
from manamap.pilot import deck_status as status_mod
from manamap.pilot import deck_versions as versions_mod
from manamap.pilot import promote as promote_mod
from manamap.pilot.common import UNPLAYABLE_STATUSES, deck_dir, deck_lifecycle, load_deck_cards, load_json
from manamap.pilot.deck_notes import (annotations, causes, feel_summary, marks,
                                      marks_summary, read_log)
from manamap.pilot.prescribe import list_all as prescriptions_of
from manamap.sim.experiment import list_all as experiments_of
from manamap.sim.forge import list_runs as sim_runs


def _common_purpose(slug):
    from manamap.pilot import common
    return common.deck_purpose(slug)


def _pct(x):
    return None if x is None else round(100 * float(x))


def _goldfish_block(base, spec=None):
    """The goldfish, as a MODEL BLOCK — weighted, defined, intervals attached.

    THE PANEL THIS FEEDS WAS 3,833 PIXELS TALL AND CLAIMED NO HEADLINE. It
    rendered every target, every turn and every assumption at full length,
    because nothing upstream had an opinion about which two figures a pilot came
    for. `deck_model.block` now refuses more than four headlines, and everything
    else is `body` or `detail` — so the same data cannot render as a wall
    whatever the renderer does.

    Runs beside the legacy `_goldfish()` roll-up, which `info.json` keeps until
    every panel reads the model.

    A deck whose format seats no commander (`spec.commanders == 0`) gets the
    SAME absent shape with a different reason: the goldfish is Commander-only
    (docs/simulation.md), so "run goldfish" would be an instruction that
    refuses. The page renders an absence with its reason either way.
    """
    if spec is not None and not spec.commanders:
        return dm.block("Goldfish", {"run": dm.absent(
            f"not modelled for {spec.name} — the goldfish is Commander-only")},
            tier="data", source="goldfish_metrics.json")
    doc = load_json(base / "goldfish_metrics.json")
    if not doc:
        return dm.block("Goldfish", {"run": dm.absent(
            "no goldfish_metrics.json — run `manamap pilot goldfish <slug>`")},
            tier="data", source="goldfish_metrics.json")
    m = doc.get("metrics") or {}
    meta = doc.get("meta") or {}
    cmd = m.get("commander") or {}
    combat = m.get("combat") or {}
    facts = {}

    if cmd.get("cast_by_turn_6_rate") is not None:
        facts["commander_by_t6"] = dm.figure(
            _pct(cmd["cast_by_turn_6_rate"]), tier="data", weight="headline",
            unit="%", n=m.get("iterations"), source="goldfish_metrics.json",
            definition="share of seeded games where the commander was CAST by "
                       "turn six — cast, not drawn")
    else:
        facts["commander_by_t6"] = dm.absent("the model did not measure the commander")

    if combat.get("median_kill_turn") is not None:
        facts["kill_turn"] = dm.figure(
            combat["median_kill_turn"], tier="data", weight="headline",
            unit="turn", n=m.get("iterations"), source="goldfish_metrics.json",
            definition="MEDIAN turn the goldfish kills on, not the mean — a mean "
                       "over a skewed sample is a true number describing no game")
    else:
        facts["kill_turn"] = dm.absent(
            "combat is opt-in and this deck has not been re-baselined for it "
            "(`model_combat` in goldfish.py)")

    if cmd.get("mean_cast_turn") is not None:
        facts["commander_mean_turn"] = dm.figure(
            cmd["mean_cast_turn"], tier="data", weight="body", unit="turn",
            source="goldfish_metrics.json",
            definition="mean turn the commander is first cast")
    for t in (m.get("targets") or []):
        if t.get("by_turn_6_rate") is None:
            continue
        facts["target:" + str(t.get("label"))] = dm.figure(
            _pct(t["by_turn_6_rate"]), tier="data", weight="body", unit="%",
            source="goldfish_metrics.json",
            definition=f"share of games assembling {t.get('label')!r} by turn six")

    # THE ASSUMPTIONS ARE DETAIL, NOT BODY — 28 strings on ur-dragon. They must
    # travel with the figures (a model's stated assumptions are the model) and
    # they must never be what a reader scrolls through to reach the numbers.
    if meta.get("model_assumptions"):
        facts["assumptions"] = dm.figure(
            list(meta["model_assumptions"]), tier="data", weight="detail",
            source="goldfish_metrics.json",
            definition="what the seeded model does NOT do; an assumption stated "
                       "is a model, one hidden is a guess")
    # THE PER-TURN CURVES. `detail` on the dossier — a three-row, ten-column
    # table is not what a pilot opens the page for — and the chart material for
    # the handbook's Performance section, which is the whole reason one model
    # feeds both.
    oh = m.get("opening_hand") or {}
    if oh.get("keep_first_seven_rate") is not None:
        facts["keepable_sevens"] = dm.figure(
            _pct(oh["keep_first_seven_rate"]), tier="data", weight="body",
            unit="%", n=m.get("iterations"), source="goldfish_metrics.json",
            definition="share of opening sevens the model would keep — two to "
                       "five lands, up to two redraws")
    for key, label, unit in (
            ("mean_available_mana_by_turn", "mana_by_turn", "mana"),
            ("land_drop_hit_rate_by_turn", "land_drops_by_turn", "rate"),
            ("mean_bodies_by_turn", "bodies_by_turn", "creatures")):
        if m.get(key):
            facts[label] = dm.figure(
                m[key], tier="data", weight="detail", unit=unit,
                source="goldfish_metrics.json",
                definition=f"{label.replace('_', ' ')}, turns one to ten")
    if oh.get("first_seven_land_histogram"):
        facts["opening_land_distribution"] = dm.figure(
            oh["first_seven_land_histogram"], tier="data", weight="detail",
            source="goldfish_metrics.json",
            definition="lands in the opening seven, over every seeded hand")

    if combat.get("kill_turn_histogram"):
        facts["kill_distribution"] = dm.figure(
            combat["kill_turn_histogram"], tier="data", weight="detail",
            source="goldfish_metrics.json",
            definition="how many of the seeded games killed on each turn")

    return dm.block("Goldfish", facts, tier="data",
                    source="goldfish_metrics.json",
                    definition=f"{m.get('iterations') or '?'} seeded games, "
                               f"seed {meta.get('seed')}; no blockers and no "
                               f"opponent — a floor on speed, never a verdict "
                               f"on board quality")


def _goldfish(base):
    doc = load_json(base / "goldfish_metrics.json")
    if not doc:
        return None
    m = doc.get("metrics") or {}
    cmd = m.get("commander") or {}
    out = {"seed": (doc.get("meta") or {}).get("seed"),
           "iterations": m.get("iterations"),
           "commander_mean_cast_turn": cmd.get("mean_cast_turn"),
           "commander_cast_by_turn_6_pct": _pct(cmd.get("cast_by_turn_6_rate")),
           "targets": [{"label": t.get("label"), "by_turn_6_pct": _pct(t.get("by_turn_6_rate"))}
                       for t in (m.get("targets") or [])]}
    # The clock, when the deck opted into `model_combat`. Absent otherwise, which
    # is every deck that has not been deliberately re-baselined — see the opt-in
    # contract in `goldfish.py`.
    #
    # THIS BLOCK HAD NEVER EXECUTED. It asked for `kill_by_turn_8_pct`,
    # `kill_turn_distribution` and `never_by_turn_10_pct`; the producer emits
    # `kill_by_turn_rate`, `kill_turn_histogram` and `no_kill_by_max_turn_rate`.
    # Not one key matched, so the first deck to opt in would have written
    # `"combat": {}` into a tracked `info.json` and rendered nothing — dead code
    # that no test could catch, because no artifact has ever carried a combat
    # block for it to run against.
    combat = m.get("combat") or {}
    if combat:
        max_turn = (doc.get("meta") or {}).get("max_turn")
        by_turn = combat.get("kill_by_turn_rate") or {}
        out["combat"] = {
            "mean_kill_turn": combat.get("mean_kill_turn"),
            "median_kill_turn": combat.get("median_kill_turn"),
            "kill_by_turn_6_pct": _pct(by_turn.get("6")),
            "kill_by_turn_8_pct": _pct(by_turn.get("8")),
            # Named from the artifact rather than hardcoded: the producer's rate is
            # over GOLDFISH_MAX_TURN, and a key saying "by_turn_10" would quietly
            # lie the moment that constant moved.
            "max_turn": max_turn,
            "no_kill_by_max_turn_pct": _pct(combat.get("no_kill_by_max_turn_rate")),
            "kill_turn_histogram": combat.get("kill_turn_histogram"),
        }
    return out


def _binding_axes(slug):
    """The audit's under/over axes — what the measurement says binds. Never a score."""
    try:
        from manamap.pilot import deck_audit
        doc = deck_audit.analyze(slug)
    except Exception:                      # noqa: BLE001 — an optional panel, never a gate
        return None
    axes = doc.get("axes") or []
    arch = doc.get("archetype")
    if isinstance(arch, dict):              # detect_archetype returns its evidence too
        arch = arch.get("archetype")
    return {"archetype": arch,
            "under": [a["axis"] for a in axes if a.get("verdict") == "under"],
            "over": [a["axis"] for a in axes if a.get("verdict") == "over"],
            "stale": [k for k, v in (doc.get("freshness") or {}).items()
                      if isinstance(v, dict) and v.get("state") not in (None, "current")]}


def _engine_summary(engine, lines):
    """`engine.json` in one block. v2 (2026-11-22) keeps the authored words under
    `reading` and computes the rest; a v1 file carries them at the top level."""
    reading = engine.get("reading") if (engine.get("_meta") or {}).get("v") == 2 else engine
    reading = reading or {}
    return {"v": (engine.get("_meta") or {}).get("v", 1),
            "thesis": reading.get("thesis"),
            "critic": (reading.get("critic") or {}).get("verdict"),
            "reading_stale": bool(reading.get("stale")) if engine.get("_meta") else None,
            "lines": len(lines),
            "verified_lines": sum(1 for l in lines if l.get("verified_by")),
            "components": len(engine.get("components") or []) if engine.get("_meta") else None,
            "spof": [s["card"] for s in engine.get("spof") or []][:6] if engine.get("_meta") else None,
            "readers": (engine.get("_meta") or {}).get("readers")}


def _open_questions(base):
    out = []
    for name, key in (("engine.json", "engine"), ("diagnosis.json", "diagnosis")):
        doc = load_json(base / name) or {}
        if key == "engine" and (doc.get("_meta") or {}).get("v") == 2:
            doc = doc.get("reading") or {}
        for q in doc.get("open_questions") or []:
            out.append({"from": key, "question": q.get("question"),
                        "settled_by": q.get("settled_by")})
    for eid, note in sorted((load_json(base / "log_annotations.json") or {}).get("entries", {}).items()):
        for q in note.get("open_questions") or []:
            out.append({"from": f"log:{eid}", "question": q.get("question"),
                        "settled_by": q.get("settled_by")})
    return out


def _deck_branch_studies(slug):
    """The deck's studies as rows, from the one summariser every surface shares."""
    try:
        from manamap.pilot import deck_branch
        return deck_branch.studies_of(slug)
    except Exception:                                   # noqa: BLE001
        return []


def _branches(slug):
    """Open branches: their state, their study, what each would change.

    Composes; computes nothing of its own. `deck_branch.branch_state` is the one
    place that decides whether a branch is an experiment, an accepted proposal,
    or merged. No ownership (2026-11-22): a row says what the list would change,
    never where a card is or what it costs.

    This is what puts a PROPOSAL on a static page. The deck dossier and the
    workbench both read `info.json` and neither can run a command, so the state
    has to travel in the artifact — derived on write, so what a page shows is the
    state at the moment it was written rather than a stored claim.
    """
    try:
        from manamap.pilot import deck_branch
        rows = []
        for name in deck_branch.names(slug):
            try:
                rows.append(deck_branch.one(slug, name))
            except Exception:
                # A branch whose list will not parse is a fact worth showing,
                # not a reason the whole dossier fails to load.
                rows.append({"name": name, "unreadable": True})
        # NEWEST FIRST (2026-10-19): the live branch is the one opened last, and
        # alphabetical order put edgar's mean-v1 tenth of fourteen behind eleven
        # stale experiments. A row with no `opened` sorts last.
        rows.sort(key=lambda r: (r.get("opened") is None, r.get("opened") or "", r.get("name") or ""),
                  reverse=False)
        rows.sort(key=lambda r: r.get("opened") or "", reverse=True)
        return rows
    except Exception:
        return []


# ── The engine, said in one word ─────────────────────────────────────────
#
# A VERDICT, WHICH THIS REPO NORMALLY REFUSES TO PUBLISH. The obsolescence index
# is the standing lesson: it shipped a judgement ("Obsoleted By") over a measure
# and **36.5% of 22,753 pairs failed a purely mechanical check** — the retrieval
# half was fine, the judgement half was not. The rule that came out of it is that
# a measure ships and THE PILOT SETS THE LINE.
#
# The cover sheet needs a word anyway: the whole point of a cover sheet is that
# you absorb it in thirty seconds, and `0.4025 [0.3929, 0.4121]` is not a
# thirty-second fact. So the word ships under three conditions, all of which the
# obsolescence index lacked:
#
#   1. THE THRESHOLDS ARE A NAMED CONSTANT the pilot can move, right here.
#   2. THE MEASURE TRAVELS WITH THE WORD — `rate`, `n` and `by_turn` are in the
#      same block, so the reader never has to look it up and never has to guess
#      what "HEALTHY" was computed from.
#   3. ABSENT MEANS ABSENT. A deck with no diagnostic, or one whose engine block
#      says `available: false`, gets NO WORD and a stated reason. It does not get
#      WEAK — that would be a measurement of a deck nobody measured.
#
# The axis is "is the engine online by turn five", which is the one figure that
# is about the machine rather than about any single card. Turn five because it is
# where the diagnostic's own bottleneck analysis sits.
ENGINE_HEALTH_TURN = "5"
#: `(floor, word)` — highest floor that the rate clears wins. The pilot's line.
ENGINE_HEALTH_BANDS = (
    (0.60, "EXCEPTIONAL"),
    (0.40, "HEALTHY"),
    (0.20, "BRITTLE"),
    (0.00, "WEAK"),
)


def engine_health(vitals):
    """One word for the cover sheet, or None with a reason. Never a bare word."""
    block = (vitals or {}).get("engine") or {}
    if not vitals:
        return None
    if not block.get("available"):
        return {"word": None, "why": block.get("why")
                or "the engine was not modelled on this deck",
                "basis": "diagnostic.json"}
    row = (block.get("online_by_turn") or {}).get(ENGINE_HEALTH_TURN) or {}
    rate = row.get("rate")
    if rate is None:
        return {"word": None,
                "why": f"no engine-online rate at turn {ENGINE_HEALTH_TURN}",
                "basis": "diagnostic.json"}
    word = next(w for floor, w in ENGINE_HEALTH_BANDS if rate >= floor)
    return {"word": word, "rate": rate, "ci95": row.get("ci95"), "n": row.get("n"),
            "turn": int(ENGINE_HEALTH_TURN),
            "bands": [[f, w] for f, w in ENGINE_HEALTH_BANDS],
            "why": (f"the engine is online by turn {ENGINE_HEALTH_TURN} in "
                    f"{rate:.0%} of {row.get('n', 0):,} seeded games"),
            "basis": "diagnostic.json"}


#: How many included lines `info.json` carries. The full list is in
#: `combos.json`; the page fetches that when a reader wants all of them.
COMBOS_TOP = 5


def _combos_block(doc):
    """`summary` plus the top lines, or an absence with its reason.

    `combos.json`'s `included` is already ranked (bracket desc, popularity desc,
    id — `deck_combos._rank`), so the top five are its first five; re-sorting
    here would be a second statement of that order.
    """
    if not doc:
        return dm.absent("no combos.json — run `manamap pilot deck-combos <slug> --write`")
    keep = ("id", "cards", "produces", "infinite", "bracket", "popularity",
            "assumes_other_commander")
    return {"summary": doc.get("summary") or {},
            "source_timestamp": (doc.get("combo_data") or {}).get("source_timestamp"),
            "top": [{k: c.get(k) for k in keep}
                    for c in (doc.get("included") or [])[:COMBOS_TOP]]}


def _dti_block(slug):
    from manamap.pilot import dti
    from manamap.pilot.common import measured_sha
    return dti.info_block(dti.load(slug), measured_sha(slug))


# ── The handbook's stamps: which list each prose block was written for ──
#
# The deck page's Play-it chapter (2026-11-22) renders the mulligan, the
# procedures, the threat read and the log's lessons. Each of those files carries
# the sha of the list it was written against; this block compares every stamp
# to the list on disk ONCE, in Python, so the page draws a chip and never
# recomputes a freshness it could get wrong. A lesson that names a card the
# list no longer holds is marked here too — `versions.json`'s `out` lists say
# which cards ever left and at which version — because a tip about Swiftfoot
# Boots on a list without one coaches a card that is not there.

#: The prose artifacts, by the key the page reads them under. Each carries its
#: stamp as `decklist_sha256_prefix` (the agents' hand-off field) or, on an
#: older file, `decklist_sha256`; a file with neither is stamped for nothing.
HANDBOOK_FILES = (("prose", "manual_prose.json"),
                  ("procedures", "poh_procedures.json"),
                  ("tutors", "tutor_guide.json"))
STAMP_FIELDS = ("decklist_sha256_prefix", "decklist_sha256")

_TIP_GAME_RE = None


def _tip_games(text):
    """The log ids a tip cites, as the captain's-log charter writes them: `(009)`,
    `(004, 005)`. A bare three-digit figure outside parentheses is not a cite."""
    import re
    global _TIP_GAME_RE
    if _TIP_GAME_RE is None:
        _TIP_GAME_RE = re.compile(r"\((\d{3}(?:,\s*\d{3})*)\)")
    out = []
    for m in _TIP_GAME_RE.finditer(text or ""):
        for gid in m.group(1).split(","):
            gid = gid.strip()
            if gid not in out:
                out.append(gid)
    return out


def _names_gone(text, gone):
    """Which cards that LEFT the list a line names. `gone` maps a card name to the
    version it last left at. A legendary is matched on its full name or on the
    part before the comma, so "Mako" does not match and "Marauding Mako" does."""
    import re
    hits = []
    for name, left_at in gone.items():
        short = name.split(",")[0].strip()
        for probe in {name, short}:
            if len(probe) >= 5 and re.search(r"(?<![\w'])" + re.escape(probe) + r"(?![\w'])", text or ""):
                hits.append({"card": name, "left_at": left_at})
                break
    return sorted(hits, key=lambda h: h["card"])


def _stamp(written_for, current_sha, versions):
    """One prose block's stamp against the list on disk."""
    if not written_for:
        return {"written_for": None, "current": None, "version": None}
    version = next((v["version"] for v in versions
                    if any(s.startswith(written_for) for s in v.get("decklist_sha256s") or [])),
                   None)
    return {"written_for": written_for[:12],
            "current": bool(current_sha) and current_sha.startswith(written_for),
            "version": version}


def _lead(base):
    """THE DECK IN ONE SENTENCE (2026-11-22): the first sentence of the Deck
    Context's Summary, links flattened to card names. The workbench card leads
    with it, before any chip; a deck with no Context has none, never a stand-in."""
    import re
    from manamap.pilot import deck_context
    try:
        text = (base / deck_context.ARTIFACT).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return None
    summary = deck_context.authored(deck_context.sections(text).get("summary") or "")
    body = "\n".join(ln for ln in summary.splitlines() if not ln.startswith("## ")).strip()
    body = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", body)
    body = re.sub(r"[*_`]", "", body)
    para = next((p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()), "")
    m = re.match(r"(.+?[.!?])(\s|$)", para.replace("\n", " "))
    lead = (m.group(1) if m else para).strip()
    return lead[:240] or None


def _handbook(slug, base, vdoc):
    """Every authored prose block the page renders, stamped against the list."""
    current_sha = (load_json(base / "cards.json") or {}).get("decklist_sha256") or ""
    versions = vdoc.get("versions") or []
    current_version = vdoc.get("current_version")
    out = {"list_sha": current_sha[:12] or None, "list_version": current_version}
    for key, fname in HANDBOOK_FILES:
        doc = load_json(base / fname)
        written = next((doc.get(f) for f in STAMP_FIELDS if doc and doc.get(f)), None)
        out[key] = _stamp(written, current_sha, versions) if doc else None

    picard = load_json(base / "captains_log.json")
    if not picard:
        out["read"] = None
        return out
    meta = picard.get("read_meta") or {}
    read = picard.get("read") or {}
    stamp = _stamp(meta.get("as_of_sha"), current_sha, versions)
    # WHICH GAMES ARE ON THIS LIST, against the list on disk rather than the
    # list the read was merged on: the join `versions.report` already made.
    on_list = set()
    for v in versions:
        if v["version"] == current_version:
            on_list.update(v.get("log_ids") or [])
    cited_games = [g["id"] for g in meta.get("games_considered") or []]
    # The cards that ever left, each with the LAST version it left at; a card
    # that came back is not gone.
    in_list = set()
    for c in (load_json(base / "cards.json") or {}).get("cards") or []:
        in_list.add(c.get("name"))
        in_list.add(str(c.get("name") or "").split(" // ")[0])
    gone = {}
    for v in versions:
        for name in v.get("out") or []:
            if name not in in_list:
                gone[name] = v["version"]
            else:
                gone.pop(name, None)
    tips = []
    for text in read.get("mindful_of") or []:
        games = _tip_games(text)
        tips.append({"games": games,
                     "on_current_list": any(g in on_list for g in games),
                     "names_gone": _names_gone(text, gone)})
    out["read"] = {**stamp,
                   "games_on_this_list": sum(1 for g in cited_games if g in on_list),
                   "games_older": sum(1 for g in cited_games if g not in on_list),
                   "tips": tips}
    return out


def _refresher(slug, log, vdoc):
    from manamap.pilot import refresher
    try:
        return refresher.compute(slug, log=log, versions=vdoc.get("versions"))
    except (FileNotFoundError, KeyError) as exc:
        return {"absent": f"not computed ({type(exc).__name__})"}


def compose(slug, verify=False, ladder=True, today=None):
    """The workbench view. `verify` RUNS THE GATES, and costs about two seconds.

    `deck_status.status(validate=True)` imports and executes all fourteen
    validator modules in-process, and `validate_diagnosis` alone is ~1s because
    it re-derives the audit. That is the right thing for `deck-status`, whose
    JOB is to say whether the artifacts hold up, and the wrong thing for the
    command the pilot runs to remember where a deck stands — measured at 7.8s
    end to end, of which ~2.3s was gates nobody asked for.

    OFF MEANS UNKNOWN, NEVER CLEAN. With `verify=False` the `invalid` key is
    None rather than `[]`, because a reader cannot tell "nothing failed" from
    "nothing was checked" and this repo has paid for that confusion elsewhere
    (`absent means ABSENT, never zero`). Every consumer must handle None.
    """
    from manamap.pilot import formats
    from manamap.pilot.card_search import deck_identity

    base = deck_dir(slug)
    facts = facts_mod.analyze(slug)
    counts = facts.get("counts") or {}
    # WHICH FORMAT, through the one resolver. Everything format-shaped below —
    # the goldfish block, the header, the `format` key, NEXT — reads this.
    spec = formats.for_deck(slug)
    # The identity the DOCUMENT licenses (`card_search.deck_identity`): the
    # commanders' identity where the format has one, the union of the main
    # cards' identities where it does not — and never WUBRG by default. Measured
    # equal to the old per-card-colours union on all fourteen Commander decks
    # before the switch (2026-10-09), so the tracked info.json did not move.
    identity = sorted(deck_identity(load_deck_cards(slug)), key="WUBRG".index)
    rows = status_mod.status(slug, validate=verify)
    vdoc = versions_mod.report(slug)
    log = read_log(slug)
    done = annotations(slug)
    rx = prescriptions_of(slug)
    brief = load_json(base / "brief.json") or {}
    branches = _branches(slug)
    vitals = load_json(base / "diagnostic.json") or {}
    bracket = load_json(base / "bracket_report.json") or {}
    combos = load_json(base / "combos.json")
    engine = load_json(base / "engine.json") or {}
    diag = load_json(base / "diagnosis.json") or {}

    # THE MODEL. One composed structure both surfaces read; no renderer touches a
    # raw artifact. Built beside the legacy roll-ups until every panel is
    # converted, so the page never renders half-shaped.
    model = {"goldfish": _goldfish_block(base, spec)}

    cur = next((v for v in vdoc["versions"] if v["version"] == vdoc["current_version"]), None)
    record = {"games": len(log),
              "win": sum(1 for e in log if e.get("result") == "win"),
              "loss": sum(1 for e in log if e.get("result") == "loss"),
              "draw": sum(1 for e in log if e.get("result") == "draw"),
              "last_played": max((e["at"][:10] for e in log), default=None),
              # DATE FIRST BOOKED — the cover sheet's one biographical fact, and
              # it is not derivable from anything else: a deck's directory is
              # created when the BUILD starts, not when it first hit a table.
              "first_played": min((e["at"][:10] for e in log), default=None),
              "undebriefed": [e["id"] for e in log if e["id"] not in done]}
    # HOW EACH GAME ENDED, folded in by id — authored, see `deck_notes.CAUSES`.
    # Counted HERE rather than in the browser so the per-game rows and the
    # roll-up beneath them cannot disagree about the vocabulary they count.
    _causes = causes(slug)
    record["causes"] = {e["id"]: _causes[e["id"]]["cause"]
                        for e in log if e["id"] in _causes}
    record["cause_counts"] = {
        c: sum(1 for v in record["causes"].values() if v == c)
        for c in sorted(set(record["causes"].values()))}
    # THE SURVEY (2026-10-18) — the pilot's own 1-5 scores, summarised per key with
    # n, min and max beside the mean; keys nobody scored are absent, never zero.
    # AUTHORED: a figure here is what the pilot said, not a measurement.
    record["feel"] = feel_summary(log)
    record["feel_n"] = sum(1 for e in log if e.get("feel"))
    # THE MARKS (2026-10-21) — the pilot's per-game COUNTS (when the commanders
    # landed, when the first wheel fired and onto what, what the kept seven held),
    # summarised with n, min, max and `never` beside each mean. AUTHORED, the
    # instrument he trusts where the goldfish is blind; absent keys are absent.
    _marks = marks(slug)
    record["marks"] = marks_summary(log, _marks)
    record["marks_n"] = sum(1 for e in log if e["id"] in _marks)
    record["marked"] = {e["id"]: _marks[e["id"]]["marks"] for e in log if e["id"] in _marks}
    lines = engine.get("lines") or []
    # A GATE ROW IS NOT A STAGE, and its `stage` is the literal "—". A stage the
    # deck's format cannot have reads `n/a` (`deck_status.applies`) and is not
    # a stage for THIS deck either: not in the denominator, never a todo.
    stage_rows = [r for r in rows if r["stage"] != "—" and r["state"] != "n/a"]

    def _name(r):
        return r["stage"] if r["stage"] != "—" else r["artifact"]

    life = deck_lifecycle(slug)
    # `format` ONLY WHEN IT IS NOT THE DEFAULT (`formats.format_key`): the
    # fourteen tracked Commander info.json files carry no key, and writing
    # "commander" into them would move every one of them for nothing.
    format_key = formats.format_key(spec)
    info = {
        "slug": slug,
        **({"format": format_key} if format_key else {}),
        "commander": facts.get("commander"),
        "lifecycle": ({"status": life[0], "headline": life[1], "body": life[2]}
                      if life else None),
        # WHICH ENVIRONMENT (PRD §3). Derived, and composed here rather than in
        # the browser: `workbench.js` computed `living.filter(e => !e.locked)`
        # and called the result "on the bench", which made the ladder a fact the
        # frontend invented. `promote.stage` is the one predicate — SLEEVED is
        # the paper lock, BENCH is the default, and only `dev` is ever stored.
        "stage": promote_mod.stage(slug),
        # THE GATE COUNT, so the rack can say how close a deck is without
        # re-deriving it. `promote --show` already computes this and nothing
        # rendered it: zur has been two requirements from the table for days and
        # the one screen whose job is "what should I work on" never said so.
        #
        # Computed from `promote.gate` rows, never counted in JavaScript — the
        # frontend inventing a second definition of "ready" is the mistake
        # `stage` above was added to undo, and doing it again one field later
        # would be worse for having known.
        # `ladder=False` skips it: on a bench deck `promote.gate` measures, and
        # it took 88 of compose's 89 seconds on emiel-blink (2026-10-07). The
        # Deck Context renders from compose and never reads the ladder.
        "gates": _gates(slug, promote_mod) if ladder else None,
        "colour_identity": identity,
        "size": counts.get("copies"), "lands": counts.get("land_copies"),
        "version": {"current": vdoc["current_version"], "of": len(vdoc["versions"]),
                    "date": cur["first_date"] if cur else None,
                    "tags": cur["tags"] if cur else [],
                    "uncommitted": vdoc["current_version"] is None and bool(vdoc["versions"])},
        # STAGES ONLY IN THE DENOMINATOR. `deck_status.status()` returns two
        # kinds of row: the lifecycle STAGES, and GATE rows for artifacts that
        # have a validator but no step in building a deck. `deck_status` itself
        # excludes the gates from its count — "counting them would make 13/15
        # become 13/17 and a deck look less finished for having MORE evidence,
        # which is backwards" (deck_status.py:483-485) — and this counted all of
        # them, so the two commands printed different fractions for one deck and
        # decks were being compared against different totals (14/20, 14/19,
        # 14/17, 8/16).
        #
        # It went unnoticed while the gate set was stable and bit the moment one
        # was added: registering `deck_versions.json` in `VALIDATED` moved every
        # deck's denominator by one with no new stage in sight.
        #
        # `_name(r)` for the same reason: a gate row's `stage` is the literal
        # "—", so `invalid` read `["—"]` on seven decks and `next` printed
        # "1 artifact(s) fail their own gate (—)", naming nothing. The fleet
        # view already had this fix (deck_status.py:386) and this did not.
        "status": {"complete": sum(1 for r in stage_rows if r["state"] == "present"),
                   "of": len(stage_rows),
                   "stale": [_name(r) for r in rows if r["state"] == "STALE"],
                   # MEASURED UNDER AN OLDER SIMULATOR (2026-10-21): a state the
                   # page shows, never a reason the dossier rebuilt anything.
                   "older_model": [_name(r) for r in rows if r.get("older_model")],
                   # None, not [] — see `compose`'s docstring.
                   "invalid": ([_name(r) for r in rows if r["state"] == "INVALID"]
                               if verify else None),
                   "verified": verify,
                   "missing": [r["stage"] for r in stage_rows
                               if r["state"] == "missing"],
                   # WHAT EACH ABSENT STAGE IS, AND HOW TO GET IT — carried from
                   # `deck_status.STAGES`, which is the one machine-readable
                   # statement of the lifecycle. The dossier made an absent
                   # section VANISH, so a freshly-built deck rendered as a thin
                   # one and said nothing about the difference; the fix is not a
                   # lookup table in JavaScript, which would be this sequence
                   # written down twice.
                   "todo": [{"stage": r["stage"], "what": r["what"], "how": r["how"]}
                            for r in stage_rows if r["state"] == "missing"]},
        # THE BRIEF IS WHAT THE DECK IS TRYING TO BE, and it was a staged,
        # tracked artifact with nowhere to read it: `deck_status` reports it,
        # `build_deck` consumes it, and neither `info.json` nor the dossier had
        # ever surfaced one. A deck whose brief and whose 99 disagree is the
        # normal state DURING a refactor, and the page could not show the
        # difference. Free-text fields are carried verbatim — this composes and
        # computes nothing, same as every other key here.
        "brief": ({"playstyle": brief.get("playstyle"),
                   "commander_rationale": brief.get("commander_rationale"),
                   "mana": brief.get("mana"),
                   "design_rules": brief.get("design_rules") or [],
                   "win_conditions": brief.get("win_conditions"),
                   "targets": brief.get("targets") or {},
                   "notes": brief.get("notes"),
                   "must_include": brief.get("must_include") or [],
                   "must_exclude": brief.get("must_exclude") or []}
                  if brief else None),
        # CANDIDATE LISTS the pilot cannot yet sleeve. A branch is not a stage
        # and deliberately not in `deck_status.STAGES`: adding one would change
        # the denominator for every deck at once and mark twelve newly
        # incomplete for something optional — the same argument that keeps `sim`
        # a todo rather than a stage.
        "branches": branches,
        # THE STUDIES (2026-11-21): every decided question about this deck, newest
        # first — the call, who decided, the pilot's words. The page leads with the
        # latest one; the goldfish's read of a branch follows it, never the reverse.
        "studies": _deck_branch_studies(slug),
        # THE HANDBOOK'S STAMPS (2026-11-22): which list the mulligan, the
        # procedures, the tutor guide and the captain's-log read were written
        # for, and which of the read's lessons name a card that has since left.
        "handbook": _handbook(slug, base, vdoc),
        # THE DECK IN ONE SENTENCE, from the Context's Summary (the workbench card's lead).
        "lead": _lead(base),
        # THE GATE AND THE OUTCOME, for the fleet row (2026-12-14).
        "kpis": _kpis(slug),
        # THE VITALS. Composed like everything else here; `diagnose --write` owns
        # the figures. It is not a lifecycle stage for the same reason `sim` is
        # not — optional, and adding one would mark twelve decks newly incomplete.
        # `vitals`, NOT `diag` — that name was already the DIAGNOSIS, and
        # `diagnosis.json` and `diagnostic.json` are one letter apart. The
        # second assignment silently won and the dossier rendered "not
        # measured" over a file full of data.
        "diagnostic": ({"harness": vitals.get("harness"),
                        "engine": vitals.get("engine"),
                        "stall": vitals.get("stall"),
                        "mana": vitals.get("mana"),
                        "decklist_sha256": vitals.get("decklist_sha256")}
                       if vitals else None),
        "bracket": {"floor": bracket.get("floor"), "floor_name": bracket.get("floor_name"),
                    "target": bracket.get("target"),
                    "within_target": bracket.get("within_target")} if bracket else None,
        # DECKCHECK'S THREAT INDEX, dated external evidence (2026-10-17): the latest
        # reading, whether it describes this list, and the derived blocks — from
        # the file alone. No clock here: the age line is the READ path's.
        "deckcheck": _dti_block(slug),
        # THE KNOWN LINES, composed from `deck-combos --write`: the summary and
        # the top five included lines. An absent report is a stated absence
        # with its reason, not a null the page would read as "no combos".
        "combos": _combos_block(combos),
        # WHETHER THIS DECK EXISTS IN PAPER, as the pilot asserted it.
        #
        # The AUTHORED half only — version, when, and the note. `paper_state`'s
        # drift needs a git walk, and `info.json` is committed and omits
        # everything git-derived because the commit that changes `decklist.txt`
        # gets its sha after anything written alongside it. `paper()` is a plain
        # file read of `deck_versions.json`, so this side of the split is free
        # and CI can compute it.
        #
        # `_next` needs it for one reason: an UNLOCKED deck is not a dead deck,
        # it is an UNKNOWN one, and telling the pilot to go and play something
        # that may never have been sleeved is a quieter version of the defect
        # that had this command recommending a deck whose cards were in another
        # deck's sleeves.
        "paper": versions_mod.paper(slug),
        "record": record,
        # NEW SINCE YOU LAST PLAYED IT (2026-12-09, Epic 10): the last logged game's list
        # against today's, in copies, and the combo lines the new cards opened.
        # Content-only, so it reads the same before and after a commit; see `refresher`.
        "refresher": _refresher(slug, log, vdoc),
        # THE COMPOSED MODEL — see `deck_model`. Both the dossier and the
        # handbook read this; neither reads a raw artifact. `goldfish` below is
        # the legacy roll-up and is deleted when the last panel converts.
        "model": model,
        "goldfish": _goldfish(base),
        # A VERDICT, travelling with its measure and its bands — see
        # `engine_health`. Absent, never WEAK, when nothing was measured.
        "engine_health": engine_health(vitals),
        "engine": _engine_summary(engine, lines) if engine else None,
        "diagnosis": {"verdict": diag.get("verdict"),
                      "skeptic": (diag.get("skeptic") or {}).get("verdict"),
                      "stale": diag.get("as_of_decklist_sha256") not in
                      (None, (load_json(base / "cards.json") or {}).get("decklist_sha256"))}
        if diag else None,
        "audit": _binding_axes(slug),
        "prescriptions": {"count": len(rx),
                          "answered": sum(1 for p in rx if "add_candidates" in p),
                          "latest": ({"id": rx[-1]["id"], "prompt": rx[-1]["prompt"],
                                      "adds": len(rx[-1].get("add_candidates") or []),
                                      "cuts": len(rx[-1].get("cut_candidates") or []),
                                      "skeptic": (rx[-1].get("skeptic") or {}).get("verdict")}
                                     if rx else None)},
        "open_questions": _open_questions(base),
        "simulation": _simulation(slug, vdoc),
        "experiments": _experiments(slug),
        "decisions": _decisions(slug),
    }
    info["next"] = _next(info, today=today)
    return info


def _current_sha(slug):
    return ((load_json(deck_dir(slug) / "cards.json") or {}).get("decklist_sha256"))


def _simulation(slug, vdoc=None):
    """The latest run, and WHETHER IT MEASURED THIS LIST.

    A run record stamps every seat's decklist sha, so a measurement made against
    a list the deck no longer holds is mechanically detectable — and nothing was
    detecting it. Edgar shipped a 0.25 win rate on the workbench for a deck that
    had been checked in and re-baselined under it. A stale figure presented as
    current is worse than an absent one: the reader has no way to know, and the
    number is exactly as precise-looking as a true one.
    """
    runs = sim_runs(slug)
    if not runs:
        return None
    r = runs[-1]
    me = (r.get("analysis") or {}).get("seats", {}).get(slug, {})
    tok = me.get("tokens") or {}
    ran_on = next((s.get("decklist_sha256") for s in r.get("seats", [])
                   if s.get("slug") == slug), None)
    cur = _current_sha(slug)
    # THE VERSION, SAID OUT LOUD BESIDE THE FIGURE. `stale` was a boolean and
    # the sha a hex string nobody could place; "measured on V3, deck is V5" is
    # what a reader can act on. Absent when the deck has no git history or the
    # run's sha matches no committed version (a working-copy run), never "V0".
    by_sha = {s: v["version"] for v in (vdoc or {}).get("versions") or []
              for s in v.get("decklist_sha256s") or []}
    on_current = sum(1 for x in runs
                     if status_mod.sim_run_describes(x, slug, cur)) if cur else None
    return {"runs": len(runs), "latest": r["run_id"], "at": r.get("at"),
            "stale": bool(ran_on and cur and ran_on != cur),
            "ran_on_decklist_sha256": ran_on,
            "ran_on_version": by_sha.get(ran_on),
            "current_version": (vdoc or {}).get("current_version"),
            "runs_on_current_list": on_current,
            "games": r.get("games_completed"),
            # WINS AND DECIDED, CARRIED RATHER THAN RECONSTRUCTED. `win_rate` is
            # over DECIDED games and `games` is the TOTAL — heliod's last run was
            # 20 wins in 100 decided out of 120 played, because 21 clocked out and
            # a clock-out has no winner. `round(win_rate * games)` therefore gives
            # 24, a count belonging to neither denominator.
            #
            # `sven.tools` did exactly that, and every comparison it printed used
            # inflated counts until the engine critic caught it. A consumer that
            # has to rebuild a numerator from a rate will eventually rebuild it
            # from the wrong one, so both travel with the rate.
            "wins": (r.get("summary") or {}).get("wins", {}).get(slug),
            "decided": (r.get("summary") or {}).get("decided"),
            "vs": [s["slug"] for s in r.get("seats", [])[1:]],
            "win_rate": me.get("win_rate"), "win_rate_ci95": me.get("win_rate_ci95"),
            # A WIN RATE NEVER TRAVELS WITHOUT THE PILOTING READING. Forge's AI
            # is documented as untrained and measured here at 0.67 land drops per
            # own turn — so the number is only readable beside whether OUR seat
            # was handled like the rest of the table. Every surface that shows one
            # shows this.
            "piloting": _piloting(r),
            # AND WHETHER THE ENGINE WAS EVER CAST — the other half of the same
            # caveat, and the one that made sharknado's 0.132 a floor.
            "engine_casts": _engine_casts(r, slug),
            "eliminated_by": me.get("eliminated_by"),
            "mean_round": (r.get("summary") or {}).get("mean_round"),
            "token_damage_share": (tok.get("token_damage_share") or {}).get("mean"),
            "tokens_observed": (tok.get("tokens_observed") or {}).get("mean")}


def _stale_words(sm):
    """"measured on V3; deck is V5" when both versions resolve; the older
    wording when either is unknown, so a deck outside git still gets a warning."""
    ran, cur = sm.get("ran_on_version"), sm.get("current_version")
    if ran is not None and cur is not None:
        return f"  ** STALE — measured on V{ran}; deck is V{cur} **"
    return "  ** STALE — measured on a list this deck no longer holds **"


def _decisions(slug):
    """The ledger, composed: how many decisions, which merges await an outcome,
    and the latest few with predicted beside realised. None when there is no
    ledger — absent, not empty."""
    from manamap.pilot import decisions
    entries = decisions.read(slug)
    if not entries:
        return None
    outcomes = {e["of"]: e for e in entries if e.get("kind") == "outcome"}
    latest = []
    for e in [x for x in entries if x.get("kind") in ("propose", "merge", "reject", "withdraw")][-5:]:
        fp = ((e.get("prediction") or {}).get("forge") or {})
        oc = outcomes.get(e["id"]) if e.get("kind") == "merge" else None
        latest.append({"id": e["id"], "at": e.get("at"), "kind": e["kind"], "branch": e.get("branch"),
                       "as_version": e.get("as_version"),
                       "predicted": ({"endpoint": (e.get("prediction") or {}).get("endpoint"),
                                      "grade": (e.get("prediction") or {}).get("grade"),
                                      "forge_delta": fp.get("delta"), "forge_ci95": fp.get("ci95"),
                                      "pod": fp.get("pod")} if e.get("prediction") else None),
                       "realised": ((oc.get("realised") or {}) | {"inside_prediction": oc.get("inside_prediction")}
                                    if oc else None)})
    return {"count": len(entries), "awaiting_outcome": decisions.awaiting(slug),
            "latest": latest}


def _engine_casts(rec, slug):
    """Did the AI ever cast the deck's engine? Derived, never stored; None on a
    record made before the block existed (not measured, not zero)."""
    try:
        from manamap.sim import engine_casts as ec
        from manamap.sim.forge import split_seat
        base, branch = split_seat(slug)
        names = ec.nonland_names(load_deck_cards(base, branch))
        q = ec.from_record(rec, names, ec.engine_set(base, branch))
        if not q:
            return None
        return {"covered": q["covered"],
                "never_cast": [r["card"] for r in q["never_cast"]][:8],
                "reading": q["reading"]}
    except Exception:
        return None


def _piloting(rec):
    """Was the AI playing this deck, or holding it? Derived, never stored."""
    try:
        from manamap.sim import pilot_quality
        q = pilot_quality.from_record(rec)
        if not q:
            return None
        return {"comparable": q["comparable"],
                "lands_ratio": q[pilot_quality.LANDS]["ratio"],
                "casts_ratio": q[pilot_quality.CASTS]["ratio"],
                "reading": q["reading"]}
    except Exception:
        return None


def _experiments(slug):
    docs = experiments_of(slug)
    if not docs:
        return None
    d = docs[-1]
    w = d["delta"]["win_rate"]
    power = d["delta"].get("power") or {}
    # An A/B is stale when NEITHER arm is the list the deck now holds — it
    # compared two lists, and if the deck has moved past both, the delta is a
    # fact about history rather than about this deck.
    cur = _current_sha(slug)
    arms = {d["arms"]["a"]["decklist_sha256"], d["arms"]["b"]["decklist_sha256"]}
    stale = bool(cur and cur not in arms)
    # `overlap` is gone rather than deprecated. It named the overlap fallacy —
    # two marginal intervals overlapping says nothing about their difference —
    # and leaving the key in the artifact re-invites the error it was removed
    # for. What replaces it is the interval on the DIFFERENCE, and the effect
    # size this experiment could have detected at all.
    return {"count": len(docs), "latest": {
        "question": d["question"], "at": d["at"], "stale": stale,
        "games_per_arm": d["games_per_arm"], "win_a": w["a"], "win_b": w["b"],
        "win_diff_ci95": w.get("ci95_diff"),
        "differs": w.get("excludes_zero"),
        "minimum_detectable_difference": power.get("minimum_detectable_difference"),
        "reading": d["delta"]["reading"]}}


def _kpis(slug):
    """THE FLEET ROW'S TWO FIGURES (2026-12-14, MEAS-1/2): the deck's declared gate and
    the outcome it sets up, each with its interval, from the goldfish page's own read
    (`experiments.dashboard`). None for a deck that declares no profile. A figure the
    reading lacks is absent with its reason, never 0; `stale_model` / `stale_list` say
    when the reading is older than the model or the list."""
    from manamap.pilot import experiments

    try:
        d = experiments.dashboard(slug)
    except Exception:                       # noqa: BLE001 — a page row, never a crash
        return None
    kpis = (d or {}).get("kpis") or []
    gate = next((k for k in kpis if k.get("tier") == "primary"), None)
    if not gate:
        return None
    win_row = (gate.get("sets_up") or {}).get("win")
    outcome = next((k for k in kpis if k.get("tier") == "secondary" and k.get("row") == win_row), None) \
        or next((k for k in kpis if k.get("tier") == "secondary"), None)

    def cell(k):
        if not k:
            return None
        out = {key: k.get(key) for key in ("name", "row", "turn", "better_is", "unit")}
        if k.get("rate") is None:
            out["absent"] = k.get("absent") or "not in the reading"
        else:
            out.update(rate=k["rate"], ci95=k.get("ci95"), n=k.get("n"))
        return out

    reading = d.get("reading") or {}
    return {"gate": cell(gate), "outcome": cell(outcome),
            "stale_model": bool(reading.get("stale_model")),
            "stale_list": bool(reading.get("stale_list"))}


def _gates(slug, promote_mod):
    """`{to, met, of, blocking}` for the next rung, or None at the top.

    Never raises: a deck mid-edit must not empty the rack, and a missing gate
    count reads as "not computed" rather than as "zero met" — absent means
    absent, which is this bench's oldest rule about a figure nobody measured.
    """
    order = list(promote_mod.LADDER)
    try:
        here = promote_mod.stage(slug)
        if here is None or here == order[-1]:
            return None
        rows = promote_mod.gate(slug, order[order.index(here) + 1])
        stuck = promote_mod.blockers(rows)
        return {"to": order[order.index(here) + 1],
                "met": len(rows) - len(stuck), "of": len(rows),
                "blocking": [r["label"] for r in stuck]}
    except Exception:                              # noqa: BLE001 - never block a page
        return None


def _next(info, today=None):
    """`today` is handed in by the READ paths only (print, --json) and never by
    `--write`: a committed info.json must not depend on the day it was written."""
    """Each suggestion is derived from a condition true right now and names the
    command. No judgment about the deck lives here."""
    nxt = []
    slug = info["slug"]
    # A deck that has been pulled apart cannot be shuffled, so every suggestion
    # that ends in "play it" or "measure it before you play it" is an
    # instruction the pilot cannot follow. Say the status instead, and say what
    # is being withheld — a silently shorter list reads as "nothing to do here",
    # which is a different claim. What survives is everything that still works
    # on a published record: a failing gate, a stale artifact, an open rules
    # question. `superseded` is NOT in this set — that list is still sleeved.
    closed = (info["lifecycle"] or {}).get("status") in UNPLAYABLE_STATUSES
    if closed:
        nxt.append(f"{info['lifecycle']['headline'].lower()} — the play/measure loop is "
                   f"closed for this deck ({info['lifecycle']['status']}); its artifacts "
                   f"stay as published. Suggestions to log a game, simulate or run an "
                   f"experiment are withheld")
    if info["status"]["invalid"]:
        nxt.append(f"{len(info['status']['invalid'])} artifact(s) fail their own gate "
                   f"({', '.join(info['status']['invalid'])}) — `deck-status {slug}` names them; "
                   f"fix before anything else reads them")
    if info["status"]["stale"]:
        nxt.append(f"stale: {', '.join(info['status']['stale'])} — regenerate against the "
                   f"current list (`/publish-deck` sequences it)")
    if info["status"].get("older_model"):
        nxt.append(f"measured under an older simulator: "
                   f"{', '.join(info['status']['older_model'])} — the figures were right "
                   f"when taken; `manamap pilot regen --slug {slug}` re-reads them when "
                   f"you want, never on its own")
    if info["version"]["uncommitted"]:
        nxt.append("decklist.txt differs from every committed version — commit it so the "
                   "log can stamp games against a version (`deck-version` will then show it)")
    # Three states, not two. LOCKED means the pilot said this exact list is
    # sleeved; a dead `status` means it demonstrably is not; and ABSENT means
    # nobody has said either way — which is most decks, and is the state every
    # build plan sits in. Only the first earns "go and play it".
    # A TEACHING DECK IS ASKED NOTHING (2026-11-03): it is sleeved AND edited in place,
    # and a paper lock would send every tweak through a branch.
    unknown = not closed and not info.get("paper") and _common_purpose(slug) != "teaching"
    if unknown:
        nxt.append(f"not marked as built in paper — if it is sleeved, "
                   f"`deck-version {slug} paper --note \"…\"` locks the list you hold "
                   f"(then drift is computed on every swap); if it is not, it is a build "
                   f"plan and the play suggestions below do not apply yet")
    # A COPY ON ANOTHER SITE (Moxfield, DeckCheck) BEHIND THE SLEEVED LIST —
    # files only, so info.json stays network-free: links.json's stamp against
    # the paper lock, or the working version when unlocked (2026-10-17).
    if not closed:
        from manamap.pilot import deck_link, dti
        nxt.extend(deck_link.drift_lines(slug, paper=info.get("paper"),
                                         current_version=info["version"]["current"]))
        # The DTI on file describes an older list (files), or is old (clock,
        # read path only).
        nxt.extend(dti.next_lines(info.get("deckcheck"), slug, today=today))
    if info["record"]["games"] == 0 and not closed:
        nxt.append(f"nothing in the captain's log — play it, then "
                   f"`deck-notes {slug} add \"…\" --result win|loss --opponents N`")
    elif info["record"]["undebriefed"]:
        ids = info["record"]["undebriefed"]
        nxt.append(f"{len(ids)} logged game(s) not yet debriefed ({', '.join(ids)}) — `/debrief {slug}`")
    from manamap.pilot import deck_branch

    # A PROPOSED BRANCH IS A DIFFERENT SENTENCE FROM AN OPEN ONE. The state does
    # the talking; `deck_branch.branch_state` is the only thing that decides it,
    # and since 2026-11-22 none of it is about where the cards are.
    for b in (info.get("branches") or []):
        prop = b.get("proposal") or {}
        as_v = prop.get("as_version")
        # A MERGED BRANCH HAS NOTHING LEFT TO DO.
        if b.get("merged") or str(b.get("state") or "").upper().startswith("MERGED"):
            continue
        # AN EXPERIMENT YOU SLEEVED PAST IS A RECORD, NOT A NEXT ACTION.
        #
        # `branch_state` already calls an unproposed branch "OPEN — no proposal,
        # this is an experiment, not a decision", and this loop ignored that and
        # printed a shopping list for every one: ur-dragon's NEXT carried SEVEN
        # and zur-enchantress's EIGHT, on decks the pilot considers finished.
        #
        # THE SIGNAL IS THE PAPER LOCK, NOT RECENCY. Suppressing every unproposed
        # branch behind the lock was the first version and it was too blunt — it
        # hid goblin-storm@zada-v1, the one branch under active work, because a
        # branch is not proposed until the pilot decides to BUY it and that comes
        # after the measuring. Recency alone decays: today's live branch is next
        # week's stale one.
        #
        # If you have SLEEVED THE DECK SINCE you last touched the branch, you
        # moved on from it — that is a decision the pilot already made with their
        # hands. Measured across the fleet: exactly two branches survive this,
        # zada-v1 (live) and sharknado@basic-island-v1 (merged, skipped above).
        # A deck with no paper lock is not sleeved and its branches ARE the work.
        _paper = info.get("paper") or {}
        _built = str(_paper.get("built_at") or "")
        # THE INFO ENTRY CARRIES NO `staged` LIST — the first version read
        # `b.get("staged")`, got an empty default every time, and suppressed
        # EVERY branch including the live one. The timestamps live on the
        # branch's own meta.
        _meta = deck_branch.meta(slug, b["name"]) or {}
        _last = max((r.get("at") or "" for r in (_meta.get("staged") or [])), default="")
        # A CLOSED DECK HAS NO NEXT ACTION AT ALL, branches included. A deck
        # that is broken down, retired or archived has no paper lock either, so
        # the sleeved-past test above cannot fire on it — zur-enchantress said
        # "the play/measure loop is closed for this deck" and then listed eight
        # branches to go shopping for.
        if closed and not (b.get("proposal") or {}).get("as_version"):
            continue
        if (_built and not (b.get("proposal") or {}).get("as_version")
                and not (_last and _last[:10] > _built[:10])):
            continue
        # MEASURE TWICE: a committed branch whose adds have no PLAYED proof under the
        # current harness is told to prove them BEFORE `simulate`, which will refuse.
        if _meta.get("commits") and not (b.get("proposal") or {}).get("as_version"):
            try:
                from manamap.sim import cast_check as _cc
                _cp = _cc.status(slug, b["name"], _cc.current_harness(slug, b["name"]))
                if _cp["unproven"] or _cp["held"] or _cp["late"]:
                    bits = [f"{len(_cp['unproven'])} unproven" if _cp["unproven"] else "",
                            f"{len(_cp['held'])} HELD" if _cp["held"] else "",
                            f"{len(_cp['late'])} cast-late" if _cp["late"] else ""]
                    nxt.append(f"branch `{b['name']}`: {', '.join(x for x in bits if x)} add(s) under the current harness — "
                               f"`manamap pilot forge-cast-check {slug} --branch {b['name']} --adds --write` "
                               f"— the Forge probe for cards the goldfish cannot see")
            # `forge_jar()` EXITS when Forge is not installed, and SystemExit is not an
            # Exception — so "no Forge, no gate" crashed deck-info on CI and on any fresh
            # clone (2026-10-03).
            except (Exception, SystemExit):            # noqa: BLE001 - no Forge, no gate
                pass
        if b.get("unreadable"):
            nxt.append(f"branch `{b['name']}` will not parse — fix "
                       f"data/decks/{slug}/branches/{b['name']}/decklist.txt")
        elif b.get("state") == deck_branch.PROPOSED:
            nxt.append(f"`{b['name']}` is PROPOSED as {as_v} — when the list is in the "
                       f"sleeves, `manamap pilot deck-branch {slug} merge {b['name']} --write`")
        elif b.get("state") == deck_branch.PROPOSED_STALE:
            nxt.append(f"`{b['name']}` was proposed as {as_v} and the list has "
                       f"changed since — recompute its study's facts (`study {slug} facts <NNN> "
                       f"--write --force`), read them, and propose again with `--study`, "
                       f"or `deck-branch {slug} withdraw {b['name']}`")
        elif b.get("state") == deck_branch.PROPOSED_OUTRUN:
            nxt.append(f"`{b['name']}` was proposed as {as_v} against "
                       f"V{prop.get('base_version')} and the deck has moved on — "
                       f"{as_v} may be taken; re-measure and propose again")
        # A BRANCH WITH NO STUDY HAS NOT BEEN DECIDED ABOUT (2026-11-21): the goldfish
        # may have read it, but nobody has asked the question in the pilot's words.
        if (not b.get("study") and not (b.get("proposal") or {}).get("as_version")
                and str(b.get("state") or "").upper().startswith("OPEN")):
            nxt.append(f"branch `{b['name']}` has no study — `manamap pilot study {slug} new "
                       f"\"<question>\" --branch {b['name']}`, then add the agents' answers, call, install")
        # A STUDIED, UNPROPOSED, LIVE BRANCH IS STILL WORK (2026-11-28). gishath@chimil-v1
        # was staged on an approved study and printed nothing at all: no line covered a
        # branch past its study and short of a proposal, so the work in flight vanished.
        elif (b.get("study") and not (b.get("proposal") or {}).get("as_version")
                and str(b.get("state") or "").upper().startswith("OPEN")):
            nxt.append(f"branch `{b['name']}` is open (latest study {b['study'].get('id')}) — "
                       f"keep staging, or `manamap pilot deck-branch {slug} propose {b['name']} "
                       f"--study <NNN>` on the pilot's word, or `withdraw`")
    for s in (info.get("studies") or []):
        if s.get("decision") == "open":
            nxt.append(f"study {s['id']} is open: {str(s.get('question') or '')[:70]} — "
                       f"`manamap pilot study {slug} call {s['id']} …`, then `install`")
    if info["prescriptions"]["count"] > info["prescriptions"]["answered"]:
        nxt.append(f"{info['prescriptions']['count'] - info['prescriptions']['answered']} open "
                   f"prescription(s) — `/prescribe {slug}` runs the doctor ⇄ skeptic loop")
    if info["diagnosis"] and info["diagnosis"]["stale"]:
        nxt.append(f"diagnosis.json describes an older list — `/diagnose-deck {slug}`")
    if info["engine"] and info["engine"]["critic"] != "pass":
        nxt.append(f"engine.json's critic verdict is {info['engine']['critic']!r} — `/engine-reading {slug}`")
    if info["engine"] and info["engine"].get("reading_stale"):
        nxt.append(f"engine.json's reading was written for another list — `/engine-reading {slug}` rewrites it "
                   f"over the computed graph")
    routed = [q for q in info["open_questions"] if q.get("settled_by")]
    if routed:
        by = {}
        for q in routed:
            by.setdefault(q["settled_by"], 0)
            by[q["settled_by"]] += 1
        nxt.append("open questions routed: " + ", ".join(f"{k} ×{v}" for k, v in sorted(by.items())))
    # A MERGE WHOSE OUTCOME CAN BE CLOSED, or one that needs the run that would close it.
    for w in ((info.get("decisions") or {}).get("awaiting_outcome") or []):
        if w.get("closable"):
            nxt.append(f"merge {w['id']} ({w['branch']}) has {w['runs_of_merged_list']} run(s) "
                       f"of the merged list at {w['pod']} — `decisions {slug} outcome` records "
                       f"predicted vs realised")
    # FORGE IS A TARGETED PROBE, NOT A NEXT STEP (2026-10-04, the pilot's ruling).
    # NEXT used to send every deck to an overnight pod run; a swap is now
    # answered in seconds by `try`, and Forge is asked a narrow question — does
    # the AI play this card — by `forge-cast-check`.
    # THE GOLDFISH LOOP AND THE FORGE PROBE ARE COMMANDER-ONLY. `try` pairs two
    # goldfish runs and `forge-cast-check` seats a Commander table, so on a
    # 60-card deck both are instructions that refuse. Withheld with the reason
    # said, same as a closed deck: a silently shorter list reads as "nothing
    # to do here", which is a different claim.
    if info.get("format"):
        from manamap.pilot import formats as _formats
        nxt.append(f"the goldfish loop (`try`, `net-change`) and the Forge probe are "
                   f"Commander-only — not offered for {_formats.get(info['format']).name}; "
                   f"`mana-analysis`, `deck-combos` and `deck-audit` are the measures here")
    if info["simulation"] is None and not closed and not info.get("format"):
        # SIMULATION IS NOT A LIFECYCLE STAGE and is not being made one here.
        # Adding it to `STAGES` would change the denominator for all eleven decks
        # in one commit and mark nine of them newly incomplete for a measurement
        # that is optional and costs 45 minutes. It is a todo because the dossier
        # has a panel for it and that panel used to vanish — which is the same
        # defect, on an artifact that happens not to be a stage.
        info["status"]["todo"].append({
            "stage": "sim", "what": "optional: a Forge probe on a card the goldfish cannot see",
            "how": f"manamap pilot forge-cast-check {slug} --card \"<name>\""})
    # NO DEFAULT `try` LINE (2026-11-21). Every live deck's NEXT used to end on "try a
    # swap in seconds", which made the goldfish the default next step for a deck with
    # nothing outstanding. A swap is a question for a study; the instrument is one
    # of its inputs and is offered when a study asks for it, not here.
    if info["bracket"] and info["bracket"].get("within_target") is False:
        nxt.append(f"bracket floor {info['bracket']['floor']} exceeds target "
                   f"{info['bracket']['target']} — `bracket-check {slug}` names the drivers")
    if not nxt:
        nxt.append("nothing outstanding — ask Jarvis a question (it opens a study), or play it")
    elif closed and len(nxt) == 1:
        nxt.append("nothing else outstanding — this deck's record is complete as it stands")
    return nxt


#: The three states a deck can be in, as words a reader can act on.
#:
#: NOT the on-disk vocabulary, deliberately: `paper` / `locked` stay exactly as
#: they are in `deck_versions.json`, because renaming a tracked key migrates
#: artifacts to change nothing a reader sees. Only the human-facing words are
#: settled here, in one place, so three surfaces cannot each invent their own.
#:
#: "Pinned" is PRD-v1's word for the first of these (§3.1) and is NOT used,
#: because the same document uses "pin" for the immutable decklist hash (§3.2) —
#: one word for a deck's physical existence and for a content sha is the
#: collision the ManaMap/Atlas rename was made to avoid. SLEEVED says the
#: physical thing plainly and cannot be confused with a hash.
STATE_SLEEVED = "SLEEVED"        # the pilot asserted this exact list is in paper
STATE_ON_BENCH = "ON THE BENCH"  # a list, not yet sleeved — every build plan
STATE_RETIRED = "RETIRED"        # broken-down / superseded / retired, one bucket


def deck_state(info):
    """Which of the three, and a short reason. See `STATE_*` above."""
    if info.get("lifecycle"):
        return STATE_RETIRED, info["lifecycle"]["headline"].lower()
    if info.get("paper"):
        p = info["paper"]
        return STATE_SLEEVED, f"V{p.get('version')}, built {p.get('built_at')}"
    return STATE_ON_BENCH, "nobody has said whether this exists in paper"


def drift_lines(slug, current_version):
    """What to physically move, from the sleeved list to the one on disk.

    READS ONLY. `deck-version <slug> paper` with no ref MOVES the lock, and it
    was run once to READ this — claiming heliod was sleeved at V8 while two of
    its cards were unbought. `paper_state` is the read side of the same
    question and this is the only thing the dossier is allowed to call.

    Never raises: a deck with no git history, no lock, or a corrupt tags file
    gets no block rather than a broken dossier.
    """
    try:
        st = versions_mod.paper_state(slug)
    except Exception:                              # pragma: no cover - defensive
        return []
    d = (st or {}).get("drift") or {}
    if not (d.get("pull_copies") or d.get("add_copies")):
        return []
    out = [f"  TO SLEEVE   V{st.get('version')} is in your hands; the repo is at "
           f"V{current_version} — pull {d['pull_copies']}, add {d['add_copies']}"]
    out += [f"               - {n}" for n in d.get("pull", [])]
    out += [f"               + {n}" for n in d.get("add", [])]
    return out


def _print(info):
    ci = "".join(info["colour_identity"]) or "C"
    state, why = deck_state(info)
    # The deck names itself. This line used to read "WORKBENCH — <slug>", which
    # named the LANDING PAGE at the top of a per-deck command — harmless while
    # "workbench" meant the whole bench, wrong once it became one surface.
    # A Commander deck names its commander(s); a 60-card deck has none, and the
    # slot carries the FORMAT instead — "ELVES — Modern · G · 60 cards" — so the
    # header never prints an empty slash-list for a deck that is whole.
    if info.get("commander"):
        who = " / ".join(info["commander"])
    else:
        from manamap.pilot import formats as _formats
        who = _formats.get(info.get("format")).name
    print(f"{info['slug'].upper()} — {who} · {ci} · "
          f"{info['size']} cards ({info['lands']} lands)")
    print(f"  {state} · {why}")
    if info["lifecycle"]:
        print(f"  ⚑ {info['lifecycle']['headline']} — {info['lifecycle']['body']}")
    print()
    v = info["version"]
    vline = (f"V{v['current']} of {v['of']} · {v['date']}" if v["current"]
             else (f"uncommitted working list ({v['of']} committed)" if v["of"] else "no git history"))
    if v["tags"]:
        vline += f" · [{', '.join(v['tags'])}]"
    print(f"  version    {vline}")
    # WHAT TO PHYSICALLY DO. The lock says which list is sleeved and the version
    # line says which list the repo holds; until now NOTHING printed the
    # difference, so the pilot could read "SLEEVED · V6" above "V8 of 8" and
    # have no idea that nine cards had to move. This is the whole reason the
    # lock exists — it is not a status badge, it is the thing drift is measured
    # from — and it is computed here rather than stored, because `info.json` is
    # committed and the git walk is not free for CI.
    #
    # COPIES, not entries: five basics moving read as "pull 0, add 0" until the
    # same morning this printed for the first time.
    for line in drift_lines(info["slug"], v.get("current")):
        print(line)
    s = info["status"]
    sline = f"{s['complete']}/{s['of']} stages"
    if s["stale"]:
        sline += f" · STALE: {', '.join(s['stale'])}"
    if s["invalid"]:
        sline += f" · INVALID: {', '.join(s['invalid'])}"
    elif s["invalid"] is None:
        # NOT CHECKED IS NOT CLEAN. Silence here would read as "every gate
        # passed", which is the one thing this command must not imply.
        sline += " · gates not run (--verify)"
    if info["bracket"]:
        b = info["bracket"]
        sline += (f" · bracket floor {b['floor']}" + (f" ({b['floor_name']})" if b.get("floor_name") else "")
                  + (f" · target {b['target']} {'✓' if b.get('within_target') else '✗'}"
                     if b.get("target") else ""))
    if info.get("deckcheck"):
        dc = info["deckcheck"]
        sline += (f" · DTI {dc['score']}/{dc['max_score']} → B{dc['bracket']} "
                  f"({dc['as_of']}, {dc['readings_n']} reading{'s' if dc['readings_n'] != 1 else ''})"
                  + (" · OLDER LIST" if dc.get("stale_list") else ""))
    print(f"  status     {sline}")
    cb = info.get("combos") or {}
    if not dm.is_absent(cb):
        cs = cb["summary"]
        print(f"  combos     {cs['included']} known line(s) · {cs['infinite']} infinite "
              f"({cs['two_card_infinite']} two-card) · {cs['near_total']} one card short")
    r = info["record"]
    rline = (f"{r['games']} game(s) · {r['win']}W {r['loss']}L" + (f" {r['draw']}D" if r["draw"] else "")
             + (f" · last {r['last_played']}" if r["last_played"] else "")
             + (f" · {len(r['undebriefed'])} un-debriefed" if r["undebriefed"] else ""))
    print(f"  record     {rline}")
    studies = info.get("studies") or []
    if studies:
        s = studies[0]
        by = ", ".join(s.get("decided_by") or []) or "—"
        print(f"  studies    {len(studies)} · latest {s['id']} {s['decision']} ({by})"
              + (f" on `{s['branch']}`" if s.get("branch") else "")
              + f" — {str(s.get('question') or '')[:60]}")
    hb = info.get("handbook") or {}
    words = []
    for key in ("prose", "procedures", "tutors", "read"):
        b = hb.get(key)
        if not b:
            continue
        words.append(f"{key} {'current' if b.get('current') else 'written for V' + str(b.get('version') or '?')}")
    stale_tips = sum(1 for t in (hb.get("read") or {}).get("tips") or [] if t["names_gone"])
    if words:
        print(f"  handbook   {' · '.join(words)}"
              + (f" · {stale_tips} lesson(s) name a card that left" if stale_tips else ""))
    g = info["goldfish"]
    if g:
        gl = f"commander mean t{g['commander_mean_cast_turn']} ({g['commander_cast_by_turn_6_pct']}% by t6)"
        if g.get("combat"):
            gl += f" · combat: {g['combat']}"
        print(f"  goldfish   {gl}   (one instrument; no blockers, no removal)")
        for t in g["targets"][:3]:
            print(f"             {t['by_turn_6_pct']}% by t6  {str(t['label'])[:70]}")
    if info["engine"]:
        e = info["engine"]
        extra = (f" · {e['components']} components · SPOF {', '.join(e['spof']) or '—'}"
                 if e.get("components") is not None else "")
        print(f"  engine     {e['verified_lines']}/{e['lines']} lines verified · critic {e['critic']}"
              f"{' · reading STALE' if e.get('reading_stale') else ''}{extra}")
        print(f"             {str(e['thesis'])[:100]}")
    if info["audit"]:
        a = info["audit"]
        print(f"  audit      {a.get('archetype')} · under: {', '.join(a['under']) or '—'} · "
              f"over: {', '.join(a['over']) or '—'}")
    if info["diagnosis"]:
        d = info["diagnosis"]
        print(f"  diagnosis  skeptic {d['skeptic']}{' · STALE' if d['stale'] else ''}")
        print(f"             {str(d['verdict'])[:100]}")
    sm = info["simulation"]
    if sm:
        print(f"  simulated  {sm['runs']} run(s)"
              + (_stale_words(sm) if sm.get("stale") else "")
              + f" · latest {sm['games']} games vs {', '.join(sm['vs'])} · "
              f"win {sm['win_rate']} ci95 {sm['win_rate_ci95']}"
              + ("" if (sm.get("piloting") or {}).get("comparable", True)
                 else " (AI PILOTED OUR SEAT WORSE THAN THE POD)")
              + ("" if (sm.get("engine_casts") or {}).get("covered", True) is not False
                 else " (THE AI NEVER CAST THE ENGINE)")
              + f" · mean round {sm['mean_round']} · "
              f"eliminated by {sm['eliminated_by']} · token dmg share {sm['token_damage_share']}")
    dc = info.get("decisions")
    if dc:
        closable = sum(1 for w in dc["awaiting_outcome"] if w.get("closable"))
        print(f"  decided    {dc['count']} line(s) in the ledger"
              + (f" · {len(dc['awaiting_outcome'])} merge(s) awaiting an outcome"
                 if dc["awaiting_outcome"] else "")
              + (f" ({closable} closable now)" if closable else ""))
        for l in dc["latest"][-3:]:
            pr, rl = l.get("predicted") or {}, l.get("realised") or {}
            print(f"             {l['id']} {l['kind']:8} {l.get('branch') or '—'}"
                  + (f" · predicted Δ {pr['forge_delta']:+.3f} at {pr['pod']}" if pr.get("forge_delta") is not None else "")
                  + (f" · realised {rl.get('rate')} ({'inside' if rl.get('inside_prediction') else 'OUTSIDE' if rl.get('inside_prediction') is False else 'no interval'})" if rl else ""))
    xp = info["experiments"]
    if xp:
        l = xp["latest"]
        print(f"  tested     {xp['count']} experiment(s)"
              + ("  ** STALE — neither arm is the current list **" if l.get("stale") else "")
              + f" · latest {l['question'][:70]}")
        print(f"             win {l['win_a']} → {l['win_b']} over {l['games_per_arm']}/arm · {l['reading'][:80]}")
    p = info["prescriptions"]
    if p["count"]:
        lt = p["latest"]
        print(f"  asked      {p['count']} prescription(s), {p['answered']} answered · latest "
              f"{lt['id']}: {lt['prompt'][:60]} → {lt['adds']} add / {lt['cuts']} cut")
    if info["open_questions"]:
        print(f"  questions  {len(info['open_questions'])} open")
        for q in info["open_questions"][:5]:
            print(f"             [{q['from']} → {q['settled_by']}] {str(q['question'])[:80]}")
    br = [b for b in (info.get("branches") or []) if not b.get("unreadable")]
    if br:
        print(f"\n  BRANCHES   {len(br)}, newest first — the page: viz/branch.html?deck={info['slug']}&branch=<name>")
        for b in br:
            obj = b.get("objective") or {}
            og = (b.get("objective_grade") or {}).get("state")
            vd = b.get("verdict") or {}
            st = b.get("study") or {}
            # THE STUDY LEADS THE ROW (2026-11-21); the goldfish's read follows, labelled.
            print(f"   {b['name']:16} {str(b.get('state') or '—'):10} +{b.get('add', 0)} -{b.get('out', 0)}"
                  + (f"  · study {st['id']} {st['decision']} ({', '.join(st.get('decided_by') or []) or '—'})"
                     if st else "  · no study")
                  + (f"  · goldfish: {vd.get('word') or vd['state']} ({vd['rose']} rose, {vd['fell']} fell)"
                     if vd.get("state") else "  · goldfish: no read")
                  + (f"  guard {obj['axis']} {obj['op']} {obj['value']:g}" if obj.get("axis") else "")
                  + (f" → {og}" if og else "")
                  + ("" if b.get("measured", True) else "  · STALE read")
                  + (f"  · Forge {b['cast_proofs']['played']}P/{b['cast_proofs']['held']}H/{b['cast_proofs']['unplayed']}U" if b.get("cast_proofs") else "")
                  + (f"  · stacks {', '.join(h['id'] for h in b['stacks'])}" if b.get("stacks") else "")
                  + (f"  · {b['base_moved']}" if b.get("base_moved") else ""))
    print("\n  NEXT")
    for n in info["next"]:
        print(f"   · {n}")


# Everything except the version block, which cannot be committed accurately.
def fetchable(info):
    """`info` minus what a committed artifact would misreport.

    `version` is derived by walking git, and the commit that changes `decklist.txt`
    receives its sha AFTER anything written in the same commit — so a committed copy
    names the previous version forever. It is dropped rather than frozen, and the
    page reads `versions.json` (built at deploy time) instead. A wrong version number
    is worse than an absent one: the log stamps games against it.
    """
    out = {k: v for k, v in info.items() if k != "version"}
    out["_note"] = ("Written by `deck-info --write`. The version block is deliberately "
                    "absent: it is a git walk, and a committed copy is one commit "
                    "behind forever. The deck page reads versions.json instead.")
    return out


def main(args):
    # --write implies --verify: the tracked info.json is read by the deck page
    # and must carry real verdicts rather than "not checked".
    from datetime import date

    def _compose():
        return compose(args.slug, verify=(getattr(args, "verify", False)
                                          or getattr(args, "write", False)),
                       # THE CLOCK ONLY ON THE READ PATHS: the tracked file is the
                       # same whatever day `--write` runs.
                       today=None if getattr(args, "write", False) else date.today())

    info = _compose()
    if getattr(args, "write", False):
        path = deck_dir(args.slug) / "info.json"
        existed = path.is_file()
        path.write_text(json.dumps(fetchable(info), indent=2, ensure_ascii=False) + "\n")
        if not existed:
            # THE FILE IS ONE OF ITS OWN STAGES (`dossier`), so a first write records
            # itself as missing and the freshness test reads the second write as a
            # different file (valgavoth, 2026-11-12). Compose once more now it exists.
            info = _compose()
            path.write_text(json.dumps(fetchable(info), indent=2, ensure_ascii=False) + "\n")
        print(f"Wrote {path}")
        return
    if getattr(args, "as_json", False):
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        _print(info)


if __name__ == "__main__":
    raise SystemExit("Run via `manamap pilot deck-info <slug>`.")
