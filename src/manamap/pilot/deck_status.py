"""Pilot: is this deck finished, and is any of it stale?

WHY THIS EXISTS. The deck lifecycle is eighteen skills and forty-four subcommands,
and until now nothing said what a COMPLETE deck looks like. Each phase knew its
own inputs; none knew the sequence. So a capability added in one development cycle
— `deck-map`, its naming pass, `engine-reading` — was reachable only by somebody
who remembered it existed, and a deck built the following month silently inherited
the old pipeline instead.

A runbook alone does not fix that: prose drifts and nobody diffs it. This does,
because it is checked. `STAGES` below is the single machine-readable statement of
what a deck can have and in what order, and the skill that sequences the work
reads the same list rather than restating it.

STALENESS IS THE OTHER HALF, and it is the failure that actually ships. Most of
these artifacts stamp the `decklist_sha256` they were derived from. A deck whose
`engine.json` was written against a decklist two swaps ago is not incomplete — it
is CONFIDENT AND WRONG, which is worse, and it looks finished from every angle
except this one.

Read-only. Computed on demand, never committed.
"""

import json

from manamap.pilot.common import deck_dir, load_json, presentable, report_errors

# The lifecycle, in dependency order. `sha` names the key an artifact stamps the
# decklist hash into, when it stamps one — an artifact with no `sha` cannot be
# checked for staleness and says so rather than being assumed current.
#
# `how` IS PART OF THE REGISTRY, not a second table somewhere else. The dossier
# used to make an absent stage VANISH — `if (!b) return ''` in every panel — so a
# freshly-built deck rendered as a thin one with nothing saying what was missing
# or how to get it. Any mapping from stage to command written in JavaScript would
# be a second copy of this sequence, which is the thing this file exists to be
# the single statement of. So the command travels with the stage, and every
# surface renders what it is given.
#
# A stage advanced by an agent names its SKILL (`/engine-reading`), because that
# is the honest instruction — there is no subcommand that writes an engine model.
# A stage that is authored says so instead of naming a command that cannot exist.
#: WHICH SIMULATOR WROTE IT (2026-10-21): the stage's path to the goldfish model
#: stamp, for the artifacts that are a goldfish run or embed one. Read as a
#: STATE (`older_model` on the row, "OLDER MODEL" in the detail), never as an
#: error — a figure measured under an older model was right when it was taken,
#: and the pilot decides when a deck is re-read (`regen --slug`). This is what
#: lets a model edit stop forcing the whole fleet to rebuild in his loop.
MODEL_STAMPED = {"goldfish": "meta.model_version",
                 "mana": "model_version",
                 "benchmark": "model_version"}

STAGES = [
    ("brief",      "brief.json",             None,  False, "the written intent a build starts from",
     "manamap pilot brew {slug} --commander \"<name>\" --theme <style>"),
    ("decklist",   "decklist.txt",           None,  True,  "the 99, tracked, and the identity everything else hangs on",
     "manamap pilot check-in {slug} --from <paper-list.txt>"),
    ("cards",      "cards.json",             None,  True,  "Scryfall resolution with printings — `fetch-deck`",
     "manamap pilot fetch-deck {slug}"),
    ("bracket",    "bracket_report.json",    "decklist_sha256",      False, "computed power floor — `bracket-check`",
     "manamap pilot bracket-check {slug}"),
    ("combos",     "combos.json",            "decklist_sha256",      False, "known lines and near misses — `deck-combos --write`",
     "manamap pilot deck-combos {slug} --write"),
    ("targets",    "goldfish_targets.json",  None,  False, "the engine DECLARATION: any_of groups, size = redundancy",
     "manamap pilot scaffold-targets {slug}   # a DRAFT to edit — the groups are "
     "yours to name; `validate-goldfish-targets {slug}` checks it"),
    ("goldfish",   "goldfish_metrics.json",  "meta.decklist_sha256", False, "seeded Monte Carlo — `goldfish`",
     "manamap pilot goldfish {slug}"),
    ("mana",       "mana_analysis.json",     "decklist_sha256",      False, "hypergeometric colour sources — run AFTER goldfish",
     "manamap pilot mana-analysis {slug}"),
    ("frame",      "strategic_frame.json",
     "decklist_sha256_prefix|decklist_sha256_12|as_of_decklist_sha256|decklist_sha256",
     False, "the strategist's read — `research-strategy` consult",
     "/research-strategy — MODE consult, on {slug}"),
    ("map",        "deck_map.json",          "decklist_sha256",      False, "the constellation — `deck-map`",
     "manamap pilot deck-map {slug}"),
    ("engine",     "engine.json",            "decklist_sha256",      False, "how it RUNS — computed, then `/engine-reading`",
     "manamap pilot engine-graph {slug} --write, then /engine-reading {slug}"),
    ("stacks",     "stacks/",                None,  False, "checker-passed lines: the only fact tier",
     "/resolve-stack — one board, one rules domain, cited"),
    # `decklist_sha256` and its two spellings, same as the frame: the guide is
    # agent-written and the producers have not agreed on a key. `None` here
    # meant no staleness check AT ALL on an artifact whose entire content is
    # card names — the thing most certain to rot when a list moves.
    ("tutors",     "tutor_guide.json",
     "decklist_sha256|decklist_sha256_prefix|decklist_sha256_12",
     False, "the tutor guide — `tutor-guide`",
     "/write-manual — the tutor guide is one of pilot-notes' artifacts"),
    ("prose",      "manual_prose.json",
     "decklist_sha256_prefix|decklist_sha256_12|as_of_decklist_sha256|decklist_sha256",
     False, "the pilot's notes — `write-manual`",
     "/write-manual {slug}"),
    ("log",        "log.jsonl",              None,  False, "the captain's log — `deck-notes add`; debriefed by the `debrief` agent",
     "manamap pilot deck-notes {slug} add \"<what happened>\" --result win|loss --opponents 3"),
    ("issue",      "issue.json",             None,  False, "authored identity: name and commander (volume/price are legacy fields)",
     'AUTHORED: data/decks/{slug}/issue.json — two keys matter now: '
     '{{"deck_name": "…", "commander": "…"}}. A deck that stops being sleeved '
     'is marked with `manamap pilot deck-state {slug} archive|retire|supersede`, '
     'never with a status key here. The cover/volume fields were the magazine '
     'renderer\'s (deleted 2026-09-13) and no live surface reads them.'),
    # ── ADDED 2026-09-13: two artifacts the GATE refused on and this board
    # could not see ──────────────────────────────────────────────────────────
    #
    # `promote.GATES[SLEEVED]` requires both, and `regen.STAGES` regenerates
    # both automatically on a pinned deck — so a pilot reading `deck-status`
    # saw a complete board while `promote` refused the rung, naming two files
    # this command had never mentioned.
    #
    # That is the failure `VALIDATED`'s own docstring records: "a dashboard that
    # is green while the gate is red is worse than no dashboard, because people
    # stop checking the gate." It was measured once on `validate-issue` and
    # fixed there; these two are the same shape, found by comparing the
    # registries against each other rather than by anything going red.
    ("sim",        "sim/",                   None,  False, "OPTIONAL Forge probe (2026-10-04): a study decides, `try` is the goldfish's read; Forge answers narrow questions — does the AI play this card",
     "manamap pilot forge-cast-check {slug} --card \"<name>\""),
    ("benchmark",  "benchmark.json",         "decklist_sha256", False, "four measures under one FROZEN harness, so decks compare — `benchmark`",
     "manamap pilot benchmark {slug}"),
    ("dossier",    "info.json",              None,  False, "the composed view the deck page fetches — `deck-info --write`",
     "manamap pilot deck-info {slug} --write"),
]

# Stages this development cycle added. Named explicitly so a deck built before
# them reports them as MISSING rather than as complete-by-omission — which is the
# exact way a new capability fails to propagate.
ADDED_2026_08 = {"map", "engine", "log"}

# THE STAGES ONLY A COMMANDER DECK CAN HAVE (2026-10-09, the first 60-card deck).
#
# The goldfish seats a commander in the command zone and deals against a table
# at 40 life with authored rates for that table; the bracket engine reads the
# Commander Bracket system; Forge's pods are four-seat Commander tables; the
# benchmark is a goldfish run under a frozen harness; the targets file is the
# goldfish's own declaration. None of those has a meaning for a Modern deck,
# and reporting them as `missing` would hold elves to a denominator it can
# never reach while suggesting commands that refuse. So `applies` is ONE
# predicate, read by `status()` here and by `deck_info.compose` through the
# rows it returns: a stage that does not apply reads `n/a` with the format
# named, is not counted in the denominator, and is not a todo.
#
# `regen.COMMANDER_ONLY_STAGES` is the same idea over regen's stage names
# (goldfish, net-change, diagnose, benchmark) — different registries, because
# regen names PRODUCERS and this names LIFECYCLE STEPS, and a test holds the
# goldfish to both.
COMMANDER_ONLY_STAGES = frozenset({"bracket", "targets", "goldfish", "sim", "benchmark"})


def applies(stage, spec):
    """Does this lifecycle stage exist for a deck of this `FormatSpec`?

    True for every stage of a Commander deck, and for every stage a 60-card
    deck can have. The one predicate, so `deck-status`, `deck-info` and the
    denominator cannot disagree about what a Modern deck is missing.
    """
    return stage not in COMMANDER_ONLY_STAGES or bool(spec.commanders)


def _not_applicable(key, name, what, how, slug, spec):
    """The row a stage that does not apply reads. `n/a`, never `missing`."""
    return {"stage": key, "artifact": name, "what": what,
            "how": how.format(slug=slug), "state": "n/a",
            "detail": f"not measured for {spec.name}",
            "required": False, "new": False}

# RETIRED 2026-08-19 with the workbench pivot (docs/history/agent-audit-2026-08-19.md):
# `map-names` (the cartographer is optional now — the deterministic fallback
# names are honest, and a gate on wit is a gate nobody should have to pass),
# `panel` (the Editor's Letter and Pilot's Log — pilot-panel is deleted) and
# `plan` (issue_plan.json — magazine-editor is deleted; build-manual renders
# with department defaults when no plan exists, and the tracked plans on the
# published decks are frozen legacy inputs until the manual is simplified).
# `shortlist` and `shortlist-art` followed on the same day: The Short List's rule
# (ten ranked cards worth knowing about, ownership not a criterion) lives in the
# doctor's prescriptions now. The renderer that read the surviving
# considering.json files, and `validate-considering`, were deleted 2026-09-13.
# A stage whose artifact exists for another reason cannot be checked by file
# presence — `panel` was checked by KEY for that reason, and the mechanism went
# with the stage; bring it back with the first such stage, not before.


def _dig(doc, path):
    """Read a dotted path. `path` may name SEVERAL, separated by `|`.

    Several because the same stamp is written under different keys by
    different producers: `strategic_frame.json` carries
    `decklist_sha256_prefix` on two decks and `decklist_sha256_12` on a
    third. One dotted path could not reach both, which is half of why the
    frame's staleness went unchecked for as long as it did. The first path
    that resolves wins.
    """
    for candidate in path.split("|"):
        cur = doc
        for part in candidate.split("."):
            if not isinstance(cur, dict):
                cur = None
                break
            cur = cur.get(part)
        if cur:
            return cur
    return None


# WHY manual_prose IS STAMP-CHECKED AND NOT CONTENT-CHECKED.
#
# The defect that prompted this was found by a human reading the rendered page,
# not by any gate: ur-dragon's `manual_prose.json` survived a re-baseline and
# went on coaching the pilot about Aggravated Assault — 18 mentions of a card
# that had left the 99, plus goldfish figures from before `model_treasures` was
# turned on. `deck-status` said `OK prose` throughout, because these five keys
# have no validator and carried no stamp.
#
# The obvious fix is a CONTENT check: flag prose naming a card this deck used to
# run and no longer does. It was built and measured before being rejected.
# Fleet-wide it finds 45 names; DFC-normalising the faces (a front face is not a
# departed card) drops that to 35 across 7 decks. But reading the singletons in
# context kills it — heliod's "Lightning Greaves is the cheap version of the same
# worry" is an UPGRADE being considered, gishath's "Ravenous Sailback, at 3 power,
# does not" is a RULES COMPARISON, and yawgmoth's "Culling the Weak takes the
# smallest engine class" is a SHORT-LIST entry. Prose legitimately discusses cards
# the deck does not hold.
#
# The discriminator against ur-dragon's real staleness — "play it the turn it
# wins", an instruction about a card you are holding — is SEMANTIC, and no regex
# separates an instruction from a discussion. A validator that fires on correct
# data trains its reader to ignore it, so the stamp ships and the content check
# does not. Same verdict, same reasoning, as the four checks rejected on
# 2026-08-24 at 46-of-57, 217-of-220, 2-of-4 and one-false-positive-fleet-wide.


def _stamp_is_stale(stamped, truth, slug=None):
    """Compare a stamp to the truth, tolerating a PREFIX.

    The other half of why the frame went unchecked: the comparison was
    `stamped != truth`, and three decks store twelve characters rather than
    the full sha. An exact test would have called gishath and heliod stale
    while they were current — a validator that fires on correct data, which
    this repo rejects checks for. Compare over the shorter of the two.

    `common.sha_matches` is that comparison, and it is shared now:
    `validate_diagnosis.is_stale` had the exact-`!=` version, which is the bug
    this docstring describes living on in another module.
    """
    from manamap.pilot import common

    if common.sha_matches(str(stamped), str(truth)):
        return False
    if slug is None:
        return True
    # Different bytes, same cards: only the art moved (`deck_versions.same_list`).
    from manamap.pilot import deck_versions
    return not deck_versions.same_list(slug, str(stamped), str(truth))


def sim_run_describes(doc, slug, sha):
    """Whether a run record's subject seat played the list whose sha is `sha`.

    The subject is the seat whose `slug` is the deck (seat 0 by construction,
    but looked up by name so a record is never misread by position). A record
    made before seats were stamped carries no sha and answers False: it
    describes SOME list, and not provably this one.
    """
    if not doc or not sha:
        return False
    seats = doc.get("seats") or []
    seat = next((s for s in seats if s.get("slug") == slug),
                seats[0] if seats else None)
    return bool(seat and seat.get("decklist_sha256") == sha)


def status(slug, validate=True):
    """Presence, staleness AND validity.

    Validity was the missing third. `deck-status` compared shas and counted
    files, which is a claim about bookkeeping rather than about correctness —
    PLAN.md recorded it reading nine decks green while two were failing their
    own validators, and it did it again live on ur-dragon mid-swap. The gates
    existed; nothing in the command ran them.
    """
    from manamap.pilot import formats

    base = deck_dir(slug)
    cards = load_json(base / "cards.json") or {}
    truth = cards.get("decklist_sha256")
    # THE resolver, not `for_doc(cards)`: a deck whose `cards.json` is not
    # written yet still declares its format in `brief.json`.
    spec = formats.for_deck(slug)

    rows = []
    for key, name, sha_path, required, what, how in STAGES:
        path = base / name
        if not applies(key, spec):
            rows.append(_not_applicable(key, name, what, how, slug, spec))
            continue
        if name.endswith("/"):
            files = sorted(path.glob("*.json")) if path.is_dir() else []
            # A STACK IS PASSING OR IT IS NOTHING; A RUN IS JUST A RUN.
            #
            # `presentable` asks whether a scenario's checker returned `pass`,
            # which is the right question for `stacks/` and meaningless for
            # `sim/` — a Forge run has no verdict to pass. Counting them the
            # same way printed "0 passing of 4" on a deck with four real runs,
            # and a reader would take that for four FAILURES.
            if key == "sim":
                # A RUN DESCRIBES THE LIST IT PLAYED, and the row now says how
                # many describe the list on disk. Measured 2026-09-21 (known-
                # issues §13): five of six sleeved decks had ZERO runs on the
                # sleeved list and `deck-status` read "4 run(s)" for each. The
                # state stays `present` — a run on an older list is older
                # evidence, not a stale artifact, and `promote.GATES` reads this
                # row's state; turning it STALE would demote every sleeved deck
                # for having been played before it was re-simulated.
                on_current = sum(1 for f in files
                                 if sim_run_describes(load_json(f), slug, truth))
                detail = f"{len(files)} run(s)"
                if files and truth:
                    detail += f", {on_current} on the current list"
                rows.append({"stage": key, "artifact": name, "what": what,
                             "how": how.format(slug=slug),
                             "state": "present" if files else "missing",
                             "detail": detail,
                             "runs": len(files),
                             "runs_on_current_list": on_current if truth else None,
                             "required": required,
                             "new": key in ADDED_2026_08})
                continue
            passing = [f for f in files
                       if presentable(json.loads(f.read_text()))]
            rows.append({"stage": key, "artifact": name, "what": what,
                         "how": how.format(slug=slug),
                         "state": "present" if passing else "missing",
                         "detail": f"{len(passing)} passing of {len(files)}",
                         "required": required, "new": key in ADDED_2026_08})
            continue

        if not path.exists():
            rows.append({"stage": key, "artifact": name, "what": what,
                         "how": how.format(slug=slug),
                         "state": "missing", "detail": "", "required": required,
                         "new": key in ADDED_2026_08})
            continue

        doc = load_json(path) if name.endswith(".json") else {}
        detail, state = "", "present"
        older_model = None

        if key == "log":
            # One line per game; `detail` says how many the debrief has read.
            # The stage's artifact is the AUTHORED log, which has no gate; the
            # DERIVED annotation beside it does, and the row runs it — a green
            # row over a broken debrief is the exact failure the last commit
            # before this stage existed to stop.
            from manamap.pilot.deck_notes import ANNOTATIONS_FILE, annotations, read_log
            entries = read_log(slug)
            state = "present" if entries else "missing"
            done = sum(1 for e in entries if e["id"] in annotations(slug))
            detail = f"{len(entries)} logged, {done} debriefed"
            if state == "present" and validate and (base / ANNOTATIONS_FILE).exists():
                ok, why = _validity(slug, ANNOTATIONS_FILE)
                if ok is False:
                    state, detail = "INVALID", why
        elif sha_path and truth:
            stamped = _dig(doc, sha_path)
            if stamped and _stamp_is_stale(stamped, truth, slug):
                state = "STALE"
                detail = f"built against {str(stamped)[:12]}…, deck is {truth[:12]}…"
            elif not stamped:
                # UNSTAMPED is not STALE and must not be reported as it: the
                # artifact may be perfectly current and simply not say so.
                # Reported anyway, because "nothing can check this" is a fact
                # the lifecycle view owes its reader — six of nine frames are
                # in this state, and one of the three that WAS stamped had
                # gone stale under a re-baseline with the row reading OK.
                detail = detail or "unstamped — staleness cannot be checked"

        # WHICH SIMULATOR PRODUCED IT — A STATE, NEVER AN ERROR (2026-10-21). A
        # figure measured under an older model was correct when it was taken;
        # reporting it is what lets the pilot choose when to re-read a deck
        # (`regen --slug`) instead of a red test forcing the whole fleet to
        # rebuild on every model edit. The row stays `present`; the stamps ride
        # on it for `deck-info` and the pages.
        model_path = MODEL_STAMPED.get(key)
        if model_path and doc and state == "present":
            from manamap.pilot import goldfish as _gf
            written = _dig(doc, model_path)
            running = _gf.model_version()
            if written and written != running:
                older_model = {"stamp": written, "current": running}
                detail = (detail + " · " if detail else "") + \
                    f"OLDER MODEL {str(written)[:12]} → {running[:12]}"
        # THE ENGINE'S CRITIC VERDICT, ADDED TO the staleness read rather than
        # replacing it.
        #
        # This used to be an `elif key == "engine"` branch ABOVE the staleness
        # check, so it short-circuited the chain: `STAGES` declares the engine's
        # stamp path as `decklist_sha256` and that check could never run, on any
        # deck, ever. The wiring was there and the current flowed nowhere.
        #
        # What it cost: edgar-vampires' `engine.json` named twelve cards the
        # deck stopped running the day the bloodline branch merged, and the row
        # read `OK  engine  critic: pass` for a week. Only a hand audit found it.
        # A model that describes a different list is stale whatever its critic
        # thought of it — the critic signed off on the OLD deck.
        if key == "engine":
            src = ((doc or {}).get("reading") or {}) if ((doc or {}).get("_meta") or {}).get("v") == 2 else (doc or {})
            verdict = (src.get("critic") or {}).get("verdict")
            critic = f"critic: {verdict or 'not run'}"
            detail = f"{detail} · {critic}" if detail else critic
            # STALE outranks it, same rule the validity check below follows: an
            # engine built against another decklist is wrong for a reason the
            # critic never looked at.
            if verdict == "fail" and state == "present":
                state = "unverified"

        # Validity LAST, and only for an artifact that is otherwise fine.
        # STALE already outranks it: an artifact built against another decklist
        # is wrong for a reason the gate cannot see, and reporting both would
        # bury the one that explains the other.
        if state == "present" and validate:
            ok, why = _validity(slug, name)
            if ok is False:
                state, detail = "INVALID", why
            elif ok is None and why:
                detail = detail or why

        rows.append({"stage": key, "artifact": name, "what": what,
                         "how": how.format(slug=slug), "state": state,
                     "detail": detail, "required": required,
                     "new": key in ADDED_2026_08,
                     **({"older_model": older_model} if older_model else {})})

    # GATED ARTIFACTS THAT ARE NOT LIFECYCLE STAGES.
    #
    # `VALIDATED` and `STAGES` are different lists and always were: `diagnosis.json`,
    # `build_plan.json` and `deck_recon.json` have gates but no stage row, so the loop
    # above never reached them and `deck-status` could not report them. It said
    # "0 failing a gate" for the whole fleet while `validate-diagnosis heliod` failed
    # in the same second — the precise divergence the `VALIDATED` map was extracted to
    # end, reappearing through the other door. A dashboard that is green while a gate
    # is red is worse than no dashboard, because people stop checking the gate.
    #
    # Reported as `state: "gate"` rather than as a stage: these are not steps in
    # building a deck and must not move the "N/15 stages" count.
    staged = {r["artifact"] for r in rows}
    for artifact in sorted(set(VALIDATED) - staged):
        if not (base / artifact).exists():
            continue
        row = {"stage": "—", "artifact": artifact, "what": "gated, not a lifecycle stage",
               "state": "gate", "detail": "", "required": False, "new": False}
        if validate:
            ok, why = _validity(slug, artifact)
            if ok is False:
                row["state"], row["detail"] = "INVALID", why
            elif ok is None and why:
                row["detail"] = why
        rows.append(row)
    return rows


# artifact filename -> the module whose `main(args)` gates it. Modules import
# LAZILY inside `_validity` so `manamap --help` stays fast, the same reason
# `registry.PILOT_STEPS` holds dotted strings rather than modules.
#
# This map used to live only in `tests/test_pilot_tracked_artifacts_validate.py`,
# which meant the TEST knew which artifacts had gates and `deck-status` — the
# command the runbook says to start with, every time — did not. It reported
# presence and staleness and called that health. Measured on ur-dragon mid-swap:
# `deck-status` FAIL=0 while `validate-issue` (legacy plan gate) FAIL=1 on the same deck, in the
# same second. A dashboard that is green while the gate is red is worse than no
# dashboard, because people stop checking the gate.
VALIDATED = {
    # THE FIRST STAGE, AND THE LAST ONE TO GET A GATE. `STAGES[0]` has listed
    # `brief.json` since the status command existed, with `sha=None` and no
    # validator — so the input to every build was the one tracked pilot artifact
    # nothing checked. A typo'd `theme` still produces a legal 99; it is just
    # built to the wrong shape, and says so only in `role_budget_grounding`.
    "brief.json": "manamap.pilot.validate_brief",
    "goldfish_log.jsonl": "manamap.pilot.validate_experiments",
    "goldfish_read.json": "manamap.pilot.validate_goldfish_read",
    "cards.json": "manamap.pilot.validate_deck",
    "deck_map.json": "manamap.pilot.validate_deck_map",
    "deck_recon.json": "manamap.pilot.validate_recon",
    # Two dated evidence artifacts of the same kind as recon (2026-09-30): the corpus
    # scan a staging --why cites, and EDHREC's commander-page figures it reads.
    "candidate_scan.json": "manamap.pilot.validate_candidate_scan",
    "edhrec_cards.json": "manamap.pilot.validate_edhrec_cards",
    # PRICES AS DATED EVIDENCE (2026-10-09): Mana Pool or Scryfall figures for a list,
    # stamped `as_of` and `source`. FORM is gated; freshness never is — and there is
    # no STAGES row and no regen stage, because the file needs the network and "a
    # gate that fails when the network is down is a gate that gets switched off".
    "prices.json": "manamap.pilot.validate_prices",
    # DECKCHECK'S THREAT INDEX AS DATED EVIDENCE (2026-10-17): readings the pilot
    # pulled after a hand-run scan, by `deckcheck --write`. The same rule as
    # prices: FORM is gated, freshness never, no STAGES row and no regen stage —
    # the file needs the network AND a scan only the pilot can run. The floor
    # (`bracket_report.json`) gates; this never does.
    "deckcheck.json": "manamap.pilot.validate_deckcheck",
    # WHERE THE DECK LIVES ELSEWHERE (2026-10-09): Moxfield URLs recorded by hand
    # with `deck-link`. Form only — Moxfield 403s every server-side request, so
    # nothing could check reachability — and no STAGES row: optional, hand-written,
    # and absent means the deck is published nowhere.
    "links.json": "manamap.pilot.validate_links",
    # THE CAPTAIN'S LOG (2026-10-18): authored and append-only, gated on FORM the
    # day the survey (`feel`) became a field a figure is computed from. A gate row,
    # never a stage: the log is the pilot's, nothing regenerates it.
    "log.jsonl": "manamap.pilot.validate_log",
    # THE RATING (2026-10-18): ★ coaching over ◆ inputs. A gate row, not a stage —
    # the skeleton is code, the judgment is an agent's, and `/rate-deck` is the
    # loop that writes it. Freshness surfaces through `deck-info`'s next lines.
    "rating.json": "manamap.pilot.validate_rating",
    # The combo report (2026-10-09): the lines a list contains and the ones it is
    # a card short of, both recomputable — gated the day it shipped.
    "combos.json": "manamap.pilot.validate_deck_combos",
    "diagnosis.json": "manamap.pilot.validate_diagnosis",
    # `diagnostic.json` — the vitals — was tracked, written by `diagnose
    # --write`, and reported by nothing: no validator, no freshness test, no row
    # here. It is composed from the goldfish, so it goes stale on every model
    # change, which made it the artifact whose staleness was least visible.
    "diagnostic.json": "manamap.pilot.validate_diagnostic",
    # A branch artifact, and the first one in this map. It is reached because
    # the validator test now recurses into `branches/*` — before that the whole
    # branch tree was gated by nothing.
    "net_change.json": "manamap.pilot.validate_net_change",
    # THE BRANCH READ (2026-12-14): the net-change's findings and the commentary over them.
    "branch_read.json": "manamap.pilot.validate_branch_read",
    # THE CAST PROOFS (2026-10-01): a branch's measurement that the Forge AI plays each
    # of its adds, stamped with the harness it was taken under; `simulate` on a branch
    # seat refuses an add this file does not prove.
    "cast_proofs.json": "manamap.pilot.validate_cast_proofs",
    # THE FORGE HINTS (2026-11-12): tracked since 2026-10-21 with a validator and no
    # place here, so a merge that cut eight hinted cards from sharknado left the file
    # naming them, and nothing said so until `forge-install --generate` refused to run.
    "forge_hints.json": "manamap.pilot.validate_forge_hints",
    # THE LAST TRACKED PILOT ARTIFACT THAT HAD NO GATE. It holds the objective a
    # branch is graded against and the pilot's acceptance of it, and nothing
    # checked either until `propose` shipped.
    "branch.json": "manamap.pilot.validate_branch",
    # THE LAST TRACKED PILOT ARTIFACT THAT HAD NO GATE (#24) — and it held the
    # most load-bearing authored claim in the repo the whole time: `paper`, the
    # assertion that one exact 99 is sleeved, which is the predicate the front
    # door filters on. It earned a gate when it grew `lifecycle`, whose new
    # invariant is that the two cannot both be set.
    "deck_versions.json": "manamap.pilot.validate_deck_versions",
    # THE DECK CONTEXT (PRD v2, 2026-10-07): the document Jarvis reads first.
    # A gate row, not a stage, while the engine/handbook stages still stand;
    # it becomes the deck's one prose stage when they are deleted (Phase 4).
    "CONTEXT.md": "manamap.pilot.validate_context",
    # Candidate watch lists (2026-10-07): sets Sean reviews before anything is staged.
    "watchlist.json": "manamap.pilot.validate_watchlist",
    "engine.json": "manamap.pilot.validate_engine",
    "goldfish_targets.json": "manamap.pilot.validate_goldfish_targets",
    # NOT a lifecycle stage, and that is exactly why it was missing: the test
    # hand-added `GATED["build_plan.json"] = validate_build` because there was
    # no `STAGES` row to hang it on. That left the TEST knowing about a gate the
    # status command did not — the two-maps divergence this map was extracted to
    # end, still open for one artifact. `deck_status` renders a validator with
    # no stage as a GATE row, so it belongs here.
    "build_plan.json": "manamap.pilot.validate_build",
    "log_annotations.json": "manamap.pilot.validate_debrief",
    # A GATE ROW, NOT A STAGE — deliberately. The stage list is the sequence a
    # deck advances through, and a captain's log is not a step toward a finished
    # deck: it is a record of a night, and it does not go stale when the deck
    # changes. Putting it in STAGES would put "N/16" on every deck and mark it
    # incomplete for nights that have not happened.
    "captains_log.json": "manamap.pilot.validate_captains_log",
    # THE DECISION LEDGER — a gate row for the same reason the captain's log is
    # one: a record of decisions is not a step toward a finished deck, and it
    # does not go stale when the list changes. `backfill` wrote the first lines
    # in the commit that registered this, so the entry names an artifact that exists.
    "decisions.jsonl": "manamap.pilot.validate_decisions",
    # The sim debrief's skeleton + prose. A GATE row, not a stage: a deck can be
    # finished without one, and it does not go stale when the list changes —
    # each run inside it says which list it measured.
    "sim_findings.json": "manamap.pilot.validate_sim_findings",
    # THE STUDIES (2026-11-21): the artifact a decision rests on — one question, the
    # facts from every source, the agents' answers, the call and who decided. A GATE
    # row, not a stage, like the ledger: a record of decisions is not a step toward a
    # finished deck. The key is a DIRECTORY; `_validity` runs the module's `main(slug)`,
    # which validates every study in it.
    "studies/": "manamap.pilot.validate_study",
    # The pilot's own claim about how each game ended, joined to the log by id.
    # Authored, tracked, and joined to a file that only grows — the shape that
    # goes quietly wrong, which is why it earned a gate on the day it shipped.
    "log_causes.json": "manamap.pilot.validate_log_causes",
    "pending.json": "manamap.pilot.validate_pending",
    "strategic_frame.json": "manamap.pilot.validate_strategic_frame",
    "tutor_guide.json": "manamap.pilot.validate_tutor_guide",
    # TWO ARTIFACTS THAT HAD NO GATE. `poh_procedures.json` is tracked on six decks and
    # `install_agent` stamps a sha into it, while nothing checked its shape —
    # `validate-poh` reads the RENDERED HTML and cannot see a condition outside the closed
    # vocabulary or a `grounded_in` citing a game nobody played. `pilot_policy.json` had
    # only a load-time raise inside the goldfish, which is a gate on the simulator's path
    # and invisible to this command and to the fleet sweep.
    "poh_procedures.json": "manamap.pilot.validate_poh_procedures",
    # THE PILOT'S KEEP LIST (2026-10-04). Every path that can cut a card refuses one
    # named here; the gate checks each is in the 99, not the commander, with a why.
    "protected.json": "manamap.pilot.validate_protected",
    # THE CHANGE LOG (2026-12-09, roadmap 4.10): one entry per merge, RENDERED from the
    # branches, their studies and measurements; the gate re-renders and compares.
    "CHANGELOG.md": "manamap.pilot.validate_history",
    # `pilot_policy.json` IS NOT HERE YET, and `test_the_registries_name_artifacts_that_
    # exist_on_a_real_deck` is why. No deck has a policy, so an entry for it is
    # indistinguishable from a typo — "either nothing writes it, or the name is wrong", in
    # that test's own words. I argued in the commit that registering the gate before the
    # first file was the point; the test has the better argument, because a dead
    # registration is exactly what this repo has been bitten by before.
    #
    # Policy validation is NOT absent in the meantime: `pilot_policy.validate` raises at
    # load inside the goldfish and `validate-pilot-policy` is a command. Only the row in
    # this map is deferred, and it is one line the moment a deck has a policy.
}

# Two validators reach for the gitignored strategy DB and report every
# `strategy:<id>` citation as an error when it is absent; one reads the corpus
# through `card_pool`. On a fresh clone those are MISSING INPUTS, not defects, so
# they report `unverified` rather than failing — the same distinction
# `tests/conftest.py`'s markers make.
_NEEDS_STRATEGY = {"tutor_guide.json", "diagnosis.json"}
_NEEDS_CORPUS = {"build_plan.json", "deck_recon.json", "candidate_scan.json", "edhrec_cards.json", "watchlist.json"}
#: Recomputed from Forge's card scripts; without them the gate is unverifiable, not red (CI has no Forge).
_NEEDS_FORGE = {"engine.json"}


def _validity(slug, artifact):
    """`(ok, detail)` — None when nothing gates it or the gate cannot run here."""
    import contextlib
    import importlib
    import io

    dotted = VALIDATED.get(artifact)
    if not dotted:
        return None, ""
    from manamap.config import OUTPUT_CSV_PATH, STRATEGY_INDEX_PATH
    if artifact in _NEEDS_STRATEGY and not STRATEGY_INDEX_PATH.exists():
        return None, "gate needs the strategy DB"
    if artifact in _NEEDS_CORPUS and not OUTPUT_CSV_PATH.exists():
        return None, "gate needs the card corpus"
    if artifact in _NEEDS_FORGE:
        from manamap.sim import forge_cards
        if not forge_cards.installed():
            return None, "gate needs Forge's card scripts"

    module = importlib.import_module(dotted)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            module.main(type("Args", (), {"slug": slug})())
    except SystemExit as exit_:
        if exit_.code:
            first = next((ln.strip() for ln in buf.getvalue().splitlines()
                          if ln.strip().startswith("-")), "")
            n = sum(1 for ln in buf.getvalue().splitlines()
                    if ln.strip().startswith("-"))
            return False, f"{n} error(s){': ' + first.lstrip('- ')[:60] if first else ''}"
    except Exception as exc:                      # a broken gate is not a green deck
        return False, f"validator raised {type(exc).__name__}: {exc}"[:90]
    return True, ""


#: FLEET FILES WITH A GATE (2026-10-18). Not per-deck, so not in `VALIDATED` and
#: not a stage: the queue (`validate-queue`) and the fleet analytics artifact
#: (`validate-fleet-analytics`). `deck-status --all` runs each, and
#: `tests/test_validators_actually_fail.py` holds them to the same exit-code
#: contract as the per-deck validators.
FLEET_VALIDATED = {
    "queue.jsonl": "manamap.pilot.validate_queue",
    "fleet/analytics.json": "manamap.pilot.validate_fleet_analytics",
    # OUTCLASSED BY, VALIDATED (2026-12-09, Epic 5): the checker's verdicts and the
    # passes the card viewer shows; the gate re-renders validated.json from the records.
    "outclassed/validated.json": "manamap.pilot.validate_outclassed",
}


def fleet_files():
    """`[(artifact, ok, detail), …]` — each fleet-level gate run once."""
    import contextlib
    import importlib
    import io

    out = []
    for artifact, dotted in FLEET_VALIDATED.items():
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                importlib.import_module(dotted).main(None)
            ok, detail = True, buf.getvalue().strip().splitlines()[-1:] or [""]
        except SystemExit as exc:
            ok = (exc.code in (None, 0))
            detail = buf.getvalue().strip().splitlines()[:1] or [str(exc)]
        out.append((artifact, ok, detail[0] if detail else ""))
    return out


def fleet(live=False):
    """One row per deck. Nine decks and no way to ask "what is outstanding
    everywhere" is the other half of the problem `pending.json` exists for —
    `deck-status` answered it one slug at a time, so nobody ever asked it nine
    times and the fleet picture lived only in a hand-kept PLAN.md table.

    `live` (2026-11-21) skips the decks `regen.is_retired` skips — broken down,
    retired, superseded — whose artifacts are a record nothing regenerates. That
    is the view `make full`'s preflight takes: a gate red on history is a gate nobody
    reads, which the tracked-artifact test learned first."""
    from manamap.config import DECKS_DIR
    from manamap.pilot.validate_pending import summarise
    out = []
    for path in sorted(DECKS_DIR.glob("*/cards.json")):
        slug = path.parent.name
        if live:
            from manamap.pilot.regen import is_retired
            if is_retired(slug):
                continue
        rows = status(slug)
        # Name the ARTIFACT, not the stage: a gate row has no stage and reported as
        # "FAILS ITS GATE: —", which tells a reader nothing about what to fix.
        def _name(r):
            return r["stage"] if r["stage"] != "—" else r["artifact"]
        stale = [_name(r) for r in rows if r["state"] == "STALE"]
        invalid = [_name(r) for r in rows if r["state"] == "INVALID"]
        # Gates are not stages — counting them makes a deck with MORE evidence look
        # less finished. Same rule the single-deck view follows. A stage the
        # deck's format cannot have (`n/a`) is not in the denominator either.
        stage_rows = [r for r in rows if r["stage"] != "—" and r["state"] != "n/a"]
        try:
            pend = summarise(slug)
        except Exception:
            pend = {"open": 0, "applied": 0, "partial": 0}
        out.append({
            "slug": slug,
            "done": sum(1 for r in stage_rows if r["state"] == "present"),
            "total": len(stage_rows),
            "stale": stale,
            "invalid": invalid,
            "pending_open": pend["open"],
            "pending_applied": pend["applied"],
            "pending_partial": pend["partial"],
        })
    return out


def _fleet_main(args):
    live = bool(getattr(args, "live", False))
    # `fleet()` with no argument when not live: a test patches `fleet` with a
    # zero-argument stand-in, and the default path must still reach it.
    rows = fleet(live=True) if live else fleet()
    if getattr(args, "as_json", False):
        print(json.dumps({"decks": rows}, indent=2))
        return
    print(f"FLEET STATUS — {len(rows)} {'live ' if live else ''}decks\n")
    print(f"  {'deck':18}{'stages':>9}{'stale':>7}{'FAIL':>6}{'queued':>8}   notes")
    for r in rows:
        q = r["pending_open"] + r["pending_partial"]
        note = []
        if r["stale"]:
            note.append("STALE: " + ", ".join(r["stale"]))
        if r["invalid"]:
            note.append("FAILS ITS GATE: " + ", ".join(r["invalid"]))
        if r["pending_applied"]:
            note.append(f"{r['pending_applied']} queued entry now applied — delete it")
        print(f"  {r['slug']:18}{r['done']:>4}/{r['total']:<4}{len(r['stale']):>7}"
              f"{len(r['invalid']):>6}{q:>8}   {'; '.join(note)}")
    tot_stale = sum(len(r["stale"]) for r in rows)
    tot_bad = sum(len(r["invalid"]) for r in rows)
    tot_q = sum(r["pending_open"] + r["pending_partial"] for r in rows)
    print(f"\n  {tot_stale} stale, {tot_bad} failing their own gate, "
          f"{tot_q} queued change(s) across the fleet")
    files = fleet_files()
    print("\n  FLEET FILES")
    for artifact, ok, detail in files:
        print(f"  {'OK  ' if ok else 'FAIL'} {artifact:24} {detail}")
    # STALE IS A STATE, INVALID IS A DEFECT. The live view (the preflight) reds only
    # on a gate that fails: a strategic frame or an engine model written for an older
    # list is agent work waiting for a spawn — "a scheduling decision that should be
    # visible in the tree rather than a red suite everyone learns to scroll past"
    # (tests/test_pilot_tracked_artifacts_validate.py) — and it is listed above.
    errors = ([] if live else
              [f"{r['slug']}: {st} is STALE" for r in rows for st in r["stale"]])
    errors += [f"{r['slug']}: {bad} FAILS its validator" for r in rows for bad in r["invalid"]]
    errors += [f"{artifact} FAILS its validator" for artifact, ok, _d in files if not ok]
    report_errors("fleet status", errors,
                  f"OK   {len(rows)} decks, nothing stale, nothing failing a gate, "
                  f"{tot_q} change(s) queued")


def main(args):
    if getattr(args, "all_decks", False):
        return _fleet_main(args)
    if not args.slug:
        raise SystemExit("deck-status needs a slug, or --all for the fleet view.")
    rows = status(args.slug)
    if getattr(args, "as_json", False):
        print(json.dumps({"slug": args.slug, "stages": rows}, indent=2))
        return

    mark = {"present": "OK  ", "missing": "  --", "STALE": "STALE",
            "INVALID": "FAIL", "unverified": " ?  ",
            # A gated artifact that is not a lifecycle stage — it passed its gate
            # but is not a step in building a deck, so it must not read as one.
            "gate": "GATE",
            # A stage the deck's FORMAT cannot have — see `applies`. Not missing:
            # a Modern deck is not incomplete for lacking a goldfish.
            "n/a": "n/a "}
    print(f"DECK STATUS — {args.slug}")
    # Which list this is. Derived from git on demand; a deck outside a repo
    # reports nothing rather than guessing.
    try:
        from manamap.pilot.deck_versions import report as _versions
        vdoc = _versions(args.slug)
        if vdoc["versions"]:
            cur = vdoc["current_version"]
            v = next((x for x in vdoc["versions"] if x["version"] == cur), None)
            if v:
                tag_s = f" [{', '.join(v['tags'])}]" if v["tags"] else ""
                print(f"  version V{cur} of {len(vdoc['versions'])} · {v['first_date']} · "
                      f"{v['games']} game(s) logged{tag_s}")
            else:
                print(f"  version: uncommitted working list "
                      f"({len(vdoc['versions'])} committed)")
    except Exception:                    # noqa: BLE001 — a header, never a gate
        pass
    print()
    for row in rows:
        flag = " NEW" if row["new"] and row["state"] == "missing" else ""
        print(f"  {mark[row['state']]:6s} {row['stage']:11s} {row['artifact']:24s}"
              f" {row['detail']}{flag}")
        if row["state"] == "missing" and row["new"]:
            print(f"         ^ added 2026-08 — a deck built before it does not have it")
        # THE FIGURE YOU ARE ABOUT TO QUOTE IS ABOUT ANOTHER LIST. Said here,
        # where the run count is, rather than left for a reader to derive from
        # a sha they were never shown.
        if (row["stage"] == "sim" and row.get("runs")
                and row.get("runs_on_current_list") == 0):
            print(f"         ! no Forge run describes the list in cards.json — "
                  f"every simulated figure for this deck is about an older list; "
                  f"`manamap pilot simulate {args.slug} --pod standard-v3 --games N`")

    # Gate rows are NOT stages — they are artifacts that have a validator but no
    # step in building a deck. Counting them would make "13/15" become "13/17" and
    # a deck look less finished for having MORE evidence, which is backwards.
    # An `n/a` row leaves the denominator too: elves reads N/14, not N/19 with
    # five stages it can never have.
    stages = [r for r in rows if r["stage"] != "—" and r["state"] != "n/a"]
    done = sum(1 for r in stages if r["state"] == "present")
    na = [r["stage"] for r in rows if r["state"] == "n/a"]
    print(f"\n  {done}/{len(stages)} stages complete"
          + (f" · {len(na)} not measured for this format ({', '.join(na)})" if na else ""))

    # Deliberately NOT a STAGES row: a queued change is intent, not a lifecycle
    # stage, and must not move the completeness count. An APPLIED entry is the
    # queue erasing itself — git owns the change now, so the entry goes.
    from manamap.pilot.validate_pending import summarise
    pend = summarise(args.slug)
    if pend["entries"]:
        bits = [f"{pend['open']} open"]
        if pend["partial"]:
            bits.append(f"{pend['partial']} partial")
        if pend["applied"]:
            bits.append(f"{pend['applied']} APPLIED (delete the entry)")
        print(f"  pending.json: {', '.join(bits)}")

    # AN OLDER MODEL IS A STATE, NOT AN ERROR (2026-10-21): said once, with the
    # command that re-reads the deck when the pilot wants it, and the exit code
    # untouched. A red board here is what used to force a fleet regen on every
    # model edit.
    older = [r for r in rows if r.get("older_model")]
    if older:
        om = older[0]["older_model"]
        print(f"  ! measured under an older simulator: "
              f"{', '.join(r['stage'] for r in older)} — model {om['stamp'][:12]}, "
              f"the simulator is {om['current'][:12]}. The figures were right when "
              f"taken; `manamap pilot regen --slug {args.slug}` re-reads them when "
              f"you want, never on its own.")

    # Staleness is an ERROR; incompleteness is a state. A half-built deck is a
    # deck in progress; a deck whose artifacts disagree about which decklist they
    # describe is one that will publish a wrong number.
    errors = [f"{r['stage']} ({r['artifact']}) is STALE — {r['detail']}"
              for r in rows if r["state"] == "STALE"]
    # An artifact that fails its own gate is a published error, not a warning.
    errors += [f"{r['stage']} ({r['artifact']}) FAILS its validator — {r['detail']}"
               for r in rows if r["state"] == "INVALID"]
    missing_required = [r["stage"] for r in rows
                        if r["required"] and r["state"] == "missing"]
    errors += [f"{s} is required and absent" for s in missing_required]
    report_errors(f"deck status for {args.slug}", errors,
                  f"OK   {args.slug} — nothing stale, "
                  f"{done}/{len(stages)} lifecycle stages present")


if __name__ == "__main__":
    raise SystemExit("Run via `manamap pilot deck-status <slug>`.")
