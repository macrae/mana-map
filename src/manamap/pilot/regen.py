"""Pilot: regenerate the fleet's derived artifacts, in dependency order.

THERE WAS NO COMMAND FOR THIS. A model change stales every deck's figures, and
the only way to rebuild them was a hand-written shell loop per artifact — one
was written during the fetchland fix on 2026-08-30 and broke twice on zsh
globbing before it ran. A loop nobody keeps is a loop that is wrong when it
matters, and it ran serially: ~125s of goldfish alone.

PARALLEL ACROSS TARGETS, NEVER WITHIN ONE. Each deck's `goldfish.run` threads a
single `random.Random(seed)` through all 10,000 games in sequence, so chunking
the games would move every published figure. Chunking the DECKS moves nothing:
each target constructs its own generator from the same seed and writes only its
own directory. The output is bit-identical to the serial run, and this module
has a test that says so.

STAGES ARE A BARRIER, and the order is not decoration. `mana_analysis` embeds
goldfish figures, `net_change` reads the deck's diagnostic, `deck-info` composes
everything. Running a later stage against an earlier stage's stale output is
exactly the "measured against the wrong list" class this repo has already paid
for, so each stage completes before the next begins.

RETIRED DECKS ARE SKIPPED, matching the freshness gates: their artifacts are
history, not claims, and regenerating a document about a deck nobody will
shuffle only churns the tree.

DECIDED BRANCHES ARE SKIPPED TOO, AND A BARE `regen` IS DECK-SCOPED (2026-10-21).
Builds are LAZY: the deck the pilot is iterating is the only thing that rebuilds
in his loop (`--slug`); a merged or rejected branch is history and its
measurement is the ledger's record (`deck_branch.is_decided`); the fleet catches
up with `--fleet` at a release or on his word; a stale model stamp elsewhere is a
state `deck-status` reports, never a reason to rebuild. Measured the morning it
changed: a model edit regenerated 182 targets in 8 minutes, about 100 of them
re-measuring experiments already decided, and the pilot killed the handbook
rebuild chained onto it — "every single change kicking off a full build is too
intensive ... severely impacts cycle time".

A 60-CARD DECK SKIPS THE GOLDFISH STAGES AND SAYS SO (2026-10-09). The goldfish
and everything read off it are Commander-only (`COMMANDER_ONLY_STAGES`); a
Modern deck still gets `mana-analysis`, `deck-combos`, `deck-info` and its Deck
Context, and the plan prints `SKIPPED goldfish elves — not modelled for Modern`
for the rest.
"""

import concurrent.futures
import contextlib
import importlib
import io
import time


from manamap import config
from manamap.pilot.common import deck_lifecycle
from manamap.progress import Progress


class _Args:
    """A parsed-args stand-in; every producer's `main` takes one of these."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):        # unset flags read as absent, not error
        return None


#: (stage, artifact, module, extra kwargs for main's Args, branch_only,
#: commander_only), in DEPENDENCY ORDER.
#: `branch_only` marks a stage that exists for candidate lists and not for the
#: deck itself — `net-change` compares a branch AGAINST the deck, so there is
#: nothing for it to say about the deck alone.
#: `commander_only` marks a stage the goldfish underwrites. The goldfish seats a
#: commander in the command zone, deals against a table and reads authored rates
#: for that table (docs/simulation.md), so a 60-card deck — `formats.for_deck`
#: says `commanders == 0` — has nothing for it to measure, and `diagnose`,
#: `benchmark` and `net-change` are all readings OF a goldfish run. `plan()`
#: drops those targets and `run()` SAYS it did: "not modelled for Modern" in the
#: echo, rather than a stage that silently never arrives — absent means absent.
STAGES = (
    # FIRST, and a pure function of cards.json plus the corpus: the bracket
    # floor stamps the list it read since 2026-10-17, so it is stale-checkable
    # and must be rebuilt like everything else `deck-info` composes. Its
    # `target` survives a rebuild: `bracket.main` re-reads it from the file.
    # A REPORT HERE, NEVER A GATE (2026-12-17): over its target the stage exited 1 and the
    # whole re-read stopped, so sleeved Heliod (floor 4, target 3, on the pilot's word until
    # clash-v1) went unmeasured night after night. `within_target` says it; `bracket-check`
    # at the command line still gates.
    ("bracket", "bracket_report.json", "manamap.pilot.bracket", {"gate": False}, False, True),
    ("goldfish", "goldfish_metrics.json", "manamap.pilot.goldfish", {}, False, True),
    ("mana-analysis", "mana_analysis.json", "manamap.pilot.mana_analysis", {}, False, False),
    ("deck-combos", "combos.json", "manamap.pilot.deck_combos", {"write": True}, False, False),
    ("net-change", "net_change.json", "manamap.pilot.net_change", {"write": True}, True, True),
    ("diagnose", "diagnostic.json", "manamap.pilot.diagnostic", {"write": True}, False, True),
    ("benchmark", "benchmark.json", "manamap.pilot.benchmark", {}, False, True),
    # THE SIMULATED RUNS' SKELETON (2026-11-24), after the goldfish it reads: a card's "never
    # cast" share is judged against the natural draws the deck's goldfish expects, so every
    # re-measure moved it and left the tracked file stale for the push gate to catch (Edgar,
    # three runs, `played_share`). Refresh only, where the file exists; the prose carries over.
    ("sim-findings", "sim_findings.json", "manamap.pilot.pilot_findings", {"write": True},
     False, False),
    ("deck-info", "info.json", "manamap.pilot.deck_info", {"write": True}, False, False),
    # LAST, after everything it quotes: the Deck Context's generated blocks are
    # rendered from compose() and the version report. Refresh only — a missing
    # CONTEXT.md is the Keeper's to seed, never the regen's to invent.
    ("context", "CONTEXT.md", "manamap.pilot.deck_context", {"refresh": True}, False, False),
)

#: THE FLEET STAGE (2026-10-18): one target, run once, AFTER every per-deck
#: stage, because it reads what they wrote (info.json, benchmark.json, the
#: diagnostic, the DTI file, the log). Not a `STAGES` row — those are per-deck
#: targets — and never skipped by format: the artifact describes the fleet.
FLEET_STAGES = (
    ("fleet-analytics", "fleet/analytics.json", "manamap.pilot.fleet_analytics", {"write": True}),
)
FLEET_STAGE_NAMES = tuple(s[0] for s in FLEET_STAGES)
STAGE_NAMES = tuple(s[0] for s in STAGES) + FLEET_STAGE_NAMES
COMMANDER_ONLY_STAGES = frozenset(s[0] for s in STAGES if s[5])


def deck_format(slug):
    """The deck's `FormatSpec`, through THE resolver (`formats.for_deck`).

    A branch inherits its deck's format, so the deck-level answer is the only
    one `plan()` needs. Imported lazily for the same reason `is_pinned` is.
    """
    from manamap.pilot import formats

    return formats.for_deck(slug)


def is_retired(slug):
    """Reuses `common.deck_lifecycle` — the authored identity, one home.

    It returns None for a deck with no `issue.json`, which is most of them now
    that the magazine is legacy. None means "nothing was declared", which is not
    retired.
    """
    life = deck_lifecycle(slug)
    return bool(life and life[0])


#: An artifact a LIVE deck should have even when it does not yet, keyed to the
#: file that proves the deck is real enough to measure.
#:
#: WHY THIS EXISTS. `targets()` used to return only places the artifact ALREADY
#: existed, which makes `regen` a refresher that can never bootstrap: a deck
#: missing `diagnostic.json` was skipped by the `diagnose` stage forever, in
#: silence, and `deck-status` reported the file as a bare GATE with nothing
#: saying why it never arrived. Two of the three PINNED decks were in that state
#: — goblin-storm and edgar-vampires — so the dossier's vitals section and the
#: cover sheet's engine-health word were absent on decks that are sleeved and
#: played. A refresher that cannot create is a refresher that hides its own
#: gaps.
#:
#: Deliberately narrow in two directions.
#:
#: ONLY PURELY-DERIVED ARTIFACTS. Nothing authored, nothing an agent writes,
#: nothing that needs a branch — creating one of those would be the tool
#: inventing a claim rather than recomputing one.
#:
#: AND ONLY ON A SLEEVED DECK — for CREATION, which is the half this constant
#: governs. A deck pinned in paper is one the pilot plays, so a missing
#: measurement is a gap to fill. A deck on the bench is malleable: it changes
#: daily, nobody has said it exists in cardboard, and MINTING a new artifact
#: there would be the tool deciding that a list which will be different tomorrow
#: deserves a tracked figure. That judgement is the pilot's.
#:
#: REFRESHING AN ARTIFACT THAT ALREADY EXISTS IS A DIFFERENT QUESTION, and
#: conflating the two cost three red cases on 2026-09-26. See `targets()`.
BOOTSTRAP = {"diagnostic.json": "goldfish_metrics.json",
             # A Commander list with a cards.json has lines in it or it does not;
             # the report is a pure function of the list and the combo file.
             "combos.json": "cards.json",
             # The floor, likewise: a pure function of the list and the corpus.
             "bracket_report.json": "cards.json"}


def is_pinned(slug):
    """Is this deck SLEEVED — built in paper, and therefore built automatically?

    Reads the paper lock, the one authored claim about cardboard, through the
    module that owns it. Not a second predicate: `deck_versions.paper` is where
    "this exact 99 is in sleeves" lives.
    """
    from manamap.pilot import deck_versions

    return bool(deck_versions.paper(slug))


def targets(artifact, slug=None, include_branches=True, skip_branches=()):
    """`(slug, branch)` for every place this artifact is tracked, OPEN branches too.

    `include_branches=False` leaves the branches out — the in-place edit's
    rebuild (`deck_edit.rebuild`), where the deck's own list moved and its
    branches' measurements are the save's job, not every edit's. A DECIDED
    branch (merged or rejected, `deck_branch.is_decided`) is never a target:
    its measurement is the record of the decision, and re-measuring a merged
    one against the list it became reads every delta as zero (known-issue 28).
    `skip_branches` names branches the caller knows are decided before their
    file says so — `merge` writes `merged` after the chain runs.

    EVERY LIVE DECK IS REFRESHED; ONLY A SLEEVED ONE IS BOOTSTRAPPED. Those are
    two questions and this function used to answer them with one gate:

        REFRESH — the artifact ALREADY EXISTS. It is tracked, committed, and a
        freshness test already recomputes it and compares byte for byte. Leaving
        it stale is not restraint, it is a red board nobody asked for. Sleeved or
        on the bench, if the file is there it gets rebuilt.

        BOOTSTRAP — the artifact is MISSING. Creating one is a judgement that
        this list deserves a tracked figure, and on a malleable bench deck that
        judgement is the pilot's. Still sleeved-only, via `BOOTSTRAP`.

        ARCHIVE — a retired or broken-down deck is history either way. Its
        artifacts are frozen as published and `is_retired` skips it first.

    WHY THIS CHANGED, 2026-09-26. The old rule read "a bare `regen` touches only
    what is in sleeves", justified by not wanting "a freshness gate on work in
    progress". THE GATE WAS ALREADY THERE: `test_pilot_artifact_freshness`
    recomputes `goldfish_metrics.json`, `mana_analysis.json` and `info.json` for
    all EIGHT live decks, `emiel-blink` and `meren-recursion` among them, and
    `test_the_fleet_is_stamped_with_the_model_that_is_running` checks every deck
    that is not retired. So the split bought none of the protection it described
    and cost real staleness: a prose edit to `MODEL_ASSUMPTIONS` moved
    `meta.model_version`, `regen` rebuilt 33 of 36 artifacts, and the suite went
    red on the two bench decks it had skipped — then red again one stage down on
    their `info.json`, which is composed from the goldfish. The fix for a stale
    tracked artifact cannot be a hand-run list in a doc.

    Naming a slug still scopes to THAT DECK ONLY, which is what `--slug` is for.
    """
    if not config.DECKS_DIR.is_dir():
        return []
    needs = BOOTSTRAP.get(artifact)
    out = []
    for deck in sorted(config.DECKS_DIR.iterdir()):
        if not deck.is_dir() or is_retired(deck.name):
            continue
        # NAMED = this deck only. Unnamed = every live deck, because an artifact
        # that exists is an artifact something already gates.
        if slug is not None and deck.name != slug:
            continue
        # CREATION is still the pinned-only half — see BOOTSTRAP's comment.
        bootstrappable = needs and (deck / needs).exists() and is_pinned(deck.name)
        if (deck / artifact).exists() or bootstrappable:
            out.append((deck.name, None))
        for branch in (sorted((deck / "branches").glob("*")) if include_branches else ()):
            # NOT bootstrapped on a branch. A branch is a candidate list, and
            # creating a measurement it never asked for is work nobody ordered.
            if not (branch.is_dir() and (branch / artifact).exists()):
                continue
            if branch.name in skip_branches or _decided(deck.name, branch.name):
                continue
            out.append((deck.name, branch.name))
    return out


def _decided(slug, branch):
    """`deck_branch.is_decided`, imported late: `deck_branch` imports this module."""
    from manamap.pilot import deck_branch
    return deck_branch.is_decided(slug, branch)


def plan(only=None, slug=None, include_branches=True, skip=(), skip_branches=()):
    """`[(stage, module, kwargs, [(slug, branch), …]), …]` — what would run.

    `slug` is passed THROUGH to `targets`, not just used to filter its result.
    Without a slug the PLAN covers every live deck (planning is free; `run`
    needs `fleet=True` to execute that); with one it sees whatever deck was
    named. Filtering afterwards would have made `regen --slug heliod` return
    nothing at all on a bench deck, which is the opposite of what naming a deck
    means.
    """
    return _plan(only, slug, include_branches, tuple(skip), tuple(skip_branches))[0]


def skipped(only=None, slug=None):
    """`[(stage, slug, format name), …]` — the commander-only stages a 60-card
    deck in scope will never get, so a reader of the plan sees the gap named
    rather than inferring it from a stage that is not listed."""
    return _plan(only, slug)[1]


def _plan(only, slug, include_branches=True, skip=(), skip_branches=()):
    """`(rows, skipped)`. One walk, because the skips are the rows' complement.

    A commander-only stage is SKIPPED for every live deck in scope whose format
    seats no commander — whether or not it holds the artifact. Holding one would
    be a defect (nothing writes a goldfish for a Modern deck) and is dropped
    from the plan the same way, rather than regenerated into a figure the
    format cannot mean.
    """
    rows, skips = [], []
    no_commander = {}
    for stage, artifact, module, kwargs, branch_only, commander_only in STAGES:
        if only and stage not in only:
            continue
        # `skip` names stages the caller has ALREADY run, or runs itself:
        # `deck_edit.rebuild` runs the goldfish and mana-analysis in its chain
        # and the Deck Context last; `deck-branch merge` runs its chain first.
        if stage in skip:
            continue
        found = [t for t in targets(artifact, slug=slug, include_branches=include_branches,
                                    skip_branches=skip_branches)
                 if not (branch_only and t[1] is None)]
        if commander_only:
            for deck_slug in _live_decks(slug):
                if deck_slug not in no_commander:
                    spec = deck_format(deck_slug)
                    no_commander[deck_slug] = spec.name if not spec.commanders else None
                if no_commander[deck_slug]:
                    skips.append((stage, deck_slug, no_commander[deck_slug]))
            found = [t for t in found if not no_commander.get(t[0])]
        if found:
            rows.append((stage, module, kwargs, found))
    return rows, skips


def _live_decks(slug=None):
    """Every deck `targets()` would consider — a `cards.json`, not retired — or
    the one named. The same gate as `targets`, so a skip is reported for exactly
    the decks a stage could otherwise have run on."""
    if not config.DECKS_DIR.is_dir():
        return []
    return [d.name for d in sorted(config.DECKS_DIR.iterdir())
            if d.is_dir() and (d / "cards.json").exists()
            and not is_retired(d.name)
            and (slug is None or d.name == slug)]


def _one(job):
    """Run one producer. Module-level and picklable, for the process pool."""
    module, kwargs, slug, branch = job
    started = time.time()
    try:
        args = _Args(slug=slug, branch=branch, **kwargs)
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            importlib.import_module(module).main(args)
        return (slug, branch, None, time.time() - started)
    except BaseException as exc:                    # noqa: BLE001 - reported
        return (slug, branch, f"{type(exc).__name__}: {exc}", time.time() - started)


class ScopeError(ValueError):
    """A bare `regen` with no deck named and no `--fleet`: refused, with the spellings."""


def run(only=None, slug=None, jobs=None, dry_run=False, echo=print,
        include_branches=True, skip=(), skip_branches=(), fleet=False):
    """Regenerate, stage by stage. Returns `{"failures": [...], "seconds": n}`.

    `include_branches=False` refreshes the deck alone, never its branches;
    `skip` leaves out stages the caller runs itself; `skip_branches` names
    branches the caller knows are decided. All refresh only artifacts that
    already exist, like every slug-scoped run (`targets`).

    DECK-SCOPED BY DEFAULT (2026-10-21). No `slug` and no `fleet` is refused:
    the fleet-wide rebuild is the pilot's explicit act (`regen --fleet`), at a
    release or on his word, never the side effect of a model edit in his loop.
    `--only fleet-analytics` alone is the one bare spelling that still means
    something (the fleet artifact is one file) and is allowed through.
    """
    unknown = sorted(set(skip) - set(STAGE_NAMES))
    if unknown:
        raise ValueError(f"skip: unknown stage(s) {', '.join(unknown)}")
    only_fleet_stage = bool(only) and set(only) <= set(FLEET_STAGE_NAMES)
    # A DRY RUN IS A PLAN, and planning the fleet is free: `regen --dry-run`
    # with nothing named prints what `--fleet` would do and writes nothing.
    if slug is None and not fleet and not only_fleet_stage and not dry_run:
        live = ", ".join(_live_decks()) or "none"
        raise ScopeError(
            "regen is deck-scoped: name the deck you are iterating with "
            "`--slug <deck>`, or `--fleet` to rebuild every live deck (a release, "
            f"or the pilot's word — never a model edit's side effect). Live: {live}")
    rows, skips = _plan(only, slug, include_branches, tuple(skip), tuple(skip_branches))
    # THE FLEET STAGE runs on a `--fleet` regen or when asked for by name
    # (`--only fleet-analytics`). A deck-scoped run leaves it alone and says so:
    # the fleet artifact is one file over every deck, and rebuilding it for one
    # deck's row is the eager habit this module stopped having. Only when the
    # tracked artifact already exists — REFRESH, never BOOTSTRAP, like every
    # other stage — and never from a caller's `skip`.
    fleet_rows = [(stage, module, kwargs) for stage, _art, module, kwargs in FLEET_STAGES
                  if (fleet or (only and stage in only)) and stage not in skip
                  and config.FLEET_ANALYTICS_PATH.exists()]
    if not fleet_rows and slug is not None and not only and config.FLEET_ANALYTICS_PATH.exists():
        echo("  fleet analytics not rebuilt — `regen --fleet`, or "
             "`manamap pilot fleet-analytics --write`")
    # A stage a deck's format cannot have, said out loud. Not a failure and not
    # a target: a 60-card deck is not incomplete for lacking a goldfish.
    for stage, s, fmt in skips:
        echo(f"  SKIPPED {stage} {s} — not modelled for {fmt}")
    if not rows and not fleet_rows:
        echo("  nothing to regenerate — no tracked artifacts matched")
        return {"failures": [], "seconds": 0.0, "ran": 0, "skipped": skips}

    total = sum(len(t) for _s, _m, _k, t in rows) + len(fleet_rows)
    echo(f"REGEN — {total} target(s) across {len(rows)} stage(s)"
         + (f", deck {slug}" if slug else "")
         + (f", {jobs} job(s)" if jobs and not dry_run else ""))
    if dry_run:
        for stage, _module, _kwargs, found in rows:
            echo(f"\n  {stage}  ({len(found)})")
            for s, b in found:
                echo(f"    {s}" + (f"@{b}" if b else ""))
        for stage, _module, _kwargs in fleet_rows:
            echo(f"\n  {stage}  (1)\n    fleet")
        echo("\n  --dry-run: nothing was written")
        return {"failures": [], "seconds": 0.0, "ran": 0, "skipped": skips}

    failures, began = [], time.time()
    progress = Progress("regen" + (f" {slug}" if slug else ""), total=total,
                        unit="targets").start()
    for stage, module, kwargs, found in rows:
        echo(f"\n  {stage}  ({len(found)})")
        jobs_list = [(module, kwargs, s, b) for s, b in found]
        started = time.time()
        progress.set(detail=stage)
        # A pool of ONE runs in-process: cheaper for a single target, and it
        # keeps `--slug` debuggable because a traceback is not pickled.
        if jobs == 1 or len(jobs_list) == 1:
            results = []
            for j in jobs_list:
                results.append(_one(j))
                progress.advance(failed=int(results[-1][2] is not None))
        else:
            # Collected as each target FINISHES (so the progress moves), then
            # put back in job order: the printed report is unchanged.
            results = [None] * len(jobs_list)
            with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as pool:
                futures = {pool.submit(_one, j): i for i, j in enumerate(jobs_list)}
                for fut in concurrent.futures.as_completed(futures):
                    results[futures[fut]] = fut.result()
                    progress.advance(failed=int(results[futures[fut]][2] is not None))
        for s, b, error, seconds in results:
            name = s + (f"@{b}" if b else "")
            if error:
                failures.append((stage, name, error))
                echo(f"    {name:34} FAILED  {error}")
            else:
                echo(f"    {name:34} ok      {seconds:5.1f}s")
        echo(f"    {'':34} stage    {time.time() - started:5.1f}s")

    for stage, module, kwargs in fleet_rows:
        echo(f"\n  {stage}  (1)")
        progress.set(detail=stage)
        s, b, error, secs = _one((module, kwargs, None, None))
        progress.advance(failed=int(error is not None))
        if error:
            failures.append((stage, "fleet", error))
            echo(f"    {'fleet':34} FAILED  {error}")
        else:
            echo(f"    {'fleet':34} ok      {secs:5.1f}s")
        echo(f"    {'':34} stage    {secs:5.1f}s")

    seconds = time.time() - began
    progress.finish(ok=not failures)
    echo(f"\n  {total} target(s) in {seconds:.1f}s"
         + (f" — {len(failures)} FAILED" if failures else ""))
    if failures:
        echo("\n  FAILURES")
        for stage, name, error in failures:
            echo(f"    {stage:16} {name:28} {error}")
    return {"failures": failures, "seconds": seconds, "ran": total, "skipped": skips}


def main(args):
    only = getattr(args, "only", None)
    only = [only] if isinstance(only, str) else only
    if only:
        unknown = sorted(set(only) - set(STAGE_NAMES))
        if unknown:
            raise SystemExit(
                f"--only: unknown stage(s) {', '.join(unknown)}. Pick from: "
                + ", ".join(STAGE_NAMES))
    try:
        result = run(only=only,
                     slug=getattr(args, "slug", None),
                     jobs=getattr(args, "jobs", None),
                     dry_run=bool(getattr(args, "dry_run", False)),
                     fleet=bool(getattr(args, "fleet", False)))
    except ScopeError as exc:
        raise SystemExit(str(exc))
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    raise SystemExit("Run via `manamap pilot regen`.")
