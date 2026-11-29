"""Every tracked agent artifact must pass its own validator.

Nothing asserted this, and the gap was not theoretical. `considering.json` on
edgar-vampires and hapatra sat in the tree FAILING `validate-considering` — each
claiming an obsolescence the rebuilt `obsolescence_index.json` no longer
supports — while `cache-status` reported `the-ten` as **HIT, inputs unchanged**.

That is worse than a stale artifact. A HIT actively says "do not regenerate", so
the cache was defending a broken file. The routine had been re-blessed rather
than re-spawned after the 2026-07-31 index rebuild, on the reasoning that
nothing in it quoted a synergy rank numerically — true, and it missed that this
artifact makes obsolescence claims the validator re-checks. CLAUDE.md's own rule
covers the case ("if a future MISS touches a routine whose output cites the
changed artifact, re-spawn it"); the judgment call simply went the wrong way.

A validator is only a gate if something runs it. This runs all of them, over
everything tracked, every time.
"""

import importlib

import pytest

from manamap.config import (CARD_ROLES_PATH, COMBO_DETAILS_PATH, DECKS_DIR,
                            OBSOLESCENCE_INDEX_PATH, OUTPUT_CSV_PATH,
                            STRATEGY_DOC_PATH, STRATEGY_INDEX_PATH,
                            SYNERGY_GRAPH_PATH)
from manamap.pilot.deck_status import VALIDATED
from manamap.pilot import (
    validate_build,
    validate_candidate_scan,
    validate_cast_proofs,
    validate_deck,
    validate_deck_map,
    validate_diagnosis,
    validate_engine,
    validate_goldfish_targets,
    validate_prescription,
    validate_stack,
    validate_strategic_frame,
    validate_tutor_guide,
    validate_edhrec_cards,
)

from manamap.pilot import deck_branch

from conftest import is_retired, module_closure, requires_branch, requires_deck

# Everything a validator in GATED can read. The CODE half is DERIVED from the
# validators themselves — `module_closure` walks their syntax trees, so a change
# to a module none of them reaches no longer re-runs 165 cases. It replaced
# `(SRC,)`, and before that a hand-traced list that was wrong in nine modules;
# `tests/test_conftest_cache.py` holds the derivation to reality.
#
# The rest is the tracked global artifacts the deck validators reach for — role
# tags, the two graphs, the combo records, the corpus and the strategy doc. Listed
# rather than digesting `data/`, which is 326 MB and mostly irrelevant.
#: EVERY validator this file drives, as MODULES — the closure's roots, DERIVED from
#: `deck_status.VALIDATED`, the registry `GATED` below is built from too.
#:
#: It was a hand-written tuple of thirteen, and the registry held twenty-five: the
#: other twelve (validate_branch, brief, captains_log, debrief, decisions,
#: deck_versions, diagnostic, log_causes, net_change, poh_procedures, protected,
#: recon, sim_findings) were outside the key, so an edit to one of them was served
#: a cached PASS it never earned (found 2026-10-05). Derived, the two cannot drift.
#: `validate_prescription` is a driver of diagnosis checks with no artifact row.
_VALIDATORS = tuple(sorted({importlib.import_module(dotted) for dotted in VALIDATED.values()}
                           | {validate_prescription}, key=lambda m: m.__name__))

INPUTS = (*module_closure(*_VALIDATORS), CARD_ROLES_PATH, COMBO_DETAILS_PATH,
          OBSOLESCENCE_INDEX_PATH, OUTPUT_CSV_PATH, STRATEGY_DOC_PATH,
          SYNERGY_GRAPH_PATH)

# artifact filename -> module exposing main(args) taking a slug.
#
# The map now lives in `deck_status.VALIDATED` and is imported rather than
# restated. It was duplicated here for one cycle, which meant the TEST knew
# which artifacts had gates while `deck-status` — the command the runbook says
# to run first, every time — did not, and reported a deck green while
# `validate-issue` failed on it in the same second. Two maps that can disagree
# about what is gated is the same class of defect as two records of what is
# applied.
#
# `build_plan.json` is gated here only: it is not a lifecycle stage, so it has
# no `STAGES` row for `deck-status` to hang a verdict on.
GATED = {name: importlib.import_module(dotted)
         for name, dotted in VALIDATED.items()}


def test_the_cache_key_covers_every_registered_validator():
    """THE KEY IS THE REGISTRY. A validator module outside `INPUTS` is a cached pass
    the test never earned — twelve were, until 2026-10-05."""
    roots = {m.__file__ for m in _VALIDATORS}
    for dotted in VALIDATED.values():
        path = importlib.import_module(dotted).__file__
        assert path in roots and any(str(i) == path for i in INPUTS), dotted


def test_the_test_does_not_know_about_a_gate_the_status_command_lacks():
    """THE HAND-PATCH IS GONE, AND THIS KEEPS IT GONE.

    `GATED["build_plan.json"] = validate_build` used to sit here, so the TEST
    knew about a gate `deck-status` did not — the exact two-maps divergence the
    `VALIDATED` map was extracted to end, left open for one artifact. Any future
    addition goes in `deck_status.VALIDATED` where both readers see it.
    """
    assert "build_plan.json" in VALIDATED
    assert set(GATED) == set(VALIDATED)

# Every one of these reads the corpus through `card_pool`, the only reader of the
# gitignored `cards.csv`: `validate_build` for the declared pool, `validate_recon`
# to prove every named card is real, legal and in identity, and `validate_deck` /
# `validate_brief` to resolve names and colour identity at all.
#
# `cards.json` AND `brief.json` WERE MISSING and it cost CI 39 of its 242
# failures. `card_pool.load_pool()` returns None with no corpus BY DESIGN, so the
# validators did not skip — they raised `AttributeError: 'NoneType' object has no
# attribute 'get'`, which is a FAILURE, not a skip. A gate that cannot run must
# say so; crashing is the one thing it must not do.
NEEDS_CORPUS = {"build_plan.json", "deck_recon.json", "cards.json", "brief.json",
                "candidate_scan.json", "edhrec_cards.json", "combos.json"}

# `engine.json` is recomputed from Forge's card scripts (`_meta.forge_digest`); where Forge is
# absent, `validate-engine` says the record is UNVERIFIABLE, which is honest at the terminal and a
# failure here. CI has no Forge, so every deck a push moved read red on that line (sharknado,
# 2026-11-29). A gate that cannot run here SKIPS with the reason, as the corpus gates do.
NEEDS_FORGE = {"engine.json"}


#: Validators that can be pointed at a branch. The rest take a slug only, so a
#: branch copy of their artifact is genuinely ungatable until they learn one —
#: named here rather than skipped silently, because "no case" and "no gate" look
#: identical from the outside.
BRANCH_AWARE = {"cards.json", "deck_map.json", "goldfish_targets.json",
                "net_change.json", "branch.json", "cast_proofs.json", "combos.json",
                "prices.json"}


def _cases():
    """(slug, branch, artifact) for every tracked copy — DECKS AND BRANCHES.

    THE BRANCH TREE WAS GATED BY NOTHING. Nine tests globbed
    `DECKS_DIR.iterdir()` at top level and none reached `branches/`, so ten
    tracked files under `ur-dragon/branches/treasure-v2/` had no validator and no
    freshness test — in a subsystem where this repo has already caught an
    artifact being measured against the wrong decklist.
    """
    if not DECKS_DIR.is_dir():
        return []
    out = []
    for d in sorted(DECKS_DIR.iterdir()):
        if not d.is_dir():
            continue
        if is_retired(d):
            continue
        for art in sorted(GATED):
            if (d / art).exists():
                out.append((d.name, None, art))
        for b in sorted((d / "branches").glob("*")):
            if not b.is_dir():
                continue
            # A decided branch's files are the record of the decision, written
            # once and never regenerated (2026-10-21) — the validators that read
            # the CURRENT list against them would fire on history.
            if deck_branch.is_decided(d.name, b.name):
                continue
            for art in sorted(set(GATED) & BRANCH_AWARE):
                if (b / art).exists():
                    out.append((d.name, b.name, art))
    return out


def _case_id(case):
    slug, branch, art = case
    return f"{slug}@{branch}/{art}" if branch else f"{slug}/{art}"


# Two validators reach through `validate_stack.load_strategy_sections` and report
# every `strategy:<id>` citation as an error when the DB is absent. The DB is
# gitignored and built locally, so on a FRESH CLONE these sixteen cases failed —
# a newcomer's first `make test` was red for a missing artifact rather than a
# defect. Found by cloning into an empty directory and running `make setup &&
# make test`, which is the only check that finds this class of thing.
NEEDS_STRATEGY = {"tutor_guide.json", "diagnosis.json"}


#: `<slug>/<artifact>` -> why it fails today. STRICT xfail, the same contract
#: uses below: if one starts passing, this table is wrong and the
#: test says so rather than going quiet.
#:
#: THIS IS FOR AN ARTIFACT AN AGENT MUST REWRITE, NEVER FOR ONE A COMMAND CAN
#: REGENERATE. A stale `goldfish_metrics.json` is a command away and belongs
#: nowhere near this table; agent-authored prose describing cards the deck no
#: longer runs is a spawn, and deferring a spawn is a scheduling decision that
#: should be visible in the tree rather than a red suite everyone learns to
#: scroll past.
#:
#: A validator that fires on correct data is worse than no validator — and a
#: suite that is permanently red is the same failure wearing different clothes,
#: because a tenth failure joining nine is invisible.
#: BOTH heliod ENTRIES CAME OFF ON 2026-09-08, and that is the contract
#: working rather than a cleanup. `deck-engineer` and `pilot-notes` rebuilt
#: `engine.json` and `tutor_guide.json` against the current 99; the strict xfail
#: then FAILED as XPASS, which is exactly what "if one starts passing, this list
#: is wrong and the test says so rather than going quiet" is for. A non-strict
#: xfail would have swallowed both and left two rebuilt artifacts ungated.
STALE_XFAIL = {
    # STALE BY A MERGE (2026-11-05): sharknado v2.3.0 (draw-engine-v1, 22 swaps,
    # played on printed proxies). The engine names Command Beacon and the tutor
    # guide fetches Knowledge Is Power, both cut; pilot-notes re-runs the guide
    # (the engine came off the same day: /analyze-engine passed round 2). The
    # debrief of game 004 names Ledger Shredder, which that game played and the
    # list has since cut — a /debrief re-run, never a hand patch.
    # `sharknado/tutor_guide.json` came off 2026-11-10: pilot-notes re-ran it for v3.0.0 (no
    # library-search tutors, an honest empty guide) and it validates — XPASS, as designed.
    # `sharknado/log_annotations.json` came off 2026-11-11: /debrief re-ran game 004 (it
    # now names only what the note names) and 005; 8 of 8 validate.
    # STALE BY A MERGE, NOT BY A DEFECT (2026-10-06). The pilot sleeved edgar
    # v2.0.0 (mardu-combo-v1, 27 swaps) and sharknado v1.2.0 (momentum-v1); the
    # agent artifacts below were written against the previous lists and name
    # cards that left. They are re-run by their agents, never hand-patched.
    # `edgar-vampires/engine.json` and `tutor_guide.json` came off 2026-10-28:
    # both were rebuilt for v2.1.0 (no Plains in the stages; Demonic Tutor has
    # its entry) and validate (XPASS).
    # `sharknado/build_plan.json` came off 2026-10-21: v1.3.0 reads floor 3 again
    # and the plan validates — the strict xfail said so (XPASS), as designed.
    # `sharknado/engine.json` came off 2026-10-24: /analyze-engine re-ran it for
    # v2.0.0 (critic pass, round 2) and it validates (XPASS).
    # It was EMPTY before, and that was the point. Its one entry was
    # `heliod/considering.json` — the retired Short List, an artifact of
    # the frozen magazine renderer with no author left to re-run it. The
    # renderer and its validator were deleted on 2026-09-13, so the
    # artifact is no longer gated and an xfail has nothing to attach to.
    #
    # It also resolves #59: `considering.json` was strict-xfailed HERE and
    # counted invalid by `deck_info.status`, two gates disagreeing about
    # one file, so an assertion on `status.invalid` could never go green.
}


@requires_deck
@pytest.mark.parametrize("case", _cases(), ids=_case_id)
def test_tracked_artifact_passes_its_validator(case, capsys, unchanged, request):
    """A tracked artifact that fails its own gate is a published error."""
    slug, branch, artifact = case
    if not branch and f"{slug}/{artifact}" in STALE_XFAIL:
        request.node.add_marker(pytest.mark.xfail(
            strict=True, reason=STALE_XFAIL[f"{slug}/{artifact}"]))
    if artifact in NEEDS_STRATEGY and not STRATEGY_INDEX_PATH.exists():
        pytest.skip("requires the strategy DB (run `manamap pilot build-strategy-db`)")
    if artifact in NEEDS_CORPUS and not OUTPUT_CSV_PATH.exists():
        pytest.skip("requires the card corpus (run `manamap extract`)")
    if artifact in NEEDS_FORGE:
        from manamap.sim import forge_cards
        if forge_cards.cardsfolder_digest() is None:
            pytest.skip("requires Forge's card scripts (`manamap pilot forge-install`)")
    unchanged(*INPUTS, DECKS_DIR / slug)
    try:
        GATED[artifact].main(
            type("Args", (), {"slug": slug, "branch": branch})())
    except SystemExit as exit_:
        if exit_.code:
            pytest.fail(f"{_case_id(case)} fails its validator:\n"
                        f"{capsys.readouterr().out}")


@requires_branch
def test_every_branch_artifact_a_validator_can_reach_is_gated():
    """NON-EMPTY GUARD, and a real one — the branch cases exist to catch a class
    this repo has already been bitten by, and a parametrize that silently yields
    zero of them would pass forever while gating nothing."""
    branch_cases = [c for c in _cases() if c[1]]
    # COUNT BRANCHES, NOT DIRECTORIES. This asked whether a `branches/`
    # directory exists — and `deck_branch.delete` removes a branch without
    # pruning its parent, so a deck whose branches have all been deleted keeps
    # an empty one. `goblin-storm` has had one for weeks. The skip then never
    # fired and the assertion below ran against zero cases; it survived only
    # because `@requires_branch` happened to skip first, which is a different
    # deck's state deciding this test's fate.
    if not any((DECKS_DIR / d.name / "branches").glob("*/branch.json")
               for d in DECKS_DIR.iterdir() if d.is_dir()):
        pytest.skip("no branches on this checkout")
    # A DECIDED BRANCH IS SKIPPED BY `_cases` ON PURPOSE (its files are the record of the
    # decision), so the guard asks whether any LIVE branch carries a gatable file. On
    # 2026-11-10 sharknado's shabraz-v1 and edgar's bracket3-v1 merged; the open branches
    # left (zur, ingris-infect) carry none, and that is a state, not the regression.
    live_gatable = [
        b for d in DECKS_DIR.iterdir() if d.is_dir() and not is_retired(d)
        for b in (d / "branches").glob("*") if b.is_dir()
        and not deck_branch.is_decided(d.name, b.name)
        and any((b / art).exists() for art in set(GATED) & BRANCH_AWARE)]
    if not live_gatable:
        pytest.skip("no live branch carries a gatable artifact on this checkout")
    assert branch_cases, (
        "a branch exists and no branch artifact is gated — the recursion in "
        "`_cases` has regressed to the top-level glob it replaced")


def _deck_slugs():
    if not DECKS_DIR.is_dir():
        return []
    return sorted(d.name for d in DECKS_DIR.iterdir()
                  if d.is_dir() and (d / "stacks").is_dir())


@requires_deck
@pytest.mark.parametrize("slug", _deck_slugs())
def test_every_tracked_stack_and_decision_passes_the_citation_contract(slug, capsys,
                                                                       unchanged):
    """`validate-stack` over a whole deck — 56 stacks and 18 decisions, ungated.

    The map above is keyed by artifact FILENAME, which is why this one is
    separate: `validate_stack` takes a slug and walks two directories. That
    shape is the reason it was never added, and the reason sisay's decision 002
    was failing its own validator in a tracked artifact while every test passed.

    The citation contract is the load-bearing promise of this whole project — a
    ✓ badge means every step quotes a real rule verbatim — so an unrun validator
    here is worse than an unrun validator anywhere else.
    """
    if not STRATEGY_INDEX_PATH.exists():
        pytest.skip("requires the strategy DB (run `manamap pilot build-strategy-db`)")
    unchanged(*INPUTS, DECKS_DIR / slug)
    try:
        validate_stack.main(type("Args", (), {"slug": slug, "stack": None,
                                              "scenario_only": False})())
    except SystemExit as exit_:
        if exit_.code:
            pytest.fail(f"{slug} stacks/decisions fail the citation contract:\n"
                        f"{capsys.readouterr().out}")


def _prescription_slugs():
    if not DECKS_DIR.is_dir():
        return []
    return sorted(d.name for d in DECKS_DIR.iterdir()
                  if d.is_dir() and (d / "prescriptions").is_dir())


@requires_deck
@pytest.mark.parametrize("slug", _prescription_slugs())
def test_every_tracked_prescription_passes_its_validator(slug, capsys, unchanged):
    """`validate-prescription` over a whole deck. Keyed by directory like stacks, so
    it cannot ride the filename map; a stale one (older decklist) is form-checked
    only by design — prescriptions accumulate and history is not an error."""
    unchanged(*INPUTS, DECKS_DIR / slug)
    try:
        validate_prescription.main(type("Args", (), {"slug": slug, "id": None})())
    except SystemExit as exit_:
        if exit_.code:
            pytest.fail(f"{slug} prescriptions fail their validator:\n"
                        f"{capsys.readouterr().out}")


def _sim_slugs():
    if not DECKS_DIR.is_dir():
        return []
    return sorted(d.name for d in DECKS_DIR.iterdir()
                  if d.is_dir() and (d / "sim").is_dir() and list((d / "sim").glob("*.json")))


@requires_deck
@pytest.mark.parametrize("slug", _sim_slugs())
def test_every_tracked_simulation_run_passes_its_validator(slug, capsys, unchanged):
    """`validate-sim` over a deck's runs: form always; analysis re-derived from the logs
    where they exist (gitignored, so only where the run was made). A sampled artifact
    cannot be replayed, but its parser can be re-run — that is the whole check."""
    from manamap.sim import validate_sim
    unchanged(*INPUTS, DECKS_DIR / slug / "sim")
    try:
        validate_sim.main(type("Args", (), {"slug": slug})())
    except SystemExit as exit_:
        if exit_.code:
            pytest.fail(f"{slug} simulation runs fail their validator:\n{capsys.readouterr().out}")


# ── The two validators that were wired into nothing ──────────────────────
@pytest.mark.regression
def test_the_strategy_doc_passes_its_validator(capsys):
    """`strategy.md` and `CHANGELOG.md` are tracked, and every `strategy:<id>`
    citation in the fleet resolves against them. Ungated until now."""
    from manamap.pilot import validate_strategy
    try:
        validate_strategy.main(type("Args", (), {})())
    except SystemExit as exit_:
        if exit_.code:
            pytest.fail(f"strategy.md fails its validator:\n"
                        f"{capsys.readouterr().out}")
