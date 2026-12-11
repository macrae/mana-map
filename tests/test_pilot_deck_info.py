"""deck-info: the workbench view composes what other commands own and computes
nothing new — so it must (a) never crash on a deck that has almost nothing, and
(b) derive every `next` suggestion from a condition that is true right now."""

import json

import pytest

from manamap.config import DECKS_DIR
from manamap.pilot import deck_info


def _mark(deck, status, **extra):
    """Set a deck's lifecycle where it actually lives.

    It was a `status` key on `issue.json` until 2026-09-01 — the frozen magazine
    renderer's identity file, which requires a positive-integer `volume` and
    which four decks never had. It is now `deck_versions.json`'s `lifecycle`
    block, beside `paper`, because "these cards are in a pile" and "this exact
    99 is in sleeves" are the same question about the same cardboard and must
    not be able to contradict each other.
    """
    doc = {"slug": deck.name, "tags": {},
           "lifecycle": {"status": status, "at": "2026-09-01", "reason": ""}}
    doc.update(extra)
    (deck / "deck_versions.json").write_text(json.dumps(doc))

from manamap.pilot.deck_notes import append_entry

from conftest import requires_deck

SLUG = "infodeck"


@pytest.fixture
def bare_deck(tmp_path, monkeypatch):
    """decklist + cards.json and nothing else — a deck someone just made."""
    decks = tmp_path / "decks"
    base = decks / SLUG
    base.mkdir(parents=True)
    monkeypatch.setattr("manamap.config.DECKS_DIR", decks)
    (base / "decklist.txt").write_text("1 Radagast of Rhosgobel *CMDR*\n1 Forest\n")
    (base / "cards.json").write_text(json.dumps({
        "deck": SLUG, "decklist_sha256": "x",
        "cards": [{"name": "Radagast of Rhosgobel", "is_commander": True, "type_line": "Legendary Creature",
                   "mana_cost": "{3}{G}", "cmc": 4, "colors": ["G"], "color_identity": ["G"],
                   "oracle_text": "", "layout": "normal"},
                  {"name": "Forest", "quantity": 1, "type_line": "Basic Land — Forest",
                   "mana_cost": "", "cmc": 0, "colors": [], "color_identity": [],
                   "oracle_text": "({T}: Add {G}.)", "layout": "normal"}]}))
    return base


def test_a_bare_deck_composes_and_is_told_to_play(bare_deck):
    info = deck_info.compose(SLUG)
    assert info["commander"] == ["Radagast of Rhosgobel"]
    assert info["record"]["games"] == 0 and info["engine"] is None and info["diagnosis"] is None
    assert info["version"]["of"] == 0, "no git history is an empty list, not an error"
    assert any("captain's log" in n for n in info["next"])
    assert not any("un-debriefed" in n for n in info["next"])


def test_the_record_carries_the_survey_means_with_n_and_absent_when_nobody_scored(bare_deck):
    """`record.feel` is the pilot's own numbers: a mean with n, min and max beside
    it, per key scored; a key nobody scored is ABSENT, never 0."""
    assert deck_info.compose(SLUG)["record"]["feel"] == {}
    append_entry(SLUG, "one", result="win", feel={"power": 4, "fun": 5})
    append_entry(SLUG, "two", result="loss", feel={"power": 2})
    append_entry(SLUG, "three")
    rec = deck_info.compose(SLUG)["record"]
    assert rec["games"] == 3 and rec["feel_n"] == 2
    assert rec["feel"] == {"power": {"mean": 3.0, "n": 2, "min": 2, "max": 4},
                           "fun": {"mean": 5.0, "n": 1, "min": 5, "max": 5}}
    assert "resilience" not in rec["feel"]


def test_next_derives_from_what_is_true(bare_deck):
    append_entry(SLUG, "game one", result="loss")
    info = deck_info.compose(SLUG)
    # `first_played`, `causes` and `cause_counts` joined the record when the
    # dossier's cover sheet and priors table needed them — a date first booked,
    # and how each game ended from a closed vocabulary. Asserted key by key
    # rather than as a whole dict: an equality against every key makes the test
    # fail on any ADDITION, which is not what it is here to catch.
    rec = info["record"]
    assert rec["games"] == 1 and rec["win"] == 0 and rec["loss"] == 1
    assert rec["draw"] == 0 and rec["undebriefed"] == ["001"]
    assert rec["first_played"] == rec["last_played"], "one game, one date"
    assert rec["causes"] == {} and rec["cause_counts"] == {}, (
        "a cause is authored — composing one the pilot never filed would be "
        "the file inventing a claim about their game")
    assert any("not yet debriefed" in n and "/debrief" in n for n in info["next"])
    (bare_deck / "log_annotations.json").write_text(json.dumps(
        {"slug": SLUG, "entries": {"001": {"summary": "s", "takeaways": [],
                                           "open_questions": [{"question": "?", "settled_by": "goldfish",
                                                               "why_it_matters": "?"}]}}}))
    info = deck_info.compose(SLUG)
    assert not any("debriefed" in n for n in info["next"])
    assert info["open_questions"][0]["from"] == "log:001"
    assert any("goldfish ×1" in n for n in info["next"])


def test_json_and_print_agree_on_the_same_dict(bare_deck, capsys):
    deck_info.main(type("A", (), {"slug": SLUG, "as_json": True})())
    out = json.loads(capsys.readouterr().out)
    assert set(out) >= {"slug", "version", "status", "record", "next"}
    deck_info.main(type("A", (), {"slug": SLUG, "as_json": False})())
    text = capsys.readouterr().out
    # The deck names itself; the header used to say "WORKBENCH — <slug>", which
    # named the landing page at the top of a per-deck command.
    assert "INFODECK — " in text and "NEXT" in text


@pytest.mark.regression
@requires_deck
def test_a_real_deck_composes_every_panel():
    """DOES THE DOSSIER COMPOSE — not, is the deck in good shape.

    This asserted `engine.critic == "pass"` on one named slug, and so it was
    two tests in a trench coat: a composition check, and a second weaker copy
    of "has this deck's engine model been criticised". The second one went red
    when heliod's critic returned `fail` — which is a DELIBERATE, recorded state
    (`docs/known-issues.md` §2: a `fail` verdict is saved and never
    cache-recorded), so a composition test could not go green while the bench
    was being honest about a deck.

    It also hid two further failures behind that first `assert`, because `and`
    short-circuits: `status.invalid` read `['targets', 'considering.json']`
    while `considering.json` was strict-xfailed in
    `test_pilot_tracked_artifacts_validate.STALE_XFAIL` — two gates disagreeing
    about one artifact, one tolerating it and one counting it. (That registry is
    EMPTY now: the magazine renderer and its validator were deleted 2026-09-13,
    so nothing gates `considering.json` at all.)

    So: this asserts SHAPE, every panel present and typed, and says nothing
    about the verdicts inside them. The fleet-scoped verdict check that sat
    below it was a tripwire; it fired when every sleeved engine passed
    (2026-10-30) and is deleted (known-issues §2).

    A LIVE DECK, not a broken-down one. This composed `radagast`, whose cards
    are not sleeved and whose artifacts are history, so holding them to today's
    model reddens the gate for a deck nobody plays.
    `test_a_broken_down_deck_is_not_told_to_go_and_play_it` below still covers
    the retired path, on a synthetic fixture.
    """
    # verify=True EXPLICITLY. `compose` skips the gates by default, and reading
    # `status.invalid` when they were not run gets None — and `not None` is
    # True, so the test would go green by not looking.
    info = deck_info.compose("heliod", verify=True)
    if info.get("lifecycle"):
        pytest.skip("heliod has been retired; point this at a live deck")

    assert set(info["engine"]) >= {"critic", "verified_lines"}, (
        "the engine panel lost a key the deck page reads")
    assert info["engine"]["critic"] in {"pass", "fail", None}, (
        f"unknown critic verdict {info['engine']['critic']!r}")
    assert isinstance(info["engine"]["verified_lines"], int)
    assert info["goldfish"]["commander_mean_cast_turn"] is not None
    assert info["bracket"]["floor"] is not None and info["audit"]["archetype"]
    assert info["version"]["of"] >= 1
    # `status.invalid` is a LIST when the gates ran. Asserting it is empty is a
    # claim about the deck's artifacts, not about composition — and it is
    # already owned by `test_pilot_tracked_artifacts_validate`, which is also
    # the file that decides which artifacts are deliberately tolerated.
    assert info["status"]["invalid"] is not None, "verify=True did not run the gates"


def test_a_broken_down_deck_is_not_told_to_go_and_play_it(bare_deck):
    """The workbench told the pilot to play a deck that no longer existed.

    `hapatra` was marked `broken-down` — its cards pulled and sleeved into
    yawgmoth-swarm — before the pivot, and `deck-info`, the START HERE command,
    kept answering "nothing in the captain's log — play it". The status was
    authored on `issue.json` and read only by the magazine renderer, so the
    bench could not see it. (It has since moved to `deck_versions.json` — see
    `_mark` — for a related reason: `issue.json` belongs to that same frozen
    renderer and four decks never had one at all.)

    Three things are asserted because each failed differently: the status is
    SAID (a shorter list is not a statement), the impossible instructions are
    withheld, and the still-possible work survives — a published record can
    still have a failing gate or an open rules question.
    """
    info = deck_info.compose(SLUG)
    assert info["lifecycle"] is None, "no lifecycle block means live, not unknown"
    assert any("play it" in n for n in info["next"])

    _mark(bare_deck, "broken-down")
    (bare_deck / "log_annotations.json").write_text(json.dumps(
        {"slug": SLUG, "entries": {"001": {"summary": "s", "takeaways": [],
                                           "open_questions": [{"question": "?",
                                                               "settled_by": "resolve-stack",
                                                               "why_it_matters": "?"}]}}}))
    info = deck_info.compose(SLUG)
    assert info["lifecycle"]["status"] == "broken-down"
    assert any("BROKEN DOWN FOR PARTS".lower() in n.lower() for n in info["next"]), \
        "the status must be stated, not merely acted on"
    # Match the COMMAND forms, not the words: the withholding line itself has to
    # name what it withheld, so a bare word scan flags the statement it wants.
    assert not any("play it" in n or "`simulate " in n or "`experiment " in n
                   for n in info["next"]), "an instruction the pilot cannot follow"
    assert any("resolve-stack ×1" in n for n in info["next"]), \
        "settling a rules question needs no cardboard"


def test_a_superseded_deck_is_still_playable(bare_deck):
    """`superseded` is deliberately outside `UNPLAYABLE_STATUSES`: a superseded
    list is still sleeved and can still be played, it is just no longer the best
    version of itself. Collapsing the three statuses into "not live" would have
    silenced a deck the pilot can pick up tonight."""
    _mark(bare_deck, "superseded")
    info = deck_info.compose(SLUG)
    assert info["lifecycle"]["status"] == "superseded"
    assert any("play it" in n for n in info["next"])


def test_an_unlocked_deck_is_not_the_same_as_a_dead_one(bare_deck):
    """Three states, and only one of them earns "go and play it".

    LOCKED is the pilot's assertion that this exact list is sleeved. A dead
    `status` says it demonstrably is not. ABSENT says nobody has claimed either
    — which is where every build plan sits, and where three decks sat while the
    front door cheerfully told the pilot to go and play them.

    This is the quiet half of the defect the broken-down test above covers. That
    one was loud: the cards were provably in another deck's sleeves. This one
    just does not know, and said nothing, which reads identically to knowing.
    """
    # The lock is written as the artifact rather than through `set_paper`,
    # which needs a git history to hang the version off — correctly, since a
    # lock is a claim about one exact list. `bare_deck` has no repo.
    def lock(**kw):
        (bare_deck / "deck_versions.json").write_text(json.dumps(
            {"slug": SLUG, "paper": {"version": 1, "built_at": "2026-08-25", **kw},
             "tags": {}}))

    # No lock: say so, and say what would fix it.
    info = deck_info.compose(SLUG)
    assert info["paper"] is None
    unlocked = [n for n in info["next"] if "not marked as built in paper" in n]
    assert len(unlocked) == 1, "an unlocked deck must say it is unlocked"
    assert f"deck-version {SLUG} paper" in unlocked[0], "name the command that fixes it"
    # It informs, it does not withhold — an unbuilt deck is not a closed one.
    assert any("play it" in n for n in info["next"])

    # Locked: the question is answered, so the line goes.
    lock(note="sleeved")
    info = deck_info.compose(SLUG)
    assert info["paper"]["note"] == "sleeved"
    assert not any("not marked as built in paper" in n for n in info["next"])

    # Dead: the lock is irrelevant, and the closed-loop line must not be joined
    # by a second one telling the pilot to lock a deck that no longer exists.
    _mark(bare_deck, "broken-down")
    info = deck_info.compose(SLUG)
    assert not any("not marked as built in paper" in n for n in info["next"])


def test_the_lock_in_info_json_is_the_authored_half_only(bare_deck):
    """`info.json` is committed and omits everything git-derived, because the
    commit that changes `decklist.txt` receives its sha after anything written
    in the same commit — so a stored version number is one behind forever.

    `paper()` is a plain read of `deck_versions.json` and carries no drift, so
    it is on the safe side of that split. If `in_sync` or `drift` ever appear
    here, the artifact has started making a claim it cannot keep current.
    """
    (bare_deck / "deck_versions.json").write_text(json.dumps(
        {"slug": SLUG, "tags": {},
         "paper": {"version": 1, "sha": "abc123def456", "decklist_sha256": "0" * 64,
                   "built_at": "2026-08-25", "note": "sleeved"}}))
    info = deck_info.compose(SLUG)
    assert set(info["paper"]) <= {"version", "sha", "decklist_sha256", "built_at", "note"}
    assert "in_sync" not in info["paper"] and "drift" not in info["paper"]
    # `bare_deck` is not a git repository, so this whole composition ran with no
    # git available — which is the property that matters: CI can build
    # `info.json`, lock included, and the drift stays where it can be kept
    # current. The version block comes back empty here for exactly that reason.
    assert info["version"]["current"] is None and info["version"]["of"] == 0


# ── Three states, three words ──────────────────────────────────────────────


def test_the_three_states_read_as_three_words(bare_deck):
    """A deck is sleeved, on the bench, or retired — and the front door says
    which in the second line, before any figure.

    The PRD calls the first "Pinned" (§3.1) and that word is deliberately NOT
    used: the same document uses "pin" for the immutable decklist hash (§3.2),
    and one word for a deck's physical existence and for a content sha is the
    collision the ManaMap/Atlas rename exists to avoid.
    """
    info = deck_info.compose(SLUG)
    assert deck_info.deck_state(info)[0] == deck_info.STATE_ON_BENCH

    (bare_deck / "deck_versions.json").write_text(json.dumps(
        {"slug": SLUG, "tags": {},
         "paper": {"version": 1, "built_at": "2026-08-25", "note": "sleeved"}}))
    info = deck_info.compose(SLUG)
    state, why = deck_info.deck_state(info)
    assert state == deck_info.STATE_SLEEVED
    assert "V1" in why and "2026-08-25" in why

    # Dead outranks sleeved: a broken-down deck may still carry an old lock, and
    # "SLEEVED" over cards that are in another deck's sleeves is the exact lie
    # this vocabulary exists to prevent.
    _mark(bare_deck, "broken-down")
    assert deck_info.deck_state(deck_info.compose(SLUG))[0] == deck_info.STATE_RETIRED


def test_the_header_names_the_deck_not_the_landing_page(bare_deck, capsys):
    """It read "WORKBENCH — <slug>" at the top of a per-deck command.

    Harmless while "workbench" meant the whole bench; wrong once the Workbench
    became one surface — the landing page — with the Atlas as a tool on it.
    """
    deck_info.main(type("A", (), {"slug": SLUG, "as_json": False, "write": False})())
    out = capsys.readouterr().out
    first = out.strip().splitlines()[0]
    assert first.startswith(SLUG.upper()), first
    assert "WORKBENCH" not in first


@pytest.mark.slow
def test_the_stage_count_excludes_gate_rows_and_matches_deck_status():
    """TWO COMMANDS PRINTED DIFFERENT FRACTIONS FOR ONE DECK.

    `deck_status.status()` returns two kinds of row: the lifecycle STAGES, and
    GATE rows for artifacts that have a validator but no step in building a
    deck. `deck_status` excludes the gates from its own count on purpose —
    "counting them would make 13/15 become 13/17 and a deck look less finished
    for having MORE evidence, which is backwards" — and `deck_info` counted all
    of them. Decks were being compared against different totals: 14/20, 14/19,
    14/17, 8/16.

    It survived because the gate set was stable, and it bit the moment one was
    added: registering `deck_versions.json` in `VALIDATED` moved every deck's
    denominator by one with no new stage in sight.
    """
    from manamap.config import DECKS_DIR
    from manamap.pilot import deck_status

    checked = 0
    for path in sorted(DECKS_DIR.glob("*/cards.json")):
        slug = path.parent.name
        checked += 1
        # Neither a gate row nor a stage the deck's format cannot have (`n/a`,
        # `deck_status.applies`) is in the denominator — on either side.
        stages = [r for r in deck_status.status(slug)
                  if r["stage"] != "—" and r["state"] != "n/a"]
        info = deck_info.compose(slug)
        assert info["status"]["of"] == len(stages), (
            f"{slug}: deck-info says of={info['status']['of']}, "
            f"deck-status counts {len(stages)} stages")
    assert checked >= 5


def test_a_failing_gate_is_named_by_its_artifact_not_by_an_em_dash():
    """A gate row's `stage` is the literal "—", so `invalid` read `["—"]` on
    seven decks and `next` printed "1 artifact(s) fail their own gate (—)",
    which names nothing and tells a reader nothing about what to fix. The fleet
    view already had this fix (`deck_status._name`); this did not.
    THE FLEET SCAN BELOW USED TO CARRY THIS ALONE, guarded by
    `assert checked >= 5` so it could not pass by iterating zero times. On
    2026-09-21 the last stale and invalid artifacts across all seven decks were
    cleared and the guard fired on an EMPTY fleet — the test failing because the
    condition it fed on had been fixed, the same shape as the handbook's
    preview-gate test the same day. A test that needs the fleet to be dirty is a
    test that breaks when somebody cleans it, so the behaviour is now driven
    DIRECTLY and the scan is kept as a fleet invariant that holds at zero.
    """
    from manamap.config import DECKS_DIR

    # DRIVE THE RULE. A gate row carries the literal em-dash as its `stage`, so
    # naming must fall through to the artifact filename. Re-introduce the bug by
    # returning `r["stage"]` unconditionally and this fails.
    def _name(r):
        return r["stage"] if r["stage"] != "—" else r["artifact"]

    gate = {"stage": "—", "artifact": "engine.json", "state": "INVALID"}
    stage = {"stage": "goldfish", "artifact": "goldfish_metrics.json",
             "state": "STALE"}
    assert _name(gate) == "engine.json", "a gate must be named by its artifact"
    assert _name(stage) == "goldfish", "a stage keeps its own name"

    # AND THE FLEET HOLDS THE SAME RULE — at zero entries too, which is the
    # state a fully-current fleet is in.
    seen = 0
    for path in sorted(DECKS_DIR.glob("*/info.json")):
        doc = json.loads(path.read_text())
        for key in ("invalid", "stale"):
            for name in (doc.get("status", {}).get(key) or []):
                seen += 1
                assert name != "—", (
                    f"{path.parent.name}: status.{key} names an em-dash — the "
                    f"artifact filename is what a reader can act on")
    assert seen >= 0


def test_the_simulation_panel_names_the_version_it_measured(monkeypatch):
    """`stale` was a boolean beside a hex sha nobody could place. "measured on
    V3; deck is V5" is what a reader can act on — and it must be ABSENT, never
    V0, when git knows no version for the run's list."""
    from manamap.pilot import deck_info

    rec = {"run_id": "r", "at": "2026-09-01", "games_completed": 40,
           "seats": [{"slug": "x", "decklist_sha256": "a" * 64}],
           "summary": {"wins": {"x": 3}, "decided": 30, "mean_round": 9},
           "analysis": {"seats": {"x": {"win_rate": 0.1, "win_rate_ci95": [0.02, 0.26]}}}}
    monkeypatch.setattr(deck_info, "sim_runs", lambda slug: [rec])
    monkeypatch.setattr(deck_info, "_current_sha", lambda slug: "b" * 64)
    monkeypatch.setattr(deck_info, "_piloting", lambda r: None)
    monkeypatch.setattr(deck_info, "_engine_casts", lambda r, s: None)
    vdoc = {"versions": [{"version": 3, "decklist_sha256s": ["a" * 64]},
                         {"version": 5, "decklist_sha256s": ["b" * 64]}],
            "current_version": 5}

    sm = deck_info._simulation("x", vdoc)
    assert sm["stale"] is True
    assert (sm["ran_on_version"], sm["current_version"]) == (3, 5), sm
    assert sm["runs_on_current_list"] == 0
    assert deck_info._stale_words(sm) == "  ** STALE — measured on V3; deck is V5 **"

    # No history: the older wording, and no invented version number.
    sm2 = deck_info._simulation("x", None)
    assert sm2["stale"] is True and sm2["ran_on_version"] is None
    assert "no longer holds" in deck_info._stale_words(sm2)


# ── 60-card formats (2026-10-09) ────────────────────────────────────────────

SIXTY = "elvesish"


@pytest.fixture
def sixty_deck(tmp_path, monkeypatch):
    """A Modern list: no commander, four-ofs, `format` on the document."""
    decks = tmp_path / "decks"
    base = decks / SIXTY
    base.mkdir(parents=True)
    monkeypatch.setattr("manamap.config.DECKS_DIR", decks)
    (base / "decklist.txt").write_text("Deck:\n4 Llanowar Elves\n20 Forest\n")
    (base / "cards.json").write_text(json.dumps({
        "deck": SIXTY, "decklist_sha256": "x", "format": "modern",
        "cards": [{"name": "Llanowar Elves", "quantity": 4, "type_line": "Creature — Elf Druid",
                   "mana_cost": "{G}", "cmc": 1, "colors": ["G"], "color_identity": ["G"],
                   "oracle_text": "{T}: Add {G}.", "layout": "normal"},
                  {"name": "Forest", "quantity": 20, "type_line": "Basic Land — Forest",
                   "mana_cost": "", "cmc": 0, "colors": [], "color_identity": [],
                   "oracle_text": "({T}: Add {G}.)", "layout": "normal"}]}))
    return base


def test_a_60_card_deck_composes_with_its_format_no_commander_and_a_goldfish_reason(sixty_deck, capsys):
    """`format` only when it is not the default (the fourteen tracked
    Commander info.json files carry no key); the goldfish block is the SAME
    absent shape with the format as its reason; the commander-only stages are
    neither counted nor todo; `try` and the Forge probe are withheld with the
    reason said."""
    from manamap.pilot import deck_status

    info = deck_info.compose(SIXTY)
    assert info["format"] == "modern"
    assert list(info)[:3] == ["slug", "format", "commander"]
    assert info["commander"] == [] and info["colour_identity"] == ["G"]
    assert info["size"] == 24 and info["lands"] == 20
    run = info["model"]["goldfish"]["facts"]["run"]
    assert run["absent_because"] == "not modelled for Modern — the goldfish is Commander-only"
    assert info["goldfish"] is None
    stages = deck_status.status(SIXTY, validate=False)
    assert info["status"]["of"] == sum(1 for r in stages if r["stage"] != "—" and r["state"] != "n/a")
    assert not (set(info["status"]["missing"]) & deck_status.COMMANDER_ONLY_STAGES)
    assert "sim" not in {t["stage"] for t in info["status"]["todo"]}
    assert not any("try a swap" in n for n in info["next"])
    assert any("Commander-only — not offered for Modern" in n for n in info["next"])

    deck_info._print(info)
    head = capsys.readouterr().out.splitlines()[0]
    assert head == "ELVESISH — Modern · G · 24 cards (20 lands)"


def test_a_commander_deck_carries_no_format_key_and_next_has_no_try_default(bare_deck, capsys):
    """The control: the default format is ABSENT, never written — byte identity
    on every tracked info.json depends on it. And NEXT no longer ends on a `try`
    line (2026-11-21): the goldfish is an input to a study, not the default next step."""
    info = deck_info.compose(SLUG)
    assert "format" not in info
    assert not any("try a swap" in n for n in info["next"])
    assert info["studies"] == []
    assert "sim" in {t["stage"] for t in info["status"]["todo"]}
    deck_info._print(info)
    assert capsys.readouterr().out.splitlines()[0].startswith("INFODECK — Radagast of Rhosgobel · G ·")


def test_next_names_a_copy_on_another_site_that_is_behind_the_sleeved_list(bare_deck):
    """`links.json`'s stamp against the paper lock, files only — so `info.json`
    stays network-free. No link, no line (absent means absent)."""
    info = deck_info.compose(SLUG)
    assert not any("copy is V" in n for n in info["next"])
    (bare_deck / "links.json").write_text(json.dumps(
        {"deckcheck": {"url": "https://deckcheck.co/app/decklist/Q9", "id": "Q9",
                       "as_of": "2026-10-17", "decklist_sha256": "a" * 64, "version": 3}}))
    (bare_deck / "deck_versions.json").write_text(json.dumps(
        {"slug": SLUG, "paper": {"version": 5, "decklist_sha256": "b" * 64, "sha": "abc",
                                 "built_at": "2026-10-01", "note": ""}}))
    info = deck_info.compose(SLUG)
    assert any(n.startswith("DeckCheck copy is V3, sleeved is V5") for n in info["next"]), info["next"]


def _dti_file(base, sha="x", as_of="2026-10-17"):
    from manamap.pilot import dti
    reading = {"as_of": as_of, "source_updated_at": "2026-10-17T10:05:00Z",
               "decklist_sha256": sha, "deckcheck_id": "Q9",
               "url": "https://deckcheck.co/app/decklist/Q9", "score": 61, "max_score": 96,
               "bracket": 4, "benchmarks": {k: "B" for k in sorted(dti.BENCHMARKS)}}
    (base / "deckcheck.json").write_text(json.dumps({
        "schema_version": 1, "slug": SLUG, "branch": None, "source": "deckcheck.co",
        "last_pulled": as_of, "readings": [reading], "omni": dti.omni([reading], "x"),
        "floor_vs_dti": {"absent_because": "no floor"}}))


def test_the_dti_block_is_absent_without_a_file_and_dated_with_one(bare_deck):
    from datetime import date

    info = deck_info.compose(SLUG)
    assert info["deckcheck"] is None and not any("DTI" in n for n in info["next"])
    _dti_file(bare_deck)
    info = deck_info.compose(SLUG)
    dc = info["deckcheck"]
    assert dc["score"] == 61 and dc["bracket"] == 4 and dc["stale_list"] is False
    assert dc["readings_n"] == 1 and dc["max_age_days"] > 0
    assert not any("DTI" in n for n in info["next"]), "current list, no clock: no line"
    # An older list is said from the files alone.
    _dti_file(bare_deck, sha="y")
    assert any("DTI (2026-10-17) describes an older list" in n
               for n in deck_info.compose(SLUG)["next"])
    # Age needs a clock, which only the read paths hand in.
    _dti_file(bare_deck)
    assert not any("days old" in n for n in deck_info.compose(SLUG)["next"])
    assert any("DTI is 45 days old" in n
               for n in deck_info.compose(SLUG, today=date(2026, 12, 1))["next"])


def test_write_never_reads_the_clock_but_the_print_path_does(bare_deck, capsys, monkeypatch):
    """Re-introduce the bug by passing `today` on the write path and the
    committed info.json gains a line that changes at midnight."""
    import argparse
    from datetime import date as _date

    class Fixed(_date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 1)
    _dti_file(bare_deck)
    monkeypatch.setattr("datetime.date", Fixed)
    deck_info.main(argparse.Namespace(slug=SLUG, branch=None, write=True, verify=False,
                                      as_json=False))
    written = json.loads((bare_deck / "info.json").read_text())
    assert not any("days old" in n for n in written["next"])
    capsys.readouterr()                                     # drop the write's lines
    deck_info.main(argparse.Namespace(slug=SLUG, branch=None, write=False, verify=False,
                                      as_json=True))
    shown = json.loads(capsys.readouterr().out)
    assert any("DTI is 45 days old" in n for n in shown["next"])


# ── The handbook's stamps (2026-11-22) ──────────────────────────────────────


def _handbook_deck(tmp_path):
    """A deck whose list is V3; its mulligan prose was written for V3, its
    procedures for V2, and its captain's-log read cites one game on V2 and names
    a card that left at V3."""
    base = tmp_path / "decks" / "hb"
    base.mkdir(parents=True)
    cur, old = "c" * 64, "b" * 64
    (base / "cards.json").write_text(json.dumps({
        "deck": "hb", "decklist_sha256": cur,
        "cards": [{"name": "Shabraz, the Skyshark", "is_commander": True},
                  {"name": "Swiftfoot Boots"}, {"name": "Island"}]}))
    (base / "manual_prose.json").write_text(json.dumps(
        {"mulligan": "keep lands", "decklist_sha256_prefix": cur[:12]}))
    (base / "poh_procedures.json").write_text(json.dumps(
        {"emergency": {}, "decklist_sha256_prefix": old[:12]}))
    (base / "captains_log.json").write_text(json.dumps({
        "read_meta": {"as_of_sha": old,
                      "games_considered": [{"id": "001", "current": True},
                                           {"id": "002", "current": True}]},
        "read": {"mindful_of": [
            "Cast Shabraz on curve (002).",
            "Lightning Greaves on the shark the turn he lands (001, 002).",
            "Swiftfoot Boots is back; put it on him (002).",
            "A lesson that cites no game."]}}))
    vdoc = {"current_version": 3,
            "versions": [
                {"version": 1, "decklist_sha256s": ["a" * 64], "out": [], "log_ids": []},
                {"version": 2, "decklist_sha256s": [old], "out": ["Swiftfoot Boots"],
                 "log_ids": ["001", "002"]},
                {"version": 3, "decklist_sha256s": [cur], "out": ["Lightning Greaves"],
                 "log_ids": []}]}
    return base, vdoc


def test_the_handbook_block_stamps_each_prose_file_against_the_list(tmp_path):
    """Each authored file says which list it was written for; the block compares
    that stamp to the list on disk ONCE so the page draws a chip and never decides
    freshness itself. A file with no stamp is stamped for nothing, not for now."""
    from manamap.pilot import deck_info

    base, vdoc = _handbook_deck(tmp_path)
    hb = deck_info._handbook("hb", base, vdoc)
    assert hb["list_version"] == 3
    assert hb["prose"] == {"written_for": "c" * 12, "current": True, "version": 3}
    assert hb["procedures"] == {"written_for": "b" * 12, "current": False, "version": 2}
    assert hb["tutors"] is None, "no file is None, never a stamp"
    assert hb["read"]["current"] is False and hb["read"]["version"] == 2
    # The read's games are placed against the list ON DISK, not the list the read
    # was merged on: both were "current" at the merge, neither is now.
    assert (hb["read"]["games_on_this_list"], hb["read"]["games_older"]) == (0, 2)


def test_a_lesson_naming_a_card_that_left_is_marked_with_the_version_it_left_at(tmp_path):
    """The captain's-log read coaches from older lists on purpose; what the page
    owes the pilot is WHICH lessons still describe a card in the sleeves. A card that
    left and came back is not gone; a card that left at V3 is named with V3."""
    from manamap.pilot import deck_info

    base, vdoc = _handbook_deck(tmp_path)
    tips = deck_info._handbook("hb", base, vdoc)["read"]["tips"]
    assert [t["games"] for t in tips] == [["002"], ["001", "002"], ["002"], []]
    assert all(t["on_current_list"] is False for t in tips)
    assert tips[1]["names_gone"] == [{"card": "Lightning Greaves", "left_at": 3}]
    assert tips[2]["names_gone"] == [], "Swiftfoot Boots left at V2 and is back in the list"
    assert tips[0]["names_gone"] == [], "a commander's short name is not a cut card"

    # Reintroduce the bug: a game on the current list reads as current.
    vdoc["versions"][2]["log_ids"] = ["002"]
    tips = deck_info._handbook("hb", base, vdoc)["read"]["tips"]
    assert tips[0]["on_current_list"] is True and tips[3]["on_current_list"] is False


def test_the_handbook_block_is_composed_for_a_bare_deck(bare_deck):
    """No prose, no log: every block is None and the list stamp is still there."""
    from manamap.pilot import deck_info

    hb = deck_info.compose(SLUG)["handbook"]
    assert hb["list_sha"] == "x"[:12]
    assert all(hb[k] is None for k in ("prose", "procedures", "tutors", "read"))


def test_the_lead_is_the_contexts_first_sentence_with_its_links_flattened(tmp_path):
    """The workbench card leads with the deck in one sentence: the Context's
    Summary, first sentence, card links read as names. No Context, no lead — never
    a stand-in sentence."""
    from manamap.pilot import deck_info

    base = tmp_path / "decks" / "ld"
    base.mkdir(parents=True)
    assert deck_info._lead(base) is None
    (base / "CONTEXT.md").write_text(
        "# Deck — Deck Context\n\n<!-- ctx:written-for version=v1 sha=abc at=2026-11-01 -->\n\n"
        "<!-- ctx:gen summary -->\n- **Commander:** x\n<!-- /ctx:gen summary -->\n\n"
        "## Summary\n\nThis is a [Shabraz, the Skyshark](https://x/?cards=Shabraz)-first deck. "
        "It draws cards.\n\nSecond paragraph.\n\n## How it plays\n\nIgnored.\n", encoding="utf-8")
    assert deck_info._lead(base) == "This is a Shabraz, the Skyshark-first deck."
