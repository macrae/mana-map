"""validate-goldfish-targets: the engine declaration is itself an artifact.

`goldfish_targets.json` drives the assembly rates deck-audit quotes and a
diagnosis prescribes against, and nothing checked it until a seven-deck run found
it wrong on six of eight decks. These tests pin the two checks that survived
being measured against the whole fleet — and the third that did not.
"""

import json

import pytest

from manamap.pilot import validate_goldfish_targets as vgt

from conftest import requires_deck


def _doc(*groups):
    """One target per group, each group a plain any_of list."""
    return {"targets": [{"label": f"target {i}", "need": [{"any_of": list(g)}]}
                        for i, g in enumerate(groups)]}


# ── Shape ────────────────────────────────────────────────────────────────

def test_empty_targets_is_an_error():
    errors = vgt._validate_shape({"targets": []})
    assert errors and "non-empty list" in errors[0]


def test_a_duplicate_member_overstates_redundancy():
    """A group's SIZE is its redundancy claim, so a repeat inflates it."""
    errors = vgt._validate_shape(_doc(["Sol Ring", "Sol Ring", "Mana Crypt"]))
    assert any("listed twice" in e for e in errors)


def test_duplicate_labels_are_flagged():
    doc = {"targets": [{"label": "same", "need": [{"any_of": ["A"]}]},
                       {"label": "same", "need": [{"any_of": ["B"]}]}]}
    assert any("duplicate label" in e for e in vgt._validate_shape(doc))


def test_an_empty_group_is_an_error():
    doc = {"targets": [{"label": "x", "need": [{"any_of": []}]}]}
    assert any("non-empty list of card names" in e for e in vgt._validate_shape(doc))


def test_a_well_formed_declaration_passes_shape():
    assert vgt._validate_shape(_doc(["Sol Ring", "Arcane Signet"])) == []


# ── Membership: the staleness guard ──────────────────────────────────────

def test_a_declared_card_no_longer_in_the_deck_is_reported():
    """A swap strands the name it removed, and the group keeps its old size."""
    doc = _doc(["Sol Ring", "Cut Long Ago"])
    errors = vgt._validate_membership(doc, {"Sol Ring"}, set())
    assert len(errors) == 1
    assert "Cut Long Ago" in errors[0]
    assert "overstates its redundancy" in errors[0]


def test_the_commander_counts_as_in_the_deck():
    """The commander is not in the 99 but is legitimately declarable."""
    doc = _doc(["Yawgmoth, Thran Physician"])
    assert vgt._validate_membership(doc, set(), {"Yawgmoth, Thran Physician"}) == []


# ── Win-line coverage ────────────────────────────────────────────────────

def test_quorum_is_two_stacks():
    """One passing stack is a line; two is a pattern.

    Both real omissions the fleet survey found clear two, so the threshold buys
    the finding without reporting every card that ever appeared on a board.
    """
    assert vgt.WIN_LINE_QUORUM == 2


def test_a_mana_only_land_is_furniture_like_a_basic():
    """A SCENARIO THAT WRITES DOWN ITS MANA IS NOT A DECLARATION WITH A HOLE.

    The rule catches an ENGINE PIECE that carries verified lines and is never
    measured. Sharknado's four stacks each list a realistic mana base, so four
    duals appeared in four passing stacks apiece and the check fired on correct
    data — the same class as the commander and the basic already skipped.

    THE ESCAPE READS THE TEXT, NOT THE TYPE LINE, and this is what keeps it
    honest: Mikokoro is heliod's ignition stage and Rogue's Passage is
    gishath's, so a land whose text does something other than make mana is
    still held to the rule. Re-introduce the bug by widening the predicate to
    every Land and the second half of this test fails.
    """
    plain = {"name": "Command Tower", "type_line": "Land",
             "oracle_text": "{T}: Add one mana of any color in your commander's color identity."}
    tapped = {"name": "Jetmir's Garden", "type_line": "Land",
              "oracle_text": "This land enters tapped.\n{T}: Add {R}, {G}, or {W}."}
    utility = {"name": "Mikokoro, Center of the Sea", "type_line": "Legendary Land",
               "oracle_text": "{T}: Add {C}.\n{2}, {T}: Each player draws a card."}
    fetch = {"name": "Rogue's Passage", "type_line": "Land",
             "oracle_text": "{T}: Add {C}.\n{4}, {T}: Target creature can't be blocked this turn."}
    spell = {"name": "Sol Ring", "type_line": "Artifact",
             "oracle_text": "{T}: Add {C}{C}."}

    assert vgt._is_mana_only_land(plain)
    assert vgt._is_mana_only_land(tapped)
    assert not vgt._is_mana_only_land(utility), "a draw ability is not furniture"
    assert not vgt._is_mana_only_land(fetch), "an evasion ability is not furniture"
    assert not vgt._is_mana_only_land(spell), "only LANDS take this escape"


@pytest.mark.regression
@requires_deck
def test_heliod_primary_win_line_is_declared():
    """The regression this module exists for, and the deck it was written on has
    since changed its win condition.

    WRITTEN 2026-07 for Hullbreaker Horror + a cheap rock + Aetherflux
    Reservoir, heliod's primary win line at the time. No goldfish target
    mentioned it, so the simulator had never measured how the deck actually
    won — and when one was declared the answer was 0.7% assembled.

    THAT LINE NO LONGER EXISTS. The pilot removed Aetherflux Reservoir,
    Hullbreaker Horror and Displacer Kitten in the paper check-in of
    2026-09-07; they hold a standing constraint against two-card infinite
    combos, `bracket_report.json` reads zero of them, and the five stack
    resolutions built on that line were retired to `stacks/retired/`.

    The deck's win condition is now APPROACH OF THE SECOND SUN, cast twice —
    20 of 27 wins over 120 Forge games, and `engine.json` marks it
    `single_point_of_failure`. So the assertion moves to the card that is
    actually the win line, and the RULE is unchanged: whatever wins the game
    must be named in a target, or the simulator measures everything except
    the thing that matters.

    A test that names a deck's card inherits that deck's decisions. This one
    would have gone on asserting a premise that stopped being true, which is
    the same failure as the `model_draw` opt-out test one file over — so the
    guard below is that the named card is STILL IN THE 99, and this fails
    loudly rather than quietly if the win condition moves again.
    """
    import json as _json
    from manamap.pilot.common import deck_dir
    base = deck_dir("heliod")
    path = base / "goldfish_targets.json"
    cards = base / "cards.json"
    if not path.exists() or not cards.exists():
        pytest.skip("heliod goldfish_targets.json not present")
    WIN = "Approach of the Second Sun"
    names = {c["name"] for c in _json.loads(cards.read_text())["cards"]}
    assert WIN in names, (
        f"{WIN!r} is no longer in heliod's 99 — this test names a card the deck "
        f"has moved on from, exactly as it did for Hullbreaker Horror. Point it "
        f"at the new win condition rather than deleting it.")
    with open(path) as f:
        doc = _json.load(f)
    declared = vgt._declared_names(doc)
    assert WIN in declared, (
        "the primary win line must stay declared — an undeclared win line is "
        "measured by nothing")
    assert not any(WIN in e for e in vgt.validate(doc, "heliod", base))


@pytest.mark.regression
@requires_deck
def test_a_commander_is_never_reported_as_an_omission():
    """Commanders sit on every board and say nothing about the engine.

    Without the exclusion this fires on Edgar Markov, Gishath, Zada and The
    Ur-Dragon — four false positives on four decks.
    """
    from manamap.pilot.common import deck_dir, load_deck_cards
    for slug in ("gishath", "goblin-storm", "ur-dragon"):
        base = deck_dir(slug)
        path = base / "goldfish_targets.json"
        if not path.exists():
            continue
        with open(path) as f:
            doc = json.load(f)
        commanders = {c["name"] for c in load_deck_cards(slug).get("cards", [])
                      if c.get("is_commander")}
        errors = vgt.validate(doc, slug, base)
        for name in commanders:
            assert not any(f"'{name}'" in e for e in errors), (
                f"{slug}: commander {name} reported as an undeclared component")


def test_an_unedited_scaffold_is_reported_on_every_run(tmp_path, capsys):
    """A scaffold that nobody rewrites is the `DECK_ROLE_BUDGET` failure exactly
    — provisional, labelled provisional, and left in place for months. It is not
    an ERROR (a gate that reddens a legitimate intermediate state teaches its
    reader to ignore the gate), so it is SAID, every run, until the key goes."""
    import json as _json

    from manamap.pilot import validate_goldfish_targets as v

    base = tmp_path / "d"
    base.mkdir()
    (base / "cards.json").write_text(_json.dumps(
        {"cards": [{"name": "Sol Ring"}, {"name": "Cmd", "is_commander": True}]}))
    (base / "goldfish_targets.json").write_text(_json.dumps({
        "scaffolded": True,
        "targets": [{"label": "RAMP drawn", "_from": "role:ramp",
                     "need": [{"any_of": ["Sol Ring"]}]}],
    }))

    class A:
        slug = "d"

    import manamap.pilot.validate_goldfish_targets as mod

    original = mod.deck_dir
    # takes (slug, branch) now — a one-arg stub is the same shape of
    # half-plumbing this pass exists to remove.
    mod.deck_dir = lambda slug, branch=None: base
    try:
        mod.main(A())
    except SystemExit:
        pass
    finally:
        mod.deck_dir = original

    out = capsys.readouterr().out + capsys.readouterr().err
    assert "SCAFFOLD" in out, "an unedited draft went unreported"
    assert "never edited" in out


def test_a_declaration_with_no_required_marking_says_so(capsys, monkeypatch, tmp_path):
    """NO `required` SILENTLY DISABLES THE FLAGSHIP METRIC.

    `diagnostic.engine` needs to know which components the deck cannot do
    without; absent that it withholds the figure — correctly, and out of sight
    of anyone running the validator, which printed a clean OK over it. Measured
    2026-08-26: 1 of 13 decks carried the marking, so `engine_online` and every
    axis built on it were validated on a sample of one.

    Reported, never failed: a declaration without it is a legitimate older file,
    and a gate that reddens twelve correct artifacts teaches its reader to
    ignore the gate. Driven through `main` — a test that re-derives the rule
    is testing itself.
    """
    import argparse

    unmarked = _doc(["Sol Ring", "Mana Crypt"])
    marked = {"targets": [dict(unmarked["targets"][0], required=True)]}

    def run(payload):
        path = tmp_path / "goldfish_targets.json"
        path.write_text(json.dumps(payload))
        monkeypatch.setattr(vgt, "deck_dir", lambda *a, **k: tmp_path)
        # REAL CARDS, because without them the deck-dependent checks do not run
        # and the headline is PARTIAL, not OK. This test asserted `OK` for
        # months over a run that had checked nothing but the file's shape —
        # it was passing THROUGH the blind spot fixed on 2026-09-04, which is
        # how that blind spot stayed invisible.
        monkeypatch.setattr(vgt, "load_deck_cards", lambda *a, **k: {"cards": [
            {"name": "Sol Ring"}, {"name": "Mana Crypt"},
            {"name": "Cmd", "is_commander": True}]})
        try:
            vgt.main(argparse.Namespace(slug="x", branch=None))
        except SystemExit:
            pass
        return capsys.readouterr().out

    assert "NO `required` MARKING" in run(unmarked)
    out = run(marked)
    assert "NO `required` MARKING" not in out
    assert out.startswith("OK"), out


# ── a kill that has to connect ──────────────────────────────────────────────

def _route_doc(label, route="commander", **flags):
    """A one-route declaration. NOT `_doc` — that name is taken at the top of
    this file, and appending a second definition silently overrode it and broke
    four passing tests that were nothing to do with this change."""
    return {"targets": [{"label": label, "route": route,
                         "any_of": [["Sol Ring"]]}], **flags}


def test_a_combat_kill_route_is_noted_because_the_goldfish_has_no_blockers():
    """The check that would have saved 39 games.

    Zur's V6 engine is "Zur attacks, fetches an aura, connects with lifelink,
    Vito drains" — every step gated on a 1/4 commander connecting. The goldfish
    reported the route assembled by turn six in 23.6% of games, and Forge on the
    pilot's own table returned **0.35 commander damage a game, best single game
    2, and 0 of 39 games reaching 21**. The route was never wrong about the
    draw and was never evidence about the kill.
    """
    from manamap.pilot.validate_goldfish_targets import _combat_route_notes

    off = _combat_route_notes(_route_doc("KILL — commander damage: a buff aura on Zur"))
    assert len(off) == 1
    assert "model_combat` is OFF" in off[0]
    assert "0 of 39" in off[0], "the note carries the measurement that earned it"

    on = _combat_route_notes(
        _route_doc("THE COMBAT KILL: a Dragon-damage MULTIPLIER", model_combat=True))
    assert len(on) == 1
    assert "NO BLOCKERS" in on[0]
    assert "simulate" in on[0], "the note must name the engine that CAN judge it"


def test_a_non_combat_route_is_not_noted():
    """The entry criterion. A drain or storm route is graded fine by the model."""
    from manamap.pilot.validate_goldfish_targets import _combat_route_notes

    for label in ("KILL — drain: a payoff plus something to feed it",
                  "RESOURCE ENGINE drawn — a draw engine that keeps drawing",
                  "A TUTOR drawn", "RAMP drawn — an accelerant of any kind"):
        assert _combat_route_notes(_route_doc(label)) == [], label


def test_a_component_is_not_a_route_and_is_not_noted():
    """`required` components are not kills, so they are not judged as one."""
    from manamap.pilot.validate_goldfish_targets import _combat_route_notes

    doc = {"targets": [{"label": "A Vampire lord or anthem drawn (the combat plan)",
                        "required": True, "any_of": [["Sol Ring"]]}]}
    assert _combat_route_notes(doc) == []


def test_it_fires_on_exactly_the_fleet_it_was_measured_against():
    """Two of ten decks, and both are genuine combat routes.

    A check that fires on correct data is worse than no check, and six proposals
    have been rejected in this repo on that ground. If this count moves, either
    a deck declared a new combat route — fine, and the note is right — or the
    pattern widened past what it was measured on.
    """
    import glob
    import json
    import pathlib as _pl

    from manamap.pilot.validate_goldfish_targets import _combat_route_notes

    root = _pl.Path(__file__).resolve().parent.parent
    files = sorted(glob.glob(str(root / "data/decks/*/goldfish_targets.json")))
    assert len(files) >= 8, "the guard iterated almost nothing"

    # DERIVED FROM THE DECLARATIONS, NOT A ROSTER. This used to pin
    # `fired == {"ur-dragon", "zur-enchantress"}`, so a deck legitimately
    # declaring a combat route — which the note exists to welcome — reddened a
    # green suite, and so did a deck legitimately dropping one.
    #
    # The expectation is read straight off the JSON by a second, independent
    # reading of the same rule: a target with a `route` that is `board`/`combat`
    # is a combat route. That is deliberately NARROWER than production, which
    # also greps the LABEL — so a deck firing on the prose path shows up as a
    # difference and has to be named below rather than absorbed silently.
    fired, by_route = set(), set()
    for f in files:
        doc = json.loads(_pl.Path(f).read_text(encoding="utf-8"))
        slug = _pl.Path(f).parent.name
        if _combat_route_notes(doc):
            fired.add(slug)
        if any((t.get("route") in {"board", "combat"}) for t in doc.get("targets", [])):
            by_route.add(slug)

    assert fired >= by_route, (
        f"a deck declares a board/combat route and the note did NOT fire on it: "
        f"{sorted(by_route - fired)} — the structured field is being ignored, "
        f"which is the rename bug this note was rewritten for")
    label_only = sorted(fired - by_route)
    assert label_only == [], (
        f"{label_only} fire on the LABEL prose alone, with no board/combat "
        f"route declared. That is production's second path and it is allowed — "
        f"but it is how a widened regex fires on a correct deck, so read each "
        f"one and add it here deliberately rather than deleting this assertion.")
    assert fired, "the note fires on no deck at all — it is measuring nothing"


def test_the_note_survives_a_rename_of_the_kill():
    """THE STRUCTURED FIELD, NOT THE LABEL PROSE.

    zur-enchantress abandoned commander damage and renamed its kill from
    "KILL — commander damage: a buff aura on Zur" to "KILL — a BOARD: a real
    body plus a way through". The rename was correct — the deck really did
    change win-con — and `_COMBAT_ROUTE`, which greps the label, silently
    stopped firing on a route that still has to CONNECT.

    That is the note's whole subject. A deck can rename its way out of the one
    warning that says its assembly rate is about the draw and not the kill.
    """
    from manamap.pilot.validate_goldfish_targets import _combat_route_notes

    renamed = {"model_combat": True, "targets": [
        {"label": "KILL — a BOARD: a real body plus a way through",
         "route": "board", "any_of": [["Sol Ring"]]}]}
    notes = _combat_route_notes(renamed)
    assert len(notes) == 1 and "NO BLOCKERS" in notes[0]

    # The control: a route the model grades honestly must stay silent, or this
    # widening would have fired on every deck with a declared kill.
    for route in ("drain", "entry"):
        quiet = {"targets": [{"label": "KILL — drain", "route": route,
                              "any_of": [["Sol Ring"]]}]}
        assert _combat_route_notes(quiet) == [], route


# ── the checks that did not run ─────────────────────────────────────────────

def test_a_missing_cards_json_is_said_and_never_printed_as_OK(tmp_path, capsys,
                                                              monkeypatch):
    """A GUARD THAT CANNOT FAIL IS A CLAIM, NOT A GUARD.

    Every check below the shape pass needs the deck's cards. Without them
    `validate` caught a bare `Exception` and returned an empty error list, which
    `main` printed as a clean `OK` — the validator asserting, in its own voice,
    that a declaration held when it had looked at nothing but the file's shape.

    Caught live on 2026-09-04: `deck-branch new` writes `decklist.txt` and no
    `cards.json`, so a branch validated between `new` and `fetch-deck` reported
    OK on a declaration naming two cards the swap had just removed. The goldfish
    found them a minute later. Nothing in the gate would ever have.

    Reported, not failed — a fresh clone legitimately has no card data, and a
    gate that reddens one teaches its reader to ignore the gate.
    """
    import argparse

    doc = _doc(["Cut Long Ago", "Also Gone"])
    (tmp_path / "goldfish_targets.json").write_text(json.dumps(doc))
    monkeypatch.setattr(vgt, "deck_dir", lambda *a, **k: tmp_path)

    def no_cards(*a, **k):
        raise FileNotFoundError("cards.json not found")

    monkeypatch.setattr(vgt, "load_deck_cards", no_cards)
    try:
        vgt.main(argparse.Namespace(slug="x", branch=None))
    except SystemExit:
        pass
    out = capsys.readouterr().out

    assert not out.startswith("OK"), (
        "the validator reported OK over checks it never ran:\n" + out)
    assert "PARTIAL" in out
    assert "DID NOT RUN" in out
    assert "fetch-deck x" in out, "the note must name the command that fixes it"


def test_the_branch_form_of_the_fix_is_named(tmp_path, capsys, monkeypatch):
    """The note has to be runnable on the deck it was printed for.

    A branch needs `--branch <name>` and the deck-level command would not help,
    which is exactly the state this was found in.
    """
    import argparse

    (tmp_path / "goldfish_targets.json").write_text(json.dumps(_doc(["A"])))
    monkeypatch.setattr(vgt, "deck_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(vgt, "load_deck_cards",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no")))
    try:
        vgt.main(argparse.Namespace(slug="zur-enchantress", branch="toolbox-v1"))
    except SystemExit:
        pass
    assert "fetch-deck zur-enchantress --branch toolbox-v1" in capsys.readouterr().out


@pytest.mark.regression
def test_a_deck_that_loads_still_reports_OK():
    """The control. Without it this change could have made every run PARTIAL."""
    import argparse

    from manamap.pilot.common import deck_dir

    base = deck_dir("zur-enchantress")
    if not (base / "goldfish_targets.json").exists():
        pytest.skip("zur-enchantress targets not present")
    notes = []
    with open(base / "goldfish_targets.json") as f:
        vgt.validate(json.load(f), "zur-enchantress", base, None, notes=notes)
    assert notes == [], f"a deck with real cards should skip nothing: {notes}"


# ── #47: a declaration shared by a deck and its open branches ───────────────

def test_a_card_in_an_open_branch_is_not_a_stranded_name(tmp_path, monkeypatch):
    """THE DECLARATION IS SHARED AND THE LISTS ARE NOT.

    A branch reads the deck's `goldfish_targets.json` — `common.deck_file`
    falls back to it — so a group naming a card the branch swaps OUT reads
    short on the branch, and adding the replacement makes the CHAMPION report a
    stranded name. There is no edit that is correct for both lists.

    Measured on heliod/splendor-v1: the protection group read 45% on the branch
    against the champion's 68%, not because the branch is less protected but
    because the authored group could not see Greater Auramancy. With both names
    present it reads 53%, the honest figure for a five-card group. The file was
    then correct for neither list and warned on each, and
    `test_tracked_artifact_passes_its_validator[heliod/goldfish_targets.json]`
    went red on a SLEEVED deck (#47).

    A name in SOME list the pilot is working on is not stranded. A name in NO
    list is, and still fails.
    """
    from manamap import config
    from manamap.pilot import validate_goldfish_targets as vgt

    root = tmp_path / "decks"
    branch = root / "slug" / "branches" / "open-v1"
    branch.mkdir(parents=True)
    monkeypatch.setattr(config, "DECKS_DIR", root)
    (root / "slug" / "decklist.txt").write_text("1 Heliod\n", encoding="utf-8")
    (branch / "decklist.txt").write_text("1 Heliod\n", encoding="utf-8")
    (branch / "branch.json").write_text(json.dumps({"slug": "slug",
                                                    "branch": "open-v1"}),
                                        encoding="utf-8")
    (branch / "cards.json").write_text(
        json.dumps({"cards": [{"name": "Greater Auramancy"}]}), encoding="utf-8")

    # The real shape is `targets[].need[].any_of[]`. The first draft of this
    # test used `targets[].any_of[]`, so `_declared_names` returned nothing and
    # the "no errors" assertion passed VACUOUSLY — caught only because the
    # second half then found no error either.
    doc = {"targets": [{"label": "protection",
                        "need": [{"any_of": ["Lightning Greaves",
                                             "Greater Auramancy"]}]}]}
    main_names = {"Lightning Greaves"}
    assert vgt._declared_names(doc) == {"Lightning Greaves", "Greater Auramancy"}, (
        "the fixture does not match the declaration's real shape")

    errors = vgt._validate_membership(doc, main_names, set(),
                                      slug="slug", branch=None)
    assert not errors, (
        f"a card in an OPEN branch was reported as stranded: {errors}")

    # The real strand still fails: a name in no list at all.
    doc["targets"][0]["need"][0]["any_of"].append("A Card Nobody Runs")
    errors = vgt._validate_membership(doc, main_names, set(),
                                      slug="slug", branch=None)
    assert len(errors) == 1 and "A Card Nobody Runs" in errors[0], (
        f"a genuinely stranded name was not caught: {errors}")

    # And a MERGED branch is history, not a list in flight.
    (branch / "branch.json").write_text(
        json.dumps({"slug": "slug", "branch": "open-v1",
                    "merged": {"at": "2026-09-01"}}), encoding="utf-8")
    errors = vgt._validate_membership(doc, main_names, set(),
                                      slug="slug", branch=None)
    assert any("Greater Auramancy" in e for e in errors), (
        "a merged branch's cards must not excuse a stranded name")


# ── KPIs (2026-12-09, roadmap Story 2.6) ─────────────────────────────────

_READING = {"steam": {"extra_cards_by_turn": {"8": {"rate": 0.4, "n": 100}}}}


def _kpi(name, row, **extra):
    return {"name": name, "why": "how it wins", "row": row, **extra}


def test_no_kpis_is_not_an_error():
    assert vgt._validate_kpis({"targets": []}) == []


def test_a_kpi_on_a_row_the_deck_reads_passes():
    doc = {"kpis": [_kpi("card draw", "extra cards by T8")]}
    assert vgt._validate_kpis(doc, _READING) == []


def test_a_kpi_on_a_row_the_deck_does_not_read_is_an_error():
    """The channel is off, so the KPI would read as absent and look like no change."""
    doc = {"kpis": [_kpi("copied spells", "finisher wheel by T8")]}
    errors = vgt._validate_kpis(doc, _READING)
    assert len(errors) == 1 and "not in this deck's goldfish reading" in errors[0]


def test_a_kpi_naming_no_such_row_is_an_error():
    errors = vgt._validate_kpis({"kpis": [_kpi("x", "damage @T6")]}, _READING)
    assert errors and "is not a net-change row" in errors[0]


def test_a_blind_kpi_needs_its_gap_said():
    assert vgt._validate_kpis({"kpis": [_kpi("commander damage", None)]})
    ok = {"kpis": [_kpi("commander damage", None, gap="no commander-damage row")]}
    assert vgt._validate_kpis(ok, _READING) == []
    assert vgt.kpi_summary(ok) == ([], ["commander damage"])


def test_kpis_are_capped_and_unique():
    many = {"kpis": [_kpi(f"k{i}", None, gap="g") for i in range(vgt.KPI_MAX + 1)]}
    assert any("at most" in e for e in vgt._validate_kpis(many))
    dupe = {"kpis": [_kpi("a", "extra cards by T8"), _kpi("b", "extra cards by T8")]}
    assert any("already another KPI" in e for e in vgt._validate_kpis(dupe, _READING))


def test_validate_runs_the_kpi_check(tmp_path, monkeypatch):
    """Driven through `validate`, the production entry: a bad KPI fails the file."""
    (tmp_path / "diagnostic.json").write_text(json.dumps(_READING))
    monkeypatch.setattr(vgt, "load_deck_cards",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no")))
    doc = {**_doc(["Sol Ring"]), "kpis": [_kpi("wheels", "finisher wheel by T8")]}
    errors = vgt.validate(doc, "x", tmp_path, notes=[])
    assert any("not in this deck's goldfish reading" in e for e in errors)


# ── The profile: tiers, guardrails, stress tests (2026-12-12) ────────────

_WIDE = {"steam": {"extra_cards_by_turn": {"8": {"rate": 0.4, "n": 100}}},
         "mana": {"mulliganed": {"rate": 0.2, "n": 100}}}


def test_a_deck_has_one_primary_kpi():
    two = {"kpis": [_kpi("a", "extra cards by T8", tier="primary"),
                    _kpi("b", None, gap="g", tier="primary")]}
    assert any("ONE primary" in e for e in vgt._validate_kpis(two, _WIDE))
    none = {"kpis": [_kpi("a", "extra cards by T8", tier="secondary")]}
    assert any("none is primary" in e for e in vgt._validate_kpis(none, _WIDE))
    odd = {"kpis": [_kpi("a", "extra cards by T8", tier="main")]}
    assert any("tier" in e for e in vgt._validate_kpis(odd, _WIDE))
    ok = {"kpis": [_kpi("a", "extra cards by T8", tier="primary"),
                   _kpi("b", None, gap="g", tier="secondary")]}
    assert vgt._validate_kpis(ok, _WIDE) == []


def test_a_guardrail_is_a_row_the_deck_reads_and_not_a_kpi():
    ok = {"kpis": [_kpi("a", "extra cards by T8")],
          "guardrails": [{"row": "mulliganed", "why": "mana must hold"}]}
    assert vgt._validate_guardrails(ok, _WIDE) == []
    both = {"kpis": [_kpi("a", "extra cards by T8")],
            "guardrails": [{"row": "extra cards by T8", "why": "w"}]}
    assert any("already a KPI" in e for e in vgt._validate_guardrails(both, _WIDE))
    dark = {"guardrails": [{"row": "stall, 2 in a row", "why": "w"}]}
    assert any("guards nothing" in e for e in vgt._validate_guardrails(dark, _WIDE))
    assert any("not a net-change row" in e for e in
               vgt._validate_guardrails({"guardrails": [{"row": "vibes", "why": "w"}]}, _WIDE))
    assert any("why is empty" in e for e in
               vgt._validate_guardrails({"guardrails": [{"row": "mulliganed"}]}, _WIDE))


def test_a_stress_test_names_its_turn_or_its_target():
    ok = {"stress": [{"kind": "wipe", "turn": 6, "why": "wiped in three games"},
                     {"kind": "counterspell", "target": "Wheel of Fortune", "why": "w"}]}
    assert vgt._validate_stress(ok) == []
    assert any("turn" in e for e in vgt._validate_stress(
        {"stress": [{"kind": "wipe", "why": "w"}]}))
    assert any("target" in e for e in vgt._validate_stress(
        {"stress": [{"kind": "counterspell", "turn": 4, "why": "w"}]}))
    assert any("kind" in e for e in vgt._validate_stress(
        {"stress": [{"kind": "mill", "turn": 4, "why": "w"}]}))
    assert any("twice" in e for e in vgt._validate_stress(
        {"stress": [{"kind": "wipe", "turn": 6, "why": "w"}] * 2}))
    many = {"stress": [{"kind": "wipe", "turn": t, "why": "w"} for t in range(3, 8)]}
    assert any("at most" in e for e in vgt._validate_stress(many))


def test_validate_runs_the_guardrail_and_stress_checks(tmp_path, monkeypatch):
    """Driven through `validate`, the production entry: a bad profile fails the file."""
    (tmp_path / "diagnostic.json").write_text(json.dumps(_WIDE))
    monkeypatch.setattr(vgt, "load_deck_cards",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no")))
    doc = {**_doc(["Sol Ring"]), "guardrails": [{"row": "vibes", "why": "w"}],
           "stress": [{"kind": "wipe", "why": "w"}]}
    errors = vgt.validate(doc, "x", tmp_path, notes=[])
    assert any("guardrails[0]" in e for e in errors) and any("stress[0]" in e for e in errors)
