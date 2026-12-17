"""Pilot: mechanically check a deck's goldfish target declaration.

`goldfish_targets.json` is a machine-readable ENGINE DECLARATION — its `any_of`
groups are the engine's components and a group's SIZE is that component's
redundancy. `deck_audit` prices those groups and quotes the rates in the engine
block, and a diagnosis then sizes its prescription off them. Nothing checked the
declaration itself, so the engine block could report an assembly rate with
complete confidence for a component that cannot assemble.

A seven-deck diagnosis run found the declaration wrong on six of eight decks, in
four different shapes: a component every one of whose members a checker-passed
stack refutes; a group declaring two cards where the deck holds four; a group
whose members do not all perform the declared function; and — twice — a deck
whose PRIMARY WIN LINE, verified by a passing stack, has no target at all. The
last is the one this module is really for: heliod's Hullbreaker Horror line and
ur-dragon's Aggravated Assault are each named in two passing stacks and in no
component, so the simulator has never once measured how those decks actually win.

Three checks, each measured against the whole fleet before being written:

  * every declared card must still be in the 99 — the staleness guard, because a
    swap silently strands the name it removed;
  * a card appearing in TWO OR MORE checker-passed stacks and in no component is
    reported as a likely omission. Commanders and basic lands are excluded: both
    are on every board and neither says anything about the engine.
  * no card may sit in TWO `any_of` legs of the same target — an AND of ORs
    satisfied twice over by one draw. See `_validate_shared_leg`; it fires on
    2 of 9 decks and both are genuine.

A check deliberately NOT implemented: "members of a group should share a role
axis". Prototyped against all eight decks, it fired hardest on the most correct
groups — goblin-storm's cantrip group agreed 1/6 with every member right, and it
flagged Howling Mine and Font of Mythos as outliers in heliod's draw engine,
which they ARE. The taxonomy is the reason: `ROLE_PATTERNS` answers "what job
does this card do in a 99", while a goldfish group is a deck-specific functional
set with no taxonomy axis (there is no `cantrip` role). A validator that fires on
correct data trains its reader to ignore it, which is worse than not having it.
"""

import json
import re

from manamap.pilot.agent_cache import passing_stacks
from manamap.pilot.common import (
    scenario_game_state,
    deck_dir,
    load_deck_cards,
    load_json,
    report_errors,
)

# A card must appear in at least this many checker-passed stacks before its
# absence from every component is worth reporting. One passing stack is a line;
# two is a pattern, and both real omissions the fleet survey found clear it.
WIN_LINE_QUORUM = 2


#: A route whose LABEL says the kill lands in combat. Matched on the label
#: because that is where the pilot writes what the route IS; a route's members
#: are cards, and a card cannot say whether the plan needs to connect.
#:
#: Measured across the fleet before it was written: it fires on 2 of 10 decks
#: (ur-dragon and zur-enchantress) and both are genuine combat routes. That is
#: the entry criterion here — a check that fires on correct data is worse than
#: no check — and this one is a NOTE rather than a failure, because a combat
#: route is a legitimate thing to declare. What is not legitimate is reading the
#: goldfish's number for it as evidence that the kill lands.
#: Route values whose kill has to CONNECT, so the goldfish's assembly rate is
#: about the DRAW and never about the kill. `drain` and `entry` are absent
#: deliberately — a drain does not care about blockers and the model grades it
#: honestly. Kept as a set rather than folded into `_COMBAT_ROUTE` because a
#: route is a declared token and a label is prose; matching them with one regex
#: is what let a rename switch the note off.
#:
#: HELD TO THE VALUES THE FLEET ACTUALLY USES. The first draft of this also
#: listed "commander" and "voltron", which sound obviously right and appear
#: nowhere — and adding them broke a fixture whose default route is "commander",
#: which is how the speculation announced itself. Widening a matcher past what
#: was swept is the mistake this file's own history is made of. Add a value when
#: a deck declares it, not before.
_COMBAT_ROUTES = frozenset({"board", "combat"})

_COMBAT_ROUTE = re.compile(
    r"commander damage|combat|attack|swing|voltron|lord or anthem", re.I)


def _combat_route_notes(doc):
    """Routes the goldfish structurally cannot grade, and why.

    THE GOLDFISH HAS NO BLOCKERS. It reports whether the PIECES WERE DRAWN, and
    for a kill that has to connect against three or four opponents that is a
    different question from whether the kill happens — the distinction the
    Edgar go-wide refactor already paid for, where the model preferred a list
    Forge then scored 31/400 against the champion's 50/400 because 1/1 tokens
    do not connect.

    Zur is the same class one turn further along and cost 39 games to find. Its
    V6 engine is *"Zur attacks, fetches an aura, connects with lifelink, Vito
    drains"* — every step gated on a 1/4 commander connecting. The goldfish
    reported the route assembled by turn six in 23.6% of games. Forge, on the
    pilot's own table: **0.35 commander damage a game, best single game 2, and
    0 of 39 games reaching 21.** The route was never wrong about the draw and
    was never evidence about the kill.

    Sharper when the combat model is OFF, because then the figure is purely
    "the cards arrived" — there is not even a modelled swing behind it.
    """
    notes = []
    combat_on = doc.get("model_combat") is True
    for target in doc.get("targets", []):
        label = target.get("label") or ""
        route = target.get("route")
        # THE STRUCTURED FIELD FIRST, the label prose second. `_COMBAT_ROUTE`
        # greps the label, and a label is free text: zur-enchantress renamed its
        # kill from "KILL — commander damage: a buff aura on Zur" to "KILL — a
        # BOARD: a real body plus a way through" and the note stopped firing on
        # a route that still has to CONNECT — the exact thing the note exists to
        # say. The rename was correct and the matcher was reading the wrong
        # field.
        #
        # Swept across all 13 declarations on 2026-09-04 before this was kept:
        # 4 newly firing, all of them the same board route on zur-enchantress
        # and its three branches, all genuinely combat kills. Zero decks that
        # were correct started reporting. The whole route vocabulary in the
        # fleet is {entry, combat, board, drain}; `drain` and `entry` are graded
        # fine by a model with no blockers, which is why they are not here.
        if not route or not (route in _COMBAT_ROUTES or _COMBAT_ROUTE.search(label)):
            continue
        head = f"\n     COMBAT ROUTE — \"{label[:56]}\"."
        if combat_on:
            notes.append(
                head + " The goldfish models a swing but has NO BLOCKERS, so "
                "its rate for this route says the pieces were drawn and not "
                "that the kill lands. Judge it in `simulate` against a pod.")
        else:
            notes.append(
                head + " `model_combat` is OFF, so this route's rate is purely "
                "\"the cards arrived\" — there is not even a modelled swing "
                "behind it, and the goldfish has no blockers either way. "
                "Zur declared exactly this and read 23.6% by t6; Forge returned "
                "0 of 39 games reaching 21 commander damage. Judge it in "
                "`simulate`.")
    return notes


def _declared_names(doc):
    """Every card named anywhere in the declaration."""
    names = set()
    for target in doc.get("targets", []):
        for need in target.get("need", []) or []:
            names.update(need.get("any_of", []) or [])
    return names


def _validate_shape(doc):
    errors = []
    targets = doc.get("targets")
    if not isinstance(targets, list) or not targets:
        return ["targets must be a non-empty list — a deck with no declared "
                "target has no engine block and no measured assembly rate"]
    seen_labels = {}
    for i, target in enumerate(targets):
        label = target.get("label")
        if not str(label or "").strip():
            errors.append(f"targets[{i}]: label is empty — the engine block "
                          f"prints it, and an unnamed component cannot be cited")
            label = f"<targets[{i}]>"
        if label in seen_labels:
            errors.append(f"targets[{i}] ({label}): duplicate label, first used "
                          f"at targets[{seen_labels[label]}]")
        else:
            seen_labels[label] = i

        need = target.get("need")
        if not isinstance(need, list) or not need:
            errors.append(f"targets[{i}] ({label}): need must be a non-empty list")
            continue
        for j, group in enumerate(need):
            members = group.get("any_of")
            if not isinstance(members, list) or not members:
                errors.append(f"targets[{i}] ({label}) need[{j}]: any_of must be "
                              f"a non-empty list of card names")
                continue
            dupes = sorted({m for m in members if members.count(m) > 1})
            if dupes:
                errors.append(
                    f"targets[{i}] ({label}) need[{j}]: {dupes} listed twice — a "
                    f"group's size is its redundancy, so a duplicate overstates it")
    return errors


def _validate_generated(doc, slug, branch=None):
    """ONE MODEL (2026-11-22). On a `targets_from: engine.json` declaration the
    generated targets must equal a fresh derivation from the deck's `engine.json`
    (`scaffold_targets.derive_from_engine`), in order, and the rest must be the
    `components.authored_targets` verbatim — a hand edit to a generated target is
    the one thing that would make the goldfish time a component the graph does
    not have. A declaration without `targets_from` is not checked here."""
    if doc.get("targets_from") is None:
        return []
    if doc.get("targets_from") != "engine.json":
        return [f"targets_from must be 'engine.json' (the only source), not {doc.get('targets_from')!r}"]
    from manamap.pilot import scaffold_targets
    try:
        fresh = scaffold_targets.derive_from_engine(slug, branch, targets_doc=doc)
    except SystemExit as exc:
        return [str(exc)]
    targets = doc.get("targets") or []
    generated = [t for t in targets if t.get("generated")]
    authored = [t for t in targets if not t.get("generated")]
    errors = []
    if targets[:len(generated)] != generated:
        errors.append("generated targets must come first, then components.authored_targets")
    if generated != fresh:
        want = {t["component"]: t for t in fresh}
        for t in generated:
            f = want.get(t.get("component"))
            if f is None:
                errors.append(f"generated target {t.get('label')!r} has no component in engine.json — "
                              f"`manamap pilot engine-graph {slug} --write` regenerates the list")
            elif f != t:
                errors.append(f"generated target {t.get('label')!r} differs from a fresh derivation "
                              f"(a hand edit, or engine.json moved) — `engine-graph {slug} --write`; "
                              f"to change a generated group, write a components.overrides entry with a why")
        for f in fresh:
            if f["component"] not in {t.get("component") for t in generated}:
                errors.append(f"component {f['component']} has no generated target — `engine-graph {slug} --write`")
    kept = list((doc.get("components") or {}).get("authored_targets") or [])
    if authored != kept:
        errors.append("the targets after the generated ones must be components.authored_targets verbatim")
    return errors


def _validate_shared_leg(doc):
    """No card may sit in two `any_of` legs of the SAME target.

    A multi-leg target is an AND of ORs, and `goldfish._target_met` marks a need
    met if ANY card it names is in hand. So a card appearing in two legs of one
    target satisfies both from a single draw, and the target reports an assembly
    rate it has not earned — silently, because every name in it is a real card
    doing a real job.

    Measured against all nine tracked declarations before being kept, per this
    module's own rule. It fires on exactly TWO decks and both are genuine:
    ur-dragon's THE COMBAT KILL (Thrakkus the Butcher in both legs, worth 5.8
    points of by-turn-six rate) and edgar's THE GO-WIDE KILL (Charismatic
    Conqueror, worth 1.6). Zero false positives — which is why this one shipped
    and the two checks proposed for `validate_engine` the same day did not, at
    50% and 1.4% precision respectively.

    The size of the error tracks the SCARCER leg, not the shared card: edgar's
    cost little because the leg it left is thirteen deep, ur-dragon's cost four
    times as much because its leg is four. The fix is always to keep the card in
    the leg where its job is rarer.
    """
    errors = []
    for i, target in enumerate(doc.get("targets", []) or []):
        label = target.get("label", f"target {i}")
        legs = [set(g.get("any_of") or []) for g in (target.get("need") or [])]
        for a in range(len(legs)):
            for b in range(a + 1, len(legs)):
                for name in sorted(legs[a] & legs[b]):
                    errors.append(
                        f"targets[{i}] ({label}): '{name}' is in BOTH need[{a}] "
                        f"and need[{b}] — one drawn card satisfies both, so this "
                        f"target's rate is an upper bound on itself. Keep it in "
                        f"the leg where its job is scarcer")
    return errors


def _open_branch_names(slug, branch):
    """Every card in every OPEN branch of this deck, as one set.

    THE DECLARATION IS SHARED AND THE LISTS ARE NOT. A branch reads the deck's
    `goldfish_targets.json` (`common.deck_file` falls back to it), so a group
    that names a card the branch swaps OUT reads short on the branch, and adding
    the replacement makes the CHAMPION read a stranded name. Measured on
    heliod/splendor-v1: the protection group read 45% on the branch against the
    champion's 68% — not because the branch is less protected, but because the
    authored group could not see Greater Auramancy. With both names present it
    reads 53%, which is the honest figure for a five-card group (#47).

    So during iteration the one file is correct for neither list and warns on
    each. A name that is in SOME list the pilot is working on is not stranded;
    a name that is in NO list is. Only the second is an error.

    A MERGED branch is not consulted: its cards are either in the 99 now or were
    cut, and a merged branch's list is history.
    """
    from manamap.pilot.common import load_json

    names = set()
    root = deck_dir(slug) / "branches"
    if not root.is_dir():
        return names
    for path in sorted(root.iterdir()):
        if not path.is_dir() or (branch and path.name == branch):
            continue
        doc = load_json(path / "branch.json") or {}
        if doc.get("merged"):
            continue
        cards = (load_json(path / "cards.json") or {}).get("cards") or []
        names.update(c["name"] for c in cards if c.get("name"))
    return names


def _validate_membership(doc, main_names, commander_names, slug=None, branch=None):
    """Every declared card must still be in the 99 — or in an OPEN branch."""
    errors = []
    known = main_names | commander_names
    elsewhere = _open_branch_names(slug, branch) if slug else set()
    for name in sorted(_declared_names(doc)):
        if name in known:
            continue
        if name in elsewhere:
            # Declared for a list the pilot is actively working on. Not an
            # error, and deliberately not a warning either: warning on every
            # in-flight branch card is how a gate teaches its reader to skim.
            continue
        errors.append(
            f"'{name}' is declared in a target but is in neither the 99 nor any "
            f"open branch — a swap stranded the name, so this group's size "
            f"overstates its redundancy")
    return errors


_MANA_ONLY_LINE = re.compile(
    r"^(?:\(?\{T\}: Add\b.*|.*\bAdd \{.*|This land enters tapped\.?|"
    r".*enters tapped unless.*|.*enters tapped\.?)$", re.I)


def _is_mana_only_land(card):
    """A land whose every line is a mana ability or an enters-tapped clause.

    THE SAME ESCAPE AS A BASIC, FOR THE SAME REASON. This check exists to catch
    an ENGINE PIECE that carries verified lines and is never measured; a
    Command Tower carries nothing. Sharknado's four stacks each list a
    realistic mana base, so four duals appeared in four passing stacks apiece
    and the rule fired on correct data — a scenario that writes down the mana
    it has is not a declaration that omits an engine.

    A LAND IS NOT AUTOMATICALLY FURNITURE, which is why this reads the text
    rather than the type line: Mikokoro is heliod's ignition stage, Kessig Wolf
    Run and Rogue's Passage are gishath's, and all three keep their line here
    because their text does something other than make mana. Measured over the
    fleet before it shipped: four names newly skipped, all sharknado's duals,
    and no deck's utility land among them.
    """
    if "Land" not in str(card.get("type_line", "")):
        return False
    text = (card.get("oracle_text") or "").strip()
    if not text:
        return True                        # a basic's blank text, or a plain dual
    for line in (l.strip() for l in text.split("\n") if l.strip()):
        if not _MANA_ONLY_LINE.match(line):
            return False
    return True


def _validate_win_line_coverage(doc, slug, main_names, commander_names, base,
                                branch=None):
    """A card carrying two or more passing stacks belongs to some component."""
    declared = _declared_names(doc)
    deck_doc = None
    basics = set()
    try:
        deck_doc = load_deck_cards(slug, branch)
        basics = {c["name"] for c in deck_doc.get("cards", [])
                  if "Basic Land" in str(c.get("type_line", ""))
                  or _is_mana_only_land(c)}
    except Exception:                      # pragma: no cover — fresh clone
        pass

    counts = {}
    stacks = list(passing_stacks(base))
    if not stacks:
        return []                          # nothing verified yet; nothing to say
    for path in stacks:
        try:
            blob = json.dumps(scenario_game_state(
                load_json(path).get("scenario", {})))
        except Exception:                  # pragma: no cover
            continue
        for name in main_names:
            if name in blob:
                counts[name] = counts.get(name, 0) + 1

    errors = []
    for name, n in sorted(counts.items()):
        if n < WIN_LINE_QUORUM or name in declared:
            continue
        if name in commander_names or name in basics:
            continue                       # on every board; says nothing
        errors.append(
            f"'{name}' appears in {n} checker-passed stacks and in no target — "
            f"the simulator never measures it, so the engine block reports rates "
            f"for a plan this card is not part of")
    return errors


#: THE DECK'S KPIs (2026-12-09, roadmap Story 2.6): the three or four things that
#: matter for how THIS deck wins, read by the goldfish, Jarvis and the study alike.
#: The backlog says "three or four"; one is allowed so a deck can start small.
KPI_MAX = 4
#: A deck that declares ROUTES (2026-12-14) may carry one more: the gate as the primary and
#: a secondary per route ("once the gate is cleared, how likely are we to be set up to
#: execute against any of these other routes").
KPI_MAX_WITH_ROUTES = 5
ROUTE_MAX = 4
SIGN_MAX = 3
ROUTE_LAST_TURN = 10

#: THE DECK'S PROFILE (2026-12-12, the pilot: "primary and secondary KPI + guardrails
#: and ways to measure ... counter spells, removal, interaction"). One KPI is the
#: primary (with no tier written, the first); the rest are secondary. Guardrails are
#: rows a change must not make worse. Stress tests are the hits the deck must take.
KPI_TIERS = ("primary", "secondary")
GUARDRAIL_MAX = 4
STRESS_MAX = 3
#: kind -> what it must name: the turn it lands, or the card (or kind of card) it hits.
STRESS_KINDS = {"wipe": "turn", "commander_removal": "turn", "graveyard_exile": "turn",
                "counterspell": "target", "permanent_removal": "target", "blockers": "turn"}


def _kpi_reading(base):
    """The deck's last goldfish reading (`diagnostic.json`), or None when there is none."""
    path = base / "diagnostic.json"
    if not path.exists():
        return None
    try:
        return load_json(path)
    except Exception:                      # pragma: no cover
        return None


def _validate_kpis(doc, reading=None):
    """Each KPI names a net-change row the goldfish actually reads on this deck, or
    says it has none.

    A KPI is `{"name", "why", "row"}`; `row` is a label from `net_change.ROWS`, or
    null with a `gap` saying what the goldfish would need. A null row is a
    DECLARED blind spot and is legitimate: most of the KPIs the pilot named on
    2026-12-01 (Sharknado's commander damage, Goblin Storm's copied spells) have no
    row yet, and the backlog's rule is "never report 'no change' for something the
    goldfish cannot see". What is NOT legitimate is a row the deck's own reading
    does not produce: the channel behind it is off, so the KPI would read as absent
    and look like the card did nothing.

    Absent `kpis` is not checked here; `main` says so on every run.
    """
    kpis = doc.get("kpis")
    if kpis is None:
        return []
    if not isinstance(kpis, list) or not kpis:
        return ["kpis must be a non-empty list — leave the key out rather than "
                "declare an empty one"]
    from manamap.pilot.net_change import _cell, all_rows
    rows = all_rows()
    errors = []
    kpi_max = KPI_MAX_WITH_ROUTES if doc.get("routes") else KPI_MAX
    if len(kpis) > kpi_max:
        errors.append(f"kpis: {len(kpis)} declared — at most {kpi_max}. A KPI is one "
                      f"of the few things the deck wins by, not every row")
    primaries = sum(1 for k in kpis if isinstance(k, dict) and k.get("tier") == "primary")
    if primaries > 1:
        errors.append(f"kpis: {primaries} are tier primary — a deck has ONE primary KPI, "
                      f"the thing it wins by; the rest are secondary")
    elif not primaries and any(isinstance(k, dict) and k.get("tier") for k in kpis):
        errors.append("kpis: tiers are declared and none is primary — name the one "
                      "the deck wins by")
    seen = set()
    for i, kpi in enumerate(kpis):
        if not isinstance(kpi, dict):
            errors.append(f"kpis[{i}]: must be an object with name, why and row")
            continue
        name = str(kpi.get("name") or "").strip()
        tag = f"kpis[{i}] ({name or '?'})"
        if not name:
            errors.append(f"kpis[{i}]: name is empty")
        if not str(kpi.get("why") or "").strip():
            errors.append(f"{tag}: why is empty — a KPI says how it ties to the win")
        tier = kpi.get("tier")
        if tier is not None and tier not in KPI_TIERS:
            errors.append(f"{tag}: tier {tier!r} is not one of {', '.join(KPI_TIERS)}")
        if "row" not in kpi:
            errors.append(f"{tag}: row is missing — name a net-change row, or null "
                          f"with a gap if the goldfish has none")
            continue
        row = kpi["row"]
        if row is None:
            if not str(kpi.get("gap") or "").strip():
                errors.append(f"{tag}: row is null and gap is empty — say what the "
                              f"goldfish would need to read it")
            continue
        if row not in rows:
            errors.append(f"{tag}: row {row!r} is not a net-change row")
            continue
        if row in seen:
            errors.append(f"{tag}: row {row!r} is already another KPI")
        seen.add(row)
        if reading is not None:
            _, blk, key, turn, _ = rows[row]
            if blk == "gate" and "gate" not in reading:
                continue           # a reading taken before the gate rows existed cannot say
            if blk == "routes" and "routes" not in reading:
                continue           # routes declared since the reading was taken: regen will say
            if blk == "signs" and "signs" not in reading:
                continue           # signs declared since the reading was taken: regen will say
            if blk == "meren" and "meren" not in reading:
                continue           # Meren's end-step block arrived 2026-12-14: regen will say
            if key == "declared" and not doc.get("gate"):
                errors.append(f"{tag}: row {row!r} needs a `gate` in this file — the "
                              f"conditions the deck must have met by turn four or five")
                continue
            if key == "declared" and "declared" not in reading["gate"]:
                continue           # declared since the reading was taken: regen will say
            if not _cell(reading, blk, key, turn):
                errors.append(
                    f"{tag}: row {row!r} is not in this deck's goldfish reading — its "
                    f"channel is off, so the KPI would read as absent and look like "
                    f"no change. Turn the channel on, or declare row null with a gap")
    return errors


def _validate_guardrails(doc, reading=None):
    """A guardrail is a row a change must not make worse: `{"row", "why"}`, a
    net-change row this deck's reading holds and that is not already a KPI. It is
    reported when it falls; it refuses nothing (an instrument reports, never rules)."""
    rails = doc.get("guardrails")
    if rails is None:
        return []
    if not isinstance(rails, list) or not rails:
        return ["guardrails must be a non-empty list — leave the key out rather than "
                "declare an empty one"]
    # Any row the bench reads, the gate's, a route's and a sign's included (2026-12-17: every
    # reader takes guardrails from the family table AND the gate rows).
    from manamap.pilot.net_change import _cell, all_rows
    rows = all_rows()
    kpi_rows = {k.get("row") for k in doc.get("kpis") or [] if isinstance(k, dict)}
    errors = []
    if len(rails) > GUARDRAIL_MAX:
        errors.append(f"guardrails: {len(rails)} declared — at most {GUARDRAIL_MAX}")
    seen = set()
    for i, rail in enumerate(rails):
        if not isinstance(rail, dict):
            errors.append(f"guardrails[{i}]: must be an object with row and why")
            continue
        row = rail.get("row")
        tag = f"guardrails[{i}] ({row or '?'})"
        if not str(rail.get("why") or "").strip():
            errors.append(f"{tag}: why is empty — say what falls apart if this row drops")
        if row not in rows:
            errors.append(f"{tag}: row {row!r} is not a net-change row")
            continue
        if row in kpi_rows:
            errors.append(f"{tag}: row {row!r} is already a KPI — a row is one or the other")
        if row in seen:
            errors.append(f"{tag}: row {row!r} is already another guardrail")
        seen.add(row)
        if reading is not None:
            _, blk, key, turn, _ = rows[row]
            if blk == "signs" and "signs" not in reading:
                continue           # signs declared since the reading was taken: regen will say
            if not _cell(reading, blk, key, turn):
                errors.append(f"{tag}: row {row!r} is not in this deck's goldfish reading — "
                              f"a guardrail that reads as absent guards nothing")
    return errors


GATE_MAX_CONDITIONS = 3
GATE_LAST_TURN = 6


def _validate_gate(doc):
    """The deck's own gate: `{"name", "why", "all": [condition, …]}`, every condition one
    of `{"series", "turn", "min"}`, `{"commander_by"}` or `{"group", "by"}`. A gate is
    EARLY (by turn six at the latest) and SHORT (three conditions at most): it is the
    setup that the win follows from, not the win described again."""
    gate = doc.get("gate")
    if gate is None:
        return []
    if not isinstance(gate, dict):
        return ["gate must be an object with name, why and all"]
    from manamap.pilot.diagnostic import GATE_SERIES
    errors = []
    for key in ("name", "why"):
        if not str(gate.get(key) or "").strip():
            errors.append(f"gate: {key} is empty")
    conds = gate.get("all")
    if not isinstance(conds, list) or not conds:
        return errors + ["gate: all must be a non-empty list of conditions"]
    if len(conds) > GATE_MAX_CONDITIONS:
        errors.append(f"gate: {len(conds)} conditions — at most {GATE_MAX_CONDITIONS}; a "
                      f"gate with many conditions is a hand, not a gate")
    labels = {t.get("label") for t in doc.get("targets") or [] if isinstance(t, dict)}

    def turn_ok(t):
        return isinstance(t, int) and not isinstance(t, bool) and 1 <= t <= GATE_LAST_TURN

    for i, c in enumerate(conds):
        tag = f"gate.all[{i}]"
        if not isinstance(c, dict):
            errors.append(f"{tag}: must be an object")
        elif "series" in c:
            if c["series"] not in GATE_SERIES:
                errors.append(f"{tag}: series {c['series']!r} is not one a gate may read "
                              f"({', '.join(GATE_SERIES)})")
            if not turn_ok(c.get("turn")):
                errors.append(f"{tag}: turn must be 1 to {GATE_LAST_TURN} — a gate is early")
            if not isinstance(c.get("min"), (int, float)) or isinstance(c.get("min"), bool) \
                    or c["min"] <= 0:
                errors.append(f"{tag}: min must be a number above zero")
        elif "commander_by" in c:
            if not turn_ok(c["commander_by"]):
                errors.append(f"{tag}: commander_by must be 1 to {GATE_LAST_TURN}")
        elif "flipped_by" in c:
            if not turn_ok(c["flipped_by"]):
                errors.append(f"{tag}: flipped_by must be 1 to {GATE_LAST_TURN}")
            if not doc.get("model_commander_flash_discount"):
                errors.append(f"{tag}: flipped_by needs a commander the model flips "
                              f"(`model_commander_flash_discount`)")
        elif "group" in c:
            if c["group"] not in labels:
                errors.append(f"{tag}: group {c['group']!r} is not the label of a target "
                              f"in this file")
            if not turn_ok(c.get("by")):
                errors.append(f"{tag}: by must be 1 to {GATE_LAST_TURN}")
        else:
            errors.append(f"{tag}: a condition names a series, commander_by or a group")
    return errors


def _route_condition_errors(c, tag, labels):
    """One condition of a route's setup: a gate's kinds, plus `any` and `window_reach`, by
    turn ten at the latest (a route is set up after the gate, not before it)."""
    from manamap.pilot.diagnostic import GATE_SERIES

    def turn_ok(t):
        return isinstance(t, int) and not isinstance(t, bool) and 1 <= t <= ROUTE_LAST_TURN
    if not isinstance(c, dict):
        return [f"{tag}: must be an object"]
    if "any" in c:
        if not isinstance(c["any"], list) or len(c["any"]) < 2:
            return [f"{tag}: any must list two or more conditions"]
        return [e for i, x in enumerate(c["any"]) for e in _route_condition_errors(x, f"{tag}.any[{i}]", labels)]
    if "window_reach" in c:
        ok = isinstance(c["window_reach"], int) and c["window_reach"] > 0
        return ([] if ok else [f"{tag}: window_reach must be a whole number above zero"]) + \
            ([] if turn_ok(c.get("by")) else [f"{tag}: by must be 1 to {ROUTE_LAST_TURN}"])
    if "series" in c:
        errs = [] if c["series"] in GATE_SERIES else [f"{tag}: series {c['series']!r} is not readable"]
        if not turn_ok(c.get("turn")):
            errs.append(f"{tag}: turn must be 1 to {ROUTE_LAST_TURN}")
        if not isinstance(c.get("min"), (int, float)) or c["min"] <= 0:
            errs.append(f"{tag}: min must be a number above zero")
        return errs
    if "group" in c:
        errs = [] if c["group"] in labels else [f"{tag}: group {c['group']!r} is not a target label"]
        return errs + ([] if turn_ok(c.get("by")) else [f"{tag}: by must be 1 to {ROUTE_LAST_TURN}"])
    if "commander_by" in c or "flipped_by" in c:
        t = c.get("commander_by", c.get("flipped_by"))
        return [] if turn_ok(t) else [f"{tag}: the turn must be 1 to {ROUTE_LAST_TURN}"]
    return [f"{tag}: a condition is any, window_reach, series, group, commander_by or flipped_by"]


def _validate_routes(doc):
    """THE ROUTES (2026-12-14): the ways the deck can win once its gate is cleared, each
    `{name, why, win, all: [condition, …]}`; read only over the gate-cleared games, so a
    deck that declares routes must declare its gate."""
    rts = doc.get("routes")
    if rts is None:
        return []
    if not isinstance(rts, list) or not rts:
        return ["routes must be a non-empty list — leave the key out rather than declare none"]
    from manamap.pilot.diagnostic import ROUTE_WINS
    errors = [] if doc.get("gate") else ["routes are read once the gate is cleared: declare a `gate`"]
    if len(rts) > ROUTE_MAX:
        errors.append(f"routes: {len(rts)} declared — at most {ROUTE_MAX}")
    labels = {t.get("label") for t in doc.get("targets") or [] if isinstance(t, dict)}
    names = set()
    for i, r in enumerate(rts):
        tag = f"routes[{i}]"
        if not isinstance(r, dict):
            errors.append(f"{tag}: must be an object with name, why, win and all")
            continue
        name = str(r.get("name") or "").strip()
        if not name:
            errors.append(f"{tag}: name is empty")
        elif name in names or name in ("any", "cleared_n", "basis"):
            errors.append(f"{tag}: name {name!r} is taken")
        names.add(name)
        if not str(r.get("why") or "").strip():
            errors.append(f"{tag} ({name}): why is empty")
        if r.get("win", "any") not in ROUTE_WINS:
            errors.append(f"{tag} ({name}): win {r.get('win')!r} is not one of {', '.join(ROUTE_WINS)}")
        conds = r.get("all")
        if not isinstance(conds, list) or not conds:
            errors.append(f"{tag} ({name}): all must be a non-empty list of conditions")
            continue
        for j, c in enumerate(conds):
            errors += _route_condition_errors(c, f"{tag}.all[{j}]", labels)
    return errors


def _validate_signs(doc):
    """THE DECK'S SIGNS (2026-12-17): leading reads over every game, each `{name, why, all:
    [condition, …]}` in the gate's grammar; each is a row (`sign: <name>`) a KPI or a
    guardrail may name. At most SIGN_MAX: a sign is a read the pilot asked for, not a list."""
    sgs = doc.get("signs")
    if sgs is None:
        return []
    if not isinstance(sgs, list) or not sgs:
        return ["signs must be a non-empty list — leave the key out rather than declare none"]
    errors = []
    if len(sgs) > SIGN_MAX:
        errors.append(f"signs: {len(sgs)} declared — at most {SIGN_MAX}")
    labels = {t.get("label") for t in doc.get("targets") or [] if isinstance(t, dict)}
    names = set()
    for i, sg in enumerate(sgs):
        tag = f"signs[{i}]"
        if not isinstance(sg, dict):
            errors.append(f"{tag}: must be an object with name, why and all")
            continue
        name = str(sg.get("name") or "").strip()
        if not name:
            errors.append(f"{tag}: name is empty")
        elif name in names:
            errors.append(f"{tag}: name {name!r} is taken")
        names.add(name)
        if not str(sg.get("why") or "").strip():
            errors.append(f"{tag} ({name}): why is empty")
        conds = sg.get("all")
        if not isinstance(conds, list) or not conds:
            errors.append(f"{tag} ({name}): all must be a non-empty list of conditions")
            continue
        for j, c in enumerate(conds):
            errors += _route_condition_errors(c, f"{tag}.all[{j}]", labels)
    return errors


def _validate_stress(doc):
    """The stress tests a deck declares: scripted hits it must take well. Each is
    `{"kind", "why"}` plus a `turn` (a wipe, commander removal, graveyard exile) or a
    `target` (a counterspell's key spell, a removed permanent). The hit is AUTHORED:
    its turn is a condition the pilot chose, never a rate the table was measured at."""
    stress = doc.get("stress")
    if stress is None:
        return []
    if not isinstance(stress, list) or not stress:
        return ["stress must be a non-empty list — leave the key out rather than "
                "declare an empty one"]
    errors = []
    if len(stress) > STRESS_MAX:
        errors.append(f"stress: {len(stress)} declared — at most {STRESS_MAX}")
    seen = set()
    for i, st in enumerate(stress):
        if not isinstance(st, dict):
            errors.append(f"stress[{i}]: must be an object with kind and why")
            continue
        kind = st.get("kind")
        tag = f"stress[{i}] ({kind or '?'})"
        if kind not in STRESS_KINDS:
            errors.append(f"{tag}: kind is not one of {', '.join(STRESS_KINDS)}")
            continue
        if not str(st.get("why") or "").strip():
            errors.append(f"{tag}: why is empty — say which games or which plan make "
                          f"this hit matter")
        needs = STRESS_KINDS[kind]
        if needs == "turn":
            turn = st.get("turn")
            if isinstance(turn, bool) or not isinstance(turn, int) or not 1 <= turn <= 10:
                errors.append(f"{tag}: turn must be a whole turn from 1 to 10")
        else:
            if not str(st.get("target") or "").strip():
                errors.append(f"{tag}: target is empty — name the spell or permanent it hits")
            turn = st.get("turn")      # optional: the hit waits until this turn
            if turn is not None and (isinstance(turn, bool) or not isinstance(turn, int)
                                     or not 1 <= turn <= 10):
                errors.append(f"{tag}: turn, when given, must be a whole turn from 1 to 10")
        key = (kind, st.get("turn") if needs == "turn" else st.get("target"))
        if key in seen:
            errors.append(f"{tag}: declared twice")
        seen.add(key)
    return errors


def kpi_summary(doc):
    """(read, blind) — the KPI names the goldfish reads, and those it is blind to."""
    read, blind = [], []
    for kpi in doc.get("kpis") or []:
        if isinstance(kpi, dict):
            (blind if kpi.get("row") is None else read).append(str(kpi.get("name") or "?"))
    return read, blind


def validate(doc, slug, base, branch=None, notes=None):
    """Return a list of error strings (empty = the declaration holds).

    `notes` collects things the caller must SAY but that are not failures. The
    one that matters is a missing `cards.json`: every check below the shape pass
    needs the deck, and without it this used to `return errors` — an empty list,
    which `main` printed as a clean `OK`. A guard that cannot fail is a claim,
    not a guard, and this one made the claim in the validator's own voice.

    Caught live on 2026-09-04: `deck-branch new` writes `decklist.txt` and no
    `cards.json`, so a branch validated between `new` and `fetch-deck` reported
    OK on a declaration with two stranded card names. The goldfish found them a
    minute later, which is the only reason it was noticed at all.
    """
    errors = _validate_shape(doc)
    if errors:
        return errors                      # shape first; the rest would cascade
    reading = _kpi_reading(base)
    errors += _validate_kpis(doc, reading)
    errors += _validate_guardrails(doc, reading)
    errors += _validate_stress(doc)
    errors += _validate_gate(doc)
    errors += _validate_routes(doc)
    errors += _validate_signs(doc)

    try:
        deck_doc = load_deck_cards(slug, branch)
    except Exception as exc:
        # NOT an error — a fresh clone has no card data and reddening it would
        # teach the reader to ignore this gate. Said instead, every run.
        if notes is not None:
            notes.append(
                f"MEMBERSHIP AND WIN-LINE CHECKS DID NOT RUN — {type(exc).__name__}: "
                f"{exc}. Only the SHAPE of this file was checked. A stranded "
                f"card name, a group whose size overstates its redundancy, and "
                f"an undeclared win line would all pass unseen. Run "
                f"`manamap pilot fetch-deck {slug}"
                f"{' --branch ' + branch if branch else ''}` and validate again.")
        return errors
    cards = deck_doc.get("cards", [])
    main_names = {c["name"] for c in cards}
    commander_names = {c["name"] for c in cards if c.get("is_commander")}

    errors += _validate_generated(doc, slug, branch)
    errors += _validate_shared_leg(doc)
    errors += _validate_membership(doc, main_names, commander_names,
                                   slug=slug, branch=branch)
    errors += _validate_win_line_coverage(doc, slug, main_names,
                                          commander_names, base, branch)
    return errors


def main(args):
    branch = getattr(args, "branch", None)
    base = deck_dir(args.slug, branch)
    path = base / "goldfish_targets.json"
    if not path.exists():
        raise SystemExit(
            f"{path} not found — a deck with no declared targets has no engine "
            f"block. Author it before running `manamap pilot goldfish {args.slug}`.")
    with open(path) as f:
        doc = json.load(f)
    notes = []
    errors = validate(doc, args.slug, base, branch, notes=notes)
    groups = sum(len(t.get("need", []) or []) for t in doc.get("targets", []))

    # AN UNEDITED SCAFFOLD IS REPORTED, NOT FAILED.
    #
    # `scaffold-targets` writes a starting file so a new deck is not a blank
    # page. Its groups are role axes, which this module's own docstring records
    # are NOT what a goldfish component is — so a scaffold that nobody rewrites
    # would have the simulator reporting assembly rates for generic buckets
    # while every reader believes it is measuring the engine. That is the
    # `DECK_ROLE_BUDGET` failure exactly: provisional, labelled provisional, and
    # left in place for months.
    #
    # It is not an ERROR, because a scaffold is a legitimate intermediate state
    # and a gate that reddens one teaches its reader to ignore the gate. It is
    # said on every run instead, so the state cannot go quiet.
    scaffold_note = ""
    if doc.get("scaffolded"):
        derived = sum(1 for t in doc.get("targets", [])
                      if str(t.get("_from", "")).startswith("role:"))
        if not derived:
            # THE FLAG OUTLIVED THE SCAFFOLD. No target is a role axis any
            # more, so somebody did the rewrite and left the marker — and the
            # old wording ("0 of 6 target(s) are role axes") read as an
            # accusation of the opposite. `validate-goldfish-targets` reports an
            # unedited draft on every run by design; saying it about an edited
            # one is the same failure one door over.
            scaffold_note = (
                "\n     The \"scaffolded\" flag outlived the scaffold — no "
                "target is a role axis any more, so this file WAS rewritten. "
                "Delete the flag; while it is set every run reports a draft.")
        else:
            scaffold_note = (
                f"\n     SCAFFOLD — never edited. {derived} of "
                f"{len(doc.get('targets', []))} target(s) are role axes rather "
                f"than this deck's components, and no win line is declared. "
                f"Rewrite the labels, regroup, then delete \"scaffolded\".")

    # NO `required` MARKING SILENTLY DISABLES THE FLAGSHIP METRIC, and the
    # validator used to print a clean OK over it. `diagnostic.engine` needs to
    # know which components the deck cannot do without; absent that it withholds
    # the figure — correctly, and out of sight of anyone running this. Measured
    # 2026-08-26: **1 of 13 decks** carries the marking, so `engine_online` and
    # every axis built on it were validated on a sample of one.
    #
    # REPORTED, NOT FAILED — same reasoning as the scaffold note above. A
    # declaration without it is a legitimate older file, not a broken one, and a
    # gate that reddens twelve correct artifacts teaches its reader to ignore
    # the gate. Saying it on every run is what keeps the state from going quiet.
    required_note = ""
    targets = doc.get("targets", [])
    if targets and not any(t.get("required") for t in targets):
        routes = sum(1 for t in targets if t.get("route"))
        required_note = (
            f"\n     NO `required` MARKING — `diagnose` cannot report an engine "
            f"figure for this deck and withholds it silently. Mark the "
            f"component(s) the deck cannot function without with "
            f"\"required\": true; the alternative kills take \"route\": "
            f"\"<name>\" and are counted as a union"
            + (f" ({routes} already carry a route)." if routes else "."))

    # THE HEADLINE WORD CARRIES HOW MUCH WAS ACTUALLY CHECKED. "OK" over a run
    # that only checked the file's shape is the validator asserting something it
    # did not look at, which is worse than saying nothing.
    # THE KPIs, said every run: which the goldfish reads and which it is blind to.
    read, blind = kpi_summary(doc)
    if not doc.get("kpis"):
        kpi_note = ("\n     NO KPIs — the deck has not named the three or four things it "
                    "wins by, so a net change cannot be sized against them. Add \"kpis\".")
    else:
        kpi_note = (f"\n     KPIs: {len(read)} read ({', '.join(read) or 'none'})"
                    + (f"; BLIND to {len(blind)} ({', '.join(blind)}) — a change to "
                       f"these is unmeasured, never 'no change'" if blind else "")
                    + f"\n     guardrails: {len(doc.get('guardrails') or [])}"
                    + f" · stress tests declared: {len(doc.get('stress') or [])}")

    headline = "OK  " if not notes else "PARTIAL"
    note_block = "".join("\n     " + n for n in notes)
    report_errors(
        path.name, errors,
        f"{headline} {path.name} — {len(doc.get('targets', []))} target(s), "
        f"{groups} component group(s); sizes are redundancy claims ◆"
        + note_block + kpi_note + required_note + scaffold_note
        + "".join(_combat_route_notes(doc)))


if __name__ == "__main__":
    raise SystemExit("Run via `manamap pilot validate-goldfish-targets <slug>`.")
