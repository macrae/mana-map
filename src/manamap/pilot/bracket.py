"""Pilot: compute a deck's Commander bracket floor and the evidence for it.

The bracket system is defined by deck *contents*, which means most of it is
mechanically checkable. Three signals do the work:

- **Game Changers** — a flag Scryfall carries on WotC's published list.
- **Combo content** — Commander Spellbook tags every variant with a bracket
  letter. Intersect a deck's names against the combo index, take the highest
  bracket among the combos it *fully contains*, and you can name the exact line
  that pushes a deck out of Bracket 2.
- **Mass land denial** — a curated list, and the honest weak spot.

Two things this module refuses to do. It does not tell you what bracket your
deck is: WotC is explicit that brackets are a conversation, not a calculator,
so we compute a **floor** — the lowest bracket the contents are consistent with
— and report what drove it. And it does not raise that floor on tutor density:
WotC removed the tutor guardrail entirely on 2025-10-21 ("not all Tutors are
created equal") and now catches the efficient ones through Game Changers
membership, which this module already counts. Tutors are reported, never scored.

Fully deterministic: set intersections over committed artifacts, no LLM calls,
no randomness. The same deck always produces the same report (◆ evidence).
"""

import json
from pathlib import Path
import re
import sys


from manamap.config import (
    BRACKET_EARLY_COMBO_MANA,
    BRACKET_LADDER,
    BRACKETS,
    FAST_MANA_CATEGORY,
    GAME_CHANGER_CATEGORIES,
    CARD_ROLES_PATH,
    COMBO_DETAILS_PATH,
    MASS_LAND_DENIAL,
    OUTPUT_CSV_PATH,
)
from manamap.pilot.card_pool import card_flags, corpus_oracle
from manamap.pilot.common import (
    deck_dir,
    load_card_roles,
    load_combo_details,
    load_deck_cards,
)

# The combo predicates and the included-line rows live in `deck_combos` now —
# the bracket is a floor over the lines a deck CONTAINS, and the module that
# also knows about near misses owns the containment. The names stay importable
# from here for every caller that learned them here (`deck_facts`, the tests).
from manamap.pilot.deck_combos import (  # noqa: F401 - re-exported
    COMMANDER_TELL,
    INFINITE_PREFIX,
    assumes_other_commander,
    combos_in_deck,
    included_combos,
    is_infinite,
)


def load_reference():
    """Load the three global artifacts an assessment needs.

    Returns (card_flags, roles, details) where card_flags is
    {name: {"game_changer": bool, "legal_commander": str}}.
    """
    missing = [p for p in (OUTPUT_CSV_PATH, CARD_ROLES_PATH, COMBO_DETAILS_PATH) if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing reference artifacts: "
            + ", ".join(str(p) for p in missing)
            + " — run `manamap extract`, `manamap card-roles`, `manamap process-combos`."
        )

    return _card_flags(), load_card_roles(), load_combo_details()


def _card_flags():
    """{name: {game_changer, legal_commander}} from cards.csv, once per process.

    Three modules built this identical dict from three separate parses; it now
    lives once in `card_pool`.
    """
    return card_flags()


#: "Take an extra turn after this one", "target player takes two extra turns": a card
#: that GIVES a turn. Swept over every Commander-legal card on 2026-12-14: 52 match.
#: Left out on purpose: the hosers that make a player SKIP an extra turn (Stranglehold,
#: Ugin's Nexus's first line, Trouble in Pairs), and Emrakul, the Promised End, whose
#: extra turn goes to the opponent it controlled.
_EXTRA_TURN = re.compile(
    r"\btakes? (?:an|one|two|three|that many|x) (?:extra|additional) turns?\b", re.I)
_EXTRA_TURN_NOT = re.compile(
    r"can't take extra turns|after that turn, that player takes an extra turn", re.I)


def written_on_older_ladder(path):
    """The date a tracked file was last committed, when that is BEFORE the current
    bracket ladder (`BRACKET_LADDER`) and the file is unchanged since; else None.

    A rules change makes an artifact's bracket figures STALE, not wrong: a build plan
    or a diagnosis that read floor 3 on 2026-12-01 was right on the ladder it was
    written on. The validators skip their bracket cross-checks for such a file and say
    so, the way an older goldfish model is reported rather than failed. A file written
    or edited since the ladder changed is checked in full. Git is the clock (CI clones
    with full history); without git the answer is None, i.e. checked in full.
    """
    import subprocess

    from manamap.config import BRACKET_LADDER
    path = Path(path)
    try:
        cwd = path.parent
        dirty = subprocess.run(["git", "status", "--porcelain", "--", path.name], cwd=cwd,
                               capture_output=True, text=True, timeout=10)
        if dirty.returncode != 0 or dirty.stdout.strip():
            return None
        got = subprocess.run(["git", "log", "-1", "--format=%cs", "--", path.name], cwd=cwd,
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    when = got.stdout.strip()
    return when if got.returncode == 0 and when and when < BRACKET_LADDER else None


def older_ladder_note(when):
    from manamap.config import BRACKET_LADDER
    return (f"OLDER LADDER — written {when}, before the {BRACKET_LADDER} bracket ladder; its "
            f"bracket figures are not checked against today's. Re-run it to read it on the new one.")


def takes_extra_turn(text):
    """Does this oracle text give a player an extra turn?"""
    text = text or ""
    return bool(_EXTRA_TURN.search(_EXTRA_TURN_NOT.sub("", text)))


def game_changer_floor(game_changers):
    """`(floor, fast)` for a deck's Game Changers on the 2026-12-14 ladder.

    Clash (3) allows three and no Permanent Fast Mana; High-Power (4) six, at most
    three of them fast mana; anything past that is Unlimited (5). None of them: 1.
    """
    fast = sorted(n for n in game_changers if n in GAME_CHANGER_CATEGORIES[FAST_MANA_CATEGORY])
    n = len(game_changers)
    if not n:
        return 1, fast
    for b in (3, 4):
        lim, fast_lim = BRACKETS[b]["game_changers"], BRACKETS[b]["fast_mana_game_changers"]
        if n <= lim and len(fast) <= fast_lim:
            return b, fast
    return 5, fast


def _categories(name):
    front = name.split(" // ")[0]
    return sorted(c for c, members in GAME_CHANGER_CATEGORIES.items() if front in members)


def assess(names, card_flags, roles, details, commanders=(), oracle=None):
    """Compute a bracket floor and the evidence for it. Returns a report dict.

    `oracle` ({name: text}) is read for extra turns; None reads the corpus.
    """
    names = sorted(set(names))
    commanders = set(commanders)
    oracle = corpus_oracle() if oracle is None else oracle
    # FILE ORDER, not ranked: the first highest-bracket line is the named driver
    # and the two-card list is written in this order, so every tracked report
    # depends on it (`included_combos`' docstring).
    all_contained = included_combos(names, commanders, details, ranked=False)

    excluded = [c for c in all_contained if c["assumes_other_commander"]]
    contained = [c for c in all_contained if not c["assumes_other_commander"]]

    game_changers = sorted(n for n in names if card_flags.get(n, {}).get("game_changer"))
    # Where Scryfall's copy of the list (the corpus) disagrees with the published one.
    corpus_disagrees = sorted(
        n for n in names
        if n in card_flags and "game_changer_corpus" in card_flags[n]
        and bool(card_flags[n]["game_changer_corpus"]) != bool(card_flags[n].get("game_changer")))
    banned = sorted(n for n in names if card_flags.get(n, {}).get("legal_commander") == "banned")
    denial = sorted(n for n in names if n in MASS_LAND_DENIAL)
    tutors = sorted(n for n in names if "tutor:unrestricted" in roles.get(n, []))
    extra_turns = sorted(n for n in names if takes_extra_turn(oracle.get(n)))

    infinites = [c for c in contained if c["infinite"]]
    two_card = [c for c in infinites if len(c["cards"]) == 2]
    early = [
        c for c in two_card
        if c.get("mana_value_needed") is not None
        and c["mana_value_needed"] <= BRACKET_EARLY_COMBO_MANA
    ]

    brackets = [c["bracket"] for c in contained if c.get("bracket") is not None]
    combo_floor = max(brackets) if brackets else 1

    # Each driver states the floor it forces and why, so a disagreement with a
    # declared bracket is always traceable to a named card or line.
    drivers = []
    floor = 1

    gc_floor, fast = game_changer_floor(game_changers)
    if game_changers:
        floor = max(floor, gc_floor)
        drivers.append({
            "signal": "game_changers",
            "forces": gc_floor,
            "detail": (f"{len(game_changers)} Game Changer(s): {', '.join(game_changers)}"
                       + (f"; {len(fast)} Permanent Fast Mana: {', '.join(fast)}" if fast else "")),
        })

    if combo_floor > 1:
        floor = max(floor, combo_floor)
        worst = max(contained, key=lambda c: (c.get("bracket") or 0))
        drivers.append({
            "signal": "combo_content",
            "forces": combo_floor,
            "detail": f"highest-bracket line present: {' + '.join(worst['cards'])}",
        })

    if two_card:
        # Clash bars a two-card combo at ANY turn since 2026-12-14; how early it
        # can assemble is reported, no longer ruled on.
        floor = max(floor, 4)
        example = (early or two_card)[0]
        drivers.append({
            "signal": "two_card_infinite",
            "forces": 4,
            "detail": (
                f"{len(two_card)} two-card infinite(s); "
                f"{len(early)} assemble at mana value <= {BRACKET_EARLY_COMBO_MANA}. "
                f"e.g. {' + '.join(example['cards'])}"
            ),
        })

    if len(extra_turns) > BRACKETS[3]["extra_turn_cards"]:
        floor = max(floor, 4)
        drivers.append({
            "signal": "extra_turns",
            "forces": 4,
            "detail": (f"{len(extra_turns)} extra-turn cards (more than one reads as intending "
                       f"more than one extra turn): {', '.join(extra_turns)}"),
        })

    if denial:
        floor = max(floor, 5)
        drivers.append({
            "signal": "mass_land_denial",
            "forces": 5,
            "detail": ", ".join(denial),
        })

    notes = [
        "Brackets are a conversation, not a calculator — this is the lowest "
        "bracket the deck's contents are consistent with, not a verdict.",
        f"Read on WotC's {BRACKET_LADDER} ladder (Exhibition, Battlecruiser, Clash, "
        "High-Power, Unlimited).",
        f"Tutor density ({len(tutors)}) is reported, never scored: WotC removed "
        "the tutor restriction on 2025-10-21 and now relies on Game Changers "
        "membership, which is already counted above.",
        "Mass land denial is checked against a curated list and is incomplete "
        "by construction.",
    ]
    if extra_turns and len(extra_turns) <= BRACKETS[3]["extra_turn_cards"]:
        notes.append(f"One extra-turn card ({extra_turns[0]}) is fine in every bracket; "
                     "with heavy recursion WotC reads it as more than one.")
    if corpus_disagrees:
        notes.append("The corpus's Game Changer flag disagrees with the published list on "
                     f"{', '.join(corpus_disagrees)}: the published list was used; a corpus "
                     "refresh is due.")
    if banned:
        notes.append(f"Deck contains Commander-banned cards: {', '.join(banned)}.")
    if excluded:
        notes.append(
            f"{len(excluded)} known line(s) excluded: they assume one of their own "
            f"pieces is your commander, and it isn't. See CR 903.9a."
        )

    return {
        "ladder": BRACKET_LADDER,
        "floor": floor,
        "floor_name": BRACKETS[floor]["name"],
        "drivers": drivers,
        "game_changers": game_changers,
        "game_changer_categories": {n: _categories(n) for n in game_changers},
        "fast_mana_game_changers": fast,
        "banned": banned,
        "mass_land_denial": denial,
        "extra_turns": extra_turns,
        "tutors": tutors,
        "combo_count": len(contained),
        "combo_bracket_floor": combo_floor,
        "two_card_infinites": [
            {"cards": c["cards"], "produces": c["produces"],
             "mana_value_needed": c.get("mana_value_needed"), "bracket": c.get("bracket")}
            for c in two_card
        ],
        "excluded_commander_assumption": [
            {"cards": c["cards"], "bracket": c.get("bracket")} for c in excluded
        ],
        "notes": notes,
    }


def offending_cards(report, target):
    """Cards to consider cutting to reach `target`, most-implicated first.

    Returns [{"name", "reason", "forces"}]. Empty when the floor already fits.
    """
    if report["floor"] <= target:
        return []

    limits = BRACKETS[target]
    limit, fast_limit = limits["game_changers"], limits["fast_mana_game_changers"]
    counts = {}

    def bump(name, reason, forces):
        entry = counts.setdefault(name, {"name": name, "reasons": set(), "forces": forces})
        entry["reasons"].add(reason)
        entry["forces"] = max(entry["forces"], forces)

    fast = report.get("fast_mana_game_changers") or []
    if fast_limit is not None and len(fast) > fast_limit:
        # Clash allows no fast-mana Game Changer at all; High-Power three.
        for name in fast:
            bump(name, "Permanent Fast Mana game changer", target + 1)

    if limit is not None and len(report["game_changers"]) > limit:
        # Everything over the limit is a candidate; the caller ranks by slot value.
        for name in report["game_changers"]:
            bump(name, "game changer", target + 1)

    if limits["two_card_infinites"] == 0:
        for combo in report["two_card_infinites"]:
            for name in combo["cards"]:
                bump(name, f"two-card infinite with {' + '.join(combo['cards'])}", 4)

    turns = report.get("extra_turns") or []
    if limits["extra_turn_cards"] is not None and len(turns) > limits["extra_turn_cards"]:
        for name in turns:
            bump(name, "more than one extra-turn card", 4)

    if not limits["mass_land_denial"]:
        for name in report["mass_land_denial"]:
            bump(name, "mass land denial", 5)

    ranked = sorted(
        counts.values(),
        key=lambda e: (-e["forces"], -len(e["reasons"]), e["name"]),
    )
    return [{"name": e["name"], "reasons": sorted(e["reasons"]), "forces": e["forces"]}
            for e in ranked]


def format_report(slug, report, target=None):
    """Human-readable assessment block."""
    lines = [f"{slug}: bracket floor {report['floor']} ({report['floor_name']})"]
    if target is not None:
        verdict = "OK  " if report["floor"] <= target else "OVER"
        lines.append(f"{verdict} target bracket {target} ({BRACKETS[target]['name']})")
    for driver in report["drivers"]:
        lines.append(f"  → {driver['signal']} forces {driver['forces']}: {driver['detail']}")
    if not report["drivers"]:
        lines.append("  → nothing in the deck raises it above 1")
    lines.append(
        f"  {report['combo_count']} known combo(s) fully contained; "
        f"{len(report['two_card_infinites'])} two-card infinite(s); "
        f"{len(report.get('extra_turns') or [])} extra-turn card(s); "
        f"{len(report['tutors'])} unrestricted tutor(s)"
    )
    for combo in report["excluded_commander_assumption"]:
        lines.append(f"  excluded (assumes its own commander): {' + '.join(combo['cards'])}")
    if target is not None and report["floor"] > target:
        lines.append("  Cut candidates:")
        for card in offending_cards(report, target)[:10]:
            lines.append(f"    - {card['name']} ({'; '.join(card['reasons'])})")
    for note in report["notes"]:
        lines.append(f"  note: {note}")
    return "\n".join(lines)


def main(args):
    branch = getattr(args, "branch", None)
    doc = load_deck_cards(args.slug, branch)
    cards = doc.get("cards", [])
    names = [c["name"] for c in cards]
    commanders = [c["name"] for c in cards if c.get("is_commander")]
    card_flags, roles, details = load_reference()
    report = assess(names, card_flags, roles, details, commanders)
    target = getattr(args, "target", None)

    report["slug"] = args.slug
    # THE LIST IT READ (2026-10-17). Every other derived artifact stamps the
    # measured sha so `deck-status` can call it STALE; this one did not, so a
    # floor computed against last month's list read OK forever, and "our floor
    # vs DeckCheck's bracket" would have compared a stale-checkable file with
    # one nothing could check.
    report["decklist_sha256"] = doc.get("decklist_sha256")
    out = deck_dir(args.slug, branch) / "bracket_report.json"

    # A deck's target bracket is a property of the DECK, not of this invocation.
    # Without this, `bracket-check <slug>` with no --target silently rewrote the
    # tracked report and dropped `target`, `within_target` and `cut_candidates` —
    # the file went from answering "is this deck inside its bracket" to answering
    # only "what is its floor", and nothing said so. It happened twice to hapatra
    # in one session, each time as a side effect of an agent re-deriving a figure.
    if target is None and out.exists():
        try:
            with open(out) as f:
                target = json.load(f).get("target")
        except (OSError, ValueError):      # pragma: no cover — unreadable report
            target = None

    if target is not None:
        report["target"] = target
        report["within_target"] = report["floor"] <= target
        report["cut_candidates"] = offending_cards(report, target)

    # Write the assessment as a ◆ artifact, not just stdout. A floor that only
    # exists in a terminal cannot be cited by validate-build, cached as a
    # routine input, or rendered into a manual.
    with open(out, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")

    if getattr(args, "as_json", False):
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_report(args.slug, report, target))
        print(f"  Wrote {out}")

    # `gate=False` is regen's: the report still says `within_target: false`, and the
    # re-read goes on measuring the list (2026-12-17).
    if target is not None and report["floor"] > target and getattr(args, "gate", True) is not False:
        sys.exit(1)


if __name__ == "__main__":
    raise SystemExit("Run via `manamap pilot bracket-check <slug>`.")
