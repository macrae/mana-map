"""Pilot: one diagnostic run — the deck's vitals, measured, with intervals.

    manamap pilot diagnose <slug> [--branch NAME] [--vs main] [--json]

MAP OF THIS FILE (in order):
  ARTIFACT / HARNESS / FLEET ..  `diagnostic.json`, the frozen seed + iterations,
                    fleet context bands, and the thresholds with their reasons.
  _place / _rate    a reading against the fleet; a rate with its Wilson interval.
  commanders / stall / declaration_fits / engine / mana / _late / steam / output
                    the axes, each read from the goldfish's per-game rows:
                    command zone, P(no legal play), engine online by when, land
                    drops and mana, late-game steam, and the magnitude series.
  PER_GAME / per_game  per-game values per row, kept for paired comparison.
  align             a branch's cards placed in the champion's slots.
  run / run_on      PUBLIC ENTRY: one reading of a list on disk / held in memory;
                    `keep_games` and `align` are what let two readings pair.
  ── Comparison ──   `ablate` (cut a set, with a same-size placebo), `compare`
                    (two readings, Newcombe on each difference), `mde` / `_mde`.
  ── Reading the numbers ──  `as_frequency` / `_pair` / `interpret`: what moved,
                    what it cost, what still limits it.
  ── CLI ──          `_print` / `_print_compare`; `main` runs one reading, or two
                    with `--vs`, and `--write` saves `diagnostic.json`.

THE LOOP THIS CLOSES is measure -> change -> re-measure. Everything here already
had a home; what was missing was a single reading that can be taken before and
after a change and compared honestly. The whole existing stack costs 12.6s on one
deck, so re-measuring is cheap enough to do on every swap rather than as a
ceremony.

WHAT IT ADDS OVER `benchmark`, and why both exist. `benchmark` freezes a harness
so twelve decks can be put beside each other; it reads the 99 and ignores the
declaration on purpose, because a benchmark that read one would rank decks partly
on how well their pilot writes JSON. This reads THE DECLARATION, and asks a
different question: is this deck doing what IT says it does. The two must not be
merged — one is cross-deck and strategy-blind, the other is strategy-relative and
never ranked against another deck.

NO AGGREGATE SCORE, AND THAT REFUSAL IS UNCHANGED. `benchmark.py` records why:
`speed` spans 400x across the fleet and ranks a combo deck last for not
attacking, `consistency` was `speed` under another name at r=0.78, and two of the
four inputs correlate at 0.97. Grading here is PER AXIS and always against this
deck's own declared target, which dissolves the archetype problem rather than
hiding it — heliod killing slowly is a fault only if heliod claims to kill fast.

EVERY RATE CARRIES AN INTERVAL. `sim/stats.wilson_bounds` already exists and a
rate published without one is what this repo refuses everywhere else.
"""

import collections
import json
import math
import statistics
from collections import Counter

from manamap.pilot.common import deck_dir, deck_file, load_json
from manamap.sim import stats as st

ARTIFACT = "diagnostic.json"

#: The frozen configuration for a diagnostic reading. Separate from
#: `benchmark.HARNESS` because they answer different questions and must be
#: versioned independently — a benchmark comparable across decks, a diagnostic
#: comparable across VERSIONS of one deck.
HARNESS = {
    # 2: a seed per game, so readings pair game by game (2026-10-04).
    "version": 2,
    "iterations": 10000,
    "seed": 20260826,
    "max_turn": 10,
}

#: Turn windows the diagnostic reports against. Turn 1 is excluded from the
#: headline stall figure on purpose and the reason is measured: on ur-dragon
#: P(stall) is 0.629 on turn one and 0.040 by turn three, because a Commander
#: deck has one mana on turn one and almost no one-drops. Including it would
#: make the metric mostly a restatement of that structural fact.
STALL_FROM_TURN = 2

#: THE LATE WINDOW, AND WHY IT IS A SECOND NUMBER RATHER THAN A NEW DEFAULT.
#: `STALL_FROM_TURN` averages the whole game, and on edgar-vampires turns 1 and 2
#: stall at 0.559 and 0.247 — most of the total, and all of it the structural
#: "no lands yet" fact the comment above already describes. That swamps the
#: window the pilot actually complains about. Their captain's log, entry 006:
#: "get out to turn eight, nine, ten and not have enough cards in hand to play
#: things", and the series bends the wrong way exactly there — 0.027 at T6
#: against 0.039 / 0.050 / 0.052 at T7-9, intervals that do not overlap.
#:
#: The headline figure is NOT moved to 7: the fleet band below was measured at
#: `STALL_FROM_TURN` and `_place` reads it, so changing it would silently
#: re-place every deck against a band that no longer describes the same thing.
LATE_FROM_TURN = 7


#: WHERE THE FLEET SITS, so a reading can be placed without being GRADED against
#: other decks. Measured across all 13 tracked decks at 4,000 games each on
#: 2026-08-26. It is context, never a verdict: the grade is strategy-relative and
#: comes from the deck's own declaration, because a combo deck is not unhealthy
#: for scoring badly on a brawler's axis.
#:
#: `tests/test_pilot_diagnostic.py` re-derives these from the fleet, so they
#: cannot outlive their evidence — the discipline `scaffold_targets.BROAD_GROUP`
#: already uses.
FLEET = {
    "stall_two_in_a_row": {"min": 0.008, "median": 0.036, "max": 0.079},
    "missed_land_drop_by_five": {"min": 0.342, "median": 0.452, "max": 0.546},
    "mulliganed": {"min": 0.163, "median": 0.213, "max": 0.261},
}

#: PRD-v1'S THRESHOLD IS INERT AND THAT IS WHY IT IS NOT HERE. It asks for
#: `P(stall by turn 4) > 0.15 -> red`. Across the whole fleet the highest reading
#: is **0.079**, so it fires on ZERO of 13 decks — a red line that can never go
#: red, which is as useless as one that always does and would have shipped
#: looking rigorous. This repo has rejected three checks for the opposite failure
#: (one fired on 27% of correct data); this is the same mistake pointing the
#: other way, and the only way to see either is to run the fleet first.
PRD_STALL_THRESHOLD_REJECTED = 0.15

#: THREE OF THE MANA READINGS ARE ONE MEASUREMENT. Measured across the fleet:
#: missed-drop-by-five vs the all-turn drop rate r = +0.994, vs mulligan rate
#: r = +0.968, and the latter two r = +0.958. They are all driven by land count.
#: `benchmark.py` already recorded the two-way version of this (r = 0.97) and
#: refused to sum them; the third member is new. They are reported together with
#: the correlation stated, so three confirmations of one fact cannot read as
#: three findings — and nothing here adds them.
#: MEASURED across 13 decks at a uniform harness with both models on:
#: board power@6 vs damage@8 r=+0.97, vs kill@10 r=+0.98; damage@8 vs kill@8
#: r=+0.92. One dimension, three views. The hoard is NOT part of it (r=0.08 to
#: 0.25 against all three), which is what makes it a real second axis rather
#: than `consistency`'s mistake again.
COMBAT_READINGS_ARE_CORRELATED = (
    "board power, damage and kill rate move together across the fleet "
    "(r = +0.86 to +0.98): they are one dimension seen three ways. Read them "
    "as one signal, and rank on only one of them — `damage_8` is the axis, "
    "because a kill rate floors out on decks that rarely kill.")

MANA_READINGS_ARE_CORRELATED = (
    "missed-drop-by-five, the all-turn drop rate and the mulligan rate move "
    "together across the fleet (r = +0.96 to +0.99): they are one measurement "
    "seen three ways, all driven by land count. Read them as one signal."
)

#: Stall is the one reading INDEPENDENT of that family — r = -0.26 to -0.41
#: against all three — so it is a genuine second dimension rather than the same
#: fact restated, which is what `consistency` turned out to be in the benchmark.


def place_in(value, band, higher_is_better=False, scope="fleet"):
    """Where a reading sits against a band `{min, median, max}` — context,
    never a grade. ONE VOCABULARY: the fleet artifact places every deck in its
    bracket's bands through this same function, so a placement word means the
    same thing on the dossier and on the fleet page. `higher_is_better` flips
    which end is "better"; `scope` names the median ("fleet" or "bracket")."""
    if band is None or value is None or "min" not in band:
        return None
    lo_word, hi_word = ("worse", "better") if higher_is_better else ("better", "worse")
    if value < band["min"]:
        return f"{lo_word} than any tracked deck"
    if value > band["max"]:
        return f"{hi_word} than any tracked deck"
    return (f"above the {scope} median" if value > band["median"]
            else f"below the {scope} median")


def _place(value, key):
    """Where a reading sits against the fleet — context, never a grade."""
    return place_in(value, FLEET.get(key))


def _rate(k, n):
    """A rate with its 95% interval, or an absent reading rather than a zero."""
    if not n:
        return None
    lo, hi = st.wilson_bounds(k, n)
    return {"rate": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": n}


def commanders(rows):
    """When is the WHOLE command zone on the battlefield.

    A PARTNER DECK'S IGNITION IS THE JOINT, NOT TWO MARGINALS. `goldfish`
    reports each commander's own cast turn and the engine needs both: on
    sharknado Brallin taxes the DISCARD half of a wheel and Shabraz the DRAW
    half, so a game that lands Brallin on turn 3 and Shabraz on turn 9 reads
    well on both rows and has nothing running until turn 9.

    ABSENT FOR A DECK WITH ONE COMMANDER, deliberately. `partner_turn` is None
    for every game there, and reporting "both online = the commander's turn"
    would put a figure on a question that deck does not have — the same reading
    as a real joint, and not one.
    """
    if not rows or "partner_turn" not in rows[0]:
        return None
    if all(r["partner_turn"] is None for r in rows):
        return None
    n = len(rows)
    turns = len(rows[0]["stall_by_turn"]) if "stall_by_turn" in rows[0] else 10
    both = [max(r["commander_turn"], r["partner_turn"]) for r in rows
            if r["commander_turn"] is not None and r["partner_turn"] is not None]
    out = {
        "both_online_by_turn": {
            str(t + 1): _rate(sum(1 for b in both if b <= t + 1), n)
            for t in range(turns)},
        "never_both_online": _rate(n - len(both), n),
    }
    if both:
        out["mean_both_online_turn"] = round(sum(both) / len(both), 3)
        out["median_both_online_turn"] = sorted(both)[len(both) // 2]
    return out


def stall(rows):
    """P(no legal play), per turn and as a run of two.

    A STALL IS A TURN WITH NOTHING CASTABLE, not a turn with nothing cast. The
    goldfish is a resource model — it never casts a wipe or a counterspell — so
    "nothing was cast" measures what the model declines to represent. Scored that
    way ur-dragon reads 6.4 dead turns in ten while its hand grows to eleven
    cards. `goldfish` records castability instead, which needs only mana value
    and available mana and is therefore true of cards the model would never pick
    up.
    """
    if not rows or "stall_by_turn" not in rows[0]:
        return None
    n = len(rows)
    turns = len(rows[0]["stall_by_turn"])
    by_turn = {}
    for t in range(turns):
        by_turn[str(t + 1)] = _rate(sum(r["stall_by_turn"][t] for r in rows), n)
    i0 = STALL_FROM_TURN - 1
    consecutive = sum(
        1 for r in rows
        if any(r["stall_by_turn"][i] and r["stall_by_turn"][i + 1]
               for i in range(i0, turns - 1)))
    # WHICH PROBLEM IT IS. A stall holding cards is a mana problem; a stall with
    # an empty hand is a draw problem, and they want opposite fixes. Measured on
    # ur-dragon: 906 stall turns, none of them an empty hand.
    stalled = [(r, i) for r in rows for i in range(i0, turns) if r["stall_by_turn"][i]]
    empty = sum(1 for r, i in stalled if r["hand_size_by_turn"][i] == 0)
    two = _rate(consecutive, n)
    return {
        "by_turn": by_turn,
        "two_in_a_row": two,
        "fleet": _place(two["rate"] if two else None, "stall_two_in_a_row"),
        "from_turn": STALL_FROM_TURN,
        "cause": {"stall_turns": len(stalled), "hand_empty": empty,
                  "mana_short": len(stalled) - empty},
        "late": _late(rows, turns),
        "basis": "a turn on which no card in hand was castable with the mana "
                 "that turn produced — not a turn on which nothing was cast",
    }


def declaration_fits(targets, names, in_flight=()):
    """Does this declaration describe THE LIST BEING MEASURED?

    A branch inherits the deck's authored `goldfish_targets.json`, which is right
    for a swap and wrong for a rebuild. Measured on ur-dragon's treasure branch:
    every one of the ten targets names cards the branch does not run, because the
    branch cut the whole Dragon-typal package the declaration was written about.

    A number computed from it would be a real measurement OF A DIFFERENT DECK,
    and it would look completely ordinary. So the mismatch is detected and the
    engine reading is withheld, which is the same contract as an absent
    declaration: absent, never zero, and always with the reason.
    """
    # A CARD ANOTHER OPEN BRANCH ADDS IS NOT STRANDED (2026-11-28). The declaration
    # names a branch's add so the branch reads it (ur-dragon's utvara-v1 put Utvara
    # Hellkite in two groups), and the sleeved list then withheld its whole engine
    # reading over a card it was never meant to run. `in_flight` is the open branches'
    # adds ONLY -- cards in no main list -- so a branch that cut the deck's package
    # (the treasure case above) is still caught: its missing cards are the 99's.
    held = set(names) | set(in_flight)
    missing = {}
    for t in targets:
        if not (t.get("required") or t.get("route")):
            continue
        gone = sorted({c for g in (t.get("need") or [])
                       for c in (g.get("any_of") or []) if c not in held})
        if gone:
            missing[t["label"]] = gone
    return missing


def _open_branch_adds(slug, branch):
    """Cards an OPEN branch other than this one runs and the deck's 99 does not."""
    from manamap.pilot.common import deck_dir, load_json
    from manamap.pilot.validate_goldfish_targets import _open_branch_names
    main = {c["name"] for c in (load_json(deck_dir(slug) / "cards.json") or {}).get("cards") or []
            if c.get("name")}
    return _open_branch_names(slug, branch) - main


def engine(rows, targets, missing=None):
    if missing:
        worst = max(missing.items(), key=lambda kv: len(kv[1]))
        return {"available": False,
                "why": (f"the declaration does not describe this list — "
                        f"{len(missing)} load-bearing target(s) name cards it does "
                        f"not run (e.g. '{worst[0][:48]}' wants "
                        f"{', '.join(worst[1][:3])}). A branch inherits the deck's "
                        f"declaration, which is right for a swap and wrong for a "
                        f"rebuild: write the branch its own "
                        f"`goldfish_targets.json`."),
                "declaration_mismatch": {k: v for k, v in list(missing.items())[:6]},
                "declared_targets": len(targets)}
    return _engine(rows, targets)


def _engine(rows, targets):
    """Is the engine online, and by when — measured, never multiplied.

    THE REFUSAL THIS RESOLVES is already on the record: "a deck with four kills
    has no single assembled_rate, and averaging them would be inventing a number
    the simulation never measured." The fix is not a cleverer average. It is for
    the declaration to say which components the deck cannot do without
    (`required: true`) and which are alternative routes to the same end
    (`route: "a"`). Then:

        engine_online = P(every REQUIRED target assembled by turn N)
        any_route     = P(at least one ROUTE assembled by turn N)

    BOTH ARE COUNTED OVER PER-ITERATION ROWS, not composed from marginals.
    Components share cards, so P(A and B) is not P(A)P(B) and a product would be
    wrong in a direction nobody could see.

    ABSENT DECLARATION MEANS AN ABSENT FIGURE, never a zero. A deck whose targets
    say nothing about required-ness gets no engine reading and a note saying so —
    the same contract `model_treasures` keeps, because "0.0" is a measurement
    nobody made.
    """
    req = [i for i, t in enumerate(targets) if t.get("required")]
    routes = [i for i, t in enumerate(targets) if t.get("route")]
    if not req:
        return {"available": False,
                "why": "no target in goldfish_targets.json is marked "
                       "`required: true`, so there is nothing to call the "
                       "engine. Mark the components this deck cannot do "
                       "without — the alternatives get `route`.",
                "declared_targets": len(targets)}
    n = len(rows)
    turns = len(rows[0]["stall_by_turn"]) if rows and "stall_by_turn" in rows[0] else 10

    def met(row, i, turn):
        got = row["target_turns"][i]
        return got is not None and got <= turn

    online, any_route = {}, {}
    for turn in range(1, turns + 1):
        online[str(turn)] = _rate(
            sum(1 for r in rows if all(met(r, i, turn) for i in req)), n)
        if routes:
            any_route[str(turn)] = _rate(
                sum(1 for r in rows if any(met(r, i, turn) for i in routes)), n)
    # The component that fails first is the one to fix, and it is the one a
    # marginal rate can name while a joint cannot.
    bottleneck = None
    if req:
        worst = min(req, key=lambda i: sum(
            1 for r in rows if met(r, i, 3)))
        bottleneck = {"label": targets[worst]["label"],
                      "by_turn_three": _rate(
                          sum(1 for r in rows if met(r, worst, 3)), n)}
    return {
        "available": True,
        "required": [targets[i]["label"] for i in req],
        "routes": [targets[i]["label"] for i in routes],
        "online_by_turn": online,
        "any_route_by_turn": any_route or None,
        "bottleneck": bottleneck,
        "basis": "counted over per-iteration assembly, so the correlations "
                 "between components that share cards are preserved",
    }


def mana(rows):
    """Land drops and available mana — the substrate everything else needs."""
    if not rows:
        return None
    n = len(rows)
    turns = len(rows[0]["mana_by_turn"])
    # THE WINDOW MATTERS AND THE OBVIOUS PHRASING IS USELESS. "Missed any land
    # drop" over ten turns is true in 95.8% of ur-dragon's games and tells you
    # nothing — every deck runs out of lands eventually. What a pilot needs is
    # whether the EARLY drops land, because that is the window a curve is built
    # against.
    early = 5
    return {
        "missed_land_drop_by_five": _rate(
            sum(1 for r in rows if not all(r["land_hits"][:early])), n),
        "missed_land_drop_rate": round(statistics.mean(
            1.0 - (sum(r["land_hits"]) / len(r["land_hits"])) for r in rows), 4),
        "mulliganed": _rate(sum(1 for r in rows if r["mulligans"]), n),
        "mean_mana_by_turn": {
            str(t + 1): round(statistics.mean(r["mana_by_turn"][t] for r in rows), 3)
            for t in range(turns)},
        "fleet": _place(
            (_rate(sum(1 for r in rows if not all(r["land_hits"][:early])), n) or {})
            .get("rate"), "missed_land_drop_by_five"),
        "correlated": MANA_READINGS_ARE_CORRELATED,
        "mana_stdev_turn_five": (
            round(statistics.pstdev([r["mana_by_turn"][4] for r in rows]), 4)
            if turns >= 5 else None),
    }


def _mean_cell(xs):
    """A MEAN with its interval and its spread. The spread rides along because
    an MDE for a mean needs it — `p(1-p)` is a proportion's variance."""
    if not xs:
        return None
    mean, sd = st._mean_sd(xs)
    half = (st.t_crit(len(xs) - 1) * sd / (len(xs) ** 0.5)
            if len(xs) > 1 and sd else 0.0)
    return {"rate": round(mean, 4),
            "ci95": [round(mean - half, 4), round(mean + half, 4)],
            "sd": round(sd, 4), "n": len(xs)}


def _late(rows, turns):
    """THE SAME CAUSE SPLIT, INSIDE THE WINDOW THE PILOT LIVES IN.

    `cause` above counts from turn 2, so on a deck that stalls 0.559 of the time
    on turn one it is mostly a statement about turn one. This asks the question
    again from `LATE_FROM_TURN`, where the pilot's complaint is, and adds the two
    things that complaint is actually about:

    - `hand_size`, per turn. The pilot's words are "not enough CARDS IN HAND",
      and the series has been collected per game since the stall block was
      written (`goldfish_turn.py`, declared beside `stall_by_turn` with the
      comment "a stall with cards left is a mana problem; a stall with an empty
      hand is a draw problem") and aggregated nowhere.
    - `vs_turn_six`, the RISE. The complaint is a SHAPE — fine, then worse — and
      not a level: a deck can hold a low average and still collapse at eight.
      Reported as a difference of two rates with an interval on the DIFFERENCE,
      because two marginal intervals overlapping implies nothing at all.

    Absent rather than zero when the model does not reach the window: a ten-turn
    goldfish on a deck with `LATE_FROM_TURN` past `max_turn` has nothing to say,
    and a 0.0 would read as "it never stalls".
    """
    i0 = LATE_FROM_TURN - 1
    if not rows or turns <= i0:
        return None
    n = len(rows)
    stalled = [(r, i) for r in rows for i in range(i0, turns) if r["stall_by_turn"][i]]
    empty = sum(1 for r, i in stalled if r["hand_size_by_turn"][i] == 0)
    # The pooled rate over the window: stall turns / turn-opportunities, which is
    # a different denominator from `by_turn`'s games and is said so in `basis`.
    opportunities = n * (turns - i0)
    rate = _rate(len(stalled), opportunities)
    # THE RISE, against the floor the series actually has rather than a turn
    # picked by hand: T6 is the minimum on every deck measured so far, but
    # asserting that would be a fleet claim, so it is found, named and reported.
    floor_i = min(range(0, i0), key=lambda i: sum(r["stall_by_turn"][i] for r in rows))
    floor = _rate(sum(r["stall_by_turn"][floor_i] for r in rows), n)
    rise = None
    if rate and floor:
        d = st.diff_proportions(sum(r["stall_by_turn"][floor_i] for r in rows), n,
                               len(stalled), opportunities)
        if d:
            rise = {"from_turn": floor_i + 1, "floor_rate": floor["rate"],
                    "diff": d["diff"], "ci95": d["ci95"],
                    "excludes_zero": d["excludes_zero"]}
    return {
        "from_turn": LATE_FROM_TURN,
        "stall_turns": len(stalled),
        "hand_empty": empty,
        "mana_short": len(stalled) - empty,
        "stall_rate": rate,
        "vs_floor": rise,
        "hand_size": {str(i + 1): _mean_cell([r["hand_size_by_turn"][i] for r in rows])
                      for i in range(i0, turns)},
        "basis": (
            "`stall_rate`'s denominator is turn-OPPORTUNITIES (games x turns in "
            "the window), not games, so it is not comparable to `by_turn`, whose "
            "denominator is games. `vs_floor` compares it to the single turn with "
            "the fewest stalls before the window — the turn is reported, not "
            "assumed. `hand_size` is the hand at the END of the turn, after the "
            "model has cast everything it could afford, so it is a FLOOR on what "
            "a pilot holding cards back would have."),
    }


def steam(rows, got):
    """DOES THE DECK KEEP GOING, AND CAN IT AFFORD TO ANSWER ANYTHING.

    The three questions edgar-vampires' captain's log kept asking that nothing
    in this module could answer: "I ran out of steam", "the interaction never
    got cast", "a two-land keep going fifth".

    `extra_cards` is ABSENT rather than zero when the deck has not opted into
    `model_draw` — the series is a flat zero on the unopted path and a reader
    cannot tell that from a deck with no draw in it, which is the one thing
    this block exists to distinguish.
    """
    if not rows:
        return None
    n = len(rows)
    turns = len(rows[0]["mana_by_turn"])
    opted = bool((got.get("metrics") or {}).get("mean_extra_cards_drawn_by_turn"))
    T = range(turns)

    in_hand = {str(t + 1): _rate(
        sum(1 for r in rows if r["interaction_in_hand_by_turn"][t]), n) for t in T}
    castable = {str(t + 1): _rate(
        sum(1 for r in rows if r["interaction_castable_by_turn"][t]), n) for t in T}
    # CONDITIONAL, AND IT IS THE INTERPRETABLE ONE. Cutting three interaction
    # spells lowers `castable` without anything about the mana changing, so the
    # raw series answers "how much interaction do you run" and this one answers
    # the question actually asked: WHEN you hold one, can you afford it? Its
    # denominator is the games where you held one, which is why it carries its
    # own interval rather than being a division a reader does by hand.
    conditional = {}
    for t in T:
        held = sum(1 for r in rows if r["interaction_in_hand_by_turn"][t])
        ok = sum(1 for r in rows if r["interaction_castable_by_turn"][t])
        conditional[str(t + 1)] = _rate(ok, held)
    return {
        "extra_cards_by_turn": (
            {str(t + 1): _mean_cell([r["drawn_extra_by_turn"][t] for r in rows])
             for t in T} if opted else None),
        # CARDS GAINED (2026-12-13): the extra draws and the cards a discover, a cascade or
        # a reveal gave from our own library without a draw.
        "cards_gained_by_turn": (
            {str(t + 1): _mean_cell([r["cards_gained_by_turn"][t] for r in rows])
             for t in T} if opted and "cards_gained_by_turn" in rows[0] else None),
        "extra_cards_unavailable": None if opted else (
            "this deck does not opt into `model_draw` in goldfish_targets.json, "
            "so every draw beyond the one-a-turn draw step is unmodelled. That "
            "is an absent measurement, not a zero."),
        "interaction_in_hand_by_turn": in_hand,
        "interaction_castable_by_turn": castable,
        "castable_given_in_hand_by_turn": conditional,
        "keep_can_act_by_t3": _rate(
            sum(1 for r in rows if r["keep_can_act_by_t3"]), n),
        # THE PILOT'S OWN KEEP RULE (`pilot_policy.json`, verb `keep`), read on
        # the hand the model kept and never used to mulligan. Absent on a deck
        # that wrote no rule — a pass rate against nothing is not a figure.
        **({"kept_hand_passes_pilot_rule": _rate(
            sum(1 for r in rows if r.get("keep_rule_pass")), n)}
           if any(r.get("keep_rule_pass") is not None for r in rows) else {}),
        "basis": (
            "`castable` is the mana left at the END OF THE MAIN PHASE — the "
            "moment the decision is made, before combat. Extra combat phases "
            "are paid for after it and attack triggers add mana after it, so on "
            "a deck with Aggravated Assault this float is larger than what "
            "survives the turn. It is also a FLOOR against the spending policy: "
            "the model casts everything it can afford every turn, so a pilot "
            "choosing to hold up two mana would score higher. A low figure is a "
            "real finding; a high one is unambiguous good news."),
    }


def wheels(rows, got):
    """WHEN THE WHEELS FIRE, AND ONTO WHAT (2026-10-21).

    sharknado log 002: "those should be finisher kind of things — Shabraz and
    Brallin are already out, they're kind of big, and I drop a wheel on them".
    The model had been firing wheels on any thin hand and recording nothing
    about the turn. These cells are the timing: when the first wheel resolves,
    how many resolve, how many resolve with a payoff out, when the first
    FINISHER lands (a wheel with a COMMANDER on the battlefield and a hand the
    thin-hand clause alone would not have thrown away), and the clog — wheel
    cards held with nothing on the battlefield to pay.

    ABSENT unless the deck opts into `model_discard`: without it no wheel is
    modelled, and a block of zeros would read as "never wheels".
    """
    if not rows or not ((got.get("metrics") or {}).get("discard")):
        return None
    n = len(rows)
    turns = len(rows[0]["wheels_cast_by_turn"])
    T = range(turns)
    cast = sum(r["wheels_cast_by_turn"][-1] for r in rows)
    paid = sum(r["wheels_with_payoff"] for r in rows)
    return {
        "first_wheel_by_turn": {str(t + 1): _rate(
            sum(1 for r in rows if r["first_wheel_turn"] is not None
                and r["first_wheel_turn"] <= t + 1), n) for t in T},
        "wheels_cast_by_turn": {str(t + 1): _mean_cell(
            [r["wheels_cast_by_turn"][t] for r in rows]) for t in T},
        # Pooled over WHEELS, so its n is the wheels fired, not the games, and
        # it has no clean per-game pairing. Under a hold policy it is 1.0 by
        # construction: this cell is the policy-on vs policy-off reading.
        "with_payoff": _rate(paid, cast),
        "finisher_by_turn": {str(t + 1): _rate(
            sum(1 for r in rows if r["finisher_wheel_turn"] is not None
                and r["finisher_wheel_turn"] <= t + 1), n) for t in T},
        "dead_in_hand_by_turn": {str(t + 1): _mean_cell(
            [r["dead_wheels_in_hand_by_turn"][t] for r in rows]) for t in T},
        # The cost beside the count (2026-11-25): cards each opponent drew off our effects.
        "opponent_cards_given_by_turn": {str(t + 1): _mean_cell(
            [r["opponent_cards_given_by_turn"][t] for r in rows]) for t in T},
        # How deep the deck digs (2026-11-25): distinct cards seen by each turn.
        "cards_seen_by_turn": {str(t + 1): _mean_cell(
            [r["cards_seen_by_turn"][t] for r in rows]) for t in T},
        "basis": (
            "a wheel is a card the model reads as one (spell or activated "
            "engine); the discard wheels it cannot parse are named in the "
            "goldfish declaration and are in none of these figures. A finisher "
            "needs a COMMANDER out, not merely any payoff, and is read once the turn has "
            "deployed. The table's dislike "
            "of a wheel is in no figure here: this counts what the model "
            "fired, not what a pod forgave."),
    }


def output(got):
    """The MAGNITUDE series, carried through from the goldfish that owns them.

    WHY THIS BLOCK HAD TO EXIST. Every other axis here is a MEMBERSHIP axis: a
    goldfish target asks whether a card was DRAWN, so the ninth member of a
    component raises assembly by the same amount whichever card it is. Measured
    on ur-dragon's treasure branch, all eight declared multipliers returned the
    identical +0.039 — a true answer to "what is one more member worth" and no
    answer at all to "which member", which is the question a pilot actually
    asks. Magnitude is the axis that can separate them, and the goldfish has
    been emitting it all along with nothing exposing it.

    ABSENT ⇒ ABSENT, NEVER ZERO. A deck without `model_treasures` has no hoard
    and one without `model_combat` has no clock; the key is missing rather than
    0.0, which is a measurement nobody made. Same contract as the flags.
    """
    m = got.get("metrics") or {}
    rows = got.get("_results") or []
    out = {}
    # EVERY FIGURE HERE CARRIES ITS INTERVAL, in the same {rate, ci95, n} shape
    # every other block uses — so `candidates._read`, `compare` and the report
    # need no special case for a mean, and a magnitude axis cannot quietly
    # become the one number in this document published bare.
    #
    # Derived from the per-iteration rows rather than restated from `metrics`,
    # because a mean with no dispersion beside it cannot produce one. A test
    # asserts these means agree with the goldfish's own to 3dp, so the goldfish
    # stays the owner of the figure in fact as well as in principle.
    def series(field, present):
        if not present or not rows:
            return None
        turns = sorted({t for r in rows for t in range(len(r.get(field) or []))})
        got_series = {}
        for t in turns:
            xs = [(r.get(field) or [0] * (t + 1))[t] for r in rows
                  if len(r.get(field) or []) > t]
            if not xs:
                continue
            mean, sd = st._mean_sd(xs)
            half = (st.t_crit(len(xs) - 1) * sd / (len(xs) ** 0.5)
                    if len(xs) > 1 and sd else 0.0)
            got_series[str(t + 1)] = {
                "rate": round(mean, 4),
                "ci95": [round(mean - half, 4), round(mean + half, 4)],
                # The spread rides along because an MDE for a MEAN needs it —
                # p(1-p) is a proportion's variance and a hoard of 6.5 has none.
                "sd": round(sd, 4),
                "n": len(xs)}
        return got_series or None

    tre = m.get("treasure") or {}
    hoard = series("treasures_by_turn", tre.get("mean_treasures_in_hoard_by_turn"))
    if hoard:
        out["hoard_by_turn"] = hoard
    com = m.get("combat") or {}
    for field, name, present in (
            ("damage_by_turn", "damage_by_turn", com.get("mean_damage_by_turn")),
            ("board_power_by_turn", "board_power_by_turn",
             com.get("mean_board_power_by_turn"))):
        got_series = series(field, present)
        if got_series:
            out[name] = got_series
    # ALL THE DAMAGE (2026-11-04): present only on a deck with the discard channel.
    total = series("total_damage_by_turn",
                   (m.get("discard") or {}).get("mean_total_damage_by_turn"))
    if total:
        out["total_damage_by_turn"] = total
    # A kill is a RATE, not a mean — it is the share of games closed by turn N,
    # so it takes a Wilson bound like every other proportion here.
    if com.get("kill_by_turn_rate") and rows:
        kills = {}
        for t in range(1, (HARNESS["max_turn"]) + 1):
            k = sum(1 for r in rows
                    if r.get("kill_turn") is not None and r["kill_turn"] <= t)
            kills[str(t)] = _rate(k, len(rows))
        out["kill_by_turn"] = kills
        # THE KILL BY ROUTE (2026-12-13): the same kills split three ways, a partition of
        # the row above, so each part is measured wherever the whole is (a zero is a
        # measured zero). Combat against an opponent who never blocks reads generously;
        # the split says how much of the clock rests on that.
        for route in KILL_ROUTES:
            out[f"kill_{route}_by_turn"] = {
                str(t): _rate(sum(_kill_route(r, t, route) for r in rows), len(rows))
                for t in range(1, HARNESS["max_turn"] + 1)}
        alt = Counter(_route_source(r) for r in rows if _kill_route(r, HARNESS["max_turn"], "alt"))
        if alt:
            # which clocks the third route is, by T10, as shares of all games
            out["kill_alt_sources"] = {k: round(v / len(rows), 4) for k, v in sorted(alt.items())}
    # DAMAGE OUTSIDE COMBAT (2026-12-12; the pilot on Ur-Dragon: "Dragons are fireballing
    # basically"): the damage dealt by entering, triggering and activated sources, which is
    # all the damage less what the attack dealt. Present only where both series are.
    if rows and all(r.get("damage_by_turn") and r.get("combat_only_by_turn") for r in rows):
        burn = {str(t): _mean_cell([v for r in rows
                                    if (v := _noncombat(r, t)) is not None])
                for t in range(1, HARNESS["max_turn"] + 1)}
        if all(burn.values()):
            out["noncombat_damage_by_turn"] = burn
    if not out:
        return {"available": False,
                "why": "no magnitude series — this deck opts into neither "
                       "`model_treasures` nor `model_combat` in "
                       "goldfish_targets.json, so there is no hoard and no "
                       "clock to read. That is an absent measurement, not a zero."}
    out["available"] = True
    out["basis"] = ("means over the same iterations as every other figure here; "
                    "a mean over a skewed sample describes no single game, so "
                    "read a difference rather than a level")
    return out


#: The three routes a kill takes (`goldfish.kill_source`): the attack dealt at least as much
#: as everything else; everything else dealt more; or a clock of its own (a combo line,
#: Approach, Call the Spirit Dragons, poison, ...).
KILL_ROUTES = ("combat", "noncombat", "alt")


def _route_source(r):
    """`goldfish.kill_source`; a won game that records no clock was won on life."""
    from manamap.pilot.goldfish import kill_source
    return kill_source(r if r.get("kill_by") else {**r, "kill_by": "life"})


def _kill_route(r, turn, route):
    """1 when the game was won by `turn` by `route`, else 0."""
    if r.get("kill_turn") is None or r["kill_turn"] > turn:
        return 0
    src = _route_source(r)
    return int(src == route if route in ("combat", "noncombat")
               else src not in ("combat", "noncombat"))


def _noncombat(r, turn):
    """Damage dealt outside the attack by the end of `turn`, or None when this game
    kept no such split."""
    a, b = r.get("damage_by_turn") or [], r.get("combat_only_by_turn") or []
    if len(a) < turn or len(b) < turn:
        return None
    return a[turn - 1] - b[turn - 1]


def _at(field, t):
    def f(r):
        xs = r.get(field) or []
        return xs[t] if len(xs) > t else None
    return f


def _two_stalls(r):
    xs = r.get("stall_by_turn") or []
    i0 = STALL_FROM_TURN - 1
    return 1 if any(xs[i] and xs[i + 1] for i in range(i0, len(xs) - 1)) else 0


def _first_big(r, mv):
    """The turn the first creature of mana value `mv`+ entered, or 99 (2026-11-07)."""
    return min((t for m, t, _route in r.get("big_arrivals") or () if m >= mv), default=99)


#: THE PILOT'S GOAL (2026-11-23): a 5-6 drop onto the battlefield THROUGH MEREN'S
#: EXPERIENCE by turn six. The threshold is the cheapest fatty she can return free.
EXPERIENCE_GOAL = 5
EXPERIENCE_GOAL_TURN = 6


def _first_meren_return(r, mv):
    """The turn Meren's end step first put a creature of mana value `mv`+ onto the
    battlefield, or 99 — EVERY return, a body cast or reanimated earlier included
    (2026-11-23; `big_arrivals` keeps only first arrivals, which undercounted her)."""
    return min((t for m, t in r.get("meren_returns") or () if m >= mv), default=99)


def _experience_at_least(r, n, turn):
    xs = r.get("experience_by_turn")
    return None if xs is None else (1 if len(xs) >= turn and xs[turn - 1] >= n else 0)


def _turns_saved(r):
    """THE CHEAT DIVIDEND, one game: for every big body (mana value 5+) that entered, the
    turns between its arrival and the first turn this game's own mana could have cast it
    (11 if it never could by turn ten); a body that came no earlier than its curve saves 0."""
    total = 0
    for mv, t, _route in r.get("big_arrivals") or ():
        curve = next((i for i, m in enumerate(r["mana_by_turn"], 1) if m >= mv), 11)
        total += max(0, curve - t)
    return total


def recursion(rows):
    """MEREN'S CLOCK (2026-11-07): her experience, the first big body on the battlefield, and
    the turns the deck's cheats save over its own curve. Absent on a deck that does not
    declare `model_commander_recursion` -- there is no graveyard tracked to read."""
    if not rows or "big_arrivals" not in rows[0]:
        return None
    n = len(rows)
    T = range(len(rows[0]["experience_by_turn"]))
    first6 = [_first_big(r, 6) for r in rows]
    via_meren = [_first_meren_return(r, EXPERIENCE_GOAL) for r in rows]
    return {
        "experience_by_turn": {str(t + 1): _mean_cell([r["experience_by_turn"][t] for r in rows])
                               for t in T},
        "experience_goal_by_turn": {
            str(t + 1): _rate(sum(1 for r in rows
                                  if r["experience_by_turn"][t] >= EXPERIENCE_GOAL), n)
            for t in T},
        "first_fatty_by_turn": {str(t + 1): _rate(sum(1 for f in first6 if f <= t + 1), n)
                                for t in T},
        "fatty_via_meren_by_turn": {
            str(t + 1): _rate(sum(1 for f in via_meren if f <= t + 1), n) for t in T},
        "turns_saved": _mean_cell([_turns_saved(r) for r in rows]),
        "basis": ("a big body is a creature of mana value 5+; its route is cast, meren (her end "
                  "step), reanimate or tutor; its curve turn is the first turn THIS game's mana "
                  "reached its mana value. No opponent, so no removal undoes an arrival."),
    }


def _meren_by(r, turn, field, dest="battlefield"):
    """One game's end-step returns up to `turn` (2026-12-14): the count (`field` None) or the
    sum of a field over the log's returns to `dest`. None on a deck with no log."""
    log = r.get("meren_return_log")
    if log is None:
        return None
    got = [e for e in log if e["turn"] <= turn and e["to"] == dest]
    if field is None:
        return len(got)
    if field == "value":
        return sum(e["tokens"] + e["cards"] for e in got)
    return sum(e[field] for e in got)


#: MEREN'S END STEP, read (2026-12-14, the pilot: "how many creatures she brings back, their
#: mana cost, damage, etb's... associated with her bring back"): (key, field, dest) per series.
MEREN_SERIES = (("returns_by_turn", None, "battlefield"),
                ("to_hand_by_turn", None, "hand"),
                ("mv_returned_by_turn", "mv", "battlefield"),
                ("damage_by_turn", "damage", "battlefield"),
                ("value_by_turn", "value", "battlefield"))


def meren_end_step(rows):
    """WHAT MEREN'S END STEP BROUGHT BACK AND WHAT IT DID, by turn, each a mean with its
    interval: returns to the battlefield, returns to hand, the mana value returned, the damage
    and drain the returns' entries dealt, and the tokens and cards they made. Absent on a deck
    whose games keep no return log (no `model_commander_recursion`)."""
    if not rows or "meren_return_log" not in rows[0]:
        return None
    out = {key: {str(t): _mean_cell([_meren_by(r, t, field, dest) for r in rows])
                 for t in range(1, 11)} for key, field, dest in MEREN_SERIES}
    out["basis"] = ("Meren's end step returns the highest mana value creature card she can put "
                    "onto the battlefield (a stated policy), else the highest to hand. An entry's "
                    "damage, drain, tokens and cards are read across it, before any multiplier; "
                    "no opponent, so nothing answers a return.")
    return out


def _fodder_deck(rows):
    return bool(rows) and "tokens_converted_by_turn" in rows[0]


def _noncombat_life(r, turn):
    from manamap.pilot.goldfish import noncombat_life
    return noncombat_life(r, turn)


def _noncombat_kill(r, turn):
    """1 when the game was won by `turn` through anything but the attack (2026-11-24)."""
    from manamap.pilot.goldfish import kill_source
    if r.get("kill_turn") is None or r["kill_turn"] > turn:
        return 0
    return 0 if kill_source(r) == "combat" else 1


def fodder(rows):
    """TOKENS INTO VALUE (2026-11-24, Edgar: "the tokens are the fodder for the engine"):
    tokens made, tokens that died to a payoff, and the mana a free outlet made off them.
    Absent on a deck that does not declare `model_sacrifice` -- nothing is converted there."""
    if not _fodder_deck(rows):
        return None
    T = range(len(rows[0]["tokens_converted_by_turn"]))
    return {
        **{key: {str(t + 1): _mean_cell([r[key][t] for r in rows]) for t in T}
           for key in ("tokens_made_by_turn", "tokens_converted_by_turn", "sac_mana_by_turn")},
        "basis": ("cumulative per game; converted = a creature token that died while a death "
                  "payoff was out to pay on it, by any cause. Outlet mana is not spent."),
    }


GATE_TURNS = ("4", "5")
#: The turns a profile's win is read on, and so the turns its kill is split by route at.
ROUTE_TURNS = ("7", "8", "10")
#: The gate series are read at every turn (the page draws them as a curve); the ROWS are
#: the two turns above.
GATE_CURVE = tuple(str(t) for t in range(1, HARNESS["max_turn"] + 1))
#: The wins a gate is read against: `block.key@turn`, each a PER_GAME key.
GATE_WINS = (("output", "kill_by_turn", "7"), ("output", "kill_by_turn", "8"),
             ("output", "kill_by_turn", "10"),
             ("gate", "commander_lethal_by_turn", "8"))


#: Each gate series as one function of a game and a turn. PER_GAME holds only the turns
#: that are ROWS (it is kept per game for pairing); the curve reads these directly.
_GATE_FN = {
    "commander_out_by_turn": lambda r, n: 1 if r.get("commander_turn") is not None
    and r["commander_turn"] <= n else 0,
    "board_four_by_turn": lambda r, n: None if not r.get("board_power_by_turn")
    else (1 if r["board_power_by_turn"][n - 1] >= 4 else 0),
    "mana_ahead_by_turn": lambda r, n: None if not r.get("mana_by_turn")
    else (1 if r["mana_by_turn"][n - 1] >= n + 1 else 0),
    "commander_lethal_by_turn": lambda r, n: 1 if r.get("commander_lethal_turn") is not None
    and r["commander_lethal_turn"] <= n else 0,
}


def _sets_up(rows, key):
    """A gate at T4 and T5 against each win: the win's rate among the games that cleared
    the gate and among those that missed it, each on its own count. A side with no games
    is left out, never zero."""
    out = {}
    for t in GATE_TURNS:
        cleared = [r for r in rows if _GATE_FN[key](r, int(t))]
        missed = [r for r in rows if not _GATE_FN[key](r, int(t))]
        per = {}
        for blk, wkey, wt in GATE_WINS:
            if blk == "gate" and not any(r.get("commander_lethal_turn") is not None for r in rows):
                continue
            win = PER_GAME[(blk, wkey, wt)]
            cell = {side: _rate(sum(win(r) for r in games), len(games))
                    for side, games in (("cleared", cleared), ("missed", missed)) if games}
            if cell:
                per[f"{blk}.{wkey}@{wt}"] = cell
        out[t] = per
    return out


#: The per-game series a deck may write its own gate in (`goldfish_targets.json` `gate`).
#: Setup the pilot builds toward; nothing here is damage dealt.
GATE_SERIES = ("board_power_by_turn", "bodies_by_turn", "standing_by_turn", "mana_by_turn", "drawn_extra_by_turn",
               "tokens_made_by_turn", "sacrifices_by_turn", "experience_by_turn",
               "life_gained_by_turn", "drain_by_turn", "treasures_by_turn",
               "cards_seen_by_turn", "commander_counters_by_turn", "hand_size_by_turn",
               "lands_by_turn", "landfall_peak_by_turn")
DECLARED = "the deck's own gate"


def condition_label(c):
    """One condition of a declared gate (or route) in words."""
    if "any" in c:
        return "(" + " or ".join(condition_label(x) for x in c["any"]) + ")"
    if "flipped_by" in c:
        return f"commander flipped by T{c['flipped_by']}"
    if "window_reach" in c:
        return f"a window reaching {c['window_reach']}+ off by T{c['by']}"
    if "series" in c:
        return (f"{c['series'].replace('_by_turn', '').replace('_', ' ')} {c['min']}+ "
                f"on T{c['turn']}")
    if "commander_by" in c:
        return f"commander out by T{c['commander_by']}"
    return f"{c.get('group')} by T{c.get('by')}"


def _condition(c, r, labels):
    """One condition on one game: 1, 0, or None when this game cannot answer it (the
    deck's channels do not produce the series, or the group is not declared)."""
    if "any" in c:
        # ONE OF SEVERAL (2026-12-14, a route's setup): held if any part held; unanswerable
        # only when none held and one could not be answered.
        parts = [_condition(x, r, labels) for x in c["any"]]
        if any(p == 1 for p in parts):
            return 1
        return None if any(p is None for p in parts) else 0
    if "flipped_by" in c:
        # A TRANSFORMING COMMANDER FLIPPED (2026-12-14, the pilot: "the gate is Heliod out
        # and flipped by some turn"): only a deck whose model flips it can answer.
        if "heliod_flip_turn" not in r:
            return None
        t = r["heliod_flip_turn"]
        return 1 if t is not None and t <= c["flipped_by"] else 0
    if "window_reach" in c:
        # HELIOD'S WINDOW REACHING N OFF on some turn by `by`: the reachable discount on the
        # last opponent's end step (base draws plus what our cards could force), a dry run.
        s = r.get("window_reach_by_turn")
        if not isinstance(s, list):
            return None
        return 1 if any(x is not None and x >= c["window_reach"] for x in s[:c["by"]]) else 0
    if "series" in c:
        s = r.get(c["series"])
        if not isinstance(s, list) or len(s) < c["turn"]:
            return None
        return 1 if s[c["turn"] - 1] >= c["min"] else 0
    if "commander_by" in c:
        return 1 if r.get("commander_turn") is not None and r["commander_turn"] <= c["commander_by"] else 0
    if c.get("group") not in labels:
        return None
    t = (r.get("target_turns") or [])[labels.index(c["group"])]
    return 1 if t is not None and t <= c["by"] else 0


def mark_declared_gate(rows, spec, targets):
    """Write each game's answer to the deck's own gate onto the game (`gate_declared`,
    and `gate_parts`, one answer per condition): every condition held, 1; any failed, 0;
    any unanswerable, None, so the gate reads absent and never as a deck that missed it."""
    conds = [c for c in (spec or {}).get("all") or [] if isinstance(c, dict)]
    if not conds:
        return
    labels = [t.get("label") for t in targets or []]
    for r in rows:
        parts = [_condition(c, r, labels) for c in conds]
        r["gate_parts"] = parts
        r["gate_declared"] = None if any(p is None for p in parts) else int(all(parts))


def _declared(rows, spec):
    """The declared gate's own cell, each condition's share, and the win when it was
    cleared against when it was missed. None when any game could not answer it."""
    if not rows or any(r.get("gate_declared") is None for r in rows):
        return None
    n = len(rows)
    conds = [c for c in spec.get("all") or [] if isinstance(c, dict)]
    per = {}
    for blk, wkey, wt in GATE_WINS:
        if blk == "gate" and not any(r.get("commander_lethal_turn") is not None for r in rows):
            continue
        win = PER_GAME[(blk, wkey, wt)]
        cell = {side: _rate(sum(win(r) for r in games), len(games))
                for side, games in (("cleared", [r for r in rows if r["gate_declared"]]),
                                    ("missed", [r for r in rows if not r["gate_declared"]]))
                if games}
        if cell:
            per[f"{blk}.{wkey}@{wt}"] = cell
    return {"cell": _rate(sum(r["gate_declared"] for r in rows), n), "sets_up": per,
            "parts": [{"label": condition_label(c),
                       **_rate(sum(r["gate_parts"][i] for r in rows), n)}
                      for i, c in enumerate(conds)]}


#: What a route's WIN is, on one game: its kill by T10 by the route the game was won by
#: (`kill_by`), or any kill.
ROUTE_WINS = {"approach": ("approach",), "life": ("life",), "combo": ("combo",),
              "any": None}


def _route_win(r, win):
    kinds = ROUTE_WINS.get(win or "any")
    return 1 if (r.get("kill_turn") is not None and r["kill_turn"] <= 10
                 and (kinds is None or r.get("kill_by") in kinds)) else 0


def routes(rows, spec, targets):
    """THE ROUTES, ONCE THE GATE IS CLEARED (2026-12-14). The pilot: "the gate is Heliod out
    and flipped by some turn... that is what everything else hinges on. the secondary
    metrics should then measure, once the gate is cleared... how likely are we to be set up
    to execute against any of these other routes".

    Over the games that cleared the deck's declared gate only: per declared route
    (`goldfish_targets.json` `routes`, each `{name, why, win, all: [condition, …]}`), the
    share SET UP (every condition held), and the route's win by T10 among the set-up games
    against the rest of the cleared games (`converts`, `converts_not_set`: two kinds of game,
    not an effect). `any` is the share set up for at least one route. None when the deck
    declares no routes or no gate, or a game could not answer."""
    spec = [x for x in spec or [] if isinstance(x, dict) and x.get("all")]
    if not spec or not rows or any(r.get("gate_declared") is None for r in rows):
        return None
    cleared = [r for r in rows if r["gate_declared"]]
    if not cleared:
        return None
    labels = [t.get("label") for t in targets or []]
    out, setups = {}, []
    for route in spec:
        marks = []
        for r in cleared:
            parts = [_condition(c, r, labels) for c in route["all"]]
            if any(p is None for p in parts):
                return None
            marks.append(int(all(parts)))
        setups.append(marks)
        yes = [r for r, m in zip(cleared, marks) if m]
        no = [r for r, m in zip(cleared, marks) if not m]
        out[route["name"]] = {
            "setup": _rate(sum(marks), len(cleared)),
            "converts": _rate(sum(_route_win(r, route.get("win")) for r in yes), len(yes)),
            "converts_not_set": _rate(sum(_route_win(r, route.get("win")) for r in no), len(no)),
            "win": route.get("win") or "any",
            "conditions": [condition_label(c) for c in route["all"]]}
    out["any"] = _rate(sum(1 for i in range(len(cleared)) if any(m[i] for m in setups)),
                       len(cleared))
    out["cleared_n"] = len(cleared)
    out["basis"] = ("among the games that cleared the deck's own gate only; a route is set "
                    "up when every one of its conditions held; its win is the kill by T10 "
                    "by that route. No opponent, no blocker, no removal")
    return out


def signs(rows, spec, targets):
    """THE DECK'S SIGNS (2026-12-17, Glarb: "add both profile rows"). A sign is a leading read
    the pilot names, `{name, why, all: [condition, …]}` in the gate's own grammar, read on
    EVERY game (not only the gate-cleared ones, as a route is): the share of games in which
    every condition held. Each becomes a row, `sign: <name>`, a KPI or a guardrail may name.
    The per-game marks are written onto the game (`sign_marks`) so two lists pair. None when
    the deck declares none, or any game cannot answer one."""
    spec = [x for x in spec or [] if isinstance(x, dict) and x.get("name") and x.get("all")]
    if not spec or not rows:
        return None
    labels = [t.get("label") for t in targets or []]
    out = {}
    for sg in spec:
        marks = []
        for r in rows:
            parts = [_condition(c, r, labels) for c in sg["all"]]
            if any(p is None for p in parts):
                return None
            marks.append(int(all(parts)))
        for r, m in zip(rows, marks):
            r.setdefault("sign_marks", {})[sg["name"]] = m
        out[sg["name"]] = {**_rate(sum(marks), len(rows)),
                           "conditions": [condition_label(c) for c in sg["all"]]}
    return out


def gate(rows, spec=None):
    """THE GATE (2026-12-12). The pilot: "T10 is a long time... there is a gate that we need
    to clear by T4 or T5 for most decks, and it is the gate that sets up the T8 -- T10 WIN".
    Each figure is the share of games that had cleared one early condition by the end of a
    turn, at every turn; `sets_up` is the win's rate when the gate was cleared against
    when it was missed. A series the deck's channels do not produce is left out, never zero."""
    n = len(rows)
    if not n:
        return None
    out, sets = {}, {}
    have = {"commander_out_by_turn": any(r.get("commander_turn") is not None for r in rows),
            "board_four_by_turn": all(r.get("board_power_by_turn") for r in rows),
            "mana_ahead_by_turn": all(r.get("mana_by_turn") for r in rows)}
    for key, ok in have.items():
        if not ok:
            continue
        out[key] = {t: _rate(sum(_GATE_FN[key](r, int(t)) for r in rows), n)
                    for t in GATE_CURVE}
        sets[key] = _sets_up(rows, key)
    if any(r.get("commander_lethal_turn") is not None for r in rows):
        out["commander_lethal_by_turn"] = {
            t: _rate(sum(_GATE_FN["commander_lethal_by_turn"](r, int(t)) for r in rows), n)
            for t in GATE_CURVE}
    own = _declared(rows, spec) if spec else None
    if own:
        out["declared"] = own["cell"]
        out["declared_parts"] = own["parts"]
        sets["declared"] = {"-": own["sets_up"]}
    if not out:
        return None
    if sets:
        out["sets_up"] = sets
    out["basis"] = ("the share of games that had cleared the condition by the END of that "
                    "turn of ours; no opponent, no blocker, no removal")
    return out


def clock(rows):
    """ACTION AT A DISTANCE (2026-11-24): the life the opponent lost to anything but the
    attack, the games won that way, and the turn a combo line first had every piece out.
    On a fodder deck only (`model_sacrifice`), so no other deck's family changes."""
    if not _fodder_deck(rows):
        return None
    n = len(rows)
    T = range(1, len(rows[0]["tokens_converted_by_turn"]) + 1)
    return {
        "noncombat_life_by_turn": {str(t): _mean_cell([_noncombat_life(r, t) for r in rows])
                                   for t in T},
        "noncombat_kill_by_turn": {str(t): _rate(sum(_noncombat_kill(r, t) for r in rows), n)
                                   for t in T},
        **({"combo_assembled_by_turn": {
            str(t): _rate(sum(1 for r in rows if r["combo_assembled_turn"] is not None
                              and r["combo_assembled_turn"] <= t), n) for t in T}}
           if "combo_assembled_turn" in rows[0] else {}),
        # Life gained, cumulative, and the hand at the end of the turn (2026-11-24: the log's
        # "every game ran dry by turn eight").
        **({"life_gained_by_turn": {str(t): _mean_cell([r["life_gained_by_turn"][t - 1]
                                                        for r in rows]) for t in T}}
           if "life_gained_by_turn" in rows[0] else {}),
        "hand_size_by_turn": {str(t): _mean_cell([r["hand_size_by_turn"][t - 1] for r in rows])
                              for t in T},
        "basis": ("non-combat = every point of life lost that was not the attack: drains, "
                  "death and arrival triggers, pings. A non-combat kill is a life kill where "
                  "those out-dealt the attacks, or a combo. The attacks meet no blockers."),
    }


def dragons(rows):
    """DRAGONS OF EVERY COLOUR (2026-11-28, the pilot: "make sure the goldfish metrics are
    measuring the right thing too... distribution of dragons on the board"). How many of the
    five colours our Dragons cover, one Dragon a colour (the matching Call the Spirit Dragons
    asks), the share of games at all five, and the turn Call's win is ready. On a deck that
    declares `model_dragon_colours` only, so no other deck's family changes."""
    if not rows or "dragon_colours_by_turn" not in rows[0]:
        return None
    n = len(rows)
    T = range(1, len(rows[0]["dragon_colours_by_turn"]) + 1)
    return {
        "colours_by_turn": {str(t): _mean_cell([r["dragon_colours_by_turn"][t - 1] for r in rows])
                            for t in T},
        "five_colour_by_turn": {str(t): _rate(sum(1 for r in rows
                                                  if r["dragon_colours_by_turn"][t - 1] >= 5), n)
                                for t in T},
        **({"spirit_ready_by_turn": {
            str(t): _rate(sum(1 for r in rows if r["spirit_ready_turn"] is not None
                              and r["spirit_ready_turn"] <= t), n) for t in T}}
           if "spirit_ready_turn" in rows[0] else {}),
        # CALL'S OTHER HALF (2026-12-12): the enchantment on the battlefield as a turn's
        # upkeep began (drawn or tutored, then cast), and the +1/+1 counters it has placed.
        **({"call_out_by_turn": {
            str(t): _rate(sum(1 for r in rows if r["call_out_by_turn"][t - 1]), n) for t in T},
            "call_counters_by_turn": {
            str(t): _mean_cell([r["call_counters_by_turn"][t - 1] for r in rows]) for t in T}}
           if "call_counters_by_turn" in rows[0] else {}),
        "basis": ("a colour counts when a DIFFERENT Dragon we control covers it (a bipartite "
                  "matching): gold Dragons by their pips, a changeling as a Dragon, the commander "
                  "once it is out. The goldfish has no removal, so a Dragon never leaves."),
    }


def castable(rows):
    """THE WATCHED CARD (2026-11-28, ur-dragon's Tiamat): the share of games whose mana could pay
    the card named in `castable_watch` by each turn -- lands, rocks, Treasures, colours, the
    eminence and the reducers out -- whether or not it is in hand. Absent on any other deck."""
    if not rows or "castable_turn" not in rows[0]:
        return None
    n = len(rows)
    T = range(1, 11)
    return {
        "card": rows[0]["castable_watch"],
        "castable_by_turn": {str(t): _rate(sum(1 for r in rows if r["castable_turn"] is not None
                                               and r["castable_turn"] <= t), n) for t in T},
        "mean_first_turn": _mean_cell([r["castable_turn"] if r["castable_turn"] is not None else 11
                                       for r in rows]),
        "basis": ("payable after the turn's land drop and before anything is cast; held or not. "
                  "Treasures count as wildcards; the goldfish has no Blood Moon and no land "
                  "destruction."),
    }


#: ONE VALUE PER GAME for each row `net_change.ROWS` reads, keyed by its
#: (block, key, turn). With a seed per game (`goldfish.run`), game i of two lists
#: deals the same shuffle, so the difference can be read GAME BY GAME — a paired
#: interval, far tighter than two independent ones at the same n. A row whose
#: denominator is itself conditional (interaction affordable, given one in hand)
#: has no clean per-game pairing and is left out, so it keeps the unpaired reading.
PER_GAME = {
    ("output", "hoard_by_turn", "10"): _at("treasures_by_turn", 9),
    ("output", "hoard_by_turn", "6"): _at("treasures_by_turn", 5),
    ("output", "damage_by_turn", "10"): _at("damage_by_turn", 9),
    ("output", "total_damage_by_turn", "10"): _at("total_damage_by_turn", 9),
    ("output", "board_power_by_turn", "6"): _at("board_power_by_turn", 5),
    ("output", "kill_by_turn", "6"):
        lambda r: 1 if r.get("kill_turn") is not None and r["kill_turn"] <= 6 else 0,
    ("output", "kill_by_turn", "10"):
        lambda r: 1 if r.get("kill_turn") is not None and r["kill_turn"] <= 10 else 0,
    # THE GATE AND THE WIN IT SETS UP (2026-12-12): `net_change.GATE_ROWS`, outside the family.
    ("output", "kill_by_turn", "8"):
        lambda r: 1 if r.get("kill_turn") is not None and r["kill_turn"] <= 8 else 0,
    **{("gate", _k, _t): (lambda r, _f=_f, _n=int(_t): _f(r, _n))
       for _k, _f in _GATE_FN.items() if _k != "commander_lethal_by_turn" for _t in GATE_TURNS},
    ("gate", "commander_lethal_by_turn", "8"):
        lambda r: _GATE_FN["commander_lethal_by_turn"](r, 8),
    # A slow commander and a saturated T8 (2026-12-12, Ur-Dragon): the cast read later,
    # the kill read earlier, and the damage that is not the attack.
    ("dragons", "call_out_by_turn", "8"):
        lambda r: (1 if r["call_out_by_turn"][7] else 0) if "call_out_by_turn" in r else None,
    ("dragons", "call_counters_by_turn", "10"): _at("call_counters_by_turn", 9),
    ("gate", "commander_out_by_turn", "6"): lambda r: _GATE_FN["commander_out_by_turn"](r, 6),
    ("gate", "commander_out_by_turn", "7"): lambda r: _GATE_FN["commander_out_by_turn"](r, 7),
    ("output", "kill_by_turn", "7"):
        lambda r: 1 if r.get("kill_turn") is not None and r["kill_turn"] <= 7 else 0,
    ("output", "noncombat_damage_by_turn", "8"): lambda r: _noncombat(r, 8),
    # The kill by route (2026-12-13), at each turn a profile's win is read on.
    **{("output", f"kill_{_rt}_by_turn", _t): (lambda r, _rt=_rt, _n=int(_t): _kill_route(r, _n, _rt))
       for _rt in KILL_ROUTES for _t in ROUTE_TURNS},
    ("gate", "declared", None): lambda r: r.get("gate_declared"),
    ("stall", "two_in_a_row", None): _two_stalls,
    ("mana", "missed_land_drop_by_five", None):
        lambda r: 0 if all((r.get("land_hits") or [])[:5]) else 1,
    ("mana", "mulliganed", None): lambda r: 1 if r.get("mulligans") else 0,
    ("steam", "extra_cards_by_turn", "8"): _at("drawn_extra_by_turn", 7),
    ("steam", "cards_gained_by_turn", "8"): _at("cards_gained_by_turn", 7),
    ("steam", "keep_can_act_by_t3", None): lambda r: 1 if r.get("keep_can_act_by_t3") else 0,
    # The pilot's keep rule: None on a deck with no rule, so the paired reading
    # is absent there rather than a column of zeros.
    ("steam", "kept_hand_passes_pilot_rule", None):
        lambda r: None if r.get("keep_rule_pass") is None else (1 if r["keep_rule_pass"] else 0),
    # The wheels' timing (2026-10-21). Absent on a deck that has not opted into
    # `model_discard` — the series is missing there, and `_at` returns None.
    ("wheels", "wheels_cast_by_turn", "10"): _at("wheels_cast_by_turn", 9),
    ("wheels", "finisher_by_turn", "8"):
        lambda r: (None if r.get("wheels_cast_by_turn") is None else
                   1 if r["finisher_wheel_turn"] is not None and r["finisher_wheel_turn"] <= 8
                   else 0),
    ("wheels", "dead_in_hand_by_turn", "5"): _at("dead_wheels_in_hand_by_turn", 4),
    ("wheels", "opponent_cards_given_by_turn", "8"): _at("opponent_cards_given_by_turn", 7),
    ("wheels", "cards_seen_by_turn", "5"): _at("cards_seen_by_turn", 4),
    # Meren's clock (2026-11-07). Absent on a deck with no graveyard tracked.
    ("recursion", "experience_by_turn", "7"): _at("experience_by_turn", 6),
    ("recursion", "first_fatty_by_turn", "6"):
        lambda r: None if "big_arrivals" not in r else (1 if _first_big(r, 6) <= 6 else 0),
    ("recursion", "turns_saved", None):
        lambda r: None if "big_arrivals" not in r else _turns_saved(r),
    # The pilot's goal (2026-11-23): Meren returning a fatty FREE by turn six.
    ("recursion", "experience_goal_by_turn", str(EXPERIENCE_GOAL_TURN)):
        lambda r: _experience_at_least(r, EXPERIENCE_GOAL, EXPERIENCE_GOAL_TURN),
    ("recursion", "fatty_via_meren_by_turn", str(EXPERIENCE_GOAL_TURN)):
        lambda r: None if "meren_returns" not in r else
        (1 if _first_meren_return(r, EXPERIENCE_GOAL) <= EXPERIENCE_GOAL_TURN else 0),
    # Meren's end step (2026-12-14). Absent on a deck whose games keep no return log.
    **{("meren", _k, str(_t)): (lambda r, _t=_t, _f=_f, _d=_d: _meren_by(r, _t, _f, _d))
       for _k, _f, _d in MEREN_SERIES for _t in (8, 10)},
    # Tokens into value (2026-11-24, Edgar). Absent on a deck without `model_sacrifice`.
    ("fodder", "tokens_converted_by_turn", "8"): _at("tokens_converted_by_turn", 7),
    ("clock", "noncombat_life_by_turn", "10"):
        lambda r: None if "tokens_converted_by_turn" not in r else _noncombat_life(r, 10),
    ("clock", "noncombat_kill_by_turn", "10"):
        lambda r: None if "tokens_converted_by_turn" not in r else _noncombat_kill(r, 10),
    ("clock", "life_gained_by_turn", "8"):
        lambda r: None if "tokens_converted_by_turn" not in r else _at("life_gained_by_turn", 7)(r),
    ("clock", "hand_size_by_turn", "8"):
        lambda r: None if "tokens_converted_by_turn" not in r else _at("hand_size_by_turn", 7)(r),
    # The watched card castable (2026-11-28). Absent on a deck without `castable_watch`.
    **{("castable", "castable_by_turn", str(_t)):
       (lambda _t: lambda r: None if "castable_turn" not in r else (
           1 if r["castable_turn"] is not None and r["castable_turn"] <= _t else 0))(_t)
       for _t in range(5, 11)},
    ("castable", "mean_first_turn", None):
        lambda r: None if "castable_turn" not in r else (
            r["castable_turn"] if r["castable_turn"] is not None else 11),
    # Dragons of every colour (2026-11-28). Absent on a deck without `model_dragon_colours`.
    ("dragons", "colours_by_turn", "8"): _at("dragon_colours_by_turn", 7),
    ("dragons", "five_colour_by_turn", "10"):
        lambda r: None if "dragon_colours_by_turn" not in r else (
            1 if r["dragon_colours_by_turn"][9] >= 5 else 0),
    ("dragons", "spirit_ready_by_turn", "10"):
        lambda r: None if "spirit_ready_turn" not in r else (
            1 if r["spirit_ready_turn"] is not None and r["spirit_ready_turn"] <= 10 else 0),
    ("clock", "combo_assembled_by_turn", "8"):
        lambda r: None if "tokens_converted_by_turn" not in r or "combo_assembled_turn" not in r
        else (1 if r["combo_assembled_turn"] is not None and r["combo_assembled_turn"] <= 8 else 0),
}


def per_game(rows):
    """{"block|key|turn": [value or None per game]} for every PER_GAME row, and each declared
    sign's per-game mark (`signs|<name>|None`)."""
    out = {f"{b}|{k}|{t}": [fn(r) for r in rows] for (b, k, t), fn in PER_GAME.items()}
    for name in {n for r in rows for n in (r.get("sign_marks") or {})}:
        out[f"signs|{name}|None"] = [(r.get("sign_marks") or {}).get(name) for r in rows]
    return out


def align(base_cards, cards):
    """`cards` reordered to `base_cards`' SLOTS: a card both lists hold keeps its
    slot, and the cards only `cards` holds fill the slots of the ones it dropped
    (by name, so the order is the same whoever builds the list).

    WHY: the goldfish shuffles the list it is given, and a seed per game fixes the
    shuffle of SLOTS, not of cards. A new card appended at the end shifts every
    slot after the one it replaced, and two lists that differ by one card then
    play different games — the pairing is lost. Aligned, game i of the two lists
    differs only where the swapped card sits."""
    def k(c):
        return str(c.get("name") or "").split(" // ")[0].strip().lower()
    pool = {k(c): c for c in cards}
    base_keys = {k(c) for c in base_cards}
    extras = sorted((c for c in cards if k(c) not in base_keys), key=lambda c: k(c))
    out = []
    for c in base_cards:
        hit = pool.pop(k(c), None)
        if hit is not None:
            out.append(hit)
        elif extras:
            out.append(extras.pop(0))
    taken = {id(c) for c in out}
    return out + [c for c in extras if id(c) not in taken] + [
        c for c in pool.values() if id(c) not in taken and k(c) in base_keys]


def run(slug, branch=None, iterations=None, seed=None, quiet=False, keep_games=False,
        align=False):
    """`align=True` measures a branch in the CHAMPION's slots (`align`), which is
    what makes its games pair with the champion's game by game."""
    from manamap.pilot.common import load_deck_cards
    doc = load_deck_cards(slug, branch)
    if align and branch:
        doc = dict(doc)
        doc["cards"] = globals()["align"](load_deck_cards(slug)["cards"], doc["cards"])
    return run_on(doc, slug, branch=branch,
                  iterations=iterations, seed=seed, quiet=quiet, keep_games=keep_games)


def _stress_landed(rows, stress):
    """What a scripted hit actually did, per game (2026-12-12): a hit that found nothing
    to take cost nothing, and the reader has to see how often that was."""
    n = len(rows)
    if not n or not stress:
        return None
    out = _stress_landed_kind(rows, stress)
    if out is not None and stress[0].get("answered"):
        from collections import Counter as _C
        by = _C(r["stress_answered_by"] for r in rows if r.get("stress_answered_by"))
        out["answered_share"] = round(sum(1 for r in rows
                                          if r.get("stress_answered_turn") is not None) / n, 4)
        out["answered_by"] = [[name, k] for name, k in sorted(by.items(), key=lambda x: (-x[1], x[0]))]
    return out


def _stress_landed_kind(rows, stress):
    n = len(rows)
    kind = stress[0].get("kind")
    if kind == "graveyard_exile":
        took = sorted(r.get("stress_exiled") or 0 for r in rows)
        return {"what": "cards exiled from our graveyard", "mean": round(sum(took) / n, 2),
                "median": took[n // 2], "min": took[0], "max": took[-1],
                "empty_share": round(sum(1 for t in took if not t) / n, 4)}
    if kind == "wipe":
        took = sorted((r.get("stress_wipe_cards") or 0) + (r.get("stress_wipe_tokens") or 0)
                      for r in rows)
        cards = sum(r.get("stress_wipe_cards") or 0 for r in rows)
        tokens = sum(r.get("stress_wipe_tokens") or 0 for r in rows)
        return {"what": "creatures destroyed", "mean": round(sum(took) / n, 2),
                "median": took[n // 2], "min": took[0], "max": took[-1],
                "empty_share": round(sum(1 for t in took if not t) / n, 4),
                "cards_mean": round(cards / n, 2), "tokens_mean": round(tokens / n, 2),
                "commander_share": round(sum(1 for r in rows
                                             if r.get("stress_removed_turn") is not None) / n, 4)}
    if kind == "blockers":
        blocks = sorted(r.get("stress_blocks") or 0 for r in rows)
        dmg = sum(r.get("stress_blocked_damage") or 0 for r in rows)
        return {"what": "our biggest attacker chump-blocked, once a turn",
                "landed_share": round(sum(1 for b in blocks if b) / n, 4),
                "blocks": {"mean": round(sum(blocks) / n, 2), "median": blocks[n // 2],
                           "min": blocks[0], "max": blocks[-1]},
                "damage_absorbed_mean": round(dmg / n, 1),
                # 2026-12-13: a chump our removal cleared, and which cards cleared them
                "cleared_mean": round(sum(r.get("stress_blockers_removed") or 0 for r in rows) / n, 2),
                "cleared_by": dict(collections.Counter(
                    x for r in rows for x in (r.get("stress_removed_blocker_by") or ())).most_common(8))}
    if kind == "commander_removal":
        hit = sorted(r["stress_removed_turn"] for r in rows
                     if r.get("stress_removed_turn") is not None)
        back = sorted(r["stress_recast_turn"] - r["stress_removed_turn"] for r in rows
                      if r.get("stress_recast_turn") is not None)
        out = {"what": "the commander removed", "landed_share": round(len(hit) / n, 4),
               "recast_share": round(len(back) / len(hit), 4) if hit else None}
        if hit:
            out["turn"] = {"mean": round(sum(hit) / len(hit), 2), "median": hit[len(hit) // 2],
                           "min": hit[0], "max": hit[-1]}
        if back:
            out["turns_to_recast"] = {"mean": round(sum(back) / len(back), 2),
                                      "median": back[len(back) // 2], "min": back[0],
                                      "max": back[-1]}
        return out
    if kind in ("permanent_removal", "counterspell"):
        key, what, flag = (("stress_perm_removed_turn", "removed (exiled) once it had been out "
                            "a turn", "stress_unbracketed") if kind == "permanent_removal" else
                           ("stress_countered_turn", "countered on its first cast",
                            "stress_counter_missed"))
        hit = sorted(r[key] for r in rows if r.get(key) is not None)
        out = {"what": f"{stress[0].get('target')} {what}",
               "landed_share": round(len(hit) / n, 4),
               # games the model could not land the hit faithfully in: any at all and the
               # report names the test NOT RUNNABLE for this card
               "unfaithful_share": round(sum(1 for r in rows if r.get(flag)) / n, 4)}
        if hit:
            out["turn"] = {"mean": round(sum(hit) / len(hit), 2), "median": hit[len(hit) // 2],
                           "min": hit[0], "max": hit[-1]}
        return out
    return None


def run_on(doc, slug, branch=None, iterations=None, seed=None, quiet=False,
           targets=None, keep_games=False, stress=None):
    """The same reading, taken on a list that need not be on disk.

    This is what lets a candidate be judged by SUBSTITUTION — put the card in,
    measure, take it out — rather than by a score over its properties. The model
    is identical; only the source of the list changes.
    """
    from manamap.pilot import goldfish
    # `targets` overrides the authored declaration FOR THIS RUN ONLY — the
    # hypothetical a candidate sweep asks: if this card counted toward that
    # component, how far would the engine move? Never written back.
    if targets is None:
        targets_doc = load_json(deck_file(slug, "goldfish_targets.json", branch)) or {}
        targets = targets_doc.get("targets") or []
    got = goldfish.run(slug, branch=branch, with_results=True, doc=doc, quiet=quiet,
                       targets_override=targets,
                       # NO BAND HERE. It costs a SECOND full simulation, and a
                       # candidate sweep calls this once per card — a twelve-card
                       # sweep would pay for twelve floor runs nothing reads.
                       # The band is shaped for the goldfish's own metrics
                       # document, not this one; `deck_branch.champion_reading`
                       # asks for it explicitly, once, where it changes a choice.
                       _band=False, stress=stress,
                       iterations=iterations or HARNESS["iterations"],
                       seed=seed if seed is not None else HARNESS["seed"],
                       max_turn=HARNESS["max_turn"])
    rows = got.get("_results") or []
    # THE DECK'S OWN GATE is read from the DECK's declaration on every arm, so a branch
    # and its deck are judged by one condition (never the branch's own copy).
    _deck_targets = load_json(deck_file(slug, "goldfish_targets.json")) or {}
    gate_spec, route_spec = _deck_targets.get("gate"), _deck_targets.get("routes")
    sign_spec = _deck_targets.get("signs")
    mark_declared_gate(rows, gate_spec, targets)
    names = {c["name"] for c in doc.get("cards", [])}
    missing = declaration_fits(targets, names, in_flight=_open_branch_adds(slug, branch))
    return {
        "slug": slug,
        "branch": branch,
        "harness": dict(HARNESS, iterations=iterations or HARNESS["iterations"],
                        seed=seed if seed is not None else HARNESS["seed"]),
        "decklist_sha256": (got.get("meta") or {}).get("decklist_sha256"),
        # WHICH SIMULATOR (2026-10-21): a diagnostic is a goldfish run read into
        # cells, so it carries the goldfish's stamp; `deck-status` reads it as a
        # STATE (older model), never as a reason to rebuild.
        "model_version": (got.get("meta") or {}).get("model_version"),
        "stall": stall(rows),
        # ABSENT unless the deck has a partner — `commanders` returns None and
        # the key is dropped rather than carrying a null, so a reader cannot
        # mistake "this deck has one commander" for "nobody measured it".
        **({"commanders": _c} if (_c := commanders(rows)) else {}),
        "engine": engine(rows, targets, missing),
        "mana": mana(rows),
        "steam": steam(rows, got),
        # ABSENT unless the deck opts into `model_discard`, like `commanders`.
        **({"wheels": _w} if (_w := wheels(rows, got)) else {}),
        # ABSENT unless the deck declares `model_commander_recursion` (Meren, 2026-11-07).
        **({"recursion": _r} if (_r := recursion(rows)) else {}),
        **({"meren": _me} if (_me := meren_end_step(rows)) else {}),
        # ABSENT unless the deck declares `model_sacrifice` (Edgar's thesis, 2026-11-24).
        **({"fodder": _f} if (_f := fodder(rows)) else {}),
        **({"clock": _k} if (_k := clock(rows)) else {}),
        **({"gate": _g} if (_g := gate(rows, gate_spec)) else {}),
        # THE ROUTES ONCE THE GATE IS CLEARED (2026-12-14), from the DECK's declaration.
        **({"routes": _rt} if (_rt := routes(rows, route_spec, targets)) else {}),
        # THE DECK'S SIGNS (2026-12-17): leading reads over every game, from the declaration.
        **({"signs": _sg} if (_sg := signs(rows, sign_spec, targets)) else {}),
        # ABSENT unless the deck declares `model_dragon_colours` (2026-11-28).
        **({"dragons": _d} if (_d := dragons(rows)) else {}),
        # ABSENT unless the deck declares `castable_watch` (2026-11-28).
        **({"castable": _cw} if (_cw := castable(rows)) else {}),
        "output": output(got),
        # Per-game values for paired comparison — only on request, so the
        # tracked diagnostic.json never carries ten thousand numbers per row.
        **({"_games": per_game(rows)} if keep_games else {}),
        **({"stress": _stress_landed(rows, stress)} if stress else {}),
        "limits": [
            "No pod, no opponent and no interaction: this measures a DECK, not "
            "a table. It is not a win rate.",
            "Strategy-relative by construction — every figure is read against "
            "this deck's own declaration and never ranked against another deck.",
            "A stall is a turn with nothing CASTABLE. The model does not cast "
            "wipes, counterspells or targeted removal, so 'nothing was cast' "
            "would measure the model rather than the deck.",
        ],
    }


# ── Comparison ───────────────────────────────────────────────────────────

#: How many placebo removals an ablation draws. Four is enough to bracket the
#: band on the fleet's spreads and cheap enough that nobody skips the control.
PLACEBO_DRAWS = 4


def ablate(doc, slug, names, axis_block, axis_key, axis_turn, branch=None,
           iterations=None, seed=None, targets=None, placebos=PLACEBO_DRAWS):
    """Remove a set of cards, measure, AND MEASURE A PLACEBO OF THE SAME SIZE.

    WHY THE PLACEBO IS NOT OPTIONAL. Taking N cards out shrinks the library, so
    every card left is drawn more often — the deck gets FASTER by construction.
    Measured on ur-dragon's treasure branch, removing any 8 non-declared cards
    raised turn-8 damage by **+0.92 on average**, and removing the 8 declared
    multipliers raised it by **+1.26**: a gap of 0.34 against an MDE of 0.56.
    Read without the control that is "cutting your multipliers kills faster",
    which is a plausible, well-shaped, interval-backed and entirely wrong
    finding — it is deck size wearing a card effect's clothes.

    The same run on the HOARD axis is the opposite: the placebos all move UP
    (+0.67 to +1.06) and the multipliers move DOWN (-0.77), so that effect is
    real and the direction alone says so.

    A verdict is therefore relative to the placebo BAND, never to the baseline.
    `candidates` is unaffected — it substitutes one-for-one and holds the size
    fixed, which is exactly why it never needed this.
    """
    import copy
    import random

    def read(d):
        cell = ((d.get(axis_block) or {}).get(axis_key) or {})
        if axis_turn:
            cell = cell.get(axis_turn) or {}
        return cell

    def run_without(drop):
        d2 = copy.deepcopy(doc)
        d2["cards"] = [c for c in d2["cards"] if c["name"] not in drop]
        return read(run_on(d2, slug, branch=branch, iterations=iterations,
                           seed=seed, quiet=True, targets=targets))

    base = read(run_on(doc, slug, branch=branch, iterations=iterations,
                       seed=seed, quiet=True, targets=targets))
    if not base:
        return {"available": False, "why": "the baseline has no reading on that axis"}
    got = run_without(set(names))
    delta = round(got["rate"] - base["rate"], 4)

    declared = set(names)
    pool = [c["name"] for c in doc["cards"]
            if not c.get("is_commander")
            and "Land" not in (c.get("type_line") or "")
            # PER ENTRY, on purpose: "is this a singleton".
            and c["name"] not in declared and (c.get("quantity") or 1) == 1]
    band = []
    if len(pool) >= len(names):
        rng = random.Random(seed if seed is not None else HARNESS["seed"])
        for _ in range(placebos):
            r = run_without(set(rng.sample(pool, len(names))))
            band.append(round(r["rate"] - base["rate"], 4))
    if not band:
        return {"available": True, "baseline": base["rate"], "delta": delta,
                "placebo": None,
                "verdict": "no placebo was possible — too few comparable cards "
                           "to remove, so this delta cannot be separated from "
                           "the effect of a smaller library"}
    lo, hi = min(band), max(band)
    inside = lo <= delta <= hi
    return {
        "available": True, "baseline": base["rate"], "delta": delta,
        "n_removed": len(names),
        "placebo": {"draws": len(band), "band": [lo, hi],
                    "mean": round(sum(band) / len(band), 4)},
        "mde": mde(base),
        "verdict": ("inside the placebo band — this is the LIBRARY GETTING "
                    "SMALLER, not these cards" if inside else
                    "outside the placebo band — a real effect of these cards"),
        "real": not inside,
    }


def compare(a, b):
    """Two readings, and the difference with an interval on the DIFFERENCE.

    UNPAIRED, for readings that carry only their summaries — a candidate sweep.
    Pairing needs per-game values: since harness v2 every game has its own seed
    (`f"{seed}:{i}"`) and `run(..., keep_games=True, align=True)` keeps them, and
    `net_change.compare_readings` pairs those game by game. That is what `try`
    and `net-change` read. Newcombe for rates here.

    `intervals_overlap` is deliberately not reported. Non-overlap implies a
    difference; overlap implies nothing at all, because two marginal intervals
    can overlap while the interval on their difference excludes zero.
    """
    out = {}
    for path, label in (("stall.two_in_a_row", "stall (2 in a row)"),
                        ("mana.missed_land_drop_by_five", "missed a land drop by T5"),
                        ("mana.mulliganed", "mulliganed")):
        ra, rb = _dig(a, path), _dig(b, path)
        if not (ra and rb):
            continue
        out[path] = _diff_rate(label, ra, rb)
    ea, eb = (a.get("engine") or {}), (b.get("engine") or {})
    # THE TWO ENGINE FIGURES MAY NOT BE ABOUT THE SAME THING, and the delta
    # between them looks identical either way. Each is measured against ITS OWN
    # declaration — that is the whole strategy-relative design — so when the
    # declarations differ, "+0.36 engine online" means "the branch assembles
    # what IT claims more often than the champion assembles what IT claims".
    # That is a real and useful comparison. It is not "the same measure, 36
    # points better", and nothing on the line would tell you which.
    same_claim = (ea.get("required") or []) == (eb.get("required") or [])
    if not same_claim and ea.get("available") and eb.get("available"):
        out["_engine_declarations_differ"] = {
            "a": ea.get("required"), "b": eb.get("required"),
            "note": "each engine figure is measured against its own declaration, "
                    "so the delta compares each list against ITS OWN intent — "
                    "not the same quantity twice."}
    if ea.get("available") and eb.get("available"):
        for turn in ("3", "5", "8"):
            ra = (ea.get("online_by_turn") or {}).get(turn)
            rb = (eb.get("online_by_turn") or {}).get(turn)
            if ra and rb:
                out[f"engine_online_turn_{turn}"] = _diff_rate(
                    f"engine online by turn {turn}", ra, rb)
    return out


def _dig(doc, path):
    cur = doc
    for part in path.split("."):
        cur = (cur or {}).get(part)
    return cur


#: Above this many games per arm the EXACT power calculation is not usable and
#: does not need to be. `stats.mde_proportion` walks a binomial grid, which is
#: the right method for `experiment` — twenty games an arm, where the normal
#: approximation is poor and the boundary matters — and it overflows a float at
#: 4,000 (`math.comb(4000, k)` exceeds the double range). At these sample sizes
#: the normal approximation is not a compromise but the regime it is valid in.
EXACT_MDE_MAX_N = 400


def _mde(p_a, n_a, n_b):
    """Smallest difference this many games could reliably detect (power 0.8).

    ONE FORMULA, in `stats`. This used to restate the normal approximation; the
    switch (exact below the cap, normal above) and both formulas now live in
    `stats.mde_proportion`, and this passes its own, tighter cap.
    """
    got = st.mde_proportion(p_a, n_a, n_b, exact_max_n=EXACT_MDE_MAX_N)
    return got.get("minimum_detectable_difference") if got else None


def mde(cell, n_a=None, n_b=None):
    """The smallest difference this design could see — for a rate OR a mean.

    A PROPORTION and a MEAN do not share a formula, and using the proportion's
    on a mean is not a bad approximation but a domain error: `p(1-p)` under a
    hoard of 6.5 is negative. Whichever a cell is, it carries what its own MDE
    needs — `sd` on a mean, nothing extra on a rate.
    """
    n_a = n_a or cell.get("n")
    n_b = n_b or n_a
    if cell.get("sd") is not None:
        # z(0.975) + z(0.80), the same constant the proportion branch uses.
        return round(2.8016 * cell["sd"] * math.sqrt(1 / n_a + 1 / n_b), 4)
    return _mde(cell["rate"], n_a, n_b)


def _diff_rate(label, ra, rb):
    """One measure, both readings, and the interval on the DIFFERENCE.

    `stats.diff_proportions` already returns diff / ci95 / excludes_zero / method
    — it is Newcombe and it names itself, so this carries its answer through
    rather than recomputing a worse one.
    """
    ka, na = round(ra["rate"] * ra["n"]), ra["n"]
    kb, nb = round(rb["rate"] * rb["n"]), rb["n"]
    d = st.diff_proportions(ka, na, kb, nb)
    # WHAT A DIFFERENCE WOULD HAVE TO BE TO BE VISIBLE AT THIS N. Below it,
    # "no change" and "not enough games" are the same reading, and a rank
    # ordering built on differences under the MDE is a ranking of noise.
    mde = _mde(ra["rate"], na, nb)
    return {"label": label, "a": ra["rate"], "b": rb["rate"],
            "delta": d["diff"], "ci95_diff": d["ci95"],
            "excludes_zero": d["excludes_zero"], "method": d["method"],
            "mde": mde}


# ── Reading the numbers ──────────────────────────────────────────────────
#
# AN INTERPRETATION IS WHERE A TOOL STARTS INVENTING THINGS, so every line here
# is derived from a comparison by a stated rule and carries the measure it came
# from. Nothing weighs one axis against another and nothing calls a trade good:
# the trade is shown, and ruling on it is the pilot's.
#
# The distinction that does the most work is between "did not change" and
# "could not be seen". They look identical on the page and they are opposite
# findings — one is evidence of no effect, the other is evidence of nothing.

#: One in N. A rate is hard to feel and a frequency is not: 0.593 is "three games
#: in five", which is the sentence a pilot can hold at the table.
def as_frequency(rate):
    if rate is None:
        return None
    if rate <= 0.0:
        return "never"
    if rate >= 0.995:
        return "every game"
    # A RELATIVE TOLERANCE, because an absolute one lies at small rates. At 0.035
    # absolute, both 0.039 and 0.053 round to "1 game in 20" — and the interval
    # on that difference EXCLUDES ZERO, so the phrasing erased a real cost.
    for denom in (2, 3, 4, 5, 6, 8, 10, 20, 50, 100):
        num = round(rate * denom)
        if num >= 1 and abs(num / denom - rate) <= max(0.008, rate * 0.10):
            g = math.gcd(num, denom)          # "2 games in 50" is "1 game in 25"
            num, denom = num // g, denom // g
            return f"{num} game{'s' if num != 1 else ''} in {denom}"
    return f"{rate:.0%} of games"


def _pair(a, b):
    """Both endpoints, phrased so they cannot collapse into each other.

    A frequency is easier to hold than a rate, and it is a PRESENTATION AID: the
    moment it would print the same words for two numbers a confidence interval
    says are different, it has to give way to the numbers.
    """
    fa, fb = as_frequency(a), as_frequency(b)
    if fa == fb:
        return f"{a:.1%} -> {b:.1%}"
    return f"{fa} -> {fb}"


GAIN, COST, FLAT, UNSEEN, LIMIT, CAVEAT = (
    "gain", "cost", "flat", "unseen", "limit", "caveat")

#: Which direction is an improvement, per measure. Without this a lower stall
#: reads as a loss.
LOWER_IS_BETTER = ("stall", "missed", "mulligan", "dead wheels")


def _better_when_lower(label):
    return any(w in label.lower() for w in LOWER_IS_BETTER)


def interpret(a, b, deltas):
    """Read a comparison: what moved, what it cost, what still limits it."""
    out = []
    for key, d in deltas.items():
        if key.startswith("_"):
            continue
        improved = (d["delta"] < 0) if _better_when_lower(d["label"]) else (d["delta"] > 0)
        if d["excludes_zero"]:
            out.append({
                "kind": GAIN if improved else COST,
                "measure": d["label"],
                "says": f"{d['label']}: {_pair(d['a'], d['b'])}",
                "detail": (f"{d['delta']:+.3f}, and the interval on the difference "
                           f"{d['ci95_diff']} excludes zero"),
            })
            continue
        # NOT THE SAME FINDING, and they look identical on the page.
        mde = d.get("mde")
        if mde is not None and abs(d["delta"]) < mde:
            out.append({
                "kind": UNSEEN, "measure": d["label"],
                "says": f"{d['label']}: no reading either way",
                "detail": (f"the difference is {d['delta']:+.3f} and this many "
                           f"games can only see {mde:.3f}. That is evidence of "
                           f"NOTHING, not evidence of no change — run more games "
                           f"if it matters."),
            })
        else:
            out.append({
                "kind": FLAT, "measure": d["label"],
                "says": f"{d['label']}: unchanged",
                "detail": (f"the difference is {d['delta']:+.3f} and the interval "
                           f"{d['ci95_diff']} spans zero, which this many games "
                           f"COULD have resolved — so it is flat, not unmeasured."),
            })
    e = (b.get("engine") or {})
    if e.get("available") and e.get("bottleneck"):
        bn = e["bottleneck"]
        r = (bn.get("by_turn_three") or {}).get("rate")
        out.append({
            "kind": LIMIT, "measure": "engine bottleneck",
            "says": f"what limits it now: {bn['label']}",
            "detail": (f"assembled {as_frequency(r)} by turn three. Widening this "
                       f"component is the change the engine figure is most "
                       f"sensitive to — `candidates --as` prices it."),
        })
    if deltas.get("_engine_declarations_differ"):
        out.append({
            "kind": CAVEAT, "measure": "engine",
            "says": "the two engine figures answer different questions",
            "detail": ("each is measured against its own declaration, so the delta "
                       "says each list meets ITS OWN intent more or less often — "
                       "not that one is better at the same thing."),
        })
    out.append({
        "kind": CAVEAT, "measure": "the model",
        "says": "no pod, no opponent, no interaction",
        "detail": ("this measures a DECK, not a table: nothing blocks, nothing "
                   "removes and nobody is racing you. It cannot tell you whether "
                   "the deck wins, only whether it does what it says."),
    })
    return out


ICON = {GAIN: "+", COST: "-", FLAT: "=", UNSEEN: "?", LIMIT: ">", CAVEAT: "!"}


def _print_reading(reading):
    print("\n  THE READING")
    for r in reading:
        print(f"    {ICON[r['kind']]} {r['says']}")
        print(f"        {r['detail']}")


# ── CLI ──────────────────────────────────────────────────────────────────

def _fmt(r):
    if not r:
        return "     —"
    return f"{r['rate']:>6.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"


def _print(doc):
    where = f"{doc['slug']}" + (f"/{doc['branch']}" if doc.get("branch") else "")
    h = doc["harness"]
    print(f"DIAGNOSTIC — {where}   ({h['iterations']} games, seed {h['seed']})")
    e = doc.get("engine") or {}
    print("\n  ENGINE")
    if not e.get("available"):
        print(f"    not measured — {e.get('why', 'no declaration')}")
    else:
        for turn in ("3", "5", "8"):
            r = (e.get("online_by_turn") or {}).get(turn)
            print(f"    online by turn {turn}   {_fmt(r)}")
        if e.get("any_route_by_turn"):
            print(f"    any kill route T8   {_fmt(e['any_route_by_turn'].get('8'))}")
        b = e.get("bottleneck")
        if b:
            print(f"    bottleneck: {b['label'][:58]}")
            print(f"                by turn 3   {_fmt(b['by_turn_three'])}")
    s = doc.get("stall") or {}
    if s:
        print("\n  STALL  (a turn with nothing castable)")
        print(f"    two in a row (from T{s['from_turn']})   {_fmt(s['two_in_a_row'])}")
        c = s["cause"]
        print(f"    cause: {c['mana_short']} mana-short, {c['hand_empty']} hand-empty")
        if s.get("fleet"):
            print(f"    ({s['fleet']})")
    o = doc.get("output") or {}
    if o:
        print("\n  OUTPUT  (magnitude — what the deck produced, not what it drew)")
        if not o.get("available"):
            print(f"    not measured — {o.get('why', '')[:88]}")
        else:
            for key, label in (("hoard_by_turn", "treasures in hoard"),
                               ("board_power_by_turn", "board power"),
                               ("damage_by_turn", "damage dealt (swing and triggers)"),
                               ("total_damage_by_turn", "all damage, event pings and drain too"),
                               ("kill_by_turn", "killed by")):
                series = o.get(key)
                if not series:
                    continue
                cells = "   ".join(f"T{t} {series[t]['rate']:>6.2f}"
                                   for t in ("6", "8", "10") if t in series)
                print(f"    {label:20} {cells}")
            if any(k in o for k in ("board_power_by_turn", "kill_by_turn")):
                print(f"    ! {COMBAT_READINGS_ARE_CORRELATED}")
            # THE ONLY AXIS THAT CAN RANK WITHIN A COMPONENT, and the reason it
            # exists is worth carrying next to the numbers.
            print("    ! a membership axis asks whether a card was DRAWN, so it "
                  "reads alike for every")
            print("      member of one component. These read what the deck "
                  "PRODUCED, which is what")
            print("      separates them. Means over a skewed sample: compare "
                  "differences, not levels.")
    w = doc.get("wheels") or {}
    if w:
        print("\n  WHEELS  (when they fire, and onto what)")
        for key, label in (("first_wheel_by_turn", "first wheel by"),
                           ("finisher_by_turn", "finisher wheel by"),
                           ("wheels_cast_by_turn", "wheels cast by"),
                           ("dead_in_hand_by_turn", "dead wheels in hand")):
            series = w.get(key) or {}
            cells = "   ".join(f"T{t} {series[t]['rate']:>6.2f}"
                               for t in ("5", "8", "10") if series.get(t))
            print(f"    {label:20} {cells}")
        if w.get("with_payoff"):
            print(f"    fired with a payoff out  {_fmt(w['with_payoff'])}  (over wheels, not games)")
    m = doc.get("mana") or {}
    if m:
        print("\n  MANA")
        print(f"    missed a drop by T5  {_fmt(m['missed_land_drop_by_five'])}")
        print(f"    missed-drop rate     {m['missed_land_drop_rate']:>6.3f}  (all turns)")
        print(f"    mulliganed           {_fmt(m['mulliganed'])}")
        if m.get("fleet"):
            print(f"    ({m['fleet']})")
        print(f"    ! {MANA_READINGS_ARE_CORRELATED}")


def _print_compare(a, b, deltas):
    an = a["slug"] + (f"/{a['branch']}" if a.get("branch") else " (champion)")
    bn = b["slug"] + (f"/{b['branch']}" if b.get("branch") else " (champion)")
    print(f"\nCOMPARISON — {an}  vs  {bn}\n")
    print(f"  {'measure':30} {'A':>7} {'B':>7} {'delta':>8}  {'ci95 on the difference':>24}")
    for key, d in deltas.items():
        if key.startswith("_"):
            continue
        mark = "  *" if d["excludes_zero"] else "   "
        print(f"  {d['label'][:30]:30} {d['a']:>7.3f} {d['b']:>7.3f} "
              f"{d['delta']:>+8.3f}  [{d['ci95_diff'][0]:>+7.3f}, {d['ci95_diff'][1]:>+7.3f}]{mark}")
    print("\n  * the interval on the DIFFERENCE excludes zero.")
    warn = deltas.get("_engine_declarations_differ")
    if warn:
        print("\n  ! THE TWO ENGINE FIGURES ANSWER DIFFERENT QUESTIONS.")
        print("    A declares: " + "; ".join(x[:44] for x in (warn["a"] or [])))
        print("    B declares: " + "; ".join(x[:44] for x in (warn["b"] or [])))
        print("    Each is measured against its own declaration, so the delta says")
        print("    each list meets ITS OWN intent more or less often — not that one")
        print("    is better at the same thing.")
    any_mde = next((d["mde"] for d in deltas.values()), None)
    if any_mde:
        print(f"  Smallest difference this many games could detect: ~{any_mde:.3f}.")
        print("  Below that, 'no change' and 'not enough games' are the same reading.")


def main(args):
    branch = getattr(args, "branch", None)
    doc = run(args.slug, branch=branch,
              iterations=getattr(args, "iterations", None),
              seed=getattr(args, "seed", None))
    other = getattr(args, "vs", None)
    if other:
        vs_branch = None if other == "main" else other
        alt = run(args.slug, branch=vs_branch,
                  iterations=getattr(args, "iterations", None),
                  seed=getattr(args, "seed", None))
        deltas = compare(alt, doc)
        if getattr(args, "json", False):
            print(json.dumps({"a": alt, "b": doc, "deltas": deltas,
                              "reading": interpret(alt, doc, deltas)}, indent=1)); return
        _print(doc); _print_compare(alt, doc, deltas)
        if not getattr(args, "no_read", False):
            _print_reading(interpret(alt, doc, deltas))
        return
    if getattr(args, "json", False):
        print(json.dumps(doc, indent=1)); return
    _print(doc)
    if getattr(args, "write", False):
        out = deck_dir(args.slug, branch) / ARTIFACT
        out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(f"\n  Wrote {out}")
