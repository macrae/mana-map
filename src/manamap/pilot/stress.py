"""`manamap pilot stress <slug>` — the deck's declared stress tests, run (2026-12-12).

A stress test is one scripted hit (`goldfish_targets.json`'s `stress`): the deck's
games are played twice on the same seeds, once clean and once taking the hit, and the
difference on the deck's own profile rows (primary, secondary, guardrails) is THE COST
OF THE HIT, paired game by game.

WHAT IT IS NOT. The hit is AUTHORED: "graveyard exile before turn 4" is a condition
the pilot chose, so the result says how the deck takes that hit and nothing about how
often a table deals it. The goldfish still has no opponent, no blocker and no other
removal. An instrument reports; it never rules.

A kind the simulator cannot yet land faithfully is listed as NOT RUNNABLE with the
reason, never run as something smaller and reported as the hit.
"""
from __future__ import annotations

import json

from manamap.pilot.common import load_deck_cards

NOT_RUNNABLE = ("the goldfish cannot land this kind of hit, and a hit run as something "
                "smaller would read as a deck that shrugs it off")
#: kind -> why a game of it could not be landed faithfully (`unfaithful_share` above zero)
UNFAITHFUL = {
    "permanent_removal": "{target} was cast at a place in the model that keeps no record of "
                         "what it set up, so removing it would leave its effects running "
                         "({share:.1%} of games)",
    "counterspell": "the model resolves {target} at a cast site that cannot take a counter "
                    "yet, so the spell would have resolved anyway ({share:.1%} of games)",
}


#: THE HIT EVERY PROFILED DECK TAKES (2026-12-13). Nothing blocks in the goldfish, on any
#: deck, so how much of each clock rests on that is asked of all of them, beside the hits
#: a deck declares (it does not count against their three). A deck that declares its own
#: `blockers` hit is read at its own turn instead.
STANDARD = ({"kind": "blockers", "turn": 5,
             "why": "Nothing blocks in the goldfish: how much of the clock rests on that, one "
                    "chump a turn on the biggest attacker from turn five",
             "source": "the goldfish's own blind spot, asked of every deck (2026-12-13)",
             "standard": True},)


def hits_of(prof):
    """The deck's declared hits, then the standard ones it does not declare itself."""
    own = list(prof.get("stress") or [])
    kinds = {s.get("kind") for s in own}
    return own + [dict(s) for s in STANDARD if s["kind"] not in kinds]


#: The hits an answer in hand can stop, and the kind of answer each needs (2026-12-13).
ANSWER_KIND = {"wipe": "wipe", "commander_removal": "target", "permanent_removal": "target"}
ANSWER_MODES = {"left": "answered with what the turn left untapped",
                "held": "answered when held up (all its mana; holding it up is not charged)"}
NO_ANSWER = ("no card in this list answers {what} from hand (an instant or flash spell); "
             "Selfless Spirit, Swiftfoot Boots and Lightning Greaves answer from the "
             "battlefield and are not read yet")


def answer_problem(st, doc):
    """Why an answered hit cannot run on this list: it holds no answer to it. None if it can."""
    from manamap.pilot.goldfish_profiles import answer_profile
    need = ANSWER_KIND.get(st.get("kind"))
    if any(need in answer_profile(c) for c in doc.get("cards") or [] if not c.get("is_commander")):
        return None
    return NO_ANSWER.format(what="a wipe" if need == "wipe" else "a removal spell")


def answered_of(st):
    """The declared hit, and beside it the same hit answered both ways."""
    if st.get("kind") not in ANSWER_KIND or st.get("answered"):
        return [st]
    return [st] + [{**st, "answered": m} for m in ANSWER_MODES]


def target_problem(st, doc):
    """Why a hit that names a card cannot be aimed at this list, or None."""
    kind, target = st.get("kind"), st.get("target")
    if kind not in ("permanent_removal", "counterspell"):
        return None
    card = next((c for c in doc.get("cards") or [] if c.get("name") == target), None)
    if card is None:
        return f"{target} is not in this list"
    tl = card.get("type_line") or ""
    if "Land" in tl.split("—")[0]:
        return f"{target} is a land: it is not cast, and the model never loses a land"
    if kind == "permanent_removal":
        if card.get("is_commander"):
            return f"{target} is the commander: declare commander_removal, which pays the tax"
        if "Instant" in tl or "Sorcery" in tl:
            return f"{target} is not a permanent: declare a counterspell on it"
    return None


def label(st):
    kind = (st.get("kind") or "?").replace("_", " ")
    if st.get("turn"):
        kind += (f" from turn {st['turn']}"
                 if st.get("kind") in ("commander_removal", "permanent_removal", "counterspell",
                                       "blockers")
                 else f" before turn {st['turn']}")
    if st.get("target"):
        kind += f" on {st['target']}"
    if st.get("answered"):
        kind += ", " + ANSWER_MODES.get(st["answered"], "answered")
    return kind


def route_rows(slug, prof=None):
    """The kill split by route at the turn the deck's win is read on (2026-12-13): T7, T8
    or T10 from its first secondary KPI, T8 when that row has no such turn."""
    from manamap.pilot import lane, net_change
    prof = prof or lane.profile(slug)
    win = (prof["secondary"][0].get("row") if prof["secondary"] else None) or ""
    turn = (net_change.all_rows().get(win) or (None,) * 4)[3]
    return net_change.ROUTE_LABELS.get(turn if turn in net_change.ROUTE_LABELS else "8")


def profile_rows(slug):
    """[(tier, row label)] the hit is read on: primary, secondaries, guardrails. A KPI
    with no row is skipped here and named by the caller as blind."""
    from manamap.pilot import lane
    prof = lane.profile(slug)
    rows = []
    if prof["primary"] and prof["primary"].get("row"):
        rows.append(("primary", prof["primary"]["row"]))
    rows += [("secondary", k["row"]) for k in prof["secondary"] if k.get("row")]
    rows += [("guardrail", g) for g in prof["guardrails"]]
    rows += [("route", r) for r in route_rows(slug, prof) if r not in [x for _, x in rows]]
    blind = [k.get("name") for k in ([prof["primary"]] if prof["primary"] else [])
             + prof["secondary"] if not k.get("row")]
    return rows, blind, hits_of(prof)


def sweep_of(st, turns):
    """The declared hit moved to each turn (2026-12-13): when in the game the deck is
    most exposed, instead of the one turn the profile names."""
    return [{**st, "turn": t} for t in turns]


def parse_turns(text):
    """'4-8' or '4,6,8' -> [4, 5, 6, 7, 8] / [4, 6, 8]; refuses a turn outside 2..10."""
    if not text:
        return None
    if "-" in text:
        lo, hi = (int(x) for x in text.split("-", 1))
        turns = list(range(lo, hi + 1))
    else:
        turns = sorted({int(x) for x in text.split(",")})
    if not turns or turns[0] < 2 or turns[-1] > 10:
        raise ValueError(f"--sweep {text!r}: turns run from 2 to 10")
    return turns


def run(slug, branch=None, iterations=None, seed=None, only=None, thesis=None, group=None,
        log=False, turns=None, answered=True):
    """Every declared stress test for a deck: the paired cost of each runnable hit on
    the deck's profile rows, and each kind that cannot run yet with the reason. With
    `turns`, each hit is run at every one of those turns instead of its declared one."""
    from manamap.pilot import diagnostic, net_change
    from manamap.pilot.goldfish_turn import STRESS_RUNNABLE
    rows, blind, declared = profile_rows(slug)
    if thesis:                       # the thesis's own row is read beside the deck's
        from manamap.pilot import experiments
        own = (experiments.theses(slug).get(thesis) or {}).get("row")
        if own and own not in [r for _, r in rows]:
            rows = rows + [("thesis", own)]
    if only:
        declared = [s for s in declared if s.get("kind") == only]
    out = {"slug": slug, "branch": branch, "blind": blind, "tests": []}
    if not declared:
        return out
    if turns:
        declared = [x for st in declared for x in sweep_of(st, turns)]
        out["sweep"] = turns
    elif answered:
        declared = [x for st in declared for x in answered_of(st)]
    doc = load_deck_cards(slug, branch)
    base = None
    for st in declared:
        test = {"hit": st, "label": label(st)}
        out["tests"].append(test)
        if st.get("kind") not in STRESS_RUNNABLE:
            test.update(runnable=False, why=NOT_RUNNABLE)
            continue
        problem = target_problem(st, doc) or (answer_problem(st, doc) if st.get("answered")
                                              else None)
        if problem:
            test.update(runnable=False, why=problem)
            continue
        if base is None:
            base = diagnostic.run_on(doc, slug, branch=branch, iterations=iterations,
                                     seed=seed, quiet=True, keep_games=True)
            out["harness"] = base["harness"]
        hit = diagnostic.run_on(doc, slug, branch=branch, iterations=iterations, seed=seed,
                                quiet=True, keep_games=True, stress=[st])
        landed = hit.get("stress") or {}
        if landed.get("unfaithful_share"):
            test.update(runnable=False, why=UNFAITHFUL[st["kind"]].format(
                target=st.get("target"), share=landed["unfaithful_share"]))
            continue
        table = {r["measure"]: r for r in net_change.compare_readings(base, hit)
                 + net_change.gate_rows(base, hit) + net_change.route_rows(base, hit)
                 + net_change.sign_rows(base, hit)}
        test.update(runnable=True, landed=hit.get("stress"), rows=[
            {"tier": tier, "row": row,
             **({k: table[row][k] for k in ("champion", "branch", "delta", "mde",
                                            "ci95_diff", "verdict")}
                if row in table else {"absent": True})}
            for tier, row in rows])
        if log:
            from manamap.pilot import experiments
            experiments.record(slug, "stress", test["label"], st, test["rows"], base,
                               branch=branch, thesis=thesis, group=group, landed=landed)
    return out


def text(out):
    name = out["slug"] + (f"@{out['branch']}" if out.get("branch") else "")
    lines = [f"STRESS — {name}: one instrument's read of a scripted hit; the study decides"]
    if not out["tests"]:
        return "\n".join(lines + ["  no stress tests declared — add \"stress\" to "
                                  "goldfish_targets.json"])
    if out.get("harness"):
        h = out["harness"]
        lines.append(f"  {h['iterations']:,} goldfish games clean and the same games taking the "
                     f"hit, same seeds (seed {h['seed']})")
    lines.append("  * the hit is AUTHORED: this is how the deck takes it, never how often a "
                 "table deals it")
    for t in out["tests"]:
        lines.append("")
        lines.append(f"  {t['label'].upper()}")
        if t["hit"].get("why"):
            lines.append(f"    why it matters: {t['hit']['why']}")
        if not t["runnable"]:
            lines.append(f"    NOT RUNNABLE — {t['why']}")
            continue
        ld = t.get("landed") or {}
        if "empty_share" in ld:
            lines.append(f"    what the hit took: {ld['what']} — mean {ld['mean']}, median "
                         f"{ld['median']}, min {ld['min']}, max {ld['max']}; nothing to take "
                         f"in {ld['empty_share']:.0%} of games")
            if "commander_share" in ld:
                lines.append(f"    of those, creature cards {ld['cards_mean']} and tokens "
                             f"{ld['tokens_mean']} a game; the commander was out and went "
                             f"with them in {ld['commander_share']:.0%} of games (two more "
                             f"to recast)" + ("" if t["hit"].get("answered")
                                                else "; nothing is cast in response"))
        elif "landed_share" in ld:
            line = f"    what the hit did: {ld['what']} in {ld['landed_share']:.0%} of games"
            if ld.get("turn"):
                at = ld["turn"]
                line += (f", on turn {at['median']} at the median (mean {at['mean']}, "
                         f"{at['min']} to {at['max']})")
            lines.append(line)
            if ld.get("turns_to_recast"):
                b = ld["turns_to_recast"]
                lines.append(f"    recast in {ld['recast_share']:.0%} of those games, "
                             f"{b['median']} turn(s) later at the median (mean {b['mean']}, "
                             f"{b['min']} to {b['max']}), paying two more")
            elif ld.get("landed_share") and t["hit"].get("kind") == "commander_removal":
                lines.append("    never recast by the last turn")
            if "landed_share" in ld and not ld["landed_share"]:
                lines.append("    THE HIT NEVER LANDED: the model never had it to hit in these "
                             "games, so the rows below show no cost for that reason alone")
            if ld.get("blocks"):
                b = ld["blocks"]
                lines.append(f"    blocks a game: mean {b['mean']}, median {b['median']}, "
                             f"{b['min']} to {b['max']}; {ld['damage_absorbed_mean']} damage "
                             "absorbed a game; attack triggers still fire")
                if ld.get("cleared_by"):
                    lines.append(f"    our removal cleared {ld['cleared_mean']} chump(s) a game: "
                                 + ", ".join(f"{k} {v}" for k, v in ld["cleared_by"].items())
                                 + " (times, over every game)")
                elif "cleared_mean" in ld:
                    lines.append("    no removal of ours cleared a chump")
            if t["hit"].get("kind") == "permanent_removal":
                lines.append("    an exile: no death trigger; what it had already made stays"
                             + ("" if t["hit"].get("answered") else "; nothing is cast in response"))
            elif t["hit"].get("kind") == "counterspell":
                lines.append("    the cast still counts and the mana is spent; the card goes to "
                             "the graveyard; nothing is cast in response")
        if ld.get("answered_share") is not None:
            by = ", ".join(f"{n} {k}" for n, k in (ld.get("answered_by") or [])[:4])
            lines.append(f"    answered in {ld['answered_share']:.0%} of games"
                         + (f" ({by})" if by else "") + "; in the rest the hit landed")
        lines.append(f"    {'':<10} {'row':<32} {'clean':>8} {'hit':>8} {'cost':>9}   read")
        for r in t["rows"]:
            if r.get("absent"):
                lines.append(f"    {r['tier']:<10} {r['row']:<32} not in this deck's reading")
                continue
            read = {"worse": "HURT", "better": "better", "noise": "no call"}[r["verdict"]]
            lines.append(f"    {r['tier']:<10} {r['row']:<32} {r['champion']:>8.3f} "
                         f"{r['branch']:>8.3f} {r['delta']:>+9.3f}   {read} (resolves {r['mde']})")
    for b in out.get("blind") or []:
        lines.append(f"\n  {b}: no goldfish row — the hit's cost to it is BLIND, argued in words")
    return "\n".join(lines)


def main(args):
    try:
        out = run(args.slug, branch=getattr(args, "branch", None),
                  iterations=getattr(args, "iterations", None), only=getattr(args, "kind", None),
                  thesis=getattr(args, "thesis", None), group=getattr(args, "group", None),
                  log=not getattr(args, "no_log", False),
                  turns=parse_turns(getattr(args, "sweep", None)),
                  answered=not getattr(args, "unanswered", False))
    except ValueError as exc:
        raise SystemExit(f"stress: {exc}")
    print(json.dumps(out, indent=1) if getattr(args, "as_json", False) else text(out))
