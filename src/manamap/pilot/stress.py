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

NOT_RUNNABLE = ("the goldfish cannot land this hit yet: it has no way to make one NAMED card "
                "leave the battlefield or the stack, and a hit run as something smaller would "
                "read as a deck that shrugs it off")


def label(st):
    kind = (st.get("kind") or "?").replace("_", " ")
    if st.get("turn"):
        kind += (f" from turn {st['turn']}" if st.get("kind") == "commander_removal"
                 else f" before turn {st['turn']}")
    if st.get("target"):
        kind += f" on {st['target']}"
    return kind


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
    blind = [k.get("name") for k in ([prof["primary"]] if prof["primary"] else [])
             + prof["secondary"] if not k.get("row")]
    return rows, blind, prof["stress"]


def run(slug, branch=None, iterations=None, seed=None, only=None):
    """Every declared stress test for a deck: the paired cost of each runnable hit on
    the deck's profile rows, and each kind that cannot run yet with the reason."""
    from manamap.pilot import diagnostic, net_change
    from manamap.pilot.goldfish_turn import STRESS_RUNNABLE
    rows, blind, declared = profile_rows(slug)
    if only:
        declared = [s for s in declared if s.get("kind") == only]
    out = {"slug": slug, "branch": branch, "blind": blind, "tests": []}
    if not declared:
        return out
    doc = load_deck_cards(slug, branch)
    base = None
    for st in declared:
        test = {"hit": st, "label": label(st)}
        out["tests"].append(test)
        if st.get("kind") not in STRESS_RUNNABLE:
            test.update(runnable=False, why=NOT_RUNNABLE)
            continue
        if base is None:
            base = diagnostic.run_on(doc, slug, branch=branch, iterations=iterations,
                                     seed=seed, quiet=True, keep_games=True)
            out["harness"] = base["harness"]
        hit = diagnostic.run_on(doc, slug, branch=branch, iterations=iterations, seed=seed,
                                quiet=True, keep_games=True, stress=[st])
        table = {r["measure"]: r for r in net_change.compare_readings(base, hit)}
        test.update(runnable=True, landed=hit.get("stress"), rows=[
            {"tier": tier, "row": row,
             **({k: table[row][k] for k in ("champion", "branch", "delta", "mde",
                                            "ci95_diff", "verdict")}
                if row in table else {"absent": True})}
            for tier, row in rows])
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
                             f"to recast); nothing is cast in response")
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
            elif ld.get("landed_share"):
                lines.append("    never recast by the last turn")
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
    out = run(args.slug, branch=getattr(args, "branch", None),
              iterations=getattr(args, "iterations", None), only=getattr(args, "kind", None))
    print(json.dumps(out, indent=1) if getattr(args, "as_json", False) else text(out))
