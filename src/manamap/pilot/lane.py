"""THE TEST FITS THE SIZE OF THE CHANGE (roadmap 2.1, 2.2, 2.3; 2026-12-09).

The backlog's complaint: every change went through the goldfish one card at a time,
single-card swaps are too noisy to read, and the process rewarded cards that move
goldfish numbers. So before any simulation, a change is SIZED and given a LANE:

- **small** (one card in, at most one out): the **judgment** lane. `card-judge`
  applies the pilot's rules of thumb (`docs/rules-of-thumb.md`); no simulation.
- **medium** (a package, 2 to PACKAGE_MAX cards in): the **goldfish-package** lane,
  the package tested as one unit with `try`/`net-change`, the KPI rows read first and
  labelled no-opponent, no-interaction. It falls back to **judgment**, saying why, when
  the goldfish is blind to most of the package or no KPI row could resolve the
  largest plausible lift in the games the goldfish runs.
- **large** (more than PACKAGE_MAX in, or `--overhaul`): **forge-deferred**. Judgment,
  with the goldfish profile as directional evidence; the real-game test (Story 2.4)
  waits until Forge is trusted.

THE ESTIMATE IS A CEILING, AND IT SAYS SO. For each KPI row (the deck's declared
`kpis`, else DEFAULT_ROWS) it takes the deck's own rate from `diagnostic.json`, the
chance any incoming card is SEEN by that turn (hypergeometric, 99 cards), an AUTHORED
share of those games it could flip (FLIP_CEILING), and the row's headroom, and asks
`sim.stats.games_for_difference` how many games per arm it would take. Unpaired, so
conservative: the goldfish pairs its arms, which roughly halves the width.

Nothing here decides a swap. It decides which test is worth running, and the study
keeps it as a fact (`study.skeleton`), so every result says which test was used and why.
"""

import json
import math

from manamap.config import GOLDFISH_ITERATIONS
from manamap.pilot.common import deck_dir, load_json

#: The most cards in a package; more is an overhaul.
PACKAGE_MAX = 9
#: AUTHORED (2026-12-09, no measurement behind it): in the games an incoming card is
#: seen, it changes a row's outcome in at most this share of them. A generous ceiling,
#: so the lane falls back to judgment only when even the best case cannot be read.
FLIP_CEILING = 0.5
#: Below this share of the incoming cards read, the goldfish is blind to the package.
MIN_READ_SHARE = 0.5
#: The rows read when a deck declares no KPIs (most decks, until the pilot approves them).
DEFAULT_ROWS = ("killed by T10", "damage @T10", "extra cards by T8")
LIBRARY = 99
OPENING = 7
LANES = ("judgment", "goldfish-package", "forge-deferred")


def size(n_in, n_out=0, overhaul=False):
    if overhaul or n_in > PACKAGE_MAX or n_out > PACKAGE_MAX:
        return "large"
    if n_in <= 1 and n_out <= 1:
        return "small"
    return "medium"


def p_seen(k, turn, library=LIBRARY):
    """The chance at least one of `k` specific cards is among the cards seen by `turn`
    (the opening seven plus a draw a turn after the first)."""
    seen = min(library, OPENING + max(0, int(turn) - 1))
    if k <= 0:
        return 0.0
    if k >= library:
        return 1.0
    miss = math.comb(library - k, seen) / math.comb(library, seen)
    return 1.0 - miss


def games_for_mean_shift(sd, shift, power_z=0.8416, max_n=GOLDFISH_ITERATIONS):
    """Games per arm to resolve a shift in a mean at 80% power, two-sided 5% (normal
    approximation, unpaired). None when it cannot be resolved within `max_n`."""
    from manamap.sim.stats import Z975
    if not shift or sd is None:
        return None
    n = math.ceil(2 * (Z975 + power_z) ** 2 * (sd / shift) ** 2)
    return n if n <= max_n else None


def kpi_rows(slug):
    """[(row label, kpi name or None)] — the deck's declared KPI rows, else the defaults.
    A KPI with no row is a declared blind spot and is returned in `blind`."""
    doc = load_json(deck_dir(slug) / "goldfish_targets.json") or {}
    kpis = [k for k in doc.get("kpis") or [] if isinstance(k, dict)]
    if not kpis:
        return [(r, None) for r in DEFAULT_ROWS], [], False
    kpis = sorted(kpis, key=lambda k: k.get("tier") != "primary")   # the primary leads
    rows = [(k["row"], k.get("name")) for k in kpis if k.get("row")]
    blind = [k.get("name") for k in kpis if not k.get("row")]
    return rows, blind, True


def profile(slug):
    """The deck's declared profile: `primary` (the KPI the deck wins by: the one tiered
    primary, else the first), `secondary`, `guardrails` (row labels) and `stress`.
    `primary` is None when no KPIs are declared."""
    doc = load_json(deck_dir(slug) / "goldfish_targets.json") or {}
    kpis = sorted((k for k in doc.get("kpis") or [] if isinstance(k, dict)),
                  key=lambda k: k.get("tier") != "primary")
    return {"primary": kpis[0] if kpis else None, "secondary": kpis[1:],
            "guardrails": [g["row"] for g in doc.get("guardrails") or []
                           if isinstance(g, dict) and g.get("row")],
            "stress": [s for s in doc.get("stress") or [] if isinstance(s, dict)]}


#: A route row's slot 3 names its part, not a turn: "converts" is the route's win by T10,
#: "setup" is read over the games that cleared the gate (`diagnostic` routes).
ROUTE_PART_TURN = {"converts": 10, "setup": 6}


def _row_turn(r):
    """The turn a row is read at: a static row's integer turn, a route row's by its part."""
    if r[1] == "routes":
        return ROUTE_PART_TURN.get(r[3], 6)
    return int(r[3]) if r[3] else 6


def estimate(slug, n_in, rows, reading):
    from manamap.pilot.net_change import _cell, all_rows
    from manamap.sim import stats
    spec = all_rows()
    out = []
    for label, kpi in rows:
        r = spec.get(label)
        cell = _cell(reading or {}, r[1], r[2], r[3]) if r else None
        if not cell or cell.get("rate") is None:
            out.append({"row": label, "kpi": kpi, "rate": None,
                        "why": "not in this deck's goldfish reading"})
            continue
        rate = float(cell["rate"])
        turn = _row_turn(r)
        seen = p_seen(n_in, turn)
        if cell.get("sd") is not None:
            # A MEAN (damage, cards, board power): no headroom to speak of, so the
            # ceiling is a shift of one standard deviation in the games it flips.
            kind, sd = "mean", float(cell["sd"])
            lift = round(seen * FLIP_CEILING * sd, 4)
            games = games_for_mean_shift(sd, lift)
        else:
            kind = "rate"
            headroom = (1 - rate) if r[4] > 0 else rate
            lift = round(seen * FLIP_CEILING * headroom, 4)
            diff = lift if r[4] > 0 else -lift
            games = (stats.games_for_difference(rate, diff, max_n=GOLDFISH_ITERATIONS)
                     if lift > 0 else None)
        out.append({"row": label, "kpi": kpi, "kind": kind, "rate": round(rate, 4),
                    "turn": turn, "lift_ceiling": lift, "games_per_arm": games,
                    "within_reach": games is not None})
    return out


def assess(slug, ins, outs=(), branch=None, overhaul=False):
    """The lane for a change, with its size, the estimate, the coverage and the reason."""
    from manamap.pilot import card_dossier
    ins, outs = list(dict.fromkeys(ins or [])), list(dict.fromkeys(outs or []))
    sz = size(len(ins), len(outs), overhaul)
    rows, kpi_blind, declared = kpi_rows(slug)
    reading = load_json(deck_dir(slug) / "diagnostic.json")
    est = estimate(slug, len(ins), rows, reading) if ins else []
    cov = card_dossier.coverage(slug, ins, branch) if ins else {"named": 0}
    read = len(cov.get("seen") or []) + len(cov.get("partial") or [])
    share = round(read / cov["named"], 3) if cov.get("named") else None
    blind_cards = sorted((cov.get("dark") or []) + (cov.get("invisible") or [])
                         + (cov.get("unknown") or []))
    reachable = [e["row"] for e in est if e.get("within_reach")]

    if sz == "small":
        lane = "judgment"
        reason = ("one card for one card: the judge's rules of thumb decide it, no simulation "
                  "(a single swap is below what the goldfish reads reliably)")
    elif sz == "large":
        lane = "forge-deferred"
        reason = (f"{len(ins)} cards in: an overhaul. Judgment, with the goldfish profile as "
                  "directional evidence; the real-game test waits for a trusted Forge (Story 2.4)")
    elif share is not None and share < MIN_READ_SHARE:
        lane = "judgment"
        reason = (f"the goldfish reads {read} of {cov['named']} incoming card(s): blind to most of "
                  "the package, so it is argued in words")
    elif not reachable:
        lane = "judgment"
        reason = ("no KPI row could resolve even the ceiling lift in "
                  f"{GOLDFISH_ITERATIONS} games per arm; the goldfish would read noise")
    else:
        lane = "goldfish-package"
        reason = (f"a package of {len(ins)}: tested as one unit; the ceiling lift is readable on "
                  f"{len(reachable)} of {len(est)} KPI row(s) ({', '.join(reachable)})")
    return {"slug": slug, "branch": branch, "size": sz, "lane": lane, "reason": reason,
            "in": ins, "out": outs, "kpis_declared": declared, "kpi_blind": kpi_blind,
            "estimate": est, "coverage": {"read": read, "named": cov.get("named", 0),
                                          "share": share, "blind": blind_cards},
            "authored": {"FLIP_CEILING": FLIP_CEILING, "PACKAGE_MAX": PACKAGE_MAX,
                         "MIN_READ_SHARE": MIN_READ_SHARE,
                         "reach_games_per_arm": GOLDFISH_ITERATIONS}}


def fact_text(a):
    """The one line a study keeps."""
    bits = [f"lane {a['lane']} ({a['size']}, {len(a['in'])} in / {len(a['out'])} out): {a['reason']}"]
    if a["coverage"]["blind"]:
        bits.append("the goldfish is blind to " + ", ".join(a["coverage"]["blind"])
                    + ": argue their value in words, never read it as no change")
    if a["kpi_blind"]:
        bits.append("KPIs with no row: " + ", ".join(a["kpi_blind"]))
    return "; ".join(bits)


def _print(a):
    print(f"LANE — {a['slug']}{'@' + a['branch'] if a['branch'] else ''}: "
          f"{a['lane'].upper()} · {a['size']} ({len(a['in'])} in, {len(a['out'])} out)")
    print(f"  why: {a['reason']}")
    c = a["coverage"]
    if c["named"]:
        print(f"  * the goldfish reads {c['read']} of {c['named']} incoming card(s)"
              + (f"; BLIND to {', '.join(c['blind'])} — argue those in words" if c["blind"] else ""))
    src = "the deck's KPIs" if a["kpis_declared"] else "default rows (no KPIs declared)"
    if a["estimate"]:
        print(f"  estimate, before any simulation — {src}; a CEILING, authored "
              f"FLIP_CEILING {a['authored']['FLIP_CEILING']}, unpaired:")
        for e in a["estimate"]:
            if e.get("rate") is None:
                print(f"    {e['row']:<28} —  {e['why']}")
                continue
            g = (f"{e['games_per_arm']} games/arm" if e["within_reach"]
                 else f"beyond {a['authored']['reach_games_per_arm']} games/arm")
            what = "rate" if e["kind"] == "rate" else "mean"
            print(f"    {e['row']:<28} {what} {e['rate']:<8.3f} ceiling ±{e['lift_ceiling']:<7.3f} {g}")
    for k in a["kpi_blind"]:
        print(f"    KPI {k!r} has no goldfish row — blind, argued in words")
    nxt = {"judgment": "card-judge: each in vs the card it replaces, citing a rule of thumb",
           "goldfish-package": "try the package as one unit (all --out/--in at once), KPI rows first",
           "forge-deferred": "judgment + net-change read as directional; Forge deferred"}[a["lane"]]
    print(f"  → {nxt}")


def main(args):
    outs, ins = list(args.out or []), list(getattr(args, "in_", None) or [])
    branch = getattr(args, "branch", None)
    if branch and not (outs or ins):
        from manamap.pilot import deck_branch
        # A DECIDED BRANCH IS NOT A CHANGE ANY MORE: merged, its diff against today's
        # list is empty or is every later release; rejected, it is history.
        state, why = deck_branch.branch_state(args.slug, branch)
        if state in (deck_branch.MERGED, deck_branch.REJECTED):
            raise SystemExit(f"lane: {args.slug}@{branch} is {state} ({why}) — a decided branch "
                             "has no lane; size the change with --out/--in, or an open branch")
        d = deck_branch.diff(args.slug, branch)
        outs, ins = list(d.get("out") or []), list(d.get("add") or [])
    if not ins and not outs:
        raise SystemExit("lane: name the change — --out A --in B …, or --branch B")
    a = assess(args.slug, ins, outs, branch=branch, overhaul=getattr(args, "overhaul", False))
    if getattr(args, "as_json", False):
        print(json.dumps(a, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        _print(a)
