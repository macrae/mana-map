"""THE BUILD CARD: is this branch a legal, valid deck, and what bracket is it
(roadmap 4.5, 2026-12-09).

Printed when a branch opens and after every staged swap, so a list that cannot be a
deck, or a swap that pushes it out of its bracket, is caught on the spot rather than
at merge. One function, every check it composes owned elsewhere:
- size, colour identity, legality, the commander: `check_in.analyze` (its `blocking`
  is what a check-in would refuse);
- the bracket floor, the Game Changers, two-card infinites, mass land denial:
  `bracket.assess`, held to the deck's TARGET (its `bracket_report.json`) and
  `config.BRACKETS`;
- the land count against the pilot's floor of 35 (`rot:lands-stay-35-36`).

A Game Changer past the target's allowance is a REFUSAL at `stage` (it was a line of
prose in the Jarvis skill until 2026-12-09; now it is code). The rest is reported.
"""

from manamap.config import BRACKET_DEFAULT, BRACKETS
from manamap.pilot.common import deck_dir, is_land, load_json

LAND_FLOOR = 35


def target_bracket(slug):
    doc = load_json(deck_dir(slug) / "bracket_report.json") or {}
    return doc.get("target") or BRACKET_DEFAULT


def card(slug, text, pool=None):
    """The build card for a decklist TEXT on this deck."""
    from manamap.pilot import bracket, check_in, card_pool
    checked = check_in.analyze(slug, text)
    main = [e for e in checked["entries"] if e.get("board", "main") == "main"]
    names = [e["name"] for e in main]
    commanders = list(checked.get("commanders") or [])
    pool = card_pool.load_pool() if pool is None else pool
    lands = None
    if pool:
        lands = sum(int(e.get("quantity") or 1) for e in main
                    if is_land(pool.get(e["name"]) or {}))
    target = target_bracket(slug)
    limits = BRACKETS.get(target) or {}
    out = {"slug": slug, "cards": checked["cards"], "commanders": commanders,
           "blocking": list(checked["blocking"]), "warnings": list(checked["warnings"]),
           "lands": lands, "target": target, "target_name": limits.get("name")}
    refusals, flags = [], []
    try:
        flags_, roles, details = bracket.load_reference()
        rep = bracket.assess(names, flags_, roles, details, commanders)
    except SystemExit as exc:                   # no corpus: the bracket half is absent
        out["bracket"] = None
        out["absent"] = str(exc)[:160]
        rep = None
    if rep is not None:
        gc_cap = limits.get("game_changers")
        inf_cap = limits.get("two_card_infinites")
        out["bracket"] = {"floor": rep["floor"], "floor_name": rep["floor_name"],
                          "game_changers": rep["game_changers"], "game_changer_cap": gc_cap,
                          "two_card_infinites": [c["cards"] for c in rep["two_card_infinites"]],
                          "mass_land_denial": rep["mass_land_denial"], "banned": rep["banned"],
                          "within_target": rep["floor"] <= target}
        if gc_cap is not None and len(rep["game_changers"]) > gc_cap:
            refusals.append(f"{len(rep['game_changers'])} Game Changers for bracket {target} "
                            f"(at most {gc_cap}): {', '.join(rep['game_changers'])}")
        fast_cap = limits.get("fast_mana_game_changers")
        fast = rep.get("fast_mana_game_changers") or []
        if fast_cap is not None and len(fast) > fast_cap:
            refusals.append(f"{len(fast)} Permanent Fast Mana Game Changer(s) for bracket {target} "
                            f"(at most {fast_cap}): {', '.join(fast)}")
        if inf_cap == 0 and rep["two_card_infinites"]:
            flags.append(f"a two-card infinite in a bracket-{target} deck: "
                         + "; ".join(" + ".join(c["cards"]) for c in rep["two_card_infinites"]))
        if not limits.get("mass_land_denial", True) and rep["mass_land_denial"]:
            flags.append("mass land denial in bracket " f"{target}: " + ", ".join(rep["mass_land_denial"]))
        if rep["floor"] > target:
            flags.append(f"the floor is bracket {rep['floor']} ({rep['floor_name']}), above the "
                         f"target {target}")
    if lands is not None and commanders and lands < LAND_FLOOR:
        flags.append(f"{lands} lands, under the pilot's floor of {LAND_FLOOR}")
    out["refusals"] = refusals
    out["flags"] = flags
    out["ok"] = not (out["blocking"] or refusals)
    return out


def format_card(c, title="BUILD CARD"):
    b = c.get("bracket") or {}
    head = (f"{title} — {c['cards']} cards"
            + (f", commander {' + '.join(c['commanders'])}" if c["commanders"] else "")
            + (f", {c['lands']} lands" if c.get("lands") is not None else ""))
    lines = [head]
    if b:
        gc = b["game_changers"]
        cap = b["game_changer_cap"]
        lines.append(f"  bracket floor {b['floor']} ({b['floor_name']}) · target {c['target']} "
                     f"({c['target_name']}) · Game Changers {len(gc)}"
                     + (f"/{cap}" if cap is not None else "")
                     + (f": {', '.join(gc)}" if gc else ""))
    elif c.get("absent"):
        lines.append(f"  bracket: not checked — {c['absent']}")
    for x in c["blocking"]:
        lines.append(f"  ✗ {x}")
    for x in c["refusals"]:
        lines.append(f"  ✗ {x}")
    for x in c["flags"]:
        lines.append(f"  ! {x}")
    for x in c["warnings"]:
        lines.append(f"  warning: {x}")
    lines.append("  OK — a legal deck inside its bracket" if c["ok"] and not c["flags"]
                 else ("  OK, with the flags above" if c["ok"] else "  NOT A DECK THIS BENCH WILL TAKE"))
    return "\n".join(lines)
