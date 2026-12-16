"""Warp and the "draw that many" combat hit (2026-12-07, Starwinder, sharknado study 059).

Starwinder read as a 7-mana 7/7 and nothing else: its "whenever a creature you control deals
combat damage to a player, you may draw that many cards" missed the flat `attack_draw` reader
("draw that many" is not a number), and warp was read on no card at all. The two are taught
together, because the card's whole case is a four-mana warp the turn Shabraz connects.

The readers are driven on the printed text. The behaviour tests run the goldfish twice on the
same seeds, once with a clause and once with it struck, on Sharknado with Starwinder swapped in
and every other nonland card blanked, so each fails if its fix is reverted.
"""

import copy

import pytest

from manamap.pilot import goldfish
from manamap.pilot.goldfish_profiles import combat_profile, engine_profile
from conftest import requires_deck, requires_dump


def _card(name, text, type_line, mana_cost, power=None, toughness=None):
    return {"name": name, "oracle_text": text, "type_line": type_line,
            "mana_cost": mana_cost, "power": power, "toughness": toughness}


STARWINDER = _card(
    "Starwinder",
    "Whenever a creature you control deals combat damage to a player, you may draw that many "
    "cards.\nWarp {2}{U}{U} (You may cast this card from your hand for its warp cost. Exile this "
    "creature at the beginning of the next end step, then you may cast it from exile on a later "
    "turn.)", "Creature — Leviathan", "{5}{U}{U}", "7", "7")
GLINT_EYE = _card(
    "Glint-Eye Nephilim",
    "Whenever this creature deals combat damage to a player, draw that many cards.\n"
    "{1}, Discard a card: This creature gets +1/+1 until end of turn.",
    "Creature — Nephilim", "{U}{B}{R}{G}", "2", "2")


# ── the readers ──────────────────────────────────────────────────────────

def test_the_team_hit_draw_is_read_and_not_flagged_unreadable():
    p = combat_profile(STARWINDER)
    assert p["team_combat_draw"] is True
    # The count is the damage, so the flat reader must not credit it as one card.
    assert p["attack_draw"] == 0
    assert p.get("unreadable") is None


def test_a_this_creature_draw_is_not_the_team_draw():
    """Scope, stated: the 14 "this creature" / "equipped creature" cards stay a floor."""
    assert combat_profile(GLINT_EYE)["team_combat_draw"] is False


def test_warp_reads_its_cost_and_colours():
    w = engine_profile(STARWINDER)["warp"]
    assert w["cost"] == 4
    assert sorted(next(iter(p)) for p in w["pips"]) == ["U", "U"]
    assert engine_profile(GLINT_EYE)["warp"] is None


# ── the behaviour, paired on the same seeds ─────────────────────────────

#: Cards the goldfish cannot read (interaction), so one coming out moves nothing measured here.
_FILLER = ("Swords to Plowshares", "Get Lost", "Chaos Warp", "Negate", "Stubborn Denial",
           "Deflecting Swat", "Flawless Maneuver", "Prismari Command", "Loran's Escape")


@pytest.fixture(scope="module")
def doc():
    from manamap.pilot import try_swap
    from manamap.pilot.common import load_deck_cards
    live = load_deck_cards("sharknado")
    if any(c["name"] == "Starwinder" for c in live["cards"]):
        d = live
    else:
        out = next(f for f in _FILLER if any(c["name"] == f for c in live["cards"]))
        d = try_swap.apply_swaps("sharknado", None, [(out, "Starwinder")])[0]
    # EVERY OTHER NONLAND CARD BLANKED: Starwinder is the deck's only draw beyond the draw
    # step. Lands keep their text (their mana), the commanders theirs (Shabraz is the attacker).
    for c in d["cards"]:
        if c["name"] == "Starwinder" or c.get("is_commander") \
                or "Land" in (c.get("type_line") or ""):
            continue
        c["oracle_text"] = ""
    return d


def _strike(doc, old, new=""):
    d = copy.deepcopy(doc)
    hit = 0
    for c in d["cards"]:
        if c["name"] == "Starwinder":
            assert old in c["oracle_text"], f"{old!r} is not in Starwinder's text"
            c["oracle_text"] = c["oracle_text"].replace(old, new)
            hit += 1
    assert hit, "Starwinder is not in the doc — the arms are identical"
    return d


def _extra(d, t="8", n=1500):
    m = goldfish.run("sharknado", doc=d, iterations=n, seed=3, quiet=True, _band=False)["metrics"]
    return m["mean_extra_cards_drawn_by_turn"][t]


@pytest.mark.regression
@requires_deck
@requires_dump
def test_a_hit_under_starwinder_draws_that_many(doc):
    """Before 2026-12-07 the clause was read as nothing, so the two arms read equal."""
    struck = _strike(doc, "you may draw that many cards", "nothing happens")
    assert _extra(doc) > _extra(struck) + 0.5


@pytest.mark.regression
@requires_deck
@requires_dump
def test_warp_puts_it_on_the_table_before_seven_mana(doc):
    """Warp is the cast that matters: struck, Starwinder waits for seven mana. Before
    2026-12-07 warp was read on no card, so the two arms read equal."""
    struck = _strike(doc, "\nWarp {2}{U}{U}")
    assert _extra(doc, "6") > _extra(struck, "6")


# ── Heliod's window (2026-12-16, heliod study 013) ──────────────────────

def test_the_team_hit_draw_is_not_reported_unread_under_combat():
    """The report named Starwinder's draw unread on Heliod's branch while the combat channel
    settled it: `draw_is_unread` asked only the flat `attack_draw` reader."""
    kw = {"model_discard": False, "model_deaths": False}
    assert goldfish.draw_is_unread(STARWINDER, model_combat=True, **kw) is False
    assert goldfish.draw_is_unread(STARWINDER, model_combat=False, **kw) is True


@pytest.fixture(scope="module")
def heliod_doc():
    from manamap.pilot import try_swap
    from manamap.pilot.common import load_deck_cards
    live = load_deck_cards("heliod")
    if any(c["name"] == "Starwinder" for c in live["cards"]):
        return live
    out = next(c["name"] for c in live["cards"]
               if c["name"] in ("Clever Impersonator", "Swords to Plowshares", "Path to Exile"))
    return try_swap.apply_swaps("heliod", None, [(out, "Starwinder")])[0]


@pytest.mark.regression
@requires_deck
@requires_dump
def test_heliods_window_warps_and_recasts_starwinder(heliod_doc, monkeypatch):
    """Under the Warped Eclipse the window warps Starwinder at the discount and recasts it from
    exile the same way; struck (`WINDOW_WARP` off, the model before 2026-12-16), it waits for
    the main phase at full price, so the paired arms draw fewer cards."""
    from manamap.pilot import goldfish_turn

    def extra():
        m = goldfish.run("heliod", doc=copy.deepcopy(heliod_doc), iterations=1500, seed=3,
                         quiet=True, _band=False)["metrics"]
        return m["mean_extra_cards_drawn_by_turn"]["10"]
    on = extra()
    monkeypatch.setattr(goldfish_turn, "WINDOW_WARP", False)
    off = extra()
    assert on > off


# ── ROAMING THRONE (2026-12-16, R&D Q056) ────────────────────────────────────

def test_roaming_throne_is_read_as_a_typed_trigger_doubler_not_panharmonicon():
    throne = {"name": "Roaming Throne", "type_line": "Artifact Creature — Golem", "cmc": 3,
              "mana_cost": "{3}", "oracle_text": "Ward {2}\nAs this creature enters, choose a creature type. "
              "This creature is the chosen type in addition to its other types. If a triggered ability of "
              "another creature you control of the chosen type triggers, it triggers an additional time."}
    eng = engine_profile(throne)
    assert eng["type_trigger_doubler"] == 1 and eng["etb_trigger_doubler"] == 0


@pytest.fixture(scope="module")
def gishath_doc():
    from manamap.pilot.common import load_deck_cards
    doc = load_deck_cards("gishath")
    if not any(c["name"] == "Roaming Throne" for c in doc["cards"]):
        pytest.skip("Gishath no longer runs Roaming Throne")
    return doc


@pytest.mark.regression
@requires_deck
@requires_dump
def test_roaming_throne_doubles_gishaths_reveal(gishath_doc, monkeypatch):
    """Gishath's combat reveal is a Dinosaur's trigger, so a Throne naming Dinosaur reveals
    again from the new top. Struck (the regex never matching, the model before 2026-12-16),
    the same seeds put fewer Dinosaurs onto the battlefield."""
    import re
    from manamap.pilot import goldfish_profiles

    def bodies():
        r = goldfish.run("gishath", doc=copy.deepcopy(gishath_doc), iterations=1500, seed=3,
                         quiet=True, _band=False)["metrics"]["commander_reveal"]
        return r["mean_bodies"]
    on = bodies()
    monkeypatch.setattr(goldfish_profiles, "_TYPE_TRIGGER_DOUBLER_RE", re.compile(r"(?!x)x"))
    off = bodies()
    assert on > off
