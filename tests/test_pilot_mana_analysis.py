"""mana-analysis's deterministic core: classes, sources, producer kinds."""

import pytest

from conftest import requires_data, requires_deck

from manamap.pilot.mana_analysis import land_classes, nonland_producer_kind
from manamap.pilot.manabase import land_colors
from conftest import ROOT


def test_tapped_snow_dual_carries_all_its_classes():
    card = {"name": "Alpine Meadow", "type_line": "Snow Land — Mountain Plains",
            "oracle_text": "({T}: Add {R} or {W}.)\nThis land enters tapped."}
    assert {"snow", "tapped"} <= land_classes(card)
    assert land_colors(card) == {"R", "W"}


def test_add_or_clause_counts_both_colours():
    card = {"name": "Clifftop Retreat", "type_line": "Land",
            "oracle_text": "Clifftop Retreat enters tapped unless you control "
                           "a Mountain or a Plains.\n{T}: Add {R} or {W}.",
            "color_identity": []}
    assert land_colors(card) == {"R", "W"}


def test_fetch_land_classified():
    card = {"name": "Windswept Heath", "type_line": "Land",
            "oracle_text": "{T}, Pay 1 life, Sacrifice this land: Search your "
                           "library for a Forest or Plains card..."}
    assert "fetch" in land_classes(card)


def test_producer_kinds_follow_the_type_line():
    rock = {"name": "Arcane Signet", "type_line": "Artifact",
            "oracle_text": "{T}: Add one mana of any color in your "
                           "commander's color identity."}
    dork = {"name": "Llanowar Elves", "type_line": "Creature — Elf Druid",
            "oracle_text": "{T}: Add {G}."}
    ritual = {"name": "Seething Song", "type_line": "Instant",
              "oracle_text": "Add {R}{R}{R}{R}{R}."}
    plain = {"name": "Bear", "type_line": "Creature — Bear", "oracle_text": ""}
    assert nonland_producer_kind(rock) == "ramp:rock"
    assert nonland_producer_kind(dork) == "ramp:dork"
    assert nonland_producer_kind(ritual) == "ramp:ritual"
    assert nonland_producer_kind(plain) is None


def test_restricted_mana_produces_nothing():
    card = {"name": "Haven", "type_line": "Land", "color_identity": [],
            "oracle_text": "{T}: Add one mana of any color. Spend this mana "
                           "only to cast a Dragon creature spell."}
    assert land_colors(card) == set()


# ── Copies, not entries: the bug that published "18 lands" for a 33-land deck ──


def _deck(tmp_path, monkeypatch, cards):
    import json
    decks = tmp_path / "decks"
    base = decks / "test-deck"
    base.mkdir(parents=True)
    monkeypatch.setattr("manamap.config.DECKS_DIR", decks)
    (base / "cards.json").write_text(json.dumps(
        {"deck": "test-deck", "decklist_sha256": "abc", "cards": cards}))
    return base


def _land(name, oracle, quantity=1, type_line="Basic Land — Island"):
    return {"name": name, "type_line": type_line, "oracle_text": oracle,
            "quantity": quantity, "is_commander": False,
            "color_identity": []}


def test_basic_land_copies_all_count_as_sources(tmp_path, monkeypatch):
    """Eleven Islands are eleven blue sources, not one entry."""
    from manamap.pilot import common
    from manamap.pilot.mana_analysis import analyze

    _deck(tmp_path, monkeypatch, [
        {"name": "Cmd", "type_line": "Legendary Creature", "oracle_text": "",
         "quantity": 1, "is_commander": True,
         "color_identity": ["U"], "mana_cost": "{1}{U}", "cmc": 2.0},
        _land("Island", "({T}: Add {U}.)", quantity=11),
        _land("Reliquary Tower", "{T}: Add {C}.", type_line="Land"),
    ])
    common.clear_memo()
    result = analyze("test-deck")

    assert result["lands"]["total"] == 12      # copies
    assert result["lands"]["entries"] == 2     # distinct cards
    assert result["sources"]["lands"]["U"] == 11
    # The table stays one row per distinct land, carrying its copy count.
    island = [r for r in result["lands"]["list"] if r["name"] == "Island"][0]
    assert island["copies"] == 11


def test_tapped_ratio_uses_copies_in_the_denominator(tmp_path, monkeypatch):
    """A lone tapped land beside 11 basics is 1-in-12, not 1-in-2."""
    from manamap.pilot import common
    from manamap.pilot.mana_analysis import analyze

    _deck(tmp_path, monkeypatch, [
        {"name": "Cmd", "type_line": "Legendary Creature", "oracle_text": "",
         "quantity": 1, "is_commander": True,
         "color_identity": ["U"], "mana_cost": "{1}{U}", "cmc": 2.0},
        _land("Island", "({T}: Add {U}.)", quantity=11),
        _land("Sunken Hollow", "This land enters tapped.\n{T}: Add {U}.",
              type_line="Land"),
    ])
    common.clear_memo()
    result = analyze("test-deck")

    assert result["lands"]["enters_tapped"] == 1
    assert result["lands"]["total"] == 12
    # 1/12 is under the one-in-three budget, so no note fires.
    assert not [n for n in result["notes"] if "enter tapped" in n]


# ── what the base charges in life ──


def _l(name, text, type_line="Land"):
    return {"name": name, "oracle_text": text, "type_line": type_line}


def test_recurring_life_is_a_cost_paid_on_every_activation():
    from manamap.pilot.mana_analysis import life_cost
    assert life_cost(_l("Tarnished Citadel",
                        "{T}: Add {C}. {T}: Add one mana of any color. "
                        "This land deals 3 damage to you."))["recurring"] == 3
    assert life_cost(_l("Mana Confluence",
                        "{T}, Pay 1 life: Add one mana of any color."))["recurring"] == 1
    assert life_cost(_l("City of Brass",
                        "Whenever City of Brass becomes tapped, it deals 1 damage "
                        "to you. {T}: Add one mana of any color."))["recurring"] == 1


def test_a_life_cost_that_buys_no_mana_is_not_a_mana_cost():
    """RE-INTRODUCING THE FIRST BUG. Sorrow's Path has NO mana ability — it just
    hurts you when it taps — and without the `add` gate it read as a 2-life
    source."""
    from manamap.pilot.mana_analysis import life_cost
    path = _l("Sorrow's Path",
              "{T}: Choose two target blocking creatures. Whenever Sorrow's Path "
              "becomes tapped, it deals 2 damage to you.")
    assert life_cost(path)["recurring"] == 0


def test_one_time_life_does_not_require_a_mana_ability():
    """RE-INTRODUCING THE SECOND BUG, and it is the one that would have shipped.

    A FETCHLAND MAKES NO MANA ITSELF. Applying the `add` gate to the one-time
    figure as well zeroed all four of ur-dragon's fetches, and the shocklands
    name THEMSELVES where the modern MDFCs say "this land". The ledger read zero
    for a list holding six shocklands and four fetches, and looked plausible.
    """
    from manamap.pilot.mana_analysis import life_cost
    fetch = _l("Wooded Foothills",
               "{T}, Pay 1 life, Sacrifice this land: Search your library for a "
               "Mountain or Forest card, put it onto the battlefield, then shuffle.")
    shock = _l("Blood Crypt",
               "As Blood Crypt enters, you may pay 2 life. If you don't, it "
               "enters tapped. {T}: Add {B} or {R}.", "Land — Swamp Mountain")
    mdfc = _l("Fell Mire",
              "As this land enters, you may pay 3 life. If you don't, it enters "
              "tapped. {T}: Add {B}.")
    assert life_cost(fetch)["one_time"] == 1, "a fetch has no `add` clause"
    assert life_cost(shock)["one_time"] == 2, "a shockland names itself"
    assert life_cost(mdfc)["one_time"] == 3
    # …and none of the three charges anything RECURRING.
    for card in (fetch, shock, mdfc):
        assert life_cost(card)["recurring"] == 0, card["name"]


def test_the_two_life_figures_are_never_the_same_number():
    """They are different KINDS of cost and summing them hides the distinction:
    a painland charges every tap, a fetch charges once."""
    from manamap.pilot.mana_analysis import life_cost
    forge = _l("Battlefield Forge",
               "{T}: Add {C}. {T}: Add {R} or {W}. This land deals 1 damage to you.")
    assert life_cost(forge) == {"recurring": 1, "one_time": 0}


@pytest.mark.regression
@requires_data
def test_no_corpus_land_is_both_recurring_and_one_time():
    """The sweep's structural claim, over the real corpus: 52 recurring, 38
    one-time, zero overlap."""
    import pytest
    from manamap.pilot.mana_analysis import life_cost
    try:
        from manamap.pilot import card_pool
        pool, oracle = card_pool.load_pool(), card_pool.corpus_oracle()
    except Exception:  # pragma: no cover
        pytest.skip("corpus not built")
    rec = one = checked = 0
    for name, info in pool.items():
        if "Land" not in (info.get("type_line") or ""):
            continue
        checked += 1
        cost = life_cost(dict(info, name=name, oracle_text=oracle.get(name, "")))
        rec += bool(cost["recurring"]); one += bool(cost["one_time"])
        assert not (cost["recurring"] and cost["one_time"]), name
    assert checked >= 1000, f"only {checked} lands swept"
    assert rec >= 40 and one >= 30, f"rec={rec} one={one}"


# ── sources that cannot pay on curve ────────────────────────────────────────

def _gated_land(name, text):
    """NOT `_land` — that name is taken at the top of this file, and appending a
    second definition silently overrode it and broke three passing tests. The
    identical mistake was made with `_doc` in the goldfish-targets suite the same
    week; a shadowed helper fails somewhere else, which is why it is hard to see.
    """
    return {"name": name, "type_line": "Land", "oracle_text": text, "mana_cost": ""}


def test_a_coloured_mode_that_costs_extra_mana_is_not_a_source_on_curve():
    """KARSTEN'S TARGETS ARE ABOUT CASTING ON CURVE.

    `land_colors` counts "{1}, {T}: Add one mana of any color" at FULL VALUE in
    every colour it makes, and a land needing an extra generic cannot pay a
    {1}{B}{B} cost on turn three the way a Swamp can. Six such lands made every
    colour in zur-enchantress read at or above target when all three were short.

    NOT DISCOUNTED — REPORTED: choosing a fraction to divide them by would be an
    authored number driving a headline figure.
    """
    from manamap.pilot.manabase import gated_colour_source

    assert gated_colour_source(_gated_land(
        "Opal Palace", "{T}: Add {C}. {1}, {T}: Add one mana of any color in "
                       "your commander's color identity."))
    assert gated_colour_source(_gated_land(
        "Darkwater Catacombs", "{1}, {T}: Add {U}{B}."))

    # THE FREE-MODE ESCAPE IS LOAD-BEARING. Both of these carry a cost clause
    # AND a free coloured tap, and flagging them would be a false positive on
    # two of the best lands in the format.
    assert not gated_colour_source(_gated_land(
        "City of Brass", "Whenever this land becomes tapped, it deals 1 damage "
                         "to you. {T}: Add one mana of any color."))
    assert not gated_colour_source(_gated_land(
        "Mana Confluence", "{T}, Pay 1 life: Add one mana of any color."))
    assert not gated_colour_source(_gated_land(
        "Command Tower", "{T}: Add one mana of any color in your commander's "
                         "color identity."))


def test_the_lookbehind_that_returned_zero_stays_fixed():
    """The first pattern used a lookbehind for "}" to spot a cost before {T}.

    Opal Palace writes "{1}, {T}: Add one mana of any color" — the character
    immediately before {T} is a SPACE — so the gated clause matched the FREE
    pattern and the whole check returned zero across the fleet. Anchoring the
    free pattern to the start of an ability is what fixes it, and this is the
    case that proves it.
    """
    from manamap.pilot.manabase import _FREE_COLOUR_TAP_RE

    assert not _FREE_COLOUR_TAP_RE.search(
        "{T}: Add {C}. {1}, {T}: Add one mana of any color in your commander's "
        "color identity."), "the gated clause must not read as a free tap"
    assert _FREE_COLOUR_TAP_RE.search("{T}: Add one mana of any color.")
    assert _FREE_COLOUR_TAP_RE.search(
        "Whenever this land becomes tapped, it deals 1 damage to you. "
        "{T}: Add one mana of any color.")


def test_a_state_gated_land_is_flagged_and_an_opponent_gated_one_is_not():
    """THE GREY HAVENS IS A WASTES THAT SCRIES.

    "{T}: Add one mana of any color among legendary creature cards IN YOUR
    GRAVEYARD" is free to activate and dead until one of your legendary
    creatures has died and stayed dead. In zur-enchantress that is two cards —
    the other four are the commander (command zone) and three indestructible
    Gods — and NOTHING in the deck mills, surveils or discards.

    Corpus sweep 2026-09-05: 132 "add one mana of any color" clauses on lands,
    11 distinct qualifiers, 117 clauses with none at all. The judgement in this
    check is what it EXCLUDES — Exotic Orchard reads an opponent's lands, and in
    a four-player pod somebody is producing something, so flagging it would be a
    false positive on a land that works.
    """
    from manamap.pilot.manabase import gated_colour_source

    assert gated_colour_source(_gated_land(
        "The Grey Havens", "When this land enters, scry 1. {T}: Add {C}. {T}: "
                           "Add one mana of any color among legendary creature "
                           "cards in your graveyard."))
    assert gated_colour_source(_gated_land(
        "Plaza of Heroes", "{T}: Add one mana of any color among legendary "
                           "permanents you control."))
    assert not gated_colour_source(_gated_land(
        "Exotic Orchard", "{T}: Add one mana of any color that a land an "
                          "opponent controls could produce."))


def test_the_floor_and_the_headline_are_both_reported():
    """A FIGURE AND ITS FLOOR, because the headline counts gated lands at full
    value and flatters every deck running them.

    A change that RAISED real coloured sources by 2/2/3 read as a DROP of two to
    three points on `lands_only`, because it had cut four gated lands. Reporting
    only one of the two numbers would have made that change look wrong.
    """
    import json
    import pathlib as _pl

    import pytest

    path = (_pl.Path(__file__).resolve().parent.parent
            / "data/decks/zur-enchantress/mana_analysis.json")
    if not path.exists():
        pytest.skip("zur-enchantress mana_analysis.json not present")
    d = json.loads(path.read_text(encoding="utf-8"))
    p = d["on_curve_probability"]
    assert "lands_only" in p and "lands_only_ungated" in p
    assert "gated" in d["sources"] and "names" in d["sources"]["gated"]
    for c in ("W", "U", "B"):
        assert p["lands_only_ungated"][c] <= p["lands_only"][c], (
            f"{c}: the floor must not exceed the headline")


# ── the maths runs on the deck's FormatSpec ─────────────────────────────────

def _sixty_card_doc(tmp_path, monkeypatch, fmt="modern"):
    """A mono-green 60-card list: no commander, four-ofs, a format key."""
    import json
    decks = tmp_path / "decks"
    base = decks / "test-deck"
    base.mkdir(parents=True)
    monkeypatch.setattr("manamap.config.DECKS_DIR", decks)
    spell = {"type_line": "Creature — Elf", "oracle_text": "", "is_commander": False,
             "color_identity": ["G"], "mana_cost": "{G}", "cmc": 1.0, "quantity": 4}
    doc = {"deck": "test-deck", "decklist_sha256": "abc", "cards": [
        dict(spell, name="Llanowar Elves"),
        dict(spell, name="Elvish Mystic"),
        dict(spell, name="Steel Leaf Champion", mana_cost="{G}{G}{G}", cmc=3.0),
        _land("Forest", "({T}: Add {G}.)", quantity=20,
              type_line="Basic Land — Forest"),
        _land("Spire Garden", "This land enters tapped unless you have two or "
                              "more opponents. {T}: Add {R} or {G}.",
              quantity=4, type_line="Land"),
    ]}
    if fmt:
        doc["format"] = fmt
    (base / "cards.json").write_text(json.dumps(doc))
    return base


def test_a_sixty_card_deck_is_measured_as_sixty_cards(tmp_path, monkeypatch):
    """Identity from the deck's own cards, the library size in the maths and
    the assumptions, the format named, and the goldfish declined by name."""
    from manamap.pilot import common
    from manamap.pilot.manabase import sources_needed
    from manamap.pilot.mana_analysis import analyze

    _sixty_card_doc(tmp_path, monkeypatch)
    common.clear_memo()
    result = analyze("test-deck")

    assert result["format"] == "modern"
    assert any("60-card library" in a for a in result["assumptions"])
    assert not any("99-card" in a for a in result["assumptions"])
    # Mono-green by its own cards, never WUBRG: Spire Garden's red is not a
    # source this deck can use, so it is not counted.
    assert result["sources"]["lands"] == {"W": 0, "U": 0, "B": 0, "R": 0, "G": 24}
    assert [r["produces"] for r in result["lands"]["list"]
            if r["name"] == "Spire Garden"] == [["G"]]
    # The Karsten target is the 60-card one, through the real function.
    assert result["source_targets"]["G"] == sources_needed(
        result["pips"]["G"]["effective_pips"], 3, deck_size=60)
    assert result["source_targets"]["G"] < sources_needed(
        result["pips"]["G"]["effective_pips"], 3)
    # In a 1v1 format the Battlebond land enters tapped every time.
    assert result["lands"]["enters_tapped"] == 4
    assert result["lands"]["enters_tapped_always"] == 4
    # The goldfish blocks stay empty maps and the reason is written down.
    assert result["goldfish"] == {"land_drop_hit_rate_by_turn": {},
                                  "mean_available_mana_by_turn": {}}
    assert "the goldfish is Commander-only; not run for Modern" in result["notes"]


def test_a_commander_deck_carries_no_format_key_and_reads_the_table(tmp_path, monkeypatch):
    """The byte-identity contract for the fourteen tracked files, in miniature:
    absent `format` is Commander, no `format` key is written back, the library
    is 99, and the same Battlebond land is an untapped dual."""
    from manamap.pilot import common
    from manamap.pilot.mana_analysis import analyze

    _deck(tmp_path, monkeypatch, [
        {"name": "Cmd", "type_line": "Legendary Creature", "oracle_text": "",
         "quantity": 1, "is_commander": True,
         "color_identity": ["G"], "mana_cost": "{1}{G}", "cmc": 2.0},
        _land("Forest", "({T}: Add {G}.)", quantity=30,
              type_line="Basic Land — Forest"),
        _land("Spire Garden", "This land enters tapped unless you have two or "
                              "more opponents. {T}: Add {R} or {G}.",
              type_line="Land"),
    ])
    common.clear_memo()
    result = analyze("test-deck")

    assert "format" not in result
    assert any("99-card library" in a for a in result["assumptions"])
    assert result["lands"]["enters_tapped"] == 1
    assert result["lands"]["enters_tapped_always"] == 0
    assert not any("Commander-only" in n for n in result["notes"])
