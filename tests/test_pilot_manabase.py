"""Tests for the mana base builder (pilot/manabase.py)."""


from manamap.pilot.manabase import (
    build,
    cards_seen,
    count_pips,
    count_sources,
    effective_pips,
    enters_tapped,
    hypergeometric_at_least,
    land_colors,
    pip_requirements,
    select_lands,
    source_targets,
    sources_needed,
)


import pytest

from conftest import assert_corpus_count, requires_data


def _spell(name, mana_cost, cmc, type_line="Instant"):
    return {"name": name, "mana_cost": mana_cost, "cmc": cmc, "type_line": type_line}


def _land(name, text, type_line="Land", ci=""):
    return {"name": name, "oracle_text": text, "type_line": type_line, "color_identity": ci}


def _basic(colour, name):
    return _land(name, f"{{T}}: Add {{{colour}}}.", f"Basic Land — {name}", colour)


# ── hypergeometric core ──


def test_cards_seen_on_the_play():
    assert cards_seen(1) == 7
    assert cards_seen(3) == 9


def test_cards_seen_on_the_draw():
    assert cards_seen(1, on_the_play=False) == 8


def test_hypergeometric_certain_when_nothing_wanted():
    assert hypergeometric_at_least(0, 7, 0) == 1.0


def test_hypergeometric_impossible_when_too_few_sources():
    assert hypergeometric_at_least(1, 7, 2) == 0.0


def test_hypergeometric_increases_with_sources():
    a = hypergeometric_at_least(20, 9, 1)
    b = hypergeometric_at_least(30, 9, 1)
    assert b > a


def test_sources_needed_grows_with_pips():
    assert sources_needed(2, 3) > sources_needed(1, 3)


def test_sources_needed_shrinks_with_time():
    assert sources_needed(1, 5) < sources_needed(1, 3)


def test_sources_needed_zero_pips():
    assert sources_needed(0, 3) == 0


# ── pip counting ──


def test_count_pips_single_colour():
    assert count_pips("{3}{R}")["R"] == 1.0


def test_count_pips_double_pip_is_not_two_singles():
    """{G}{G} must weigh more than one {G} — v1 counted them flat."""
    assert count_pips("{G}{G}")["G"] == 2.0


def test_count_pips_hybrid_splits_evenly():
    pips = count_pips("{W/U}")
    assert pips["W"] == 0.5
    assert pips["U"] == 0.5


def test_count_pips_generic_only():
    assert all(v == 0 for v in count_pips("{4}").values())


def test_count_pips_empty():
    assert all(v == 0 for v in count_pips("").values())


# ── requirements ──


def test_pip_requirements_ignores_lands():
    cards = [_spell("Mountain", "", 0, "Basic Land — Mountain"), _spell("Bolt", "{R}", 1)]
    reqs = pip_requirements(cards)
    assert reqs["R"]["cards"] == 1


def test_pip_requirements_tracks_heaviest_and_earliest():
    cards = [_spell("A", "{G}", 1), _spell("B", "{2}{G}{G}", 4)]
    reqs = pip_requirements(cards)
    assert reqs["G"]["max_pips"] == 2
    assert reqs["G"]["earliest_turn"] == 1


def test_pip_requirements_drops_unused_colours():
    assert set(pip_requirements([_spell("A", "{R}", 1)])) == {"R"}


def test_source_targets_respects_the_planning_horizon():
    """A turn-1 single pip must not demand a turn-1-probability source count."""
    early = source_targets({"R": {"max_pips": 1, "effective_pips": 1, "earliest_turn": 1,
                                  "cards": 1, "total_pips": 1.0}})
    at_three = sources_needed(1, 3)
    assert early["R"] == at_three


# ── effective pips: one bomb must not distort the base ──


def test_effective_pips_ignores_a_lone_outlier():
    """A single {B}{B}{B} in a deck of single pips would demand 48 sources."""
    weights = [1] * 20 + [3]
    assert effective_pips(weights) == 1


def test_effective_pips_respects_a_real_quorum():
    weights = [2] * 10 + [1] * 10
    assert effective_pips(weights) == 2


def test_effective_pips_empty():
    assert effective_pips([]) == 0


def test_requirements_report_both_effective_and_max():
    cards = [_spell("A", "{B}", 1)] * 10 + [_spell("B", "{B}{B}{B}", 3)]
    reqs = pip_requirements(cards)
    assert reqs["B"]["max_pips"] == 3
    assert reqs["B"]["effective_pips"] == 1


# ── land colour detection ──


def test_land_colors_from_basic_subtype():
    assert land_colors(_land("Temple Garden", "", "Land — Forest Plains")) == {"G", "W"}


def test_land_colors_from_add_symbol():
    assert land_colors(_land("Bad River", "{T}: Add {U}.")) == {"U"}


def test_land_colors_any_color():
    assert land_colors(_land("City of Brass", "{T}: Add one mana of any color.")) == set("WUBRG")


def test_restricted_any_color_is_not_a_five_colour_source():
    """Haven of the Spirit Dragon taps for {C} in a deck with no Dragons.

    A greedy selector reaches for these precisely because they look like they
    cover everything, which is how a Vampire deck ended up running two
    Dragon-restricted lands.
    """
    haven = _land(
        "Haven of the Spirit Dragon",
        "{T}: Add {C}. {T}: Add one mana of any color. Spend this mana only to "
        "cast a Dragon creature spell.")
    assert land_colors(haven) == set()


def test_restricted_source_does_not_fall_back_to_color_identity():
    """The fallback would smuggle the restriction back in through the side door."""
    card = _land("Restricted Thing",
                 "{T}: Add one mana of any color. Spend this mana only to cast a Dragon.",
                 ci="W")
    assert land_colors(card) == set()


def test_tribal_restriction_is_counted_conservatively():
    """Cavern of Souls is nearly free in a tribal deck, but understating a
    source is recoverable and overstating one is not."""
    cavern = _land(
        "Cavern of Souls",
        "{T}: Add {C}. {T}: Add one mana of any color. Spend this mana only to "
        "cast a creature spell of the chosen type.")
    assert land_colors(cavern) == set()


def test_unrestricted_any_color_still_counts_fully():
    grotto = _land("Hidden Grotto", "{T}: Add {C}. {1}, {T}: Add one mana of any color.")
    assert land_colors(grotto) == set("WUBRG")


def test_enters_tapped_detection():
    assert enters_tapped(_land("Guildgate", "This land enters tapped."))
    assert not enters_tapped(_land("Plains", "{T}: Add {W}."))


# ── selection ──


def test_select_lands_prefers_lands_that_close_a_real_gap():
    """A five-colour land in a two-colour deck is worth its two colours, no more."""
    pool = [
        _land("City of Brass", "{T}: Add one mana of any color."),
        _land("Temple Garden", "", "Land — Forest Plains"),
    ]
    chosen, _, _ = select_lands(pool, {"G": 1, "W": 1}, slots=1)
    # Both cover both needed colours; the tie breaks deterministically by name
    assert len(chosen) == 1


def test_select_lands_skips_lands_that_help_nothing():
    pool = [_land("Island", "{T}: Add {U}.", "Basic Land — Island", "U")]
    chosen, remaining, _ = select_lands(pool, {"R": 2}, slots=5)
    assert chosen == []
    assert remaining == {"R": 2}


def test_select_lands_respects_the_tapped_budget():
    pool = [_land(f"Gate{i}", "This land enters tapped. {T}: Add {R}.") for i in range(10)]
    chosen, _, tapped = select_lands(pool, {"R": 10}, slots=10, tapped_budget=2)
    assert tapped <= 2
    assert len(chosen) <= 2


def test_select_lands_is_deterministic():
    pool = [_land("B", "{T}: Add {R}."), _land("A", "{T}: Add {R}.")]
    first, _, _ = select_lands(pool, {"R": 1}, slots=1)
    second, _, _ = select_lands(list(reversed(pool)), {"R": 1}, slots=1)
    assert [c["name"] for c in first] == [c["name"] for c in second]


# ── end to end ──


def test_build_fills_every_slot():
    spells = [_spell(f"S{i}", "{R}", 1) for i in range(30)]
    lands, _ = build(spells, [], 36, {"R": _basic("R", "Mountain")})
    assert len(lands) == 36


def test_build_mono_colour_meets_its_target():
    spells = [_spell(f"S{i}", "{1}{R}{R}", 3) for i in range(20)]
    lands, diag = build(spells, [], 36, {"R": _basic("R", "Mountain")})
    assert diag["shortfalls"] == {}
    assert diag["on_curve_probability"]["R"] >= 0.90


def test_build_reports_a_shortfall_rather_than_hiding_it():
    """Not enough slots for the requirement — say so, don't silently succeed."""
    spells = [_spell(f"S{i}", "{G}{G}{W}{W}", 4) for i in range(20)]
    _, diag = build(spells, [], 10, {"G": _basic("G", "Forest"), "W": _basic("W", "Plains")})
    assert diag["shortfalls"]


def test_build_splits_basics_between_colours():
    spells = [_spell("A", "{G}", 1), _spell("B", "{W}", 1)]
    lands, _ = build(spells, [], 20, {"G": _basic("G", "Forest"), "W": _basic("W", "Plains")})
    names = {land["name"] for land in lands}
    assert names == {"Forest", "Plains"}


def test_build_diagnostics_state_their_method():
    spells = [_spell("A", "{R}", 1)]
    _, diag = build(spells, [], 20, {"R": _basic("R", "Mountain")})
    assert "hypergeometric" in diag["method"]


def test_build_is_deterministic():
    spells = [_spell(f"S{i}", "{R}", 1) for i in range(10)]
    basics = {"R": _basic("R", "Mountain")}
    a, da = build(spells, [], 30, basics)
    b, db = build(spells, [], 30, basics)
    assert [c["name"] for c in a] == [c["name"] for c in b]
    assert da == db


def test_count_sources_counts_each_colour_a_land_makes():
    lands = [_land("Temple Garden", "", "Land — Forest Plains")]
    assert count_sources(lands, {"G", "W"}) == {"G": 1, "W": 1}


# ── fetchlands: colours the DECK supplies, not the card ──


_FOOTHILLS = _land(
    "Wooded Foothills",
    "{T}, Pay 1 life, Sacrifice this land: Search your library for a Mountain "
    "or Forest card, put it onto the battlefield, then shuffle.")
_PANORAMA = _land(
    "Bant Panorama",
    "{T}: Add {C}. {1}, {T}, Sacrifice this land: Search your library for a "
    "basic Forest, Plains, or Island card, put it onto the battlefield tapped, "
    "then shuffle.")
_CRYPT = _land("Blood Crypt", "", "Land — Swamp Mountain")
_POOL = _land("Breeding Pool", "", "Land — Forest Island")


def test_a_fetchland_with_no_pool_produces_nothing():
    """THE BYTE-IDENTICAL GUARANTEE. `goldfish` calls this with a pool now, but
    anything that cannot supply one must get exactly the old answer."""
    assert land_colors(_FOOTHILLS) == set()


def test_a_fetchland_produces_what_it_can_actually_find():
    """Foothills reaches Blood Crypt on the Mountain type, so it is a black
    source in a deck holding one — the claim `mana-fit` could not make."""
    assert land_colors(_FOOTHILLS, pool=[_CRYPT]) == {"B", "R"}
    assert land_colors(_FOOTHILLS, pool=[_CRYPT, _POOL]) == {"B", "R", "G", "U"}


def test_a_fetchland_is_blind_to_lands_the_deck_does_not_hold():
    """The control the deck-blind version could not have: same card, empty deck."""
    assert land_colors(_FOOTHILLS, pool=[]) == set()
    assert land_colors(_FOOTHILLS, pool=[_land("Island", "", "Basic Land — Island")]) == set()


def test_a_basic_of_type_fetch_cannot_find_a_dual():
    """RE-INTRODUCING THE BUG THIS DISTINCTION EXISTS FOR. Bant Panorama and
    Wooded Foothills read almost identically — `a basic Forest, Plains, or
    Island card` against `a Mountain or Forest card`. Twenty corpus lands are
    the Panorama shape. Dropping the word `basic` makes the Panorama a
    five-colour source off duals it can never legally fetch."""
    forest = _land("Forest", "", "Basic Land — Forest")
    assert land_colors(_PANORAMA, pool=[_POOL]) == set(), "found a nonbasic dual"
    assert land_colors(_PANORAMA, pool=[forest]) == {"G"}
    # …while the true fetch DOES reach the dual, on the same pool.
    assert land_colors(_FOOTHILLS, pool=[_POOL]) == {"G", "U"}


_CAVE_TEXT = ("{T}: Add {C}. {3}, {T}, Sacrifice this land: Search your library "
              "for a land card, put it onto the battlefield tapped, then shuffle.")


def test_a_fetch_cannot_fetch_itself():
    """DEFENSIVE, and the assertion has to drive `fetch_targets` to see it.

    Going through `land_colors` proves nothing here: a self-fetch would be
    priced with a bare `land_colors`, which for a fetch is the empty set, so the
    union is unchanged either way and the test passes with the guard removed.
    No printed card is both a fetch and a legal target for itself — this holds
    the line for one that is.
    """
    from manamap.pilot.manabase import fetch_targets
    self_typed = _land(
        "Selffinder",
        "{T}, Sacrifice this land: Search your library for a Mountain card, "
        "put it onto the battlefield, then shuffle.",
        "Land — Mountain")
    assert fetch_targets(self_typed, [self_typed]) == []
    assert [c["name"] for c in fetch_targets(self_typed, [self_typed, _CRYPT])] \
        == ["Blood Crypt"]


def test_fetch_resolution_terminates_on_mutually_fetching_lands():
    """THE REASON TARGETS ARE PRICED WITH A BARE `land_colors`.

    Colours cannot show this — union is idempotent, so one hop and two hops
    agree on every real board. The failure mode is not a wrong colour, it is no
    answer at all: two `a land card` fetches each find the other and recurse
    until the stack ends. Urza's Cave is the printed one; a second is enough to
    close the loop.
    """
    cave = _land("Urza's Cave", _CAVE_TEXT)
    twin = _land("Urza's Other Cave", _CAVE_TEXT)
    # THE CARD IS IN ITS OWN POOL, which is how every caller passes it —
    # `mana_analysis` hands over the deck's whole land list. Leave it out and
    # the loop cannot close: cave finds twin, twin self-excludes, done.
    assert land_colors(cave, pool=[cave, twin, _CRYPT]) == {"B", "R"}
    assert land_colors(cave, pool=[cave, _FOOTHILLS]) == set()


def test_a_pool_does_not_move_a_land_that_does_not_fetch():
    """The control: `pool` must be inert for every land that is not a fetch."""
    for card in (_CRYPT, _POOL,
                 _land("City of Brass", "{T}: Add one mana of any color.")):
        assert land_colors(card) == land_colors(card, pool=[_CRYPT, _POOL])


def test_searches_that_are_not_at_will_battlefield_fetches_are_excluded():
    """Each of these fails the gate for a DIFFERENT reason, and each was read
    card by card in the corpus sweep."""
    from manamap.pilot.manabase import fetch_profile
    hand = _land("Thaumatic Compass",
                 "{3}, {T}: Search your library for a basic land card, reveal "
                 "it, put it into your hand, then shuffle.")
    death = _land("Flagstones of Trokair",
                  "{T}: Add {W}. When Flagstones of Trokair is put into a "
                  "graveyard from the battlefield, you may search your library "
                  "for a Plains card, put it onto the battlefield tapped.")
    cycle = _land("Ash Barrens",
                  "{T}: Add {C}. Basic landcycling {1} ({1}, Discard this card: "
                  "Search your library for a basic land card, reveal it, put it "
                  "into your hand, then shuffle.)")
    assert fetch_profile(hand) is None, "into your HAND is not a source"
    assert fetch_profile(death) is None, "a death trigger is not at-will"
    assert fetch_profile(cycle) is None, "landcycling is a cost paid from hand"
    # A search for a NON-LAND noun is not a fetch however it is worded.
    dragon = _land("Maelstrom of the Spirit Dragon",
                   "{T}: Add {C}. {4}, {T}, Sacrifice this land: Search your "
                   "library for a Dragon card, put it onto the battlefield.")
    assert fetch_profile(dragon) is None, "a Dragon is not a land"
    assert land_colors(death, pool=[_CRYPT]) == {"W"}, "keeps its own {W}, gains nothing"


@pytest.mark.regression
@requires_data
def test_no_corpus_fetch_produces_a_colour_without_a_pool():
    """THE BYTE-IDENTICAL GUARANTEE, over the real corpus.

    `land_colors(card) == land_colors(card, pool=None)` would be the obvious
    assertion and it is worthless — both arguments take the same branch, so it
    holds however the fetch layer is wired. This asserts the property that
    branch exists to protect instead: a fetch handed no deck produces NOTHING,
    which is what keeps `goldfish` reproducible for every caller that has no
    pool to give. A default pool, or a fetch layer that ran unconditionally,
    fails here.

    Measured at the time of the change: 1266 corpus lands, 16 true fetches and
    20 basic-of-type, all of them empty without a pool.
    """
    import pytest
    from manamap.pilot.manabase import fetch_profile
    try:
        from manamap.pilot import card_pool
        pool = card_pool.load_pool()
        oracle = card_pool.corpus_oracle()
    except Exception:  # pragma: no cover - corpus absent
        pytest.skip("corpus not built")
    lands = fetches = 0
    for name, info in pool.items():
        if "Land" not in (info.get("type_line") or ""):
            continue
        card = dict(info, name=name, oracle_text=oracle.get(name, ""))
        lands += 1
        if fetch_profile(card) is None:
            continue
        fetches += 1
        # Its OWN text may still make mana (the Panoramas tap for {C}); what it
        # may never do is claim a colour only a target could supply.
        assert land_colors(card) <= land_colors(dict(card, oracle_text=""))\
            | {c for c in "WUBRG" if "{%s}" % c in (card["oracle_text"] or "")}, name
    assert lands >= 1000, f"only {lands} lands swept"
    assert fetches >= 30, f"only {fetches} fetches found"


# ── a coloured mode gated on controlling a basic land ──
#
# Gleaming Bastion and its four cycle-mates read "{T}: Add {C}. {T}: Add {W} or
# {U}. Activate only if this land entered this turn or if you control a basic
# land." In a deck with no basics the coloured mode is dead from the turn after
# it enters, so counting it as an untapped W/U dual overstates the base by a
# source in each colour. Measured on sharknado, which runs zero basics: W read
# 27 against a true 26 and U read 34 against 33.


_BASTION = _land(
    "Gleaming Bastion",
    "{T}: Add {C}.\n{T}: Add {W} or {U}. Activate only if this land entered "
    "this turn or if you control a basic land.",
)
#: The OTHER half of the corpus match, and the reason the gate is scoped to the
#: sentence. Its coloured tap is unconditional; only the tapped-ness is gated.
_AGNA = _land(
    "Agna Qel'a",
    "This land enters tapped unless you control a basic land.\n{T}: Add {U}.\n"
    "{2}{U}, {T}: Draw a card, then discard a card.",
)


def test_basic_gated_colours_catches_the_gated_mode_only():
    from manamap.pilot.manabase import basic_gated_colours
    assert basic_gated_colours(_BASTION) == {"W", "U"}
    # Gated tapped-ness is not gated colour. A whole-text match would strip
    # blue off Agna Qel'a and report a mono-blue deck's land as making nothing.
    assert basic_gated_colours(_AGNA) == set()
    assert basic_gated_colours(_basic("U", "Island")) == set()


def test_land_colors_is_unchanged_without_a_pool():
    """No deck in hand, no answer to a question about the deck — byte-identical.

    This is what keeps `gated_colour_source`, the land selector and a fetch
    target priced one level deep reproducible.
    """
    assert land_colors(_BASTION) == {"W", "U"}
    assert land_colors(_AGNA) == {"U"}


def test_land_colors_drops_the_gated_mode_in_a_deck_with_no_basics():
    nonbasic = [_BASTION, _land("Command Tower", "{T}: Add one mana of any color.")]
    assert land_colors(_BASTION, pool=nonbasic) == set()
    # One basic anywhere in the deck switches the mode back on.
    with_basic = nonbasic + [_basic("U", "Island")]
    assert land_colors(_BASTION, pool=with_basic) == {"W", "U"}
    # A basic of ANY type counts — the gate says "a basic land", not a type.
    with_forest = nonbasic + [_basic("G", "Forest")]
    assert land_colors(_BASTION, pool=with_forest) == {"W", "U"}


def test_agna_qela_keeps_its_colour_in_a_deck_with_no_basics():
    """The enters-tapped-unless half of the corpus match keeps its colour.

    What saves Agna is the `activate only if` ANCHOR, not the sentence window —
    its text says "enters tapped unless you control a basic land" and never
    "activate only if". Re-introducing a whole-text window does NOT fail this
    test, which is why the case below exists as well.
    """
    nonbasic = [_AGNA, _land("Reliquary Tower", "{T}: Add {C}.")]
    assert land_colors(_AGNA, pool=nonbasic) == {"U"}


def test_a_gate_on_a_DIFFERENT_ability_does_not_touch_the_mana():
    """The sentence window, tested on the thing it exists for.

    A land whose coloured tap is unconditional and whose SEPARATE activated
    ability is basic-gated must keep its colour. Matching "activate only if …
    control a basic land" against the whole oracle text strips it — and no
    corpus card has this shape today, so nothing else in this file would
    notice the window being removed.
    """
    from manamap.pilot.manabase import basic_gated_colours
    split = _land(
        "Testing Grounds",
        "{T}: Add {U}.\n{2}, {T}: Draw a card. Activate only if you control "
        "a basic land.",
    )
    assert basic_gated_colours(split) == set()
    assert land_colors(split, pool=[split]) == {"U"}


def test_land_classes_stops_calling_it_an_untapped_dual_without_basics():
    from manamap.pilot.mana_analysis import land_classes
    assert "untapped-dual" in land_classes(_BASTION)
    nonbasic = [_BASTION, _land("Command Tower", "{T}: Add one mana of any color.")]
    assert "untapped-dual" not in land_classes(_BASTION, pool=nonbasic)
    assert "untapped-dual" in land_classes(_BASTION, pool=nonbasic + [_basic("U", "Island")])


@pytest.mark.regression
@requires_data
def test_the_basic_gate_fires_on_exactly_the_cycle_across_the_corpus():
    """The sweep, asserted. Ten corpus lands mention controlling a basic land
    and they split five/five; a change that moves either count is a change to
    what the gate means and must be read card by card before it lands."""
    import pytest
    from manamap.pilot.manabase import basic_gated_colours
    try:
        from manamap.pilot import card_pool
        pool = card_pool.load_pool()
        oracle = card_pool.corpus_oracle()
    except Exception:  # pragma: no cover - corpus absent
        pytest.skip("corpus not built")
    lands = mentions = gated = 0
    gated_names = []
    for name, info in pool.items():
        if "Land" not in (info.get("type_line") or ""):
            continue
        card = dict(info, name=name, oracle_text=oracle.get(name, ""))
        lands += 1
        if "control a basic land" not in (card["oracle_text"] or "").lower():
            continue
        mentions += 1
        if basic_gated_colours(card):
            gated += 1
            gated_names.append(name)
    assert lands >= 1000, f"only {lands} lands swept"
    assert_corpus_count(mentions, 10, "lands that mention controlling a basic land")
    # NAMED, and a SUBSET: these five are the rule (each is gated on a basic), and a
    # new set may add a sixth without anything being wrong.
    assert {"Dark Fortress", "Gathering Place", "Gleaming Bastion",
            "Hidden Lair", "Training Compound"} <= set(gated_names), gated_names


# ── the library size is the format's, not a constant ──


def _p_at_least_independent(successes, draws, wanted, deck_size):
    """P(X >= wanted), hypergeometric, written WITHOUT the production formula.

    Production takes `1 - P(misses)` over `math.comb`; this sums the pmf of the
    successes directly, over factorials, so the two agree only if both are the
    hypergeometric and not because one copied the other.
    """
    from math import factorial as f

    def choose(n, k):
        return 0 if k < 0 or k > n else f(n) // (f(k) * f(n - k))

    total = choose(deck_size, draws)
    return sum(choose(successes, i) * choose(deck_size - successes, draws - i)
               for i in range(wanted, min(successes, draws) + 1)) / total


def test_hypergeometric_takes_the_library_size_it_is_given():
    """`deck_size=60` is a constructed library; the default stays 99."""
    from manamap.pilot.manabase import DECK_SIZE_AFTER_COMMANDER

    assert DECK_SIZE_AFTER_COMMANDER == 99
    checked = 0
    for successes, draws, wanted in ((13, 9, 1), (22, 9, 2), (24, 8, 2), (16, 7, 1)):
        ours = hypergeometric_at_least(successes, draws, wanted, 60)
        assert ours == pytest.approx(_p_at_least_independent(successes, draws, wanted, 60))
        # A smaller library with the same sources is the better draw.
        assert ours > hypergeometric_at_least(successes, draws, wanted)
        checked += 1
    assert checked == 4


def test_sources_needed_in_a_sixty_card_library():
    """THE 60-CARD FIGURE, DRIVEN THROUGH THE REAL FUNCTION AND VERIFIED BY HAND.

    One pip by turn 3 on the play is 9 cards seen. In 60 cards, twelve sources
    give P(at least one) = 1 - C(48,9)/C(60,9) = 0.8866 and thirteen give
    1 - C(47,9)/C(60,9) = 0.9078, so the first count at or over 90% is 13.
    (Karsten's published table says 12 for this cell; it models mulligans and
    a coin-flip on the draw, which this arithmetic deliberately does not —
    the assumptions string says so — so his figure is NOT what is pinned.)
    The same call without `deck_size` is the Commander answer, 22.
    """
    assert sources_needed(1, 3, deck_size=60) == 13
    assert hypergeometric_at_least(12, 9, 1, 60) < 0.9 < hypergeometric_at_least(13, 9, 1, 60)
    assert sources_needed(1, 3) == 22
    # Every cell is the first k whose independently computed probability
    # clears the target, in both libraries.
    checked = 0
    for pips, turn in ((1, 3), (2, 3), (2, 4), (1, 5)):
        for size in (60, 99):
            k = sources_needed(pips, turn, deck_size=size)
            draws = cards_seen(turn)
            assert _p_at_least_independent(k, draws, pips, size) >= 0.9
            assert _p_at_least_independent(k - 1, draws, pips, size) < 0.9
            checked += 1
    assert checked == 8


def test_targets_and_achieved_probability_carry_the_library_size():
    from manamap.pilot.manabase import achieved_probability

    reqs = pip_requirements([_spell("A", "{G}", 1)] * 10 + [_spell("B", "{G}{G}", 3)] * 3)
    sixty, commander = source_targets(reqs, deck_size=60), source_targets(reqs)
    assert sixty["G"] == sources_needed(reqs["G"]["effective_pips"], 3, deck_size=60)
    assert sixty["G"] < commander["G"], "a smaller library wants fewer sources"
    # Hitting the 60-card target reads at or over 90% ONLY against 60 cards.
    sources = {"G": sixty["G"]}
    assert achieved_probability(reqs, sources, deck_size=60)["G"] >= 0.9
    assert achieved_probability(reqs, sources)["G"] < 0.9


def test_build_states_the_library_it_was_sized_against():
    spells = [_spell(f"s{i}", "{R}", 2) for i in range(20)]
    _, diag = build(spells, [], 24, {"R": _basic("R", "Mountain")}, deck_size=60)
    assert "over 60 cards" in diag["method"]
    _, default = build(spells, [], 36, {"R": _basic("R", "Mountain")})
    assert "over 99 cards" in default["method"]


# ── a "two or more opponents" land is a tapland in exactly one format ──


def test_two_or_more_opponents_reads_by_the_number_of_opponents():
    """The Battlebond cycle: an untapped dual at a Commander table, a tapland
    in a 1v1 match, because one opponent is not two. The predicate's default
    is the Commander reading, so every tracked figure is unchanged."""
    from manamap.pilot.manabase import enters_tapped_unconditionally

    spire = _land("Spire Garden", "This land enters tapped unless you have two "
                                  "or more opponents. {T}: Add {R} or {G}.")
    assert not enters_tapped_unconditionally(spire)
    assert not enters_tapped_unconditionally(spire, multiplayer=True)
    assert enters_tapped_unconditionally(spire, multiplayer=False)
    # Lands whose condition is NOT about opponents read the same in both.
    guildgate = _land("Guildgate", "This land enters tapped. {T}: Add {R} or {G}.")
    check = _land("Clifftop Retreat", "This land enters tapped unless you control "
                                      "a Mountain or a Plains. {T}: Add {R} or {W}.")
    shock = _land("Blood Crypt", "As this land enters, you may pay 2 life. If you "
                                 "don't, it enters tapped. {T}: Add {B} or {R}.")
    for multiplayer in (True, False):
        assert enters_tapped_unconditionally(guildgate, multiplayer=multiplayer)
        assert not enters_tapped_unconditionally(check, multiplayer=multiplayer)
        assert not enters_tapped_unconditionally(shock, multiplayer=multiplayer)
