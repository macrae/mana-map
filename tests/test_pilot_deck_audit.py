"""deck-audit: the cited axis table and the engine-activation read.

The load-bearing test in this file is `test_every_axis_quote_is_verbatim`. The
whole premise of the module is that an agent can cite a target instead of
inventing one, and a quote that has drifted out of `strategy.md` is a citation
the validator will reject at the far end of a spawn. Failing here is cheap;
failing there costs an agent round.
"""


import pytest

from manamap.config import (
    DECK_ARCHETYPE_BUDGETS,
    DECK_ARCHETYPE_BUDGET_CITATION,
    DECK_AXIS_NOT_MEASURED,
    DECK_AXIS_TARGETS,
    DECK_AXIS_TARGETS_BY_FORMAT,
    DECK_AXIS_TARGETS_CONSTRUCTED,
    ENGINE_REDUNDANCY_CITATION,
)
from manamap.pilot import deck_audit
from manamap.pilot.common import load_strategy_db
from manamap.pilot.manabase import DECK_SIZE_AFTER_COMMANDER, hypergeometric_at_least
from manamap.pilot.validate_stack import _normalize_ws

from conftest import requires_deck, requires_roles, requires_strategy


#: THE PRODUCTION NORMALIZER, imported rather than restated. The local copy
#: claimed to be "the same whitespace normalization validate_citations uses" and
#: was not: production ALSO strips `strategy.md`'s 43 inline `(strategy:…)`
#: cross-references, added precisely because a quotable sentence containing one
#: was otherwise impossible to write. So the two citation tests below were
#: STRICTER than the validator they mirror, and would fire on a quote the
#: validator accepts — a validator firing on correct data, inside a test.
_ws = _normalize_ws


def _card(name, oracle="", type_line="Creature — Human", quantity=1, **kw):
    return {"name": name, "oracle_text": oracle, "type_line": type_line,
            "quantity": quantity, **kw}


# ── The citation contract ────────────────────────────────────────────────

@pytest.mark.regression
@requires_strategy
def test_every_axis_quote_is_verbatim():
    """Every table a format can be audited against, not only Commander's."""
    sections, _, _ = load_strategy_db()
    tables = {id(t): t for t in DECK_AXIS_TARGETS_BY_FORMAT.values()}
    checked = 0
    for table in tables.values():
        checked += 1
        for axis, spec in table.items():
            assert spec["source"] in sections, f"{axis} cites a section that does not exist"
            body = _ws(sections[spec["source"]]["text"])
            assert _ws(spec["quote"]) in body, (
                f"{axis}: quote is not verbatim text of {spec['source']} — "
                f"strategy.md drifted, or the quote was retyped"
            )
    assert checked >= 2, "the constructed table was not swept"


def test_not_measured_axes_are_absent_from_the_format_and_present_in_commanders():
    """An axis a format cannot cite is ABSENT with a reason, never zero — and
    the reason must be about a real Commander axis, not a name nothing measures."""
    checked = 0
    for key, absent in DECK_AXIS_NOT_MEASURED.items():
        table = DECK_AXIS_TARGETS_BY_FORMAT[key]
        for axis, why in absent.items():
            checked += 1
            assert axis not in table, f"{key}: {axis} is both measured and not measured"
            assert axis in DECK_AXIS_TARGETS, f"{key}: {axis} is not a Commander axis"
            assert why.strip(), f"{key}: {axis} carries no reason"
    assert checked >= 8


def test_the_by_format_table_covers_every_known_format():
    from manamap.pilot import formats
    for name, spec in formats.FORMATS.items():
        assert formats.format_key(spec) in DECK_AXIS_TARGETS_BY_FORMAT, name
    assert DECK_AXIS_TARGETS_BY_FORMAT[None] is DECK_AXIS_TARGETS
    assert DECK_AXIS_TARGETS_BY_FORMAT["commander"] is DECK_AXIS_TARGETS


@pytest.mark.regression
@requires_strategy
def test_archetype_and_engine_citations_are_verbatim():
    sections, _, _ = load_strategy_db()
    for citation in (DECK_ARCHETYPE_BUDGET_CITATION, ENGINE_REDUNDANCY_CITATION):
        body = _ws(sections[citation["rule"]]["text"])
        assert _ws(citation["quote"]) in body


def test_every_archetype_override_names_a_real_axis():
    for archetype, overrides in DECK_ARCHETYPE_BUDGETS.items():
        for axis in overrides:
            assert axis in DECK_AXIS_TARGETS, (
                f"{archetype} overrides '{axis}', which is not an axis — an "
                f"override on a name nothing measures is silently inert"
            )


def test_computed_odds_reproduce_the_cited_figures():
    """The engine block prices redundancy itself; the quote is corroboration.

    If these ever disagree the module is quoting a number it does not produce,
    which is exactly the failure the citation contract exists to prevent.
    """
    quoted = {5: 0.31, 7: 0.41, 10: 0.54}
    for copies, cited in quoted.items():
        computed = hypergeometric_at_least(copies, 7, 1, DECK_SIZE_AFTER_COMMANDER)
        assert abs(computed - cited) < 0.01, f"{copies} copies: {computed} vs {cited}"


# ── Verdicts ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value,low,high,expected", [
    (5, 8, None, "under"),
    (8, 8, None, "at"),
    (9, 8, None, "at"),
    (4, 1, 3, "over"),
    (2, 1, 3, "at"),
    (0, 1, 3, "under"),
    (4, None, None, "informational"),
])
def test_verdict(value, low, high, expected):
    assert deck_audit._verdict(value, low, high) == expected


# ── Counting ─────────────────────────────────────────────────────────────

def test_count_copies_counts_copies_not_entries():
    cards = [_card("Swamp", type_line="Basic Land — Swamp", quantity=11)]
    roles = {"Swamp": ["land:basic"]}
    copies, names = deck_audit._count_copies(cards, roles, ("land:basic",))
    assert copies == 11
    assert names == ["Swamp"]


def test_count_copies_counts_a_card_once_per_axis():
    """Two matching roles on one card is one card, not two.

    deck-facts' histogram sums role instances, which double-counts here: a card
    that is both draw:burst and draw:engine would read as two cards of draw.
    """
    cards = [_card("Two Jobs")]
    roles = {"Two Jobs": ["draw:burst", "draw:engine"]}
    copies, _ = deck_audit._count_copies(cards, roles, deck_audit.AXIS_ROLES["card-advantage"])
    assert copies == 1


# ── Interaction breadth ──────────────────────────────────────────────────

def test_catch_all_removal_answers_three_classes():
    """"Return target nonland permanent" names no type and answers three."""
    cards = [_card("Cyclonic Rift", "Return target nonland permanent you don't "
                                    "control to its owner's hand.",
                   type_line="Instant")]
    roles = {"Cyclonic Rift": ["removal:bounce"]}
    breadth = deck_audit._interaction_breadth(cards, roles)
    assert breadth["creature"] == ["Cyclonic Rift"]
    assert breadth["artifact"] == ["Cyclonic Rift"]
    assert breadth["enchantment"] == ["Cyclonic Rift"]
    assert breadth["land"] == [], "'nonland permanent' must not answer land"


def test_destroy_target_permanent_answers_land_too():
    cards = [_card("Beast Within", "Destroy target permanent. Its controller "
                                   "creates a 3/3 green Beast creature token.",
                   type_line="Instant")]
    roles = {"Beast Within": ["removal:spot"]}
    breadth = deck_audit._interaction_breadth(cards, roles)
    assert breadth["land"] == ["Beast Within"]


def test_a_search_clause_does_not_make_a_creature_exile_land_removal():
    """Winds of Abandon exiles CREATURES and ramps the opponents it hits.

    `(destroy|exile)[^.]{0,90}\\bland` put "land" within 90 characters of "exile"
    and credited the land class to a card that gives every opponent a basic land.
    The direction matters: it was scored as ANSWERING the players it accelerates.
    """
    cards = [_card("Winds of Abandon",
                   "Exile target creature you don't control. Overload {4}{W}{W} — "
                   "Exile all creatures you don't control. For each creature "
                   "exiled this way, its controller searches their library for a "
                   "basic land card, puts it onto the battlefield, then shuffles.",
                   type_line="Sorcery")]
    roles = {"Winds of Abandon": ["removal:spot"]}
    breadth = deck_audit._interaction_breadth(cards, roles)
    assert breadth["land"] == []
    assert breadth["creature"] == ["Winds of Abandon"]


def test_a_search_clause_after_the_kill_still_counts():
    """Ghost Quarter destroys a land and THEN offers the search — a true positive.

    The tempered pattern must discriminate on whether the search redirects the
    object, not on whether the word appears; excluding every card whose text says
    "search" would drop Ghost Quarter, Sowing Salt and Mwonvuli Acid-Moss.
    """
    cards = [_card("Ghost Quarter",
                   "{T}: Add {C}. {T}, Sacrifice this land: Destroy target land. "
                   "Its controller may search their library for a basic land card, "
                   "put it onto the battlefield, then shuffle.", type_line="Land")]
    roles = {"Ghost Quarter": ["removal:spot"]}
    assert deck_audit._interaction_breadth(cards, roles)["land"] == ["Ghost Quarter"]


def test_an_exclusion_clause_spares_lands_rather_than_answering_them():
    """"Destroy all other permanents except for lands" protects them."""
    cards = [_card("Scourglass",
                   "{T}, Sacrifice this artifact: Destroy all permanents except "
                   "for artifacts and lands.", type_line="Artifact")]
    roles = {"Scourglass": ["removal:sweeper"]}
    assert deck_audit._interaction_breadth(cards, roles)["land"] == []


def test_a_mana_value_floor_cannot_reach_a_land():
    """A land has no mana cost, so it is always mana value 0.

    Despark reads "exile target permanent", so the catch-all credited it with all
    five classes — but "mana value 4 or greater" excludes every land in Magic.
    """
    cards = [_card("Despark", "Exile target permanent with mana value 4 or greater.",
                   type_line="Instant")]
    roles = {"Despark": ["removal:spot"]}
    breadth = deck_audit._interaction_breadth(cards, roles)
    assert breadth["land"] == []
    assert breadth["creature"] == ["Despark"], "it still answers the nonland classes"


def test_cannot_be_regenerated_is_not_protection():
    """A clause that REMOVES protection must not read as granting it."""
    assert not deck_audit._AXIS_PROBES["protection"].search("It can't be regenerated.")


def test_toward_does_not_match_ward():
    assert not deck_audit._AXIS_PROBES["protection"].search(
        "Each {B} in the mana costs of permanents you control counts toward your "
        "devotion to black.")


def test_self_exile_is_not_graveyard_hate():
    """Necropotence exiles its own discards; delve, escape and flashback likewise."""
    cards = [_card("Necropotence", "Whenever you discard a card, exile that card "
                                   "from your graveyard.", type_line="Enchantment")]
    roles = {"Necropotence": ["stax"]}
    assert deck_audit._interaction_breadth(cards, roles)["graveyard"] == []


def test_x_sweeper_answers_creatures():
    """`-X/-X` is not `-\\d+/-\\d+`; Toxic Deluge read as answering nothing."""
    cards = [_card("Toxic Deluge", "All creatures get -X/-X until end of turn.",
                   type_line="Sorcery")]
    roles = {"Toxic Deluge": ["removal:sweeper"]}
    assert deck_audit._interaction_breadth(cards, roles)["creature"] == ["Toxic Deluge"]


def test_a_counterspell_is_not_counted_for_breadth():
    """The corpus warns a counter answers a permanent only on the way in.

    Under-counting breadth reports a gap that may not exist; over-counting hides
    one that does, so the conservative direction is the deliberate one.
    """
    cards = [_card("Counterspell", "Counter target spell.", type_line="Instant")]
    roles = {"Counterspell": ["counterspell"]}
    breadth = deck_audit._interaction_breadth(cards, roles)
    assert all(names == [] for names in breadth.values())


# ── Probes ───────────────────────────────────────────────────────────────

def test_probe_names_a_draw_engine_the_taxonomy_missed():
    """Yawgmoth draws a card per activation and is filed as removal:debuff."""
    cards = [
        _card("Yawgmoth, Thran Physician",
              "Pay 1 life, Sacrifice another creature: Put a -1/-1 counter on up "
              "to one target creature and draw a card."),
        _card("Skullclamp", "Whenever equipped creature dies, draw two cards.",
              type_line="Artifact — Equipment"),
    ]
    roles = {"Yawgmoth, Thran Physician": ["removal:debuff"],
             "Skullclamp": ["draw:engine"]}
    probed = deck_audit._probe_uncounted("card-advantage", cards, roles, ["Skullclamp"])
    assert probed == ["Yawgmoth, Thran Physician"], "counted cards must not repeat"


def test_ramp_probe_skips_lands():
    """A land that taps for mana is the mana base, not acceleration."""
    cards = [_card("Castle Locthwain", "{T}: Add {B}.",
                   type_line="Land"),
             _card("Sol Ring", "{T}: Add {C}{C}.", type_line="Artifact")]
    probed = deck_audit._probe_uncounted("ramp", cards, {}, [])
    assert probed == ["Sol Ring"]


def test_probe_is_silent_for_axes_without_one():
    assert deck_audit._probe_uncounted("power", [_card("X", "draw a card")], {}, []) == []


# ── Engine components ────────────────────────────────────────────────────

def test_component_size_ignores_cards_not_in_the_deck():
    """Redundancy is what the shuffler can find, not what the target file remembers."""
    comp = deck_audit._component(
        {"any_of": ["In Deck", "Ghost"]}, {"In Deck"}, {"In Deck": ["sac-outlet"]})
    assert comp["size"] == 1
    assert comp["cards"] == ["In Deck"]
    assert comp["not_in_deck"] == ["Ghost"]


def test_component_shared_role_needs_two_members():
    """One card's roles describe the card, not the group's job."""
    single = deck_audit._component({"any_of": ["A"]}, {"A"}, {"A": ["sac-outlet"]})
    assert single["shared_roles"] == []
    pair = deck_audit._component({"any_of": ["A", "B"]}, {"A", "B"},
                                 {"A": ["sac-outlet"], "B": ["sac-outlet"]})
    assert pair["shared_roles"] == ["sac-outlet"]


def test_component_falls_back_to_a_shared_axis():
    """Sol Ring is ramp:rock and Dark Ritual is ramp:ritual — one job, two names."""
    comp = deck_audit._component(
        {"any_of": ["Sol Ring", "Dark Ritual"]}, {"Sol Ring", "Dark Ritual"},
        {"Sol Ring": ["ramp:rock"], "Dark Ritual": ["ramp:ritual"]})
    assert comp["shared_roles"] == []
    assert comp["shared_axes"] == ["ramp"]


def test_component_odds_shrink_with_the_group():
    one = deck_audit._component({"any_of": ["A"]}, {"A"}, {})
    five = deck_audit._component({"any_of": list("ABCDE")}, set("ABCDE"), {})
    assert one["odds"]["opening_seven"] < five["odds"]["opening_seven"]
    assert one["odds"]["opening_seven"] == pytest.approx(0.071, abs=0.001)
    assert one["thin"] and not five["thin"]


def test_singleton_component_gets_no_role_route():
    """The bug this guards: a component holding only Blowfly Infestation returned
    Massacre Wurm and Dismember, because Blowfly is filed as removal:debuff."""
    pool = {"Massacre Wurm": {"color_identity": set("B"), "legal": True,
                              "edhrec_rank": 1, "game_changer": False,
                              "type_line": "Creature", "cmc": 6.0, "mana_cost": ""}}
    comp = deck_audit._component({"any_of": ["Blowfly Infestation"]},
                                 {"Blowfly Infestation"},
                                 {"Blowfly Infestation": ["removal:debuff"]})
    closers = deck_audit._closers(comp, [], {"Blowfly Infestation"}, set("B"), pool,
                                  {"Massacre Wurm": ["removal:debuff"]}, None)
    assert closers["by_role"] == []
    assert closers["role_signature"] is None
    assert "combo route" in closers["note"]


def test_closers_report_unavailable_without_a_pool():
    comp = deck_audit._component({"any_of": ["A", "B"]}, {"A", "B"},
                                 {"A": ["sac-outlet"], "B": ["sac-outlet"]})
    closers = deck_audit._closers(comp, [], {"A", "B"}, set("B"), None, {}, None)
    assert closers["available"] is False
    assert "pipeline run" in closers["reason"]


def test_closers_exclude_cards_already_in_the_deck():
    pool = {name: {"color_identity": set("B"), "legal": True, "edhrec_rank": i,
                   "game_changer": False, "type_line": "Creature", "cmc": 1.0,
                   "mana_cost": ""}
            for i, name in enumerate(("Already In", "Available"))}
    roles = {"A": ["sac-outlet"], "B": ["sac-outlet"],
             "Already In": ["sac-outlet"], "Available": ["sac-outlet"]}
    comp = deck_audit._component({"any_of": ["A", "B"]}, {"A", "B"}, roles)
    closers = deck_audit._closers(comp, [], {"A", "B", "Already In"}, set("B"),
                                  pool, roles, None)
    assert [c["name"] for c in closers["by_role"]] == ["Available"]


def test_closers_respect_colour_identity():
    pool = {"Off Colour": {"color_identity": set("G"), "legal": True,
                           "edhrec_rank": 1, "game_changer": False,
                           "type_line": "Creature", "cmc": 1.0, "mana_cost": ""}}
    roles = {"A": ["sac-outlet"], "B": ["sac-outlet"], "Off Colour": ["sac-outlet"]}
    comp = deck_audit._component({"any_of": ["A", "B"]}, {"A", "B"}, roles)
    closers = deck_audit._closers(comp, [], {"A", "B"}, set("B"), pool, roles, None)
    assert closers["by_role"] == []


# ── Archetype ────────────────────────────────────────────────────────────

def test_archetype_override_wins_over_the_frame():
    detected = deck_audit.detect_archetype("yawgmoth-swarm", override="aggro")
    assert detected == {"archetype": "aggro", "source": "--archetype"}


def test_unknown_archetype_yields_no_overrides():
    overrides, citation = deck_audit.archetype_overrides(None)
    assert overrides == {} and citation is None
    overrides, citation = deck_audit.archetype_overrides("tribal-goats")
    assert overrides == {} and citation is None


def test_known_archetype_carries_its_citation():
    overrides, citation = deck_audit.archetype_overrides("control")
    assert overrides["sweepers"] == (5, 7)
    assert citation["rule"] == "strategy:deckbuilding.archetype-selection"


# ── Integration ──────────────────────────────────────────────────────────

@pytest.mark.regression
@requires_deck
@requires_roles
def test_audit_is_deterministic():
    import json
    first = json.dumps(deck_audit.analyze("goblin-storm"), sort_keys=True)
    second = json.dumps(deck_audit.analyze("goblin-storm"), sort_keys=True)
    assert first == second


@pytest.mark.regression
@requires_deck
@requires_roles
def test_audit_emits_every_axis_with_a_source():
    audit = deck_audit.analyze("goblin-storm")
    names = [a["axis"] for a in audit["axes"]]
    assert len(names) == len(set(names)), "an axis emitted twice"
    for axis in audit["axes"]:
        assert axis["verdict"] in {"under", "at", "over", "informational"}
        if axis["target"] is not None:
            assert axis["target"]["source"].startswith("strategy:")
            assert axis["target"]["quote"]
        assert axis["measured"]["how"], f"{axis['axis']} does not say how it measured"


@pytest.mark.regression
@requires_deck
@requires_roles
def test_audit_reports_freshness_against_the_current_decklist():
    audit = deck_audit.analyze("goblin-storm")
    fresh = audit["freshness"]
    assert fresh["decklist_sha256"]
    assert "goldfish_metrics.json" in fresh["artifacts"]
    # Whatever the answer, it must be a real comparison rather than an assumption.
    for name, state in fresh["artifacts"].items():
        assert set(state) >= {"present"}, name


# ── Taplands: "enters tapped" is a superset (2026-08-03) ─────────────────

def test_a_shockland_does_not_always_enter_tapped():
    """"you may pay 2 life. If you don't, it enters tapped" is a CHOICE."""
    from manamap.pilot.manabase import enters_tapped, enters_tapped_unconditionally
    shock = {"oracle_text": "({T}: Add {W} or {B}.) As this land enters, you may "
                            "pay 2 life. If you don't, it enters tapped."}
    assert enters_tapped(shock)
    assert not enters_tapped_unconditionally(shock)


def test_unless_you_have_two_or_more_opponents_is_not_a_tapland():
    """In Commander that condition is ALWAYS true — it is an untapped dual.

    Three of these were being counted against edgar-vampires' tapland budget,
    and sisay was flagged OVER at seventeen with zero lands that always enter
    tapped.
    """
    from manamap.pilot.manabase import enters_tapped_unconditionally
    assert not enters_tapped_unconditionally(
        {"oracle_text": "This land enters tapped unless you have two or more "
                        "opponents. {T}: Add {B} or {R}."})


def test_an_unconditional_tapland_counts():
    from manamap.pilot.manabase import enters_tapped_unconditionally
    assert enters_tapped_unconditionally(
        {"oracle_text": "This land enters tapped. {T}: Add {R}, {W}, or {B}."})


def test_an_untapped_land_counts_as_neither():
    from manamap.pilot.manabase import enters_tapped, enters_tapped_unconditionally
    plain = {"oracle_text": "{T}: Add {B}."}
    assert not enters_tapped(plain)
    assert not enters_tapped_unconditionally(plain)


def test_a_search_effect_with_no_target_in_its_own_deck_is_reported():
    """`Scour for Scrap` searched for an artifact card in a deck holding zero
    artifacts — a four-mana instant that could not resolve into anything, and
    which the goldfish declaration was counting as a tutor.

    Driven through `_dead_searches` with the real oracle wording rather than a
    re-derivation of the rule. The two negative cases are the ones that killed
    the first two versions of this check against the fleet: a disjunction where
    only ONE branch is present (every fetchland, every Enlightened Tutor), and a
    qualifier-plus-filler phrase where the filler carries no type (Moggcatcher's
    "Goblin permanent card" in a Goblin deck).
    """
    from manamap.pilot.deck_audit import _dead_searches

    def card(name, type_line, text=""):
        return {"name": name, "type_line": type_line, "oracle_text": text}

    dead = card("Scour for Scrap", "Instant",
                "Search your library for an artifact card, reveal it, put it into "
                "your hand, then shuffle.")
    assert _dead_searches([dead, card("Plains", "Basic Land — Plains")]) == \
        [("Scour for Scrap", "artifact")], "no artifact in the deck — it is a blank"

    # ONE branch of a disjunction is enough.
    tutor = card("Enlightened Tutor", "Instant",
                 "Search your library for an artifact or enchantment card, reveal "
                 "it, then shuffle and put that card on top.")
    assert _dead_searches([tutor, card("Rhystic Study", "Enchantment")]) == [], \
        "an enchantment satisfies 'artifact or enchantment'"

    # The qualifier carries the type; 'permanent' is filler.
    mogg = card("Moggcatcher", "Creature — Kithkin",
                "{2}, {T}: Search your library for a Goblin permanent card, put it "
                "onto the battlefield, then shuffle.")
    assert _dead_searches([mogg, card("Krenko, Mob Boss", "Legendary Creature — Goblin Warrior")]) == [], \
        "a Goblin is present — 'Goblin permanent' must not key on 'permanent'"

    # A fetchland is satisfied by ONE of its basics — and would genuinely be dead
    # without either, which is why this is asserted with the basic present rather
    # than skipped. (The `land` bail-out above covers "search for a basic land".)
    land = card("Wooded Foothills", "Land",
                "{T}, Pay 1 life, Sacrifice this land: Search your library for a "
                "Mountain or Forest card, put it onto the battlefield, then shuffle.")
    assert _dead_searches([land, card("Forest", "Basic Land — Forest")]) == [], \
        "a Forest satisfies 'Mountain or Forest'"


@pytest.mark.regression
@requires_deck
def test_the_dead_search_check_stays_quiet_across_the_fleet():
    """A check that fires on correct data is worse than no check, and two earlier
    versions of this one did: v1 flagged 2 of 3, v2 flagged 23 of 47. This asserts
    the third stays silent everywhere except where a real dead card lives, so a
    future widening cannot quietly reintroduce the false positives.
    """
    import json

    from manamap.config import DECKS_DIR
    from manamap.pilot.deck_audit import _dead_searches

    fired, checked = {}, 0
    for path in sorted(DECKS_DIR.glob("*/cards.json")):
        cards = json.loads(path.read_text())["cards"]
        checked += 1
        hits = _dead_searches(cards)
        if hits:
            fired[path.parent.name] = [n for n, _ in hits]
    assert checked >= 8, f"only {checked} deck(s) swept — the sweep is the point"
    allowed = {"zur-enchantress"}
    assert set(fired) <= allowed, (
        f"the check fired on {sorted(set(fired) - allowed)}; read those cards "
        f"before widening it — {fired}")


# ── The audit per format (C5, 2026-10-09) ────────────────────────────────

def _synthetic_deck(tmp_path, monkeypatch, fmt="modern", sideboard=True):
    """A mono-green 60-card list on disk: no commander, four-ofs, a format key,
    and fifteen sideboard cards. `fmt=None` writes a Commander-shaped doc."""
    import json
    decks = tmp_path / "decks"
    base = decks / "test-deck"
    base.mkdir(parents=True)
    monkeypatch.setattr("manamap.config.DECKS_DIR", decks)
    spell = {"type_line": "Creature — Elf", "oracle_text": "", "is_commander": False,
             "color_identity": ["G"], "mana_cost": "{G}", "cmc": 1.0, "quantity": 4}
    land = {"type_line": "Basic Land — Forest", "oracle_text": "({T}: Add {G}.)",
            "is_commander": False, "color_identity": [], "quantity": 24}
    doc = {"deck": "test-deck", "decklist_sha256": "abc", "cards": [
        dict(spell, name="Llanowar Elves"),
        dict(spell, name="Elvish Mystic"),
        dict(spell, name="Steel Leaf Champion", mana_cost="{G}{G}{G}", cmc=3.0),
        dict(land, name="Forest"),
    ]}
    if fmt:
        doc["format"] = fmt
        if sideboard:
            doc["sideboard"] = [
                dict(spell, name="Weather the Storm", type_line="Instant", quantity=4),
                dict(spell, name="Veil of Summer", type_line="Instant", quantity=4),
                dict(spell, name="Collector Ouphe", quantity=4),
                dict(spell, name="Scavenging Ooze", quantity=3),
            ]
    else:
        doc["cards"].append(dict(spell, name="Ezuri, Renegade Leader", quantity=1,
                                 is_commander=True, cmc=3.0,
                                 type_line="Legendary Creature — Elf Warrior"))
    (base / "cards.json").write_text(json.dumps(doc))
    return base


def test_a_sixty_card_audit_reads_the_constructed_table(tmp_path, monkeypatch):
    from manamap.pilot import common
    _synthetic_deck(tmp_path, monkeypatch)
    common.clear_memo()
    audit = deck_audit.analyze("test-deck", load_pool_fn=lambda: {})

    assert audit["format"] == "modern"
    assert audit["not_measured"] == DECK_AXIS_NOT_MEASURED["modern"]
    axes = {a["axis"]: a for a in audit["axes"]}
    for absent in audit["not_measured"]:
        assert absent not in axes, f"{absent} was emitted AND listed as not measured"
    assert set(axes) == set(DECK_AXIS_TARGETS_CONSTRUCTED) - {"colour-sources"}, (
        "every constructed axis but the one whose artifact is absent")
    # The land band is the constructed one, through the real row.
    mb = axes["mana-base"]
    assert (mb["target"]["low"], mb["target"]["high"]) == (24, 26)
    assert mb["target"]["source"] == "strategy:sixty-card.curve.lands"
    assert mb["measured"]["value"] == 24 and mb["verdict"] == "at"
    # Fifteen, counted in copies, inside the 0-15 band.
    sb = axes["sideboard"]
    assert sb["measured"]["value"] == 15 and sb["verdict"] == "at"
    assert sb["target"]["high"] == 15
    assert sb["measured"]["declared"] is True
    # The 60-card curve is counted in copies, not entries: 8 one-drops.
    assert axes["curve"]["measured"]["one_and_two_drops"] == 8
    assert axes["curve"]["measured"]["nonland_copies"] == 12
    assert axes["curve"]["target"]["formula"] == "fundamental-turn"
    # Bodies, for the second wave; the same count as creatures, reported.
    assert axes["threat-density"]["measured"]["value"] == 12
    assert axes["threat-density"]["verdict"] == "informational"
    # No archetype override, and the audit says why.
    assert audit["archetype"]["overrides"] == {}
    assert audit["archetype"]["note"] == deck_audit.NO_CONSTRUCTED_BUDGETS
    # The artifacts a format cannot have say why, and are not "missing".
    fresh = audit["freshness"]["artifacts"]
    assert fresh["bracket_report.json"] == {"present": False, "why": deck_audit.NO_BRACKET}
    assert fresh["goldfish_metrics.json"] == {"present": False, "why": deck_audit.NO_GOLDFISH}
    assert not any("bracket_report.json" in n for n in audit["notes"])
    assert any("MIDRANGE band" in n for n in audit["notes"])
    # And the report prints the map under the axes.
    report = deck_audit.format_report(audit)
    assert "not measured for modern" in report
    assert "the bracket is a Commander construct" in report


def test_a_sixty_card_audit_with_no_sideboard_reads_zero_and_says_so(tmp_path, monkeypatch):
    from manamap.pilot import common
    _synthetic_deck(tmp_path, monkeypatch, sideboard=False)
    common.clear_memo()
    audit = deck_audit.analyze("test-deck", load_pool_fn=lambda: {})
    sb = next(a for a in audit["axes"] if a["axis"] == "sideboard")
    assert sb["measured"]["value"] == 0
    assert sb["measured"]["declared"] is False
    assert "optional" in sb["measured"]["note"]


def test_a_commander_audit_carries_no_format_and_no_not_measured(tmp_path, monkeypatch):
    """The byte-identity invariant for the fourteen tracked decks, in miniature:
    the two keys are written only off the default."""
    from manamap.pilot import common
    _synthetic_deck(tmp_path, monkeypatch, fmt=None)
    common.clear_memo()
    audit = deck_audit.analyze("test-deck", load_pool_fn=lambda: {})
    assert "format" not in audit
    assert "not_measured" not in audit
    assert "note" not in audit["archetype"]
    axes = {a["axis"]: a for a in audit["axes"]}
    assert "sideboard" not in axes
    assert "mana-sources" in axes and "tutors" in axes
    assert axes["mana-base"]["target"]["source"] == "strategy:deckbuilding.ratios"
    assert audit["freshness"]["artifacts"]["bracket_report.json"]["present"] is False
    assert "why" not in audit["freshness"]["artifacts"]["bracket_report.json"]


def test_axis_targets_and_not_measured_follow_the_spec():
    from manamap.pilot import formats
    assert deck_audit.axis_targets(formats.COMMANDER) is DECK_AXIS_TARGETS
    assert deck_audit.axis_targets(formats.STANDARD) is DECK_AXIS_TARGETS_CONSTRUCTED
    assert deck_audit.axis_targets(formats.PAUPER) is DECK_AXIS_TARGETS_CONSTRUCTED
    assert deck_audit.not_measured(formats.COMMANDER) == {}
    assert "power" in deck_audit.not_measured(formats.PIONEER)


def test_sixty_card_interaction_counts_sweepers_in():
    """Walser's 60-card target is "counting counterspells, removal and sweepers
    together"; comparing a count without sweepers against it is the wrong unit."""
    from manamap.pilot import formats
    assert "removal:sweeper" not in deck_audit.axis_roles("interaction", formats.COMMANDER)
    assert "removal:sweeper" in deck_audit.axis_roles("interaction", formats.MODERN)
    assert deck_audit.axis_roles("ramp", formats.MODERN) == deck_audit.AXIS_ROLES["ramp"]


def test_archetype_overrides_are_commander_only():
    from manamap.pilot import formats
    assert deck_audit.archetype_overrides("control", formats.MODERN) == ({}, None)
    overrides, citation = deck_audit.archetype_overrides("control", formats.COMMANDER)
    assert overrides["sweepers"] == (5, 7) and citation


def test_engine_odds_are_priced_over_the_format_library():
    """A named card is 7.1% of an opener in 99 cards and 11.7% in 60."""
    ninety_nine = deck_audit._component({"any_of": ["A"]}, {"A"}, {})
    sixty = deck_audit._component({"any_of": ["A"]}, {"A"}, {}, library_size=60)
    assert ninety_nine["odds"]["opening_seven"] == pytest.approx(0.071, abs=0.001)
    assert sixty["odds"]["opening_seven"] == pytest.approx(0.117, abs=0.001)


def test_axis_takes_its_table_as_a_parameter():
    row = deck_audit._axis("sideboard", 15, "copies", [], "how",
                           table=DECK_AXIS_TARGETS_CONSTRUCTED)
    assert row["target"]["source"] == "strategy:sixty-card.sideboard"
    with pytest.raises(KeyError):
        deck_audit._axis("sideboard", 15, "copies", [], "how")   # not a Commander axis
    karsten = deck_audit._axis("colour-sources", 0, "x", [], "how",
                               table=DECK_AXIS_TARGETS_CONSTRUCTED)
    assert karsten["target"]["deck_size"] == 60
    assert "deck_size" not in deck_audit._axis("colour-sources", 0, "x", [], "how")["target"]
