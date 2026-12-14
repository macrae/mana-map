"""`model-coverage` — what the goldfish cannot see, said BEFORE the games.

Every expensive fidelity surprise on this bench was found after the run:
eminence (a 400-game Forge arm), the token doublers, the fetchlands. The
`*_not_modelled` lists could not have warned, because they are only populated
for a channel the deck has ALREADY opted into — a deck that models nothing
reports nothing missing.

MEASURED across the fleet when this shipped: 236 DARK cards, and the only two
decks under five were edgar-vampires and ur-dragon — the two where the problem
had already been hit the expensive way and the flags turned on.

    blar             23 dark   combat (20)
    gishath          34 dark   combat (33)
    goblin-storm     36 dark   combat (28)
    kinnan           37 dark   combat (32)
    yawgmoth-swarm   39 dark   combat (28)
"""

import pytest

from conftest import requires_data, simulator_source

from manamap.pilot import model_coverage as mc

SLUG = "gishath"


def _report(slug=SLUG, branch=None):
    try:
        return mc.analyze(slug, branch)
    except FileNotFoundError:
        pytest.skip(f"{slug} has no cards.json")


@pytest.mark.regression
def test_dark_is_per_channel_not_per_card(monkeypatch):
    """THE BUG THIS SHIPPED WITH FOR ONE ITERATION. Nearly every creature feeds
    `bodies`, which is always on, so "seen if anything is active" reported a
    deck that opts into NOTHING as 0 dark. A card is dark when ANYTHING about it
    is unread, whatever else is read.

    THE DECLARATION IS PATCHED, NOT HUNTED. This named gishath until 2026-09-11
    and goblin-storm until 2026-09-26, and each time the named deck had its
    channels correctly declared this test broke — which made declaring a deck
    properly a change that turns the board red. `declares_nothing` gives the
    blind declaration without needing a blind deck.
    """
    from conftest import declares_nothing
    declares_nothing(monkeypatch, mc)
    report = _report(SLUG)
    assert report["counts"]["dark"] > 0, "a deck with no flags cannot be all-seen"
    dark = [r for r in report["cards"] if r["state"] == "dark"]
    # …and the proof it is per-channel: at least one dark card also has an
    # ACTIVE channel. Under the per-card reading it would have been "seen".
    assert any(r["active"] for r in dark), "no dark card has an active channel"


@pytest.mark.regression
def test_a_deck_with_a_flag_on_is_not_dark_for_that_channel():
    """The control. Without it the test above passes on a broken analyzer that
    calls everything dark."""
    report = _report()
    for row in report["cards"]:
        for channel in row["dark_channels"]:
            flag = mc.CHANNELS[channel]
            assert flag and not report["flags"][flag], (
                f"{row['name']}: {channel} is dark but {flag} is on")


@pytest.mark.regression
def test_the_declaration_is_resolved_the_way_the_simulation_resolves_it():
    """RE-INTRODUCING A REAL BUG. `goldfish` reads the declaration through
    `common.deck_file`, which FALLS BACK from a branch to the deck — a branch
    has its own measurements but not its own authored files. Reading
    `deck_dir(slug, branch)` directly instead reported ur-dragon@landbase-v1 as
    30 cards dark when the declaration the simulation actually used makes it 2.

    A coverage report that disagrees with the model it reports on is worse than
    no report, so this asserts the two agree.
    """
    from manamap.config import DECKS_DIR

    slug = "ur-dragon"
    if not (DECKS_DIR / slug / "cards.json").exists():
        pytest.skip("ur-dragon absent")
    branches = [b.name for b in (DECKS_DIR / slug / "branches").glob("*")
                if b.is_dir() and not (b / "goldfish_targets.json").exists()
                and (b / "cards.json").exists()]
    if not branches:
        pytest.skip("no branch without its own declaration")
    deck = mc.analyze(slug)
    for branch in branches:
        assert mc.analyze(slug, branch)["flags"] == deck["flags"], (
            f"{slug}@{branch} resolved a different declaration than the deck")


@pytest.mark.regression
def test_states_are_exhaustive_and_exclusive():
    report = _report()
    counts = report["counts"]
    assert sum(counts.values()) == report["distinct"] == len(report["cards"])
    assert set(counts) == {"seen", "partial", "dark", "invisible"}


def test_the_headline_is_empty_when_nothing_is_dark_and_names_the_branch():
    """It is printed as a preflight by `goldfish` and `net-change`, so silence
    has to mean "nothing to say" rather than "not computed"."""
    clean = {"counts": {"dark": 0}, "distinct": 9, "slug": "x",
             "branch": None, "dark_by_channel": {}}
    assert mc.headline(clean) == ""
    noisy = dict(clean, counts={"dark": 3},
                 dark_by_channel={"combat": ["a", "b", "c"]}, branch="b1")
    line = mc.headline(noisy)
    assert "3 of 9" in line and "combat" in line and "--branch b1" in line


@pytest.mark.regression
def test_an_invisible_card_is_not_reported_as_dark():
    """A removal spell in a resource model is CORRECTLY invisible, and calling
    that a defect would make the report noise."""
    report = _report()
    for row in report["cards"]:
        if row["state"] == "invisible":
            assert not row["possible"] and not row["dark_channels"], row["name"]


# ── the sentinel that read as a capability ──────────────────────────────────

def test_an_unmodelled_treasure_trigger_is_not_a_dark_channel():
    """A SENTINEL MEANING "I CANNOT MODEL THIS" IS NOT EVIDENCE THAT A FLAG
    WOULD HELP.

    `treasure_trigger` is a string and one of its values is "unmodelled". The
    channel test read it for truthiness, so a card the parser had explicitly
    given up on counted as feeding the treasure channel — and the report then
    told the pilot to set `model_treasures` to light it up.

    Setting it does nothing. Measured on zur-enchantress 2026-09-04: both its
    treasure cards are in this state, the flag returned BYTE-IDENTICAL figures,
    and the hoard was 0.0 at every one of the ten turns. Across the fleet, 21
    cards in 7 decks — including Goldspan Dragon and Old Gnawbone on ur-dragon,
    whose genuinely nonzero hoard comes from its other sources entirely.

    That inflates DARK, which this module's own docstring calls "the thing that
    invalidates a run". Overstating it makes an honest run look untrustworthy
    and sends the reader to a switch that is not connected to anything.

    The draw channel never had this bug because it tests NAMED KEYS rather than
    the truthiness of a free-form field — `draw` carries the same "unmodelled"
    sentinel and correctly ignores it. This aligns treasure with draw.
    """
    from manamap.pilot.model_coverage import channels_for

    def profile(**over):
        base = {"is_land": False, "produces": 0, "reduces": None,
                "scales_with_colors": False, "creature_bodies": 0, "bodies": 0,
                "tutor": None, "treasure_n": 0, "treasure_trigger": None,
                "treasure_bonus": False, "treasure_doubler": False,
                "token_doubler": False, "sac_outlet": False,
                "combat": {}, "draw": {}, "death": {}}
        base.update(over)
        return base

    # The exact shape of Black Market Connections and Goldspan Dragon.
    unmodelled = profile(treasure_trigger="unmodelled", treasure_n=1)
    assert "treasure" not in channels_for(unmodelled), (
        "a trigger the turn loop never branches on was reported as a channel "
        "a flag would switch on")

    # THE CONTROL. Without it this change would have silently switched the
    # channel off for every deck that legitimately uses it.
    for trigger in ("upkeep", "landfall", "etb", "cast"):
        assert "treasure" in channels_for(
            profile(treasure_trigger=trigger, treasure_n=1)), trigger

    # And the paths that do not depend on a trigger at all still count.
    assert "treasure" in channels_for(profile(treasure_doubler=True))
    assert "treasure" in channels_for(profile(token_doubler=True))
    assert "treasure" in channels_for(profile(treasure_bonus=True))


# ── read correctly, never played ────────────────────────────────────────────

@pytest.mark.regression
def test_no_deck_computes_an_effect_it_never_gets_to_apply():
    """A CARD CAN BE READ CORRECTLY AND NEVER CAST.

    Every casting loop in `simulate_once`'s main phase selects on a channel:
    draws, ramps, makes Treasure, has a body. A card matching none of them sits
    in hand for ten turns while its profile says exactly what it would have
    done — and the figure that results is not low, it is a different number
    about a different deck.

    `goldfish.py` already carried a comment about patching this once, for damage
    doublers: "Gratuitous Violence and Dictate of the Twin Gods are
    enchantments, read correctly and never cast." It was patched case by case,
    and nothing looked for the next one.

    The fleet sweep on 2026-09-04 found 228 never-cast cards across ten decks
    (26%), of which four were live losses:

        zur-enchantress  Sanctum of Stone Fangs, Northern Air Temple — found
            first, and they were the reason two Shrines measured as EXACTLY
            nothing. Casting them nearly doubled the deck's drain.
        zur-enchantress  Steel of the Godhead, Sheltered by Ghosts — Auras that
            grant lifelink.
        edgar-vampires   Ashnod's Altar, Altar of Dementia — free sacrifice
            outlets with no body. `free_sac_outlet` was set inside the BODIES
            loop, so a SLEEVED deck ran its engine on 2 of its 4 outlets.

    The other 224 are correct: a counterspell should never be cast in a
    goldfish, and this module's docstring says so. The defect is only ever a
    card that is never cast AND feeds a channel that is switched ON.
    """
    import glob
    import pathlib as _pl

    from manamap.pilot.model_coverage import silent_losses

    root = _pl.Path(__file__).resolve().parent.parent
    decks = sorted(_pl.Path(f).parent.name
                   for f in glob.glob(str(root / "data/decks/*/cards.json")))
    if len(decks) < 5:
        pytest.skip("deck data not present")

    checked, offenders = 0, {}
    for slug in decks:
        losses = silent_losses(slug)
        checked += 1
        if losses:
            offenders[slug] = losses
    assert checked >= 5, "the loop stopped checking"
    assert not offenders, (
        "these cards feed a channel the deck switched ON and no casting loop "
        "will ever select them, so the model computes an effect it never "
        "applies:\n" + "\n".join(
            f"  {s}: " + ", ".join(f"{n} ({'/'.join(ch)})" for n, ch in v)
            for s, v in offenders.items()))


@pytest.mark.regression
def test_a_mass_animator_feeds_the_combat_channel_and_is_castable():
    """Opalescence and Starfield of Nyx were INVISIBLE to this report on the branch
    built around them (zur-enchantress/best-v1, 2026-09-09) while `goldfish` had
    consumed `mass_animate_threshold` under `model_combat` since 09-03 and cast
    the card on sight. Two mirrors drifted at once — `channels_for` and
    `never_cast` — and the fleet test could only see the second, because it asks
    whether a modelled effect is applied, never whether an applied effect is
    reported. Proven by reverting either edit: this fails on `state`, the fleet
    test fails on `never_cast`.
    """
    report = _report("zur-enchantress", "drain-v4")
    rows = {r["name"]: r for r in report["cards"]}
    checked = 0
    for name in ("Opalescence", "Starfield of Nyx"):
        if name not in rows:
            continue
        checked += 1
        assert "combat" in rows[name]["possible"], rows[name]
        assert rows[name]["state"] != "invisible", rows[name]
    assert checked >= 1, "neither mass animator is on the branch this test was written against"


def test_a_channel_the_model_reads_is_reported_as_read():
    """THE FOURTH DRIFT OF THIS MIRROR, and the file predicted it.

    `channels_for` answers "does the model read this card at all"; `never_cast`
    answers "would any loop play it". They are different questions and they
    drift apart one channel at a time. `combat` records the third instance in a
    comment — mass animation was consumed for eight days while reporting as
    INVISIBLE on the branch built around it.

    2026-09-14 made it four. `activated_draw`, `draw_multiplier`, `blood` and
    `artifact_sac` were taught to `never_cast` in the commit that added them,
    and not to this mirror. So Teferi's Ageless Insight reported as "no channel
    reads it; only its mana cost is known" while the same model measured it at
    **+2.95 extra cards by turn ten** on the deck built around it. Both figures
    came off one run; they could not both be true.

    THE FLEET TEST CANNOT CATCH THIS, which is why it needs its own. That test
    asks whether a modelled effect is APPLIED — it walks the loops. This asks
    whether an applied effect is REPORTED. A card can be read, cast, and acted
    on while the coverage page calls it invisible, and the coverage page is what
    a pilot reads before trusting a run.

    Re-introduce the bug by dropping any of the four keys from `channels_for`.
    """
    from manamap.pilot.goldfish_profiles import blood_profile, draw_profile
    from manamap.pilot.model_coverage import channels_for

    def probe(**over):
        base = {"is_land": False, "produces": 0, "reduces": 0,
                "scales_with_colors": 0, "land_mana_bonus": 0,
                "creature_bodies": 0, "bodies": 0, "tutor": False,
                "treasure_trigger": None, "treasure_bonus": 0,
                "treasure_doubler": False, "token_doubler": False,
                "sac_outlet": None, "attack_enabler": None,
                "combat": {}, "death": {}, "drain": {}, "event": {},
                "blood": (0, None), "artifact_sac": {},
                "draw": draw_profile({"name": "x", "oracle_text": "",
                                      "type_line": "", "cmc": 0})}
        base.update(over)
        return channels_for(base)

    def draw_of(text, type_line="Enchantment"):
        return draw_profile({"name": "x", "oracle_text": text,
                             "type_line": type_line, "cmc": 4})

    # A DRAW DOUBLER IS READ — this is the card that exposed it.
    assert "draw" in probe(draw=draw_of(
        "If you would draw a card except the first one you draw in each of your "
        "draw steps, draw two cards instead.")), (
        "a draw doubler reports as invisible while the model doubles its draws")

    # A DRAW YOU BUY IS READ.
    assert "draw" in probe(draw=draw_of(
        "{1}, {T}, Sacrifice this artifact: Draw a card.", "Artifact"))

    # A BLOOD TOKEN IS A DISCARD ENGINE: its cost pitches and its effect draws.
    assert "discard" in probe(blood=blood_profile(
        {"name": "x", "type_line": "Creature",
         "oracle_text": "When this creature enters, create a Blood token."}))

    # AND A PAYOFF ON AN ARTIFACT SACRIFICE.
    assert "discard" in probe(
        artifact_sac={"per_artifact_sac_damage": 1, "unmodelled": None})

    # The control: a vanilla rock still reads as mana and nothing else.
    assert probe(produces=2) == {"mana"}


# ── the pump loop, mirrored (2026-10-11) ────────────────────────────────────

#: Every key goldfish_turn's pump loop casts on, plus the untapper
#: `_try_untap` casts between combats. A value that reads as "set" for each.
_PUMP_KEYS = {
    "spell_pump_single": 3, "spell_pump_team": 1, "spell_counters": 1,
    "spell_double_strike": True, "spell_power_multiplier": 2,
    "spell_power_to_each_opponent": True, "spell_extra_combat": 1,
    "spell_token_copy": 1, "spell_untap": True,
}


def _bare_profile(**over):
    from manamap.pilot.goldfish_profiles import draw_profile
    base = {"is_land": False, "produces": 0, "reduces": 0,
            "scales_with_colors": 0, "land_mana_bonus": 0, "ritual": None,
            "creature_bodies": 0, "bodies": 0, "tutor": False,
            "treasure_trigger": None, "treasure_bonus": 0,
            "treasure_doubler": False, "token_doubler": False,
            "sac_outlet": None, "attack_enabler": None, "discover_n": 0,
            "combat": {}, "death": {}, "drain": {}, "event": {},
            "blood": (0, None), "artifact_sac": {},
            "draw": draw_profile({"name": "x", "oracle_text": "",
                                  "type_line": "", "cmc": 0})}
    base.update(over)
    return base


@pytest.mark.parametrize("key,value", sorted(_PUMP_KEYS.items()))
def test_every_pump_key_is_read_and_cast_under_model_combat(key, value):
    """THE PUMP LOOP CASTS ON NINE KEYS AND THE MIRRORS KNEW ONE.

    `channels_for` listed `spell_token_copy` and `never_cast` none of them, so
    Haze of Rage, Wild Ride, Boros Charm and Seize the Day read as INVISIBLE
    while the loop cast them — and the fleet test could not see it, because a
    card that feeds no channel is never a silent loss. Adding the keys to
    `channels_for` alone flagged seven decks; adding them to `never_cast` too
    is what makes that green honestly. Re-introduce the bug by dropping any key
    from either mirror."""
    p = _bare_profile(combat={key: value})
    assert "combat" in mc.channels_for(p), f"{key} is cast and reported unread"
    assert not mc.never_cast(p, {"model_combat": True}), (
        f"{key}: the pump loop casts it and `never_cast` says nothing does")
    # The control: the loop is gated on the flag, so is the mirror.
    assert mc.never_cast(p, {}), f"{key} is cast with model_combat OFF"


def test_a_multiplier_of_one_is_not_a_pump():
    """`spell_power_multiplier` is a factor; 1 doubles nothing and the loop's
    own predicate is `> 1`."""
    p = _bare_profile(combat={"spell_power_multiplier": 1})
    assert "combat" not in mc.channels_for(p)
    assert mc.never_cast(p, {"model_combat": True})


@pytest.mark.regression
def test_goblin_storm_pumps_are_cast():
    """The cards that exposed it, on the deck that runs them."""
    from manamap.pilot import goldfish
    try:
        cards = {c["name"]: c for c in mc.load_deck_cards("goblin-storm")["cards"]}
    except FileNotFoundError:
        pytest.skip("goblin-storm has no cards.json")
    flags, _named = mc.declaration("goblin-storm")
    assert flags.get("model_combat"), "goblin-storm no longer declares combat"
    checked = 0
    for name in ("Haze of Rage", "Wild Ride"):
        if name not in cards:
            continue
        checked += 1
        p = goldfish.classify(cards[name])
        assert "combat" in mc.channels_for(p), name
        assert not mc.never_cast(p, flags), name
    assert checked >= 1, "neither pump is on goblin-storm any more"


# ── discover, the floor (2026-10-11) ────────────────────────────────────────

def test_a_discover_spell_is_read_always_and_cast():
    """Discover is card selection with no authored rate: ALWAYS ON, like
    `tutor`, and the discover loop casts it whatever the deck declares."""
    assert mc.CHANNELS["discover"] is None
    p = _bare_profile(discover_n=4)
    assert "discover" in mc.channels_for(p)
    assert not mc.never_cast(p, {})
    assert "discover" not in mc.channels_for(_bare_profile())


# ── cascade (2026-10-11) ─────────────────────────────────────────────────────

def test_a_cascade_card_is_read_always_and_cast():
    """Cascade, the card's own keyword: ALWAYS ON like discover, and the
    cascade loop casts a cascade card no other loop selects — so a sorcery
    whose only readable text is cascade is neither invisible nor never cast.
    Re-introduce the gap by deleting the `cascade` line in `never_cast`."""
    assert mc.CHANNELS["cascade"] is None
    p = _bare_profile(cascade=1)
    assert "cascade" in mc.channels_for(p)
    assert not mc.never_cast(p, {})
    assert "cascade" not in mc.channels_for(_bare_profile())
    assert mc.never_cast(_bare_profile(), {})


@pytest.mark.regression
@requires_data
def test_an_unread_replacement_on_a_counted_resource_is_partial():
    """Torbran and Lae'zel read SEEN for months while the line that was the
    whole card went unread (2026-10-11). A replacement on damage, life,
    counters, tokens or draws that no reader consumed is now PARTIAL; a
    graveyard or ETB redirect touches nothing counted and stays SEEN.
    Re-introduce the gap by returning None from `unread_replacement` and the
    first assert fails."""
    from manamap.pilot import card_pool
    oracle = card_pool.corpus_oracle()

    def state(name, type_line="Creature — Vampire"):
        card = {"name": name, "oracle_text": oracle[name], "type_line": type_line,
                "power": "2", "toughness": "2", "mana_cost": "{2}{B}", "cmc": 3}
        return mc.card_state(card, {"model_combat": True, "model_draw": True})

    # A life-gain doubler no reader consumes (Bloodletter was the example until its
    # life-loss doubler was read on 2026-11-11; it is SEEN now, below).
    assert state("Boon Reflection")["state"] == "partial"
    # Read now, so no longer partial.
    assert state("Bloodletter of Aclazotz")["state"] == "seen"
    assert state("Torbran, Thane of Red Fell")["state"] == "seen"
    assert state("Lae'zel, Vlaakith's Champion")["state"] == "seen"
    # A redirect of a non-counted thing is not a REPLACEMENT gap in this model. (Its
    # enters trigger, a free cast from the graveyard, is unread, and since 2026-12-13 that
    # makes it partial by the body-read-ability-not rule, not this one.)
    assert state("Goblin Dark-Dwellers")["unread_kind"] != "replacement"


# ── the fifth drift: what the wheel deck's own cards were reported as (2026-11-25) ──────────

def _corpus_card(name):
    """One corpus card as `classify` reads it, from the frame `card_pool` owns."""
    from manamap.pilot import card_pool
    row = card_pool.load_frame().set_index("name").loc[name]
    card = {"name": name, "oracle_text": card_pool.corpus_oracle()[name]}
    for k in ("type_line", "mana_cost", "cmc", "power", "toughness", "colors",
              "color_identity", "keywords", "produced_mana"):
        if k not in row:
            continue
        v = row[k]
        if hasattr(v, "tolist"):              # a numpy array or scalar
            v = v.tolist()
        if isinstance(v, tuple):
            v = list(v)
        if v is None or (isinstance(v, float) and v != v):
            continue
        card[k] = v
    return card


_WHEELS = {"model_combat": True, "model_draw": True, "model_discard": True,
           "model_treasures": True, "model_drain": True, "model_hand_limit": True}


@pytest.mark.regression
@requires_data
def test_an_equipment_hit_is_reported_as_read_where_it_is_cast():
    """FIRESHRIEKER AND MASK OF MEMORY READ INVISIBLE on sharknado while `_engine_permanent`
    cast and equipped both: `never_cast` listed the equipment keys (2026-11-06) and
    `channels_for` never did, and `try` withheld its rows on them. Both mirrors read
    `EQUIP_HIT_KEYS` now. Re-introduce the drift by dropping `*EQUIP_HIT_KEYS` from
    `channels_for` and every assert here fails."""
    for name in ("Fireshrieker", "Mask of Memory"):
        row = mc.card_state(_corpus_card(name), _WHEELS)
        assert row["state"] == "seen" and "combat" in row["active"], (name, row)
    from manamap.pilot import goldfish
    for key in mc.EQUIP_HIT_KEYS:
        profile = goldfish.classify(_corpus_card("Fireshrieker"))
        profile["combat"] = {k: v for k, v in profile["combat"].items()
                             if k not in mc.EQUIP_HIT_KEYS}
        profile["combat"][key] = 2
        assert "combat" in mc.channels_for(profile), key
        assert not mc.never_cast(profile, _WHEELS), key


@pytest.mark.regression
@requires_data
def test_a_wheel_paid_for_with_its_own_body_is_not_dark_on_sacrifice():
    """Magus of the Wheel read DARK on sharknado's sacrifice channel. Its "Sacrifice this
    creature" is the cost of its own wheel, which `_fire_engine_wheels` pays and takes the
    body with it under discard -- not a death the sacrifice channel arranges. Re-introduce it
    by counting `self_sac` whatever its cost pays for, and the first assert fails. A body
    that sacrifices itself for something else stays on the sacrifice channel."""
    magus = mc.card_state(_corpus_card("Magus of the Wheel"), _WHEELS)
    assert magus["state"] == "seen" and "sacrifice" not in magus["possible"], magus
    spore = mc.card_state(_corpus_card("Sakura-Tribe Elder"), _WHEELS)
    assert "sacrifice" in spore["possible"], spore


@pytest.mark.regression
@requires_data
def test_a_flashback_wheel_is_read_by_the_wheel_path_not_recursion():
    """Echo of Eons read DARK on recursion: flashback's reminder text matches the Hogaak
    pattern "you may cast this card from your graveyard", but `_fire_wheels` casts a flashback
    wheel or draw spell from `flashback_yard` under discard and draw. A flashback the loop does
    NOT cast (Electroduplicate) is PARTIAL with the reason, not DARK and not seen. Re-introduce
    it by dropping `and not _flashback` and Echo reads dark again."""
    echo = mc.card_state(_corpus_card("Echo of Eons"), _WHEELS)
    assert echo["state"] == "seen" and "recursion" not in echo["possible"], echo
    dup = mc.card_state(_corpus_card("Electroduplicate"), _WHEELS)
    assert dup["state"] == "partial" and "Flashback" in dup["unread"], dup


@pytest.mark.regression
@requires_data
def test_no_maximum_hand_size_is_read_cast_and_its_redirect_named():
    """Library of Leng read INVISIBLE on jaws-v1 while the draw loop cast it under
    `model_hand_limit`. Its channel is always read -- with the rule off no hand has a maximum,
    so Reliquary Tower is not DARK there. Its discard-to-top replacement is READ since
    2026-11-25 (`discard_to_top`, the discard channel), so Leng is SEEN; a card whose redirect no
    reader took would be PARTIAL with the sentence named. Re-introduce a drift (drop
    `hand_limit` or `discard_to_top` from `channels_for`, or the `never_cast` mirror) and an
    assert fails."""
    leng = _corpus_card("Library of Leng")
    row = mc.card_state(leng, _WHEELS)
    assert row["state"] == "seen" and {"hand_limit", "discard"} <= set(row["active"]), row
    from manamap.pilot import goldfish
    profile = goldfish.classify(leng)
    assert not mc.never_cast(profile, _WHEELS)
    assert not mc.never_cast(profile, {"model_discard": True, "model_draw": True})
    unread = dict(profile, discard_to_top=False)
    assert "top of your library" in mc.unread_replacement(leng, unread)
    tower = mc.card_state(_corpus_card("Reliquary Tower"), {"model_draw": True})
    assert tower["state"] != "dark", tower


def test_history_reads_the_studies_and_ranks_the_register(tmp_path, monkeypatch):
    """The blind spots over time come from the studies' own coverage stamps
    (2026-12-09): a card blind in two studies outranks one blind in one, and a card
    the corpus does not hold counts as blind, not as seen."""
    import json
    from manamap.pilot import model_coverage, study
    monkeypatch.setattr(study, "studies_dir", lambda slug: tmp_path)
    stamps = [("001", "2026-11-01", {"named": 2, "share": 0.5, "invisible": ["Fork"]}),
              ("002", "2026-11-02", {"named": 2, "share": 0.0, "dark": ["Fork"],
                                     "unknown": ["New Card"]}),
              ("003", "2026-11-03", None)]
    for sid, when, cov in stamps:
        doc = {"id": sid, "opened": when}
        if cov is not None:
            doc["goldfish_coverage"] = cov
        (tmp_path / f"{sid}.json").write_text(json.dumps(doc))
    report = model_coverage.history("x")
    assert [r["id"] for r in report["studies"]] == ["001", "002"]
    reg = {e["name"]: e for e in report["register"]}
    assert reg["Fork"]["studies"] == 2 and reg["Fork"]["states"] == ["dark", "invisible"]
    assert reg["New Card"]["states"] == ["unknown"]
    assert report["register"][0]["name"] == "Fork"
    assert reg["Fork"]["last"] == "2026-11-02"


# ── body read, ability not (2026-12-13) ─────────────────────────────────────────────────────

def _body(name, text, type_line="Creature — Beast"):
    return {"name": name, "oracle_text": text, "type_line": type_line, "power": "3",
            "toughness": "3", "mana_cost": "{2}{G}", "cmc": 3}


def test_an_ability_the_model_never_reads_makes_the_card_partial_not_seen():
    """Protean Hulk read as a 6/6 on hulk-v1 for ten days and `try` called it seen. A card whose
    rules text changes nothing in its profile is PARTIAL, and the report says why. PROVED RED by
    returning None from `unread_text`: the first card reads seen. (Hulk itself is read since
    the same day.)"""
    flags = {"model_combat": True, "model_draw": True}
    hulk = mc.card_state(_body("Test Hulk", "When this creature dies, return target land card "
                                            "from your graveyard to the battlefield."), flags)
    assert (hulk["state"], hulk["unread_kind"]) == ("partial", "text")
    golem = mc.card_state(_body("Test Golem", "When this creature enters, destroy target nonland "
                                              "permanent an opponent controls."), flags)
    assert (golem["state"], golem["unread_kind"]) == ("partial", "stress")   # removal: the blocker stress
    rollick = mc.card_state(dict(_body("Test Rollick", "Exile target creature."), type_line="Instant",
                                 power=None, toughness=None), flags)
    assert (rollick["state"], rollick["unread_kind"]) == ("partial", "stress")
    raider = mc.card_state(_body("Test Raider", "When this creature enters, each opponent sacrifices "
                                                "an enchantment."), flags)
    assert (raider["state"], raider["unread_kind"]) == ("partial", "opponent")
    # an ability that returns OUR card is ours, not the opponent's
    own = mc.card_state(_body("Test Retriever", "When this creature dies, return another target "
                                                "artifact card from your graveyard to your hand."), flags)
    assert own["unread_kind"] == "text"
    # a read ability and a vanilla body stay seen
    assert mc.card_state(_body("Test Seer", "When this creature enters, draw a card."), flags)["state"] == "seen"
    assert mc.card_state(_body("Test Bear", ""), flags)["state"] == "seen"
