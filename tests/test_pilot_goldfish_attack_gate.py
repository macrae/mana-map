"""A creature that may not attack does not attack (2026-10-04).

Until then the goldfish swung with every body: 315 Defender creatures, and Kefnet
the Mindful — "Kefnet can't attack or block unless you have seven or more cards in
hand" — as a free 5/5 flyer every turn. Swept on the Scryfall dump: 312 never, 85
held back on a condition the model cannot evaluate, and two it can (Kefnet, seven
or more cards; Hazoret the Fervent, one or fewer).
"""
import pytest

from conftest import requires_data, requires_deck

from manamap.pilot import goldfish_profiles as gp


def _c(name, text, type_line="Creature — Test"):
    return {"name": name, "type_line": type_line, "oracle_text": text}


def test_defender_never_attacks_and_a_plain_body_does():
    assert gp.attack_gate(_c("Wall of Test", "Defender\nWhen this creature enters, draw a card."))["kind"] == "never"
    assert gp.attack_gate(_c("Plain Bear", "Trample")) is None
    assert gp.attack_gate(_c("Not A Creature", "Defender", type_line="Artifact")) is None


def test_the_gods_hand_conditions_are_read_both_ways():
    k = gp.attack_gate(_c("Kefnet the Mindful", "Flying, indestructible\n"
                          "Kefnet can't attack or block unless you have seven or more cards in hand."))
    assert k == {"kind": "hand", "min_hand": 7, "why": "you have seven or more cards in hand"}
    h = gp.attack_gate(_c("Hazoret the Fervent", "Indestructible, haste\n"
                          "Hazoret can't attack or block unless you have one or fewer cards in hand."))
    assert h["kind"] == "hand" and h["max_hand"] == 1


def test_only_the_card_itself_is_gated_not_what_it_forbids_others():
    # A card that stops OTHER creatures from attacking is not itself gated.
    assert gp.attack_gate(_c("Propaganda Golem", "Creatures your opponents control can't attack you.")) is None
    # "Can't attack alone" is not a gate in a model where nothing attacks alone.
    assert gp.attack_gate(_c("Mogg Flunkies", "Mogg Flunkies can't attack alone.")) is None
    # An unevaluable condition holds the creature back and says why.
    g = gp.attack_gate(_c("Sea Monster", "This creature can't attack unless defending player controls an Island."))
    assert g["kind"] == "unless" and "Island" in g["why"]


def test_a_transformed_back_face_is_not_the_creature_that_entered():
    g = gp.attack_gate(_c("Captive // Abomination",
                          "Defender // Trample", type_line="Creature — Werewolf // Creature — Werewolf"))
    assert g["kind"] == "never"     # read on the FRONT face only


@pytest.mark.regression
@requires_data
@requires_deck
def test_switching_the_gate_off_gives_back_kefnets_phantom_swings(monkeypatch):
    """DRIVEN THROUGH THE SIMULATOR and proved by RE-INTRODUCING THE BUG: with the gate
    blinded, sharknado's champion deals MORE damage by turn ten, because Kefnet swings
    again without seven cards in hand. Measured 2026-10-04: 60.879 gated, 61.408 not.
    Kefnet left the list in v1.2.0 (2026-10-06), so it is swapped back in for a
    Mountain here (the Islands left by v2.0.0) — the gate is the claim, not the
    decklist."""
    from manamap.pilot import diagnostic, try_swap
    doc, _, _, _ = try_swap.apply_swaps("sharknado", None, [("Mountain", "Kefnet the Mindful")])
    on = diagnostic.run_on(doc, "sharknado", iterations=1500, seed=5, quiet=True)
    monkeypatch.setattr(gp, "attack_gate", lambda card: None)
    off = diagnostic.run_on(doc, "sharknado", iterations=1500, seed=5, quiet=True)
    a = on["output"]["damage_by_turn"]["10"]["rate"]
    b = off["output"]["damage_by_turn"]["10"]["rate"]
    assert b > a, f"blinding the gate should restore Kefnet's free swings ({a} vs {b})"


# ── the seats at the table (2026-10-04) ───────────────────────────────────

def test_a_trigger_window_ends_at_a_face_boundary():
    """Defacing Duskmage: the front face's trigger only PREPARES the card; the
    "Draw two cards" belongs to the spell face across the " // "."""
    e = gp.event_payoffs({"name": "Defacing Duskmage // Vandal's Edit",
                          "type_line": "Creature — Dog Warlock // Instant",
                          "oracle_text": "Deathtouch\nWhenever an opponent draws their second card "
                                         "each turn, this creature becomes prepared. // "
                                         "Draw two cards. Each player loses 2 life."})
    assert e["opponent_second_draw_our_draw"] == 0
    m = gp.event_payoffs({"name": "Faerie Mastermind", "type_line": "Creature — Faerie Rogue",
                          "oracle_text": "Flash\nFlying\nWhenever an opponent draws their second "
                                         "card each turn, you draw a card."})
    assert m["opponent_second_draw_our_draw"] == 1


@pytest.mark.slow
@requires_data
@requires_deck
def test_what_we_draw_off_opponents_scales_with_the_seats(monkeypatch):
    """Faerie Mastermind draws once per OPPONENT drawing a second card — at a
    four-player table that is three opponents. Proved by setting the seats to one:
    the swap that adds Mastermind must then be worth fewer cards. Measured
    2026-10-04: Hallcreeper -> Mastermind +0.62 extra cards by T8 at three seats,
    -0.17 at one. Since v1.2.0 (2026-10-06) the deck RUNS Mastermind, so its worth
    is measured by taking it OUT for the Hallcreeper it replaced."""
    from manamap.pilot import diagnostic, goldfish_turn, try_swap
    swap = [("Faerie Mastermind", "Silent Hallcreeper")]

    def gain():
        a = diagnostic.run("sharknado", iterations=1500, seed=5, quiet=True)
        doc, _, _, _ = try_swap.apply_swaps("sharknado", None, swap)
        b = diagnostic.run_on(doc, "sharknado", iterations=1500, seed=5, quiet=True)
        return (a["steam"]["extra_cards_by_turn"]["8"]["rate"]
                - b["steam"]["extra_cards_by_turn"]["8"]["rate"])

    three = gain()
    monkeypatch.setattr(goldfish_turn, "GOLDFISH_OPPONENTS", 1)
    one = gain()
    assert three > one, (three, one)


# ── Treasure off the opponents' draws (2026-10-04) ────────────────────────

def test_the_tithe_and_the_splendor_are_read_and_the_replacement_is_not():
    tithe = {"oracle_text": "Whenever an opponent draws a card, that player may pay {2}. "
                            "If the player doesn't, you create a Treasure token.",
             "type_line": "Enchantment"}
    assert gp.treasure_profile(tithe) == (1, "opponent_draw_tax")
    splendor = {"oracle_text": "Whenever an opponent draws their second card each turn, "
                               "you create a Treasure token.", "type_line": "Enchantment"}
    assert gp.treasure_profile(splendor) == (1, "opponent_second_draw")
    hull = {"oracle_text": "Flash\nIf an opponent would draw a card except the first one they draw "
                           "in each of their draw steps, instead you create a Treasure token.",
            "type_line": "Creature — Human Pirate"}
    assert gp.treasure_profile(hull)[1] == "unmodelled"


@pytest.mark.regression
@requires_data
@requires_deck
def test_an_opponent_who_always_pays_the_tithe_costs_the_deck_its_mana(monkeypatch):
    """BLINDING BY THE ASSUMPTION ITSELF: at a pay rate of 1.0 every opponent pays
    {2} and Smothering Tithe makes nothing, so sharknado (model_treasures on since
    2026-10-04) must read lower than at the stated 0.5."""
    from manamap.pilot import diagnostic, goldfish_turn
    stated = diagnostic.run("sharknado", iterations=1500, seed=5, quiet=True)
    monkeypatch.setattr(goldfish_turn, "TITHE_PAY_RATE", 1.0)
    always = diagnostic.run("sharknado", iterations=1500, seed=5, quiet=True)
    a = stated["output"]["damage_by_turn"]["10"]["rate"]
    b = always["output"]["damage_by_turn"]["10"]["rate"]
    assert a > b, f"Tithe's Treasure should be worth damage by turn ten ({a} vs {b})"


# ── rituals (2026-10-05) ───────────────────────────────────────────────────

def test_the_rituals_are_read_and_the_costly_ones_refused():
    def r(name, text, tl="Instant"):
        return gp.ritual_profile({"name": name, "type_line": tl, "oracle_text": text})
    assert r("Dark Ritual", "Add {B}{B}{B}.") == {"kind": "fixed", "n": 3,
                                                   "colors": frozenset({"B"}), "impulse": 0}
    assert r("Battle Hymn", "Add {R} for each creature you control.")["kind"] == "creatures"
    br = r("Brightstone Ritual", "Add {R} for each Goblin on the battlefield.")
    assert br["kind"] == "typed" and br["type"] == "Goblin"
    jw = r("Jeska's Will", "Choose one. If you control a commander as you cast this spell, you may "
           "choose both instead.\n• Add {R} for each card in target opponent's hand.\n• Exile the "
           "top three cards of your library. You may play them this turn.", "Sorcery")
    assert jw["kind"] == "opp_hand" and jw["impulse"] == 3
    assert r("Mana Geyser", "Add {R} for each tapped land your opponents control.",
             "Sorcery")["kind"] == "opp_tapped_lands"
    # An additional cost or restricted mana is refused, not read as free mana.
    assert r("Infernal Plunge", "As an additional cost to cast this spell, sacrifice a "
             "creature.\nAdd {R}{R}{R}.", "Sorcery") is None
    assert r("Geosurge", "Add {R}{R}{R}{R}{R}{R}{R}. Spend this mana only to cast artifact or "
             "creature spells.", "Sorcery") is None
    assert r("Lightning Bolt", "Lightning Bolt deals 3 damage to any target.") is None


@pytest.mark.regression
@requires_data
@requires_deck
def test_a_ritual_is_cast_when_it_is_the_difference(monkeypatch):
    """PROVED BY BLINDING: sharknado with Mana Geyser and Jeska's Will in the list
    reads more damage by turn ten when the rituals are read than when they are not.
    Measured 2026-10-05: 64.19 against 63.70 at 3,000 games, seed 9. Both rituals
    were in the list from v1.2.0 (2026-10-06) until v1.3.0 (2026-10-19) cut Mana
    Geyser, after which one ritual read within noise of none (94.94 against 95.15)
    — so the test puts Geyser back in a Mountain's slot for the measurement: the
    claim is about the READER, not about which list is sleeved today. v2.1.0
    (2026-10-26) cut Jeska's Will too, so it goes back in a second land's. v2.3.0
    (2026-11-05) left one Mountain, so the second slot is Ferrous Lake: both arms
    run the same doc, so which land makes room changes nothing the test reads."""
    from manamap.pilot import diagnostic, goldfish_library, try_swap
    doc, _, _, _ = try_swap.apply_swaps(
        "sharknado", None, [("Mountain", "Mana Geyser"), ("Ferrous Lake", "Jeska's Will")])
    on = diagnostic.run_on(doc, "sharknado", iterations=1500, seed=9, quiet=True)
    monkeypatch.setattr(goldfish_library, "ritual_profile", lambda card: None)
    off = diagnostic.run_on(doc, "sharknado", iterations=1500, seed=9, quiet=True)
    assert (on["output"]["damage_by_turn"]["10"]["rate"]
            > off["output"]["damage_by_turn"]["10"]["rate"])
