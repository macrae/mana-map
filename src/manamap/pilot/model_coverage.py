"""Pilot: what the goldfish CANNOT see in this deck — BEFORE you run it.

THE MOST EXPENSIVE FAILURE ON THIS BENCH IS A MODEL THAT CANNOT READ THE DECK,
and every instance of it was discovered the same way: after the games.

  * Edgar Markov's EMINENCE mints a token on every other Vampire cast. It was
    not modelled at all, understating bodies at turn ten by 50%, and the deck's
    whole axis was invisible. `deck-audit` had described it in prose the entire
    time.
  * The token doublers doubled Treasures and nothing else, though the code's own
    comment said "Procession-style".
  * `land_colors` read every fetchland as producing NOTHING, so `mana-fit`
    scored a strict improvement as a five-colour regression.

Each cost a full re-run, and in the eminence case a 400-game Forge arm.

Nothing warned first, and the reason is structural: the `*_not_modelled` lists
(`draw_not_modelled`, `treasure_sources_not_modelled`,
`combat_effects_not_modelled`) are only populated for a channel the deck has
ALREADY OPTED INTO. A deck that models nothing reports nothing missing. Measured
across the fleet: SEVEN OF ELEVEN decks set no model flag at all, and every one
of them is silently scored by a model that cannot see combat, draw, sacrifice or
Treasures.

So this command answers the question in the other direction — not "what did the
channel miss" but "what would this deck need, and is it switched on".

THREE STATES PER CARD, and the middle one is the point:

  seen       a channel reads it, and that channel is ON
  DARK       a channel would read it, and that channel is OFF  <- the trap
  invisible  no channel reads it at all; the model knows only its mana cost

`invisible` is not a defect on its own — a removal spell in a resource model is
correctly invisible. A large DARK count is the thing that invalidates a run.
"""

import json
import re

from manamap.pilot.common import deck_file, expand_copies, load_deck_cards
from manamap.pilot.goldfish_profiles import is_death_engine


#: channel -> the `goldfish_targets.json` flag that switches it on. None means
#: the channel is always read, so a card it sees is never DARK.
CHANNELS = {
    "mana": None,
    "bodies": None,
    "tutor": None,
    "target": None,
    "treasure": "model_treasures",
    "combat": "model_combat",
    "draw": "model_draw",
    "sacrifice": "model_sacrifice",
    "drain": "model_drain",
    "attack_enabler": "model_commander_attack_tutor",
    "discard": "model_discard",
    # THE GRAVEYARD AND OWN-DEATH READERS (2026-11-07/08): loaders, reanimation, discard
    # tutors, recurring bodies, no-mana casts, Mazirek's counters and the clamp — every one
    # acts only under Meren's commander declaration. It sat in NOT_A_CHANNEL for two days,
    # so Persist and Reanimate read INVISIBLE while the turn loop cast them every game; the
    # blind gate in `try` made that lie expensive, which is how it surfaced.
    "recursion": "model_commander_recursion",
    # DISCOVER N, read on an instant or sorcery and ALWAYS ON, like `tutor`
    # beside it: it is card selection, it needs no authored rate, and a deck
    # without the keyword never reaches the branch, so nothing else moves.
    "discover": None,
    # CASCADE, the card's own keyword (2026-10-11). Always on for the reason
    # discover is: card selection with no authored rate, and a deck without
    # the keyword never reaches `_cascade`. Grants are not read.
    "cascade": None,
    # APPROACH OF THE SECOND SUN (2026-11-23): an alternate win the turn loop casts twice and
    # wins on, under the deck's `model_approach` declaration.
    "approach": "model_approach",
    # CALL THE SPIRIT DRAGONS (2026-11-27): an alternate win read off the board at our upkeep,
    # always on -- a list without the card never reaches it.
    "spirit_dragons": None,
    # HELIOD'S FLASH WINDOW (2026-11-23): Howling Mine, Forced Fruition, Folio, Vision Skeins,
    # Scroll Rack, Sensei's Top and Dig Through Time, played in the opponents' turns under the
    # commander's `model_commander_flash_discount` declaration.
    "flash_window": "model_commander_flash_discount",
    # NO MAXIMUM HAND SIZE (2026-11-25): the cleanup step is a rule every deck has, but the one
    # card class that ACTS on it -- Library of Leng, Reliquary Tower, Thought Vessel -- is cast by
    # the draw loop only under `model_hand_limit` (goldfish_turn: "Cast, or the limit it lifts is
    # never lifted"). No channel listed it, so Leng read INVISIBLE on a deck with the flag on.
    # ALWAYS READ, NOT FLAGGED: with `model_hand_limit` off no hand in the model has a maximum, so
    # the card's text is moot rather than unread -- flagging it turned Reliquary Tower and Thought
    # Vessel DARK on three decks where nothing was missing (the fleet sweep, 2026-11-25).
    "hand_limit": None,
    # THE LANDS IN THE GRAVEYARD (2026-12-17, Glarb): lands played from the graveyard, a land
    # spell's regrowth, a tap-to-surveil, under the deck's `model_lands` declaration.
    "lands": "model_lands",
}

#: `model_colors` defaults to TRUE where the other four default to False, so it
#: is not a channel in the same sense — a deck cannot forget to turn it on.
DEFAULT_ON = ("model_colors",)

#: FLAGS THAT ARE NOT A CASTING CHANNEL, each with the reason it is not.
#:
#: A card is DARK when it feeds a channel whose flag is off. These three gate
#: something other than a channel, so a card cannot be dark on them — but they
#: were in no channel and in no exemption either, which made them invisible to
#: the command whose entire job is naming what the model cannot see.
#:
#: `test_every_model_flag_is_visible_to_model_coverage` derives the flag list
#: from `run()`, so a new one fails until it is classified here or above. That
#: matters because the two worst measurement errors this project has had were
#: both a commander ability the model did not read: eminence absent entirely,
#: and the attack tutor firing 5.70 times a game against Forge's 1.22.
NOT_A_CHANNEL = {
    # A TRIGGER, not a cast. `model_deaths` decides whether creatures die at
    # all; the cards that PAY OFF a death are already covered by `sacrifice`
    # and `drain`, and a death payoff with no outlet is dark on those.
    "model_deaths": "gates a game event, not a casting channel",
    # A RULE OF THE GAME (CR 514.1), not a card's channel: every deck has a cleanup step
    # whether or not it declares one. Opt-in so a deck keeps its figures until it is re-read.
    # The cards that lift it are read by the always-on `hand_limit` channel above.
    "model_hand_limit": "the cleanup step, a rule rather than a casting channel",
    # SPELLBOOK'S INFINITE LINES (2026-11-09): a game-ending EVENT read off the board, not a
    # casting channel; the pieces are cast by the channels that already read them.
    "model_combos": "a deck-level event (an assembled infinite), not a casting channel",
    # DRAGONS OF EVERY COLOUR (2026-11-27, ur-dragon): a board REPORT -- how many of the five
    # colours different Dragons cover each upkeep -- not a casting channel.
    "model_dragon_colours": "a board report (Dragons covering the five colours), not a casting channel",
    # ONE CARD IN THE CORPUS EACH. Declared per deck rather than parsed,
    # because a commander ability only one card has is not a pattern — see
    # zur-enchantress, where modelling both of Zur's abilities took kill-by-t8
    # from 0.153 to 0.327 on an unchanged 99.
    "model_commander_animate": "a per-deck commander declaration, not a channel",
    "model_commander_combat_reveal": "a per-deck commander declaration, not a channel",
    # ZADA, HEDRON GRINDER, and she is the only card in the corpus with the
    # ability. What the copies multiply is the spell's DRAW, so the cards that
    # FEED this are already covered by `draw` and a fodder spell whose draw is
    # unreadable is dark there — which is the honest place for it. The flag
    # itself multiplies an existing channel rather than opening a new one.
    "model_commander_copy": "a per-deck commander declaration that multiplies "
                            "the draw channel, not a channel of its own",
}


#: The trigger values `goldfish`'s turn loop actually branches on. Anything
#: else — the "unmodelled" sentinel above all — produces no Treasure whatever
#: the flag says, so it cannot be DARK on this channel. Kept beside CHANNELS
#: rather than imported from goldfish so that adding a trigger there without
#: teaching this module about it fails a test instead of going quiet.
#: The Blood triggers the turn loop actually credits. `combat` and
#: `unmodelled` are READ and not acted on -- a Blood made by connecting is
#: one a blocker can prevent, and this model has no blockers.
_MODELLED_BLOOD_TRIGGERS = ("etb", "per_opponent", "spell")
_MODELLED_TREASURE_TRIGGERS = frozenset({"upkeep", "landfall", "etb", "cast",
                                         # 2026-10-04: Smothering Tithe, Gleaming Splendor
                                         "opponent_draw_tax", "opponent_second_draw"})

#: Proliferate timings the turn loop applies (`goldfish_turn._register_statics` and the land
#: drop); "cast" and "other" are read and not applied, and "activated" only when its cost is
#: one the loop pays (`proliferate_cost` not None: mana, tap, discard). A test holds it to the loop.
READ_PROLIFERATE = frozenset({"landfall", "etb", "activated"})


#: AN EQUIPMENT'S HIT, ONE HOME (2026-11-25). `_engine_permanent` casts a bodiless combat
#: trigger on any of these under model_combat, and `never_cast` mirrored them since 2026-11-06 --
#: but `channels_for` did not, so Fireshrieker (double strike) and Mask of Memory (draw two on a
#: hit) read INVISIBLE on sharknado while the turn loop cast and equipped both every game, and
#: `try` withheld its rows on them. Both mirrors read this tuple now.
EQUIP_HIT_KEYS = ("attack_draw", "attack_damage", "attack_mana", "attack_treasure",
                  "equip_power", "equip_double_strike")


def _experience_read(profile):
    """The experience economy the turn loop applies (2026-11-08): Toph's landfall,
    Constrictor's and Vorinclex's replacements, a landfall or ETB proliferate."""
    xp = profile.get("experience") or {}
    return bool(xp.get("landfall_experience") or xp.get("player_plus")
                or (xp.get("player_times") or 1) > 1 or bool(xp.get("earthbend"))
                or (xp.get("proliferate") in READ_PROLIFERATE
                    and (xp.get("proliferate") != "activated" or xp.get("proliferate_cost"))))


def _nonzero(profile, keys):
    return any((profile or {}).get(k) for k in keys)


def channels_for(profile):
    """Every channel this card's text would feed, flags ignored."""
    found = set()
    if profile["is_land"] or profile["produces"] or profile.get("land_mana_bonus") or profile["reduces"] \
            or profile.get("reduces_pips") \
            or profile["scales_with_colors"] or profile.get("ritual") or profile.get("land_ramp"):
        found.add("mana")
    if profile["creature_bodies"] or profile["bodies"]:
        found.add("bodies")
    _ly = (profile.get("engine") or {}).get("land_yard") or {}
    if _ly.get("play") or _ly.get("regrowth") or _ly.get("tap_surveil") \
            or (profile.get("engine") or {}).get("landfall") \
            or (profile.get("engine") or {}).get("land_return"):
        found.add("lands")
    if profile["tutor"]:
        found.add("tutor")
    # ONLY A TRIGGER THE TURN LOOP ACTS ON. `treasure_trigger` is a string, and
    # one of its values is the sentinel "unmodelled" — which is TRUTHY, so a
    # card the parser explicitly gave up on was counted as feeding this channel.
    # The consequence is the opposite of the one this module exists to prevent:
    # it told the pilot to set `model_treasures` on cards that produce nothing
    # either way, and inflated the DARK count — the figure this file calls "the
    # thing that invalidates a run".
    #
    # Measured across the fleet on 2026-09-04: 21 cards in 7 decks, including
    # BOTH of zur-enchantress's, where flipping the flag returned byte-identical
    # figures and a hoard of 0.0 at every turn. Goldspan Dragon and Old Gnawbone
    # are in the same state on ur-dragon, whose nonzero hoard comes from its
    # OTHER treasure sources entirely.
    #
    # Such a card is INVISIBLE — no channel reads it — not DARK.
    if profile["treasure_trigger"] in _MODELLED_TREASURE_TRIGGERS \
            or profile["treasure_bonus"] or profile["treasure_doubler"] \
            or profile["token_doubler"]:
        found.add("treasure")
    if _nonzero(profile.get("combat"), (
            "etb_damage_self_power", "etb_damage_count", "etb_damage_fixed",
            "etb_life_loss_fixed", "token_created_life_loss", "etb_token_bodies",
            "etb_copy", "power", "cast_token_bodies", *EQUIP_HIT_KEYS,
            # Inti's discard on the swing (2026-11-25), with the reading.
            "attack_discard_counter",
            # THE THIRD DRIFT OF THIS MIRROR. Mass animation (Starfield of Nyx,
            # Opalescence) is consumed under `model_combat` and had been since
            # 2026-09-03; the key was never listed here, so the one card that
            # makes forty enchantments into bodies read as INVISIBLE on the
            # branch built around it, and the fleet test could not see it
            # because that test asks whether a modelled effect is applied,
            # not whether an applied effect is reported. Found on best-v1.
            "mass_animate_threshold",
            # Poison, added with the fields (2026-09-10): infect and toxic are
            # bodies too, so this only matters for the per-attacker ping.
            "infect", "toxic", "attack_ping_per_attacker",
            # Team haste (2026-09-11), listed with the channel.
            "team_haste", "attack_token_scales",
            "spell_damage_greatest_power", "cast_damage",
            # THE FOURTH DRIFT OF THIS MIRROR, and the most expensive so far.
            # A spell that token-copies a target creature read as INVISIBLE, so
            # `model-coverage` could not warn that the four such cards in mono-
            # red were unpriced — and a `candidates` sweep ranked the best card
            # a Zada deck can run at exactly zero, indistinguishable from a card
            # that does not help. Seven passes of that sweep built a branch
            # around "lean into Zada" without one of them.
            "spell_token_copy",
            # A static lord or anthem (2026-10-05), listed with the channel.
            "static_lord",
            # THE PUMP LOOP'S KEYS, 2026-10-11. goldfish_turn's pump loop casts
            # on every one of these and `_try_untap` on the last; only the
            # token copy had been listed, so Haze of Rage read as invisible.
            "spell_pump_single", "spell_pump_team", "spell_pump_team_greatest", "spell_counters",
            "spell_double_strike", "spell_power_to_each_opponent",
            "spell_extra_combat", "spell_untap",
            # With their channels, 2026-11-04.
            "spell_team_double_strike", "power_scales", "prowess")) \
            or ((profile.get("combat") or {}).get("team_damage_multiplier") or 1) > 1 \
            or _nonzero(profile.get("engine"), (
                "cast_team_pump", "cast_token_x", "draw_pump", "cast_double_strike_cost")) \
            or (profile.get("engine") or {}).get("equip_haste") is not None \
            or ((profile.get("combat") or {}).get("spell_power_multiplier") or 1) > 1 \
            or (profile.get("counter_mod") or {}).get("plus") \
            or ((profile.get("counter_mod") or {}).get("times") or 1) > 1 \
            or (profile.get("damage_bonus") or {}).get("amount") \
            or (profile.get("face_damage") or {}).get("kind"):
        found.add("combat")
    if (profile.get("draw") or {}).get("spell_draw_hand") is not None:
        found.add("draw")       # Live Long and Prosper (2026-11-27): 0 means "equal to the hand"
    if _nonzero(profile.get("draw"), (
            "etb_draw", "spell_draw", "recurring_draw", "arrival_draw",
            # Pre-existing drift folded in: cast_draw and the X path were
            # read by the loops and never listed here.
            "cast_draw", "x_draw_multiplier",
            # 2026-09-11: draw for greatest power, draw per type on entry.
            "spell_draw_greatest_power", "etb_draw_per_type",
            "spell_draw_greatest_mv", "life_gain_paid_draw",
            # Smuggler's Share (2026-11-25), with the reading.
            "end_step_opp_two_draws",
            # League Guildmage's wheel copy (2026-11-26), with the reading.
            "spell_copy_x_pips", "sac_regrow_spell", "etb_hand_redraw",
            "spell_no_max_hand_one_turn",
            # THE FOURTH DRIFT OF THIS MIRROR, and the file predicted it two
            # channels up. `activated_draw` and `draw_multiplier` shipped on
            # 2026-09-14 and were taught to `never_cast` — which asks whether a
            # card would be CAST — but not to `channels_for`, which asks whether
            # the model reads it at all. So Teferi's Ageless Insight reported as
            # INVISIBLE, "no channel reads it; only its mana cost is known",
            # while the same model measured it at +2.95 extra cards by turn ten
            # on the deck built around it.
            #
            # The fleet test cannot catch this one either, for the reason the
            # combat comment gives: it asks whether a modelled effect is
            # APPLIED, not whether an applied effect is REPORTED. Found by the
            # deck-engineer, which read both figures in one sitting and said
            # they could not both be true.
            "activated_draw")) or (profile.get("draw") or {}).get("draw_multiplier", 1) > 1 \
            or _nonzero(profile.get("engine"), ("activation_discount", "copy_entry")) \
            or profile.get("draw_trigger_doubler") \
            or _nonzero(profile.get("spell_count"), ("etb_yard_spell", "etb_free_yard_cast")):
        # Krang (2026-11-25); Thor's and Torrential Gearhulk's spell back from the graveyard
        # (2026-11-27), each with the reading.
        found.add("draw")
    # THE DISCARD CHANNEL: a wheel, a loot's rider, or a payoff on a discard
    # or a draw. Named keys, never the dict's truthiness.
    if _nonzero(profile.get("draw"), ("wheel_draws", "spell_discard",
                                      # The wheel a PERMANENT carries, added
                                      # with the channel (2026-09-13) rather
                                      # than in the session that notices the
                                      # mirror has drifted for a third time.
                                      "activated_wheel",
                                      # A Blood token is a DISCARD engine: its
                                      # cost pitches a card and its effect draws
                                      # one, which is what both commanders here
                                      # charge for. Listed with the channel.
                                      "activated_draw_discards")) \
            or (profile.get("blood") or (0, None))[1] in _MODELLED_BLOOD_TRIGGERS \
            or any(v for k, v in (profile.get("artifact_sac") or {}).items()
                   if k != "unmodelled") \
            or any(v for k, v in (profile.get("event") or {}).items() if k != "unmodelled") \
            or _nonzero(profile.get("engine"), ("cast_loot", "loyalty_loot", "cycling", "end_step_wheel")) \
            or profile.get("discard_to_top"):     # Library of Leng's redirect (2026-11-25)
        found.add("discard")
    # A SACRIFICE THAT IS THE COST OF THE CARD'S OWN WHEEL (Magus of the Wheel) is paid by
    # `_fire_engine_wheels`, which takes the body with it under the discard channel; it is not a
    # death the sacrifice channel arranges (2026-11-25: Magus read DARK on sharknado for it).
    _own = profile.get("own_death") or {}
    _wheel_cost = (profile.get("draw") or {}).get("activated_wheel_sacs_self")
    if profile["sac_outlet"] or (_own.get("self_sac") and not _wheel_cost) or any(_own.get(k) for k in (
            # the deaths a card causes among our own creatures (2026-11-07). The clamp joined
            # 2026-11-11, when the loop started clamping under `model_sacrifice` and not under
            # Meren's declaration alone; before that, crediting it here said goblin-storm's
            # Skullclamp was read when nothing killed with it.
            "self_edict", "clamp")) or _nonzero(profile.get("death"), (
            # `death_damage` listed WITH the field, not after somebody hits the
            # gap the expensive way. Pashalik Mons and Boggart Shenanigans read
            # as invisible while the deck's whole conversion was bodies dying.
            "death_drain", "death_draw", "death_treasure", "death_damage")) \
            or profile.get("death_trigger_doubler"):
        # Teysa Karlov / Drivnod multiply the death payoffs (2026-11-11).
        found.add("sacrifice")
    # Named keys, not the truthiness of the dict — `drain` carries an
    # "unmodelled" sentinel like `draw` does, and reading the dict as a whole
    # would repeat the treasure bug fixed in dfe72f9 one channel over.
    if profile.get("attack_enabler"):
        found.add("attack_enabler")
    if _nonzero(profile.get("drain"), (
            "payoff_equal", "payoff_fixed", "gain_recurring",
            "gain_per_enchantment", "gain_per_creature",
            "drain_recurring", "drain_per_enchantment",
                        "gain_team_counters", "gain_self_counter",
            # ADDED WITH THE FIELDS THEMSELVES, and only because the fleet
            # test failed first. This mirror has now drifted twice — once
            # for `model_deaths`, once here — and both times the guard
            # caught it inside the hour. That is the argument for the
            # guard, not against the mirror.
            "drain_etb", "gain_etb", "drain_per_type", "gain_per_type", "lifelink")):
        found.add("drain")
    yard, own, rec = (profile.get("yard") or {}), (profile.get("own_death") or {}), \
        (profile.get("recurring") or {})
    # A FLASHBACK SPELL'S YARD CAST IS NOT RECURSION (2026-11-25). `cast_from_yard` matches
    # flashback's reminder text ("You may cast this card from your graveyard for its flashback
    # cost"), but the turn loop casts a flashback wheel or draw spell from `flashback_yard` under
    # the discard and draw channels (`_fire_wheels`), never under Meren's declaration -- so Echo of
    # Eons read DARK on sharknado while its flashback fired every game it was discarded.
    _flashback = (profile.get("engine") or {}).get("flashback")
    if (yard.get("reanimate") or yard.get("to_yard") or yard.get("discard_tutor")
            or own.get("no_mana") or (own.get("cast_from_yard") and not _flashback)
            or own.get("sac_team_counter")
            # the self-feeding bodies (2026-11-23, study 010): dies as it enters, exploit,
            # tokens that sacrifice themselves -- applied under Meren's declaration only
            or own.get("dies_on_entry") or own.get("self_sac_tokens")
            or own.get("exploit") is not None
            or rec.get("upkeep") or rec.get("end_step") or rec.get("return_cost")
            or rec.get("return_landfall")
            or _experience_read(profile)):
        found.add("recursion")
    # AN X TEAM PUMP (Craterhoof, Overwhelming Stampede, Pathbreaker Ibex) is read under
    # `model_combat` on any deck since 2026-12-17 (Glarb's Q093); it was Meren's alone.
    if own.get("team_pump_x"):
        found.add("combat")
    if profile.get("approach"):
        found.add("approach")
    if (profile.get("engine") or {}).get("spirit_dragons_win"):
        found.add("spirit_dragons")
    if any((profile.get("window") or {}).get(k) for k in (
            "static_extra", "fruition", "folio", "spell_each_draw", "scroll_rack", "top", "dig",
            "target_draw", "self_bounce", "trisk", "x_pinger")):
        found.add("flash_window")
    if (profile.get("engine") or {}).get("token_anthem") \
            or (profile.get("engine") or {}).get("token_replace") \
            or (profile.get("engine") or {}).get("etb_trigger_doubler") \
            or (profile.get("engine") or {}).get("type_trigger_doubler") \
            or (profile.get("engine") or {}).get("sneak_attack") \
            or (profile.get("engine") or {}).get("etb_discover_cap") \
            or (profile.get("engine") or {}).get("etb_tutor_dragons"):
        found.add("combat")     # Intangible Virtue, Divine Visitation (2026-11-27); Panharmonicon,
        #                         Sneak Attack, Breaching Dragonstorm (2026-11-28)
    if (profile.get("engine") or {}).get("token_entry_ladder"):
        found.add("draw")       # Belladonna Took's life, card and counters (2026-11-27)
    if (profile.get("engine") or {}).get("draw_counter_token"):
        found.add("bodies")     # a token per eight cards drawn (Ominous Seas, 2026-11-27)
    if (profile.get("engine") or {}).get("extra_land_drops"):
        found.add("mana")       # an extra land drop each turn (Wayward Swordtooth, 2026-11-27)
    if profile.get("discover_n") or (profile.get("engine") or {}).get("end_step_discover") \
            or (profile.get("engine") or {}).get("cast_power_discover") \
            or (profile.get("engine") or {}).get("upkeep_reveal_cast") \
            or (profile.get("engine") or {}).get("etb_discover") \
            or (profile.get("combat") or {}).get("attack_discover"):
        found.add("discover")
    if profile.get("cascade"):
        found.add("cascade")
    if profile.get("no_max_hand"):
        found.add("hand_limit")
    return found


#: What each casting loop in `goldfish.simulate_once`'s main phase selects on.
#: MIRRORS the loops; it does not replace them, and the fleet assertion in
#: `tests/test_pilot_model_coverage.py` is what keeps the mirror honest.
#:
#: This exists because a card can be READ correctly and never PLAYED. Every
#: loop selects on a channel — draws, ramps, makes Treasure, has a body — and a
#: card matching none of them sits in hand for ten turns while its profile says
#: exactly what it would have done. `goldfish.py` already carries a comment
#: about patching that once for damage doublers ("read correctly and never
#: cast"); the fleet sweep on 2026-09-04 found two more classes.
def never_cast(profile, flags):
    """True when no casting loop would ever select this card.

    NOT a defect on its own: a counterspell should never be cast in a goldfish,
    and most of the 26% of the fleet this matches is exactly that. The defect is
    a card that is never cast AND feeds a channel that is switched ON — the
    model understands it, was told to look, and never puts it on the table.
    """
    if profile["is_land"] or profile["bodies"] > 0 or profile["produces"] > 0 \
            or profile.get("land_mana_bonus") \
            or profile["tutor"] or profile["reduces"] \
            or profile.get("ritual") \
            or profile.get("land_ramp") \
            or profile.get("discover_n") \
            or (profile.get("engine") or {}).get("end_step_discover") \
            or (profile.get("engine") or {}).get("extra_land_drops") \
            or (flags.get("model_lands") and (((profile.get("engine") or {}).get("land_yard") or {})
                                              .get("play") or ((profile.get("engine") or {})
                                                              .get("land_yard") or {}).get("regrowth")
                                              or (profile.get("engine") or {}).get("landfall")
                                              or (profile.get("engine") or {}).get("land_return"))) \
            or (profile.get("engine") or {}).get("cast_power_discover") \
            or (profile.get("engine") or {}).get("upkeep_reveal_cast") \
            or (profile.get("engine") or {}).get("etb_discover") \
            or (profile.get("engine") or {}).get("draw_counter_token") \
            or (profile.get("engine") or {}).get("token_anthem") \
            or (profile.get("engine") or {}).get("token_replace") \
            or (profile.get("engine") or {}).get("etb_trigger_doubler") \
            or (profile.get("engine") or {}).get("type_trigger_doubler") \
            or (profile.get("engine") or {}).get("sneak_attack") \
            or (profile.get("engine") or {}).get("etb_discover_cap") \
            or profile.get("cascade") \
            or (profile.get("approach") and flags.get("model_approach")) \
            or (profile.get("engine") or {}).get("spirit_dragons_win") \
            or (flags.get("model_commander_flash_discount") and any(
                (profile.get("window") or {}).get(k) for k in (
                    "static_extra", "fruition", "folio", "scroll_rack", "top")
                + (("spell_each_draw", "dig", "target_draw", "self_bounce", "x_pinger")
                   if flags.get("model_approach") else ()))):
        # the discover / cascade loops cast it (2026-10-11); the Approach loop (2026-11-23)
        return False
    cb = profile.get("combat") or {}
    if flags.get("model_combat"):
        if any((cb.get("etb_damage_self_power"), cb.get("etb_damage_count"),
                cb.get("etb_damage_fixed"), cb.get("etb_token_bodies"),
                cb.get("etb_copy"), (cb.get("team_damage_multiplier") or 0) > 1,
                # goldfish casts a mass animator on sight under model_combat
                # (`if model_combat and c["combat"]["mass_animate_threshold"]`);
                # added here in the same edit as the channel, because the fleet
                # test failed the moment the channel alone was taught.
                cb.get("mass_animate_threshold"), cb.get("attack_ping_per_attacker"),
                # a bodiless combat trigger (an Equipment's hit) is cast by
                # `_engine_permanent` since 2026-11-06
                *(cb.get(k) for k in EQUIP_HIT_KEYS),
                # a haste enabler is cast by the combat-payoff loop
                cb.get("team_haste"), cb.get("cast_damage"),
                cb.get("spell_damage_greatest_power"),
                # a noncreature anthem is cast by its own loop once there is a
                # board (2026-10-05); a creature lord is a body and cast anyway
                cb.get("static_lord"),
                # THE PUMP LOOP, mirrored key for key (goldfish_turn's
                # `if model_combat and battlefield:` pump loop), and the
                # untapper `_try_untap` casts between combats. Only the token
                # copy had been listed, so every pump in the fleet read as
                # never cast while the loop cast it (2026-10-11).
                cb.get("spell_pump_single"), cb.get("spell_pump_team"),
                cb.get("spell_pump_team_greatest"),
                cb.get("spell_counters"), cb.get("spell_double_strike"),
                (cb.get("spell_power_multiplier") or 1) > 1,
                cb.get("spell_power_to_each_opponent"),
                cb.get("spell_extra_combat"), cb.get("spell_token_copy"),
                cb.get("spell_untap"), cb.get("spell_team_double_strike"),
                # `_engine_permanent`'s engines, mirrored (2026-11-04).
                (profile.get("engine") or {}).get("cast_team_pump"),
                (profile.get("engine") or {}).get("draw_pump"),
                (profile.get("engine") or {}).get("equip_haste") is not None,
                (profile.get("engine") or {}).get("cast_double_strike_cost") is not None)):
            return False
        if cb.get("extra_combat_cost") is not None or cb.get("extra_combat_free"):
            return False
        # Mirrors goldfish_turn's `_engine_permanent` (2026-10-11).
        cm = profile.get("counter_mod") or {}
        if cm.get("plus") or (cm.get("times") or 1) > 1:
            return False
        # Mirrors goldfish_turn's burn loop (`_is_burn`), 2026-10-11.
        if (profile.get("face_damage") or {}).get("kind"):
            return False
    # `_engine_permanent` again: these ask no flag beyond what they say (2026-11-04).
    _eng = profile.get("engine") or {}
    if _eng.get("activation_discount") or _eng.get("copy_entry"):
        return False
    if _eng.get("cast_token_x") and (flags.get("model_combat") or flags.get("model_draw")):
        return False
    # CYCLING IS NOT A CAST, and it is what the card is used for: `_cycle_what_is_left`.
    if flags.get("model_draw") and flags.get("model_discard") \
            and (_eng.get("cast_loot") or _eng.get("loyalty_loot") or _eng.get("cycling")
                 or _eng.get("end_step_wheel")):
        return False
    # Gated like goldfish_turn's `_engine_permanent`: combat OR discard.
    if (flags.get("model_combat") or flags.get("model_discard")) \
            and (profile.get("damage_bonus") or {}).get("amount"):
        return False
    if flags.get("model_treasures") and (profile["treasure_doubler"]
                                         or profile["treasure_bonus"]):
        return False
    # The draw loop casts a no-maximum-hand-size card under model_hand_limit (goldfish_turn:
    # "Cast, or the limit it lifts is never lifted"); mirrored 2026-11-25, Library of Leng.
    if flags.get("model_hand_limit") and profile.get("no_max_hand"):
        return False
    # ...and under model_discard for its redirect (the same draw loop's condition).
    if flags.get("model_discard") and profile.get("discard_to_top"):
        return False
    if flags.get("model_draw") and _nonzero(profile.get("draw"), (
            "spell_draw", "etb_draw", "recurring_draw", "arrival_draw", "cast_draw",
            "x_draw_multiplier",
            "spell_draw_greatest_power", "etb_draw_per_type",
            "spell_draw_greatest_mv", "life_gain_paid_draw", "end_step_opp_two_draws",
            "spell_copy_x_pips", "sac_regrow_spell")):
        return False
    if flags.get("model_draw") and (profile.get("draw") or {}).get("spell_draw_hand") is not None:
        return False
    # A wheel is selected by the draw loop under model_discard; a payoff
    # permanent by the engine loop.
    # A BLOOD MAKER IS CAST FOR THE BLOOD, and a rock that cashes itself in for
    # a card is cast for the card. Both ship here in the same commit as their
    # channel rather than in the session that notices the deck never played
    # them -- the rule the `activated_wheel` line below was written under, and
    # the failure this file exists to catch.
    # A DRAW YOU BUY AND A DRAW DOUBLER ARE DRAW CARDS. Gating them on
    # `model_discard` as well was wrong: heliod runs two doublers with
    # model_draw ON and model_discard OFF, so the model priced both and no loop
    # would have cast either. Blood keeps the pair — cracking one is a discard
    # AND a draw, and a deck that has not opted into discard cannot be paid.
    if flags.get("model_draw") and (
            _nonzero(profile.get("draw"), ("activated_draw",))
            or ((profile.get("draw") or {}).get("draw_multiplier") or 1) > 1):
        return False
    if flags.get("model_discard") and flags.get("model_draw") and (
            (profile.get("blood") or (0, None))[1] in _MODELLED_BLOOD_TRIGGERS
            or any(v for k, v in (profile.get("artifact_sac") or {}).items()
                   if k != "unmodelled")):
        return False
    if flags.get("model_discard") and (
            _nonzero(profile.get("draw"), ("wheel_draws", "activated_wheel"))
            or any(v for k, v in (profile.get("event") or {}).items() if k != "unmodelled")):
        return False
    if flags.get("model_drain") and (_nonzero(profile.get("drain"), (
            "payoff_equal", "payoff_fixed", "gain_recurring",
            "gain_per_enchantment", "gain_per_creature",
            "drain_recurring", "drain_per_enchantment",
                        "gain_team_counters", "gain_self_counter",
            # ADDED WITH THE FIELDS THEMSELVES, and only because the fleet
            # test failed first. This mirror has now drifted twice — once
            # for `model_deaths`, once here — and both times the guard
            # caught it inside the hour. That is the argument for the
            # guard, not against the mirror.
            "drain_etb", "gain_etb", "drain_per_type", "gain_per_type"))
            or (profile.get("drain") or {}).get("lifelink")):
        return False
    if flags.get("model_sacrifice") and profile.get("sac_outlet"):
        return False
    # A CLAMP (2026-11-07), mirroring `_engine_permanent` in the same commit.
    if (flags.get("model_commander_recursion") or flags.get("model_sacrifice")) \
            and (profile.get("own_death") or {}).get("clamp"):
        return False
    # …and the reanimation spells, which the loop casts under the same declaration (2026-11-09:
    # they joined the `recursion` channel and the fleet guard caught the mirror one step behind).
    if flags.get("model_commander_recursion") and ((profile.get("yard") or {}).get("discard_tutor")
                                                   or (profile.get("yard") or {}).get("to_yard")
                                                   or (profile.get("yard") or {}).get("reanimate")):
        return False
    # DEATH ENGINES. Added when `model_deaths` shipped and NOT at the same time
    # as goldfish's own casting predicate — the fleet test caught the drift
    # within the hour, which is the whole reason it exists. A mirror that is
    # only checked by hand is a mirror that is wrong.
    # THE MIRROR DRIFTED A THIRD TIME, on 2026-09-28, when `death_damage` shipped:
    # this listed the fields by name and the new one was not among them, so
    # Boggart Shenanigans read as never-cast on a deck that had switched the
    # channel ON. ONE PREDICATE, ONE HOME — both sides now ask
    # `is_death_engine`, which is the only thing that knows every death payoff,
    # so adding the next field cannot desynchronise them.
    if (flags.get("model_deaths") or flags.get("model_sacrifice")) \
            and is_death_engine(profile.get("death") or {}):
        return False
    # An attack enabler is only meaningful where a commander attack trigger is
    # declared; there it is the card that lets the engine start at all.
    if flags.get("model_commander_attack_tutor") and profile.get("attack_enabler"):
        return False
    return True


def silent_losses(slug, branch=None):
    """`[(name, [channels])]` — cards that feed an ACTIVE channel and are never
    cast. This list must be EMPTY; anything in it is a measured effect the model
    computes and then never gets the chance to apply."""
    import json as _json

    from manamap.pilot import goldfish
    from manamap.pilot.common import deck_dir

    path = deck_dir(slug, branch) / "goldfish_targets.json"
    if not path.exists():
        return []
    flags = _json.loads(path.read_text(encoding="utf-8"))
    active = {ch for ch, flag in CHANNELS.items()
              if flag is None or flags.get(flag)}
    out = []
    for card in load_deck_cards(slug, branch).get("cards", []):
        p = goldfish.classify(card)
        if not never_cast(p, flags):
            continue
        feeds = channels_for(p) & active
        if feeds:
            out.append((card["name"], sorted(feeds)))
    return out


def declaration(slug, branch=None):
    """`(flags, named)` — which channels the deck switches on, and which cards its
    declared targets name. Read the way `goldfish.run` reads it (`deck_file` falls
    back from a branch to the deck)."""
    targets_doc = {}
    path = deck_file(slug, "goldfish_targets.json", branch)
    if path.exists():
        targets_doc = json.loads(path.read_text(encoding="utf-8")) or {}
    flags = {flag: bool(targets_doc.get(flag))
             for flag in sorted({f for f in CHANNELS.values() if f})}
    named = {name
             for target in (targets_doc.get("targets") or [])
             for need in (target.get("need") or [])
             for name in (need.get("any_of") or [])}
    return flags, named


#: A REPLACEMENT ON A RESOURCE THE MODEL COUNTS — damage, life, counters, tokens,
#: draws — that no reader consumed (2026-10-11). Torbran and Lae'zel both read
#: as SEEN for months while the line that was the whole card went unread: the
#: body put them in the `bodies` channel and nothing asked about the rest. A
#: graveyard or enter-the-battlefield redirect (Goblin Dark-Dwellers, Mox
#: Diamond) touches nothing counted and is left alone; on the 2026-10-11 fleet
#: this flags exactly Bloodletter of Aclazotz, whose life-loss doubler is real
#: and unread.
_UNREAD_REPLACEMENT_RE = re.compile(
    r"[^.\n]*\bwould\b[^.\n]*\b(?:damage|life|counters?|tokens?|draws?)\b"
    r"[^.\n]*\binstead\b[^.\n]*|[^.\n]*\b(?:damage|life|counters?|tokens?|draws?)\b"
    r"[^.\n]*\bwould\b[^.\n]*\binstead\b[^.\n]*", re.I)


#: A DISCARD REDIRECTED OUT OF THE GRAVEYARD (2026-11-25): Library of Leng's "discard it, but you
#: may put it on top of your library instead of into your graveyard". No reader consumes it -- a
#: wheel under Leng is modelled as throwing the hand away -- so a Leng the hand-limit channel reads
#: is PARTIAL, not seen, and `try` says what it missed.
_UNREAD_DISCARD_REDIRECT_RE = re.compile(
    r"[^.\n]*\bdiscard\b[^.\n]*\binstead of into (?:your|its owner's) graveyard\b[^.\n]*", re.I)


def unread_flashback(profile):
    """A flashback the turn loop never casts, or None. `_fire_wheels` casts from `flashback_yard`
    only a wheel or a draw spell (2026-11-04); any other flashback card's second cast is unread --
    Electroduplicate, Seize the Day -- so the card is PARTIAL, not seen (2026-11-25)."""
    fb = (profile.get("engine") or {}).get("flashback")
    draw = profile.get("draw") or {}
    if fb and not (draw.get("wheel_draws") or draw.get("spell_draw")):
        return "Flashback: the turn loop casts only a wheel or a draw spell from the graveyard"
    return None


def unread_replacement(card, profile):
    """The replacement sentence no reader consumed, or None."""
    text = re.sub(r"\([^)]*\)", " ", card.get("oracle_text") or "")
    redirect = _UNREAD_DISCARD_REDIRECT_RE.search(text)
    if redirect and not profile.get("discard_to_top"):
        return redirect.group(0).strip()
    m = _UNREAD_REPLACEMENT_RE.search(text)
    if not m:
        return None
    read = (profile["counter_mod"]["plus"] or profile["counter_mod"]["times"] > 1
            or profile["damage_bonus"]["amount"] or profile["token_doubler"]
            or profile["draw"]["draw_multiplier"] > 1
            or profile["combat"]["team_damage_multiplier"] > 1
            or profile["treasure_bonus"] or profile["treasure_doubler"]
            or profile.get("life_loss_doubler")
            # Divine Visitation's token replacement is read (2026-11-27).
            or (profile.get("engine") or {}).get("token_replace"))
    return None if read else m.group(0).strip()


#: AN ABILITY ON THE CARD (2026-12-13): a trigger ("When", "Whenever", "At the beginning") or an
#: activated ability (a cost, then a colon). Reminder text and quoted grants are stripped first.
_ABILITY_RE = re.compile(
    r"\b(?:When|Whenever|At the beginning)\b[^.\n]*"
    r"|(?:\{[^}]+\}|\bSacrifice\b|\bDiscard\b)[^.:\n]{0,40}:[^.\n]*")
#: WHAT AN UNREAD ABILITY ACTS ON. One that needs an opponent's board, hand or spell is read by
#: nothing in a goldfish with no opponent; the stress tests are where it can be priced.
_OPPONENT_RE = re.compile(
    r"\bopponents?\b|\btarget (?:nonland |nontoken )?(?:permanent|creature|artifact|enchantment|"
    r"player|spell|planeswalker)\b(?! card)|\bdestroy\b|\bexile target\b|\bcounter target\b|"
    r"\beach other creature\b|\bfrom a graveyard\b", re.I)


def _bare(card):
    """The card with its rules text removed: a body and nothing else."""
    bare = dict(card, oracle_text="")
    if bare.get("card_faces"):
        bare["card_faces"] = [dict(f, oracle_text="") for f in bare["card_faces"]]
    return bare


def unread_text(card, profile):
    """BODY READ, ABILITY NOT (2026-12-13). The card has an ability, yet classifying it with its
    rules text removed gives the same profile: the text changed nothing the model reads. Protean
    Hulk read as a 6/6 for ten days on hulk-v1 and `try` called it seen. Returns `(kind, the
    ability)` -- kind `opponent` when the ability acts on an opponent's things, else `text` -- or
    None. A commander ability a deck declares (Zada's copy, `model_commander_copy`) is read by
    the declaration, not the profile, and is never flagged."""
    if "Land" in (card.get("type_line") or ""):
        return None
    text = re.sub(r"\([^)]*\)|\"[^\"]*\"", " ", card.get("oracle_text") or "")
    m = _ABILITY_RE.search(text)
    if not m and not profile.get("removal"):
        return None
    from manamap.pilot import goldfish
    from manamap.pilot.goldfish_profiles import commander_copies_spells
    if card.get("is_commander") and commander_copies_spells(card):
        return None
    # REMOVAL IS READ BY THE BLOCKER STRESS ALONE (2026-12-13): the plain rows have no opponent's
    # creature to remove, so a card whose only read is `removal` is still partly read there.
    _drop = lambda d: json.dumps({k: v for k, v in d.items() if k != "removal"},
                                 sort_keys=True, default=str)
    if _drop(profile) != _drop(goldfish.classify(_bare(card))):
        return None
    ability = m.group(0).strip() if m else next(
        (x.strip() for x in re.split(r"[.\n]", text) if re.search(r"\b(?:destroy|exile)\b", x, re.I)),
        text.strip()[:90])
    if profile.get("removal"):
        return "stress", ability
    ours = re.search(r"\byou control\b|\byour graveyard\b", ability, re.I) and not re.search(
        r"\bopponents?\b", ability, re.I)
    return ("opponent" if _OPPONENT_RE.search(ability) and not ours else "text"), ability


def card_state(card, flags, named=()):
    """One card: which channels could read it, which are on, and its state —
    `seen`, `partial` (seen, but a replacement on a counted resource went
    unread), `dark` (something about it feeds a channel that is OFF) or
    `invisible` (no channel reads it at all). Shared by the coverage report and
    `try`, so a swap screen and this report can never disagree about a card."""
    from manamap.pilot import goldfish
    profile = goldfish.classify(card)
    possible = channels_for(profile)
    # BEING NAMED IN A TARGET GROUP IS NOT BEING READ (2026-11-04). It is what `seen`-by-drawing
    # asks and nothing more: Fiery Emancipation, Mystic Remora, Akroma's Will and seven others
    # read "seen" here for being named, were never cast, and did nothing. "target" is listed so a
    # reader sees the declaration beside what reads the card, and it cannot lift a card out of
    # `invisible` on its own: a card nothing reads has no channel, named or not.
    if card["name"] in named and possible:
        possible.add("target")
    active = {c for c in possible
              if CHANNELS[c] is None or flags.get(CHANNELS[c])}
    # DARK IS PER-CHANNEL, NOT PER-CARD, and getting this wrong hid the
    # whole problem on the first pass: nearly every creature feeds `bodies`,
    # which is always on, so "seen if anything is active" reported gishath —
    # a deck that opts into NOTHING — as 0 dark. A card is dark when
    # ANYTHING about it is not being read, whatever else is.
    state = ("dark" if possible - active
             else "seen" if active else "invisible")
    unread = unread_replacement(card, profile) or unread_flashback(profile)
    unread_kind = "replacement" if unread else None
    # A reader's `unmodelled` mark is NOT used here: it is per reader (the draw reader marks
    # Skullclamp, Kokusho, Smothering Tithe and Rhystic Study, which other channels read), so on
    # the 2026-12-13 fleet it flagged 82 cards, most of them read. Measured, then left out.
    if not unread:
        got = unread_text(card, profile)
        if got:
            unread_kind, unread = got
    if state == "seen" and unread:
        state = "partial"
    # A REMOVAL SPELL NOTHING ELSE READS (2026-12-13, Deadly Rollick): the blocker stress reads
    # it, the plain rows do not. Partly read, so it is named where it is priced.
    if state == "invisible" and profile.get("removal"):
        state, unread_kind = "partial", "stress"
        unread = unread or "removal: read only by the blocker stress, where it clears a chump"
    return {
        "name": card["name"],
        "possible": sorted(possible),
        "active": sorted(active),
        "dark_channels": sorted(possible - active),
        "state": state,
        "unread": unread,
        "unread_kind": unread_kind if state == "partial" else None,
    }


def analyze(slug, branch=None):
    """`{flags, cards, counts}` — what this deck needs and what is switched on."""
    from manamap.pilot import goldfish

    doc = load_deck_cards(slug, branch=branch)
    cards = expand_copies(doc["cards"] if isinstance(doc, dict) else doc)
    # `deck_file`, NOT `deck_dir(slug, branch)` — READS FALL BACK. A branch has
    # its own measurements but not its own AUTHORED files, and `goldfish.run`
    # resolves the declaration exactly this way. Reading the branch directory
    # directly reported ur-dragon@landbase-v1 as 30 cards dark when the deck's
    # declaration (which the simulation actually used) makes it 2 — a coverage
    # report that disagrees with the model it reports on is worse than none.
    flags, named = declaration(slug, branch)
    seen_names, rows = set(), []
    for card in cards:
        if card["name"] in seen_names:
            continue
        seen_names.add(card["name"])
        rows.append(card_state(card, flags, named))

    rows.sort(key=lambda r: (r["state"] != "dark", r["name"]))
    counts = {state: sum(1 for r in rows if r["state"] == state)
              for state in ("seen", "partial", "dark", "invisible")}
    # Which OFF channel is costing the most cards — the thing to switch on first.
    by_channel = {}
    for row in rows:
        if row["state"] != "dark":
            continue
        for channel in row["possible"]:
            if CHANNELS[channel] and not flags.get(CHANNELS[channel]):
                by_channel.setdefault(channel, []).append(row["name"])
    return {"slug": slug, "branch": branch, "flags": flags,
            "cards": rows, "counts": counts, "dark_by_channel": by_channel,
            "distinct": len(rows)}


def headline(report):
    """One line, for a preflight. Empty string when nothing is dark."""
    dark = report["counts"]["dark"]
    partial = report["counts"].get("partial", 0)
    if not dark and not partial:
        return ""
    where = report["slug"] + (f" --branch {report['branch']}"
                              if report["branch"] else "")
    bits = []
    if dark:
        worst = sorted(report["dark_by_channel"].items(),
                       key=lambda kv: (-len(kv[1]), kv[0]))
        parts = ", ".join(f"{len(names)} {channel}" for channel, names in worst)
        bits.append(f"{dark} of {report['distinct']} distinct cards are DARK ({parts})")
    if partial:
        # 2026-12-13: a card whose body is read and whose ability is not is counted here too.
        bits.append(f"{partial} partly read (their rows are a floor)")
    return f"MODEL COVERAGE — {'; '.join(bits)}. `model-coverage {where}` names them."


def _print(report):
    print(f"MODEL COVERAGE — {report['slug']}"
          + (f" @ {report['branch']}" if report["branch"] else "")
          + f"   {report['distinct']} distinct card(s)")
    print("\n  CHANNELS")
    for flag, on in report["flags"].items():
        print(f"    {flag:22} {'ON' if on else 'off'}")
    for flag in DEFAULT_ON:
        print(f"    {flag:22} ON  (defaults on; not something a deck forgets)")

    c = report["counts"]
    print(f"\n  {'seen':10} {c['seen']:>4}   every channel it feeds is switched on")
    print(f"  {'DARK':10} {c['dark']:>4}   it feeds a channel that is OFF — whatever else is on")
    print(f"  {'invisible':10} {c['invisible']:>4}   no channel reads it; only its mana cost is known")
    print(f"  {'PARTIAL':10} {c['partial']:>4}   seen, but part of the card is unread: its rows are a floor")
    why = {"text": "body read, ability not", "opponent": "needs an opponent: price it in a stress test",
           "stress": "removal: priced in the blocker stress only",
           "replacement": "a replacement is unread"}
    for row in report["cards"]:
        if row["state"] == "partial":
            print(f"      {row['name']} ({why.get(row.get('unread_kind'), 'unread')}): "
                  f"\"{row['unread'][:90]}\"")

    if report["dark_by_channel"]:
        print("\n  DARK, BY CHANNEL — this is what would change if you switched it on")
        for channel, names in sorted(report["dark_by_channel"].items(),
                                     key=lambda kv: (-len(kv[1]), kv[0])):
            flag = CHANNELS[channel]
            print(f"\n    {channel}  ({len(names)} card(s)) — set \"{flag}\": true "
                  f"in goldfish_targets.json")
            for name in names[:12]:
                print(f"      {name}")
            if len(names) > 12:
                print(f"      … {len(names) - 12} more")
    else:
        print("\n  Nothing is dark: every channel this deck would use is switched on.")

    print("\n  A CARD IS NOT A DEFECT FOR BEING INVISIBLE. The goldfish models "
          "resource\n  development, so removal and interaction are correctly "
          "invisible to it. A large\n  DARK count is the figure that invalidates "
          "a run — the deck has the cards, and\n  the model was told not to look.")


def history(slug):
    """THE BLIND SPOTS OVER TIME (2026-12-09, roadmap Story 2.6), read from the studies.

    Every study stamps `goldfish_coverage` on the day it was opened, so the record
    already exists; this reads it rather than keeping a second log. `try` writes
    nothing by design, and a history kept beside the studies could disagree with them.
    Returns `{"slug", "studies": [...], "register": [...]}` — one row per study that
    carries a coverage stamp, oldest first, and every card that was ever dark or
    invisible with how many studies it was blind in and when it was last seen blind.
    """
    from manamap.pilot import study
    rows, blind = [], {}
    base = study.studies_dir(slug)
    for path in sorted(base.glob("*.json")) if base.is_dir() else []:
        doc = json.loads(path.read_text(encoding="utf-8"))
        cov = doc.get("goldfish_coverage")
        if not isinstance(cov, dict):
            continue
        when = doc.get("opened") or ""
        dark, invisible = list(cov.get("dark") or []), list(cov.get("invisible") or [])
        unknown = list(cov.get("unknown") or [])   # not in the corpus: blind too
        rows.append({"id": doc.get("id") or path.stem, "opened": when,
                     "named": cov.get("named"), "share": cov.get("share"),
                     "dark": dark, "invisible": invisible, "unknown": unknown})
        for state, names in (("dark", dark), ("invisible", invisible), ("unknown", unknown)):
            for name in names:
                entry = blind.setdefault(name, {"name": name, "studies": 0,
                                                "states": set(), "last": ""})
                entry["studies"] += 1
                entry["states"].add(state)
                entry["last"] = max(entry["last"], when)
    rows.sort(key=lambda r: (r["opened"], str(r["id"])))
    register = sorted(({**e, "states": sorted(e["states"])} for e in blind.values()),
                      key=lambda e: (-e["studies"], e["name"]))
    return {"slug": slug, "studies": rows, "register": register}


def _print_history(report):
    rows = report["studies"]
    print(f"MODEL COVERAGE OVER TIME — {report['slug']}   {len(rows)} stud(ies) with a "
          f"coverage stamp")
    if not rows:
        print("\n  No study carries a coverage stamp yet; `study new` stamps one.")
        return
    print("\n  STUDY                                   OPENED      NAMED  SEEN   BLIND")
    for r in rows:
        share = "" if r["share"] is None else f"{r['share']:.0%}"
        print(f"  {str(r['id'])[:38]:38}  {r['opened']:10}  {r['named'] or 0:>5}  "
              f"{share:>5}  {len(r['dark']) + len(r['invisible']) + len(r['unknown']):>5}")
    reg = report["register"]
    print(f"\n  THE REGISTER — {len(reg)} card(s) the goldfish could not read in at least "
          f"one study,\n  most often first. A card here twice is a blind spot worth a model "
          f"fix, not a footnote.")
    for e in reg[:25]:
        print(f"    {e['studies']:>3}x  {e['name'][:44]:44}  {'/'.join(e['states']):17}  "
              f"last {e['last']}")
    if len(reg) > 25:
        print(f"    … {len(reg) - 25} more (--json for all)")


def main(args):
    if getattr(args, "history", False):
        report = history(args.slug)
        if getattr(args, "as_json", False):
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            _print_history(report)
        return
    report = analyze(args.slug, branch=getattr(args, "branch", None))
    if getattr(args, "as_json", False):
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print(report)


if __name__ == "__main__":
    raise SystemExit("Run via `manamap pilot model-coverage <slug>`.")
