"""THE LIBRARY: a decklist becomes a shuffled pile of CLASSIFIED cards.

MOVED OUT OF `goldfish.py` ON 2026-09-13, verbatim. Four functions and one
authored constant, and they are the seam between the card readers and the game:
`classify` runs every profile in `goldfish_profiles` once per card and returns
the flat dict the turn loop reads, `build_library` expands copies into that pile,
`keepable` is the mulligan rule, and `_target_met` asks whether a declared
engine component has been assembled.

`classify`'s output is the model's ONTOLOGY — the set of things the simulator can
see about a card — and `test_metric_hygiene` sweeps its emitted keys to assert
that nothing is computed and never read.
"""

import contextlib
import json
import pathlib
import random
import re
from manamap import console
from manamap.config import (
    GOLDFISH_ITERATIONS,
    GOLDFISH_MAX_MULLIGANS,
    GOLDFISH_MAX_TURN,
    GOLDFISH_MULLIGAN_MAX_LANDS,
    GOLDFISH_MULLIGAN_MIN_LANDS,
    GOLDFISH_OPPONENT_LIFE,
    GOLDFISH_POISON_TO_LOSE,
    GOLDFISH_SEED,
)
from manamap.pilot import manabase
from manamap.pilot.common import (
    deck_dir, deck_file, front_field, load_deck_cards)

from manamap.pilot.goldfish_profiles import (
    answer_profile,
    mill_profile,
    death_tutor_profile,
    removal_profile,
    no_max_hand,
    discard_to_top,
    draw_trigger_doubler,
    land_gate,
    mana_gate,
    land_ramp,
    engine_profile,
    tutor_filter,
    tutor_reaches,
    cascade_n,
    treasure_cascade_grant,
    copy_fodder,
    discover_n,
    spell_count_profile,
    GOLDFISH_MULLIGAN_MAX_LANDS,
    GOLDFISH_MULLIGAN_MIN_LANDS,
    TOKEN_DOUBLER_RE,
    TREASURE_BONUS_RE,
    _ATTACK_ENABLER_RE,
    _EERIE_RE,
    _SCALING_COLOR_MANA_RE,
    _TUTOR_MODE_COST_RE,
    _TUTOR_SAC_RE,
    _TUTOR_TO_BATTLEFIELD_RE,
    _TUTOR_TO_TOP_RE,
    _corpus_creature_types,
    _land_mana_bonus,
    artifact_sac_payoffs,
    blood_profile,
    body_count,
    cast_pips,
    cast_token_profile,
    combat_profile,
    ritual_profile,
    cost_reduction,
    pip_reduction,
    self_discount,
    creature_body_count,
    death_profile,
    devotion_gate,
    drain_profile,
    draw_profile,
    event_payoffs,
    front_field,
    is_tutor,
    manabase,
    net_produced_mana,
    phase_mana,
    land_aura_mana,
    x_power_mana,
    creature_wild,
    legendary_wild,
    room_profile,
    own_death_profile,
    approach_profile,
    window_profile,
    recurring_body_profile,
    graveyard_profile,
    experience_profile,
    sac_mana_profile,
    sac_consolidate_profile,
    costed_sac_profile,
    power_sac_draw_profile,
    blood_arrival_profile,
    paid_arrival_draw_profile,
    self_death_tokens_profile,
    self_death_drain_profile,
    dies_back_profile,
    grows_on_death_profile,
    sac_cost_spell_profile,
    first_main_modes_profile,
    sac_outlet_profile,
    subtypes_of,
    token_doubler,
    death_trigger_doubler,
    life_loss_doubler,
    counter_mod,
    damage_bonus,
    damage_source,
    spell_face_damage,
    treasure_profile,
)


#: A PILOT DOES NOT CAST STROKE OF GENIUS FOR X=1. Scryfall counts {X} as
#: zero, so an X spell's `cmc` is its FIXED part and every cheapest-first
#: casting loop in this module would fire it on the turn that part is
#: affordable — Stroke of Genius on turn three for X=0, drawing nothing and
#: burning the card. The floor is authored and it is the only authored number
#: in this channel; it is stated in `model_assumptions` for that reason.
X_DRAW_MIN = 2


#: A TWO-OR-COLOUR SYMBOL, "{2/G}": payable with two generic or one of the colour.
_TWOBRID_RE = re.compile(r"\{2/([WUBRG])\}", re.I)

def classify(card, pool=None):
    """Return a compact sim-card dict for one physical copy.

    `pool` is the deck's lands, and it exists for ONE card class: a fetchland's
    colours are a property of the deck, not of the card (`manabase.land_colors`).
    Without it every fetch is a colourless land that never produces anything.
    """
    type_line = card.get("type_line", "")
    text = card.get("oracle_text") or ""
    is_land = "Land" in type_line and "Creature" not in type_line.split("//")[0]
    # A TRANSFORMING CARD IS ITS FRONT FACE until it flips (2026-10-05). Legion's
    # Landing reads "Legendary Enchantment // Legendary Land", so the whole-line
    # test PLAYED IT AS A LAND DROP: the champion had a phantom 37th land, and
    # cutting it read as +2.5 points of missed drops by T5. A modal DFC is
    # different — its land face really is a land drop — so only these layouts
    # narrow. Swept: 32 corpus cards; fleet: edgar (Legion's Landing), sharknado
    # (Treasure Map), zur-enchantress (Profane Procession).
    if card.get("layout") in ("transform", "flip", "meld"):
        is_land = "Land" in type_line.split("//")[0]
    is_tutor_card = bool(not is_land and is_tutor(card))
    mode_cost = _TUTOR_MODE_COST_RE.search(text) if is_tutor_card else None
    # None for every card that is not a Room, so this is a pure widening: a deck
    # with no Room takes the same `cmc` and the same `pips` it always did, and
    # its output is byte-identical.
    room = room_profile(card)
    if room:
        # EVERY TEXT-DERIVED PROFILE BELOW NOW READS ONE DOOR. Rebinding `card`
        # and `text` here rather than patching each profile call means bodies,
        # draw, drain, combat and the rest are all attributed correctly by
        # construction, and a profile added later inherits the fix for free.
        # The TYPE LINE is deliberately left whole: the permanent really is an
        # Enchantment whichever door is open.
        card = dict(card, oracle_text=room["entry_text"])
        text = room["entry_text"]
        # What the OTHER door does, applied when it is unlocked and not before.
        # Same parsers, different half — no new effect vocabulary is invented,
        # and the corpus sweep says that is enough: of the 26 Rooms with a "when
        # you unlock this door" clause the effects are tokens (5), counters (4),
        # recursion (4) and draw (2), all of which these already read.
        _unlocked = dict(card, oracle_text=room["unlock_text"])
        room["on_unlock"] = {
            "bodies": body_count(_unlocked),
            "creature_bodies": creature_body_count(_unlocked),
            "draw": draw_profile(_unlocked),
            "drain": dict(drain_profile(_unlocked),
                          eerie=bool(_EERIE_RE.search(room["unlock_text"]))),
            "combat": combat_profile(_unlocked),
        }
    # OCELOT PRIDE'S CAT IS AN END-STEP TOKEN, NOT AN ENTRY (2026-11-27): the body counter read its
    # "create a 1/1 white Cat" and its token copies as bodies made on the cast (three in all). The
    # turn loop makes them at the end step instead (`end_step_life_token`, `end_step_token_copy`).
    _body_type_line = (type_line.split("//")[0]
                       if card.get("layout") in ("transform", "flip", "meld") else type_line)
    # ...and only the FRONT's text counts its bodies: Legion's Landing's back face (Adanto) makes
    # tokens by activation, not on the cast.
    _body_card = (dict(card, oracle_text=(card.get("oracle_text") or "").split(" // ")[0])
                  if card.get("layout") in ("transform", "flip", "meld") else card)
    _engine = engine_profile(card)
    # Ominous Seas' Kraken is made off draws in the turn loop, not on the cast (2026-11-27).
    _end_step_tokens = bool(_engine["end_step_life_token"] or _engine["end_step_token_copy"]
                            or _engine["draw_counter_token"])
    _combat = combat_profile(card)
    if _end_step_tokens:
        _combat = dict(_combat, token_bodies=0, token_power=0)
    return {
        "name": card["name"],
        "is_land": is_land,
        # A ROOM COSTS ONE DOOR, NOT BOTH. `cmc` is what the model SPENDS, and
        # it doubles as the animated body's size — which is correct for a Room
        # with one door open, per CR 709.5. `room["full_mv"]` takes over once
        # both are.
        "cmc": room["entry_cost"] if room else int(card.get("cmc") or 0),
        "room": room,
        # The eerie flag lives on the DRAIN PROFILE and not here, because the
        # scorer holds profiles rather than cards — and a duplicate on the card
        # was set and never read, which `test_metric_hygiene` caught by name.
        # A flag the model sets is a claim the model must act on.
        # A GOD IS NOT A CREATURE BELOW ITS DEVOTION THRESHOLD. None when the
        # card carries no such clause, which is 20 of the 23 enchantment
        # creatures in the list this was written for.
        "devotion_gate": devotion_gate(card),
        # CARRIED FOR THE COMMANDER'S ATTACK TUTOR, which filters on the printed
        # type. Nothing else in this model reads a type line at simulation time —
        # every other question is answered here, at classify time — so this key
        # exists for one caller and says so. Without it the filter matched the
        # empty string and the tutor silently never fired.
        "type_line": type_line,
        # What it actually costs to USE the tutor mode, which is what decides
        # when the wildcard comes online.
        "tutor_cmc": int(card.get("cmc") or 0) + (int(mode_cost.group(1)) if mode_cost else 0),
        # A SCALING DORK PRODUCES AT LEAST ONE. Without this it never reaches
        # the rock loop at all, which is how it came to read as zero.
        # NET OF THE ABILITY'S OWN COST (2026-11-04): a Signet adds one mana to a turn,
        # not two. `produces_gross` is what it stands for in colours.
        "produces": 0 if "Land" in type_line else (
            net_produced_mana(card.get("oracle_text"), type_line)[0]
            or phase_mana(card)
            or land_aura_mana(card)[0]
            or (1 if _SCALING_COLOR_MANA_RE.search(text) else 0)),
        "produces_gross": 0 if "Land" in type_line else (
            net_produced_mana(card.get("oracle_text"), type_line)[1] or phase_mana(card)
            or land_aura_mana(card)[0]),
        # SELVALA'S X off the board (2026-12-15): the turn adds the greatest power less the {G}
        # and the 1 already credited above.
        "x_power_mana": "Land" not in type_line and x_power_mana(card),
        # A CREATURE-ONLY RAINBOW LAND (2026-12-15): a wildcard for a creature spell's pips.
        "creature_wild": creature_wild(card),
        # ...and its legendary twin (Delighted Halfling, Plaza of Heroes).
        "legendary_wild": legendary_wild(card),
        "land_mana_bonus": 0 if "Land" in type_line else _land_mana_bonus(text),
        "mana_gate": mana_gate(card),
        "land_ramp": land_ramp(card),
        # THE FRONT FACE DECIDES (2026-11-27, Legion's Landing): a transform card whose BACK is a land
        # is cast as its front, and the front's entry token is a body.
        "bodies": 0 if "Land" in _body_type_line else (
            (1 if "Creature" in type_line else 0) if _end_step_tokens else body_count(_body_card)),
        # Creature-only body count and the combat profile ride along always;
        # they are READ only under `model_combat`, so a non-opted deck is
        # byte-identical and this stays a pure widening of the sim card.
        "creature_bodies": 0 if "Land" in _body_type_line else (
            (1 if "Creature" in type_line else 0) if _end_step_tokens
            else creature_body_count(_body_card)),
        "combat": _combat,
        # A ritual's mana and what it depends on; cast by `goldfish_turn`'s ritual
        # step only when it makes a card in hand castable this turn.
        "ritual": ritual_profile(card),
        # ON EVERY CARD, not only the commander. Read under `model_combat` /
        # `model_draw` like the rest, so a deck that opts into neither is
        # byte-identical.
        "cast_token": cast_token_profile(card),
        # The scorer holds a drain profile, not the card, so the flag that
        # decides whether an unlock re-fires this payoff has to travel with it.
        "drain": dict(drain_profile(card), eerie=bool(_EERIE_RE.search(text))),
        "attack_enabler": bool(_ATTACK_ENABLER_RE.search(
            card.get("oracle_text", "") or "")),
        "draw": draw_profile(card),
        "no_max_hand": no_max_hand(card),
        # Library of Leng (2026-11-25): a discard may go to the top of the library instead.
        "discard_to_top": discard_to_top(card),
        # Krang (2026-11-25): our draw-caused triggers fire an additional time.
        "draw_trigger_doubler": draw_trigger_doubler(card),
        # What it does on a cast, an equip, an upkeep or an activation (2026-11-04).
        "engine": _engine,
        # Discard- and draw-triggered payoffs, read on every card and acted on
        # under `model_discard` only.
        "event": event_payoffs(card),
        "death": death_profile(card),
        "token_doubler": token_doubler(card),
        # Teysa Karlov / Drivnod: every death trigger of ours fires once more (2026-11-11).
        "death_trigger_doubler": death_trigger_doubler(card),
        # Bloodletter of Aclazotz: an opponent's life loss on our turn, doubled (2026-11-11).
        "life_loss_doubler": life_loss_doubler(card),
        # Hardened Scales / Lae'zel (+N) and Doubling Season (xN) on every
        # counter event on a creature you control (2026-10-11).
        "counter_mod": counter_mod(card),
        # Torbran-class +N per damage instance, and what this card is as a
        # damage SOURCE for one to ask (colours; deals damage, not life loss).
        "damage_bonus": damage_bonus(card),
        "damage_source": damage_source(card),
        "face_damage": spell_face_damage(card),
        "sac_outlet": sac_outlet_profile(card),
        # What a free outlet adds per creature (Ashnod's Altar: 2), 2026-11-24.
        "sac_mana": sac_mana_profile(card),
        # Vish Kal grows by what it eats (2026-11-24).
        "sac_consolidate": sac_consolidate_profile(card),
        # CONVOKE (2026-11-24): each creature tapped pays {1} -- Lethal Scheme, Clever
        # Concealment. Read by the interaction-affordable check, summoning-sick bodies included.
        "convoke": bool(re.search(r"(?:^|\n|\s)Convoke\b", card.get("oracle_text") or "")),
        # What it answers when a stress test is run answered (2026-12-13): "wipe", "target".
        "answers": answer_profile(card),
        "mill": mill_profile(card),
        # Costed sacrifices that drain or draw, Anje's Blood, Mentor's paid draw (2026-11-24).
        "costed_sac": costed_sac_profile(card),
        "power_sac_draw": power_sac_draw_profile(card),
        "blood_arrival": blood_arrival_profile(card),
        "paid_arrival_draw": paid_arrival_draw_profile(card),
        # Elenda: a counter on every death, X tokens when she dies (2026-11-24).
        "self_death_tokens": self_death_tokens_profile(card),
        "self_death_drain": self_death_drain_profile(card),
        "dies_back": dies_back_profile(card),
        "death_tutor": death_tutor_profile(card),
        "removal": removal_profile(card),
        "grows_on_death": grows_on_death_profile(card),
        # Village Rites, Deadly Dispute: a body for cards (2026-11-24).
        "sac_cost_spell": sac_cost_spell_profile(card),
        # Black Market Connections' modes, every first main phase (2026-11-24).
        "first_main_modes": first_main_modes_profile(card),
        # Deaths it causes among OUR creatures (Meren's experience, 2026-11-07).
        "own_death": own_death_profile(card),
        # Approach of the Second Sun, played under `model_approach` (2026-11-23).
        "approach": approach_profile(card),
        # Heliod's flash window (`model_commander_flash_discount`, 2026-11-23).
        "window": window_profile(card),
        # Bodies it adds every turn or how it comes back (Meren's supply, 2026-11-07).
        "recurring": recurring_body_profile(card),
        # Into the graveyard, or back out of it (Meren's reanimator half, 2026-11-07).
        "yard": graveyard_profile(card),
        # Experience from lands, counter replacements on the player, proliferate (2026-11-08).
        "experience": experience_profile(card),
        "tutor": is_tutor_card,
        # What it can reach: a tutor fills only a target group it can fetch for.
        "tutor_filter": tutor_filter(card) if is_tutor_card else None,
        # A top-of-library tutor delivers on the next draw step, not this turn.
        "tutor_delay": 1 if is_tutor_card and _TUTOR_TO_TOP_RE.search(text) else 0,
        "tutor_needs_body": bool(is_tutor_card and _TUTOR_SAC_RE.search(text)),
        # The searched creature ENTERS rather than going to hand; the type it
        # may be, or "" for any creature.
        "tutor_to_battlefield": (
            (_TUTOR_TO_BATTLEFIELD_RE.search(text).group(1) or "")
            if is_tutor_card and _TUTOR_TO_BATTLEFIELD_RE.search(text) else None),
        "treasure_n": 0 if is_land else treasure_profile(card)[0],
        # A one-a-turn mode (Monument to Endurance) is paid by the discard channel, not here.
        "treasure_trigger": None if is_land or event_payoffs(card)["per_discard_modes"]
                            else treasure_profile(card)[1],
        # BLOOD, shaped exactly like Treasure beside it: `(count, trigger)`.
        # A LAND CAN MAKE BLOOD -- Voldaren Estate does, for {5} and a tap --
        # so this one is deliberately NOT gated on `is_land` the way Treasure
        # is. Its trigger reads `unmodelled` there anyway, which is the honest
        # answer for an activation this model has no slot for.
        "blood": blood_profile(card),
        # WHAT AN ARTIFACT LEAVING THE BATTLEFIELD PAYS. The event a Blood
        # token creates every time it is cracked, and the reason Jaws is worth
        # more than the tokens he makes.
        "artifact_sac": artifact_sac_payoffs(card),
        # Xorn makes no Treasure of its own; it adds one to every event.
        # WHAT IT PRODUCES and WHAT IT COSTS, in colours. Both ride along
        # always and are READ only under `model_colors`, so the colourless path
        # stays byte-identical — the `creature_bodies` rule.
        #
        # THE TURN LOOP BROKE THAT RULE AND THIS COMMENT WAS THE TELL (#35,
        # fixed 2026-09-13). `sources` — the colours on the battlefield — was
        # APPENDED to only under the flag, and `scales_with_colors` producers
        # read it in BOTH arms to size their own output. So with the flag off
        # they found an empty list and made one mana instead of up to five: the
        # flag added a castability penalty and unlocked a production bonus at
        # once, and on a five-colour deck the bonus won. `sources` is tracked
        # unconditionally now and read only under the flag, which is what this
        # paragraph always claimed. `land_colors` is
        # `manabase`'s and is deliberately restriction-aware: Haven of the
        # Spirit Dragon taps for {C} in a Vampire deck, and counting it as five
        # sources is how a mana base comes out looking fine and cannot cast its
        # spells.
        # `pool` resolves a fetchland against what it can actually go and get.
        # A non-land is unaffected: `fetch_profile` gates on the type line.
        "colors": land_aura_mana(card)[1] or frozenset(manabase.land_colors(card, pool=pool)),
        # What of that the board has to allow, in play (2026-11-04); None for a plain land.
        "land_gate": land_gate(card),
        # WHETHER A ZADA-STYLE ABILITY CAN MULTIPLY THIS SPELL. Read here so the
        # casting loop can see it; the ability itself is declared per deck.
        "copy_fodder": copy_fodder(card),
        # DISCOVER N on an instant or sorcery, else 0. ALWAYS READ — the cast
        # and the walk happen only when a card carries it, so a deck without
        # one never reaches the branch and stays bit-identical.
        "discover_n": discover_n(card),
        # CASCADE, the card's OWN keyword, counted (Maelstrom Wanderer is 2).
        # Always read, like discover: it fires in `_note_cast` only when a
        # card carries it, so a deck without one stays bit-identical.
        "cascade": cascade_n(card),
        # Rain of Riches: the turn's first spell paid with a Treasure has cascade.
        "treasure_cascade": treasure_cascade_grant(card),
        # THE SPELL-COUNT CHANNELS: storm, per-cast damage, magecraft.
        "spell_count": spell_count_profile(card),
        # THE PIPS MUST COME FROM THE DOOR THE COST CAME FROM. `front_field`
        # always answers with the left half, which is the wrong half on the six
        # Rooms whose back door is cheaper.
        "pips": room["entry_pips"] if room
                else cast_pips(front_field(card, "mana_cost") or "")
                + [frozenset(c) for c in _TWOBRID_RE.findall(front_field(card, "mana_cost") or "")],
        # A {2/C} SYMBOL IS PAID WITH ONE MANA OF ITS COLOUR (2026-11-27, Dragonclaw Strike): its
        # mana value counts two, but a deck that makes the colour spends one. `cmc` stays the mana
        # value; `reduced_cost` subtracts this, and the colour joins `pips` above.
        "twobrid_saving": 0 if room else len(_TWOBRID_RE.findall(front_field(card, "mana_cost") or "")),
        "treasure_bonus": bool(TREASURE_BONUS_RE.search(text)),
        # Anointed Procession et al. make none either, and DOUBLE every event.
        # Rides on the card always and is read only under `model_treasures`, so
        # a non-opted deck stays byte-identical — the `creature_bodies` rule.
        "treasure_doubler": bool(TOKEN_DOUBLER_RE.search(text)),
        # Static cost reduction, and what this card IS so a reduction can be
        # tested against it. Both ride along always and are read only when a
        # reducer is actually in play, so a deck with none stays byte-identical.
        "reduces": cost_reduction(card, _corpus_creature_types()),
        # A spell that costs {X} less off our own board (Henge, the Ghaltas); `reduced_cost` reads it.
        "self_discount": self_discount(card),
        # Morophon's coloured reduction (2026-11-27); None for every other card.
        "reduces_pips": pip_reduction(card, _corpus_creature_types()),
        # Priced at CAST TIME from the colours actually in play, so it enters
        # the rock loop (`produces > 0`) and its real output is computed there.
        "scales_with_colors": bool(_SCALING_COLOR_MANA_RE.search(text)),
        "subtypes": subtypes_of(type_line, text),
        "is_creature": "Creature" in type_line,
    }


def build_library(doc):
    """Expand the main deck (minus commanders) into per-copy sim cards."""
    library = []
    commanders = []
    # The fetch pool is every land in the list, commander included — a fetch
    # searches the LIBRARY, and what it may find does not depend on which zone
    # the search was started from.
    pool = [c for c in doc["cards"] if "Land" in str(c.get("type_line") or "")]
    for card in doc["cards"]:
        if card.get("is_commander"):
            commanders.append(card)
            continue
        library.extend([classify(card, pool=pool)] * card.get("quantity", 1))
    return library, commanders


def keepable(hand):
    lands = sum(1 for c in hand if c["is_land"])
    return GOLDFISH_MULLIGAN_MIN_LANDS <= lands <= GOLDFISH_MULLIGAN_MAX_LANDS


#: How a sim card is read against each class a `keep` rule may name. The keys
#: are held to `pilot_policy.KEEP_CLASSES` by a test, so a class the policy
#: accepts and this cannot read is impossible.
KEEP_CLASS_PREDICATES = {
    "wheel": lambda c: (not c["is_land"]) and bool(
        c["draw"]["wheel_draws"] or c["draw"]["activated_wheel"]),
    # A CREATURE, not a card that makes a Treasure (2026-11-04): `bodies` counts every token,
    # so Smothering Tithe passed "needs a body". Shark Typhoon's bodies left with its X tokens.
    "body": lambda c: (not c["is_land"]) and c["creature_bodies"] > 0,
    "ramp": lambda c: (not c["is_land"]) and c["produces"] > 0,
}


def keep_rule_passes(hand, rule):
    """Would the pilot's own rule have kept this seven? REPORTED, NEVER ENFORCED
    — `keepable` above is the rule the model mulligans by; this reads the hand it
    kept against the pilot's `keep` policy (`pilot_policy.keep_rule`): every
    `max` cap respected and at least one card of any `needs_any` class."""
    counts = {cls: sum(1 for c in hand if pred(c))
              for cls, pred in KEEP_CLASS_PREDICATES.items()}
    for cls, cap in (rule.get("max") or {}).items():
        if counts[cls] > cap:
            return False
    needs = rule.get("needs_any") or []
    return (not needs) or any(counts[cls] > 0 for cls in needs)


def _tutors_fill(unmet, tutors, type_lines):
    """Can each unmet need take a tutor that can reach one of its names? One tutor, one need;
    the need with the fewest tutors in reach chooses first, exact at these sizes."""
    def reach(need, filt):
        return any(tutor_reaches(filt, type_lines.get(n)) for n in need["any_of"])
    free = list(tutors)
    for need in sorted(unmet, key=lambda n: sum(reach(n, f) for f in tutors)):
        hit = next((f for f in free if reach(need, f)), _NO_TUTOR)
        if hit is _NO_TUTOR:
            return False
        free.remove(hit)
    return True


_NO_TUTOR = object()


def _target_met(target, names_in_hand, commander_cast, tutors=0, type_lines=None):
    """Is this target assembled, allowing `tutors` wildcards to fill holes?

    `tutors` is a count of unrestricted wildcards, or (2026-11-04) a list of the ready tutors'
    `tutor_filter`s with `type_lines` naming each card's type: Idyllic Tutor filled a WHEEL
    group, which it cannot fetch, on every deck that named one.

    `tutors` is applied per target independently — each target is a separate
    counterfactual ("could this have been assembled by now"), exactly as the
    unassisted metric already treats them. It is NOT a shared pool drained
    across targets, which would make one target's rate depend on the order the
    others happen to be listed in.
    """
    if target.get("commander") and not commander_cast:
        return False
    # THE HOTTEST LINE IN THE SIMULATION. Profiled on edgar at 2,000 games,
    # this function and its two generator expressions were 0.797s of a 2.088s
    # loop — 38% — over 290,127 calls, because the `any_of` scan is rebuilt in
    # Python on every call for every unmet need on every turn of every game.
    #
    # The `any_of` list is CONSTANT for the whole run, so the set is built once
    # per need and cached on it. `names_in_hand` is already a set (`seen`), so
    # `isdisjoint` is a C-level intersection test. Same predicate, same result:
    # a need is unmet exactly when none of its names has been seen.
    #
    # Cached on the need dict rather than threaded through the signature
    # because the raw need dicts never reach the artifact — `target_stats`
    # takes only `target["label"]` — so there is nothing for a private key to
    # leak into.
    budget = len(tutors) if isinstance(tutors, list) else tutors
    unmet = []
    for need in target["need"]:
        names = need.get("_any_of_set")
        if names is None:
            names = need["_any_of_set"] = frozenset(need["any_of"])
        if names.isdisjoint(names_in_hand):
            unmet.append(need)
            # Counting past the tutor budget cannot change the answer.
            if len(unmet) > budget:
                return False
    if unmet and isinstance(tutors, list):
        return _tutors_fill(unmet, tutors, type_lines or {})
    return True
