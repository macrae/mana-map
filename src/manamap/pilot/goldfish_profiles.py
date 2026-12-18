"""The goldfish's CARD READERS — what a card is, from its oracle text.

MOVED OUT OF `goldfish.py` ON 2026-09-13, verbatim. 194 module-level names,
about 120 regexes, and not one of them touches a game state: every function
here is a pure function of a card, which is what makes the boundary real rather
than a place the file happened to be cut.

The simulator imports them; nothing here imports the simulator. That direction
is the whole point — `goldfish.py` was 5,830 lines and the classifiers were
two thirds of it, so a reader looking for the turn loop had to scroll past
every regex in the project first.

EVERY LESSON THESE CARRY IS IN `docs/gotchas-bench.md` and in the docstrings
below: the trigger pattern whose `.*` ate the subject noun, the condition scoped
to the wrong clause, the fetchland whose colours are a property of the DECK, the
`.*` in `token_bodies` that credits a free body. They were paid for one at a
time and they are why this file is long.

INDEX OF THE READERS, by channel (each takes a card dict and returns a profile):
  draw and discard   draw_profile, activated_wheel, activated_draw, blood_profile,
                     event_payoffs, has_event_payoff
  bodies and tokens  creature_body_count, body_count, cast_token_profile,
                     token_doubler, is_etb_engine
  sacrifice/deaths   sac_outlet_profile, own_death_profile, recurring_body_profile,
                     graveyard_profile, death_profile, is_death_engine,
                     artifact_sac_payoffs, drain_profile
  combat             combat_profile (the big one: power, haste, flying, attack_gate,
                     static_lord, every ETB and attack payoff), attack_gate,
                     static_lord + lord_applies, team_haste_grant
  spells             spell_count_profile (storm, magecraft, per-cast damage),
                     spell_pump, spell_counters, spell_treasure, spell_untap,
                     spell_combat_effects, spell_token_copy, ritual_profile
  the copy commander commander_copies_spells, copy_fodder
  mana               treasure_profile, produced_mana, cost_reduction, reduced_cost,
                     mana_value, cast_pips, can_pay
  odds and ends      is_tutor, room_profile, subtypes_of, chosen_type_for,
                     devotion_gate, devotion_of
`goldfish_library.classify` calls them once per card per run; the turn loop
(`goldfish_turn.simulate_once`) reads only the profiles.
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
    GOLDFISH_OPPONENTS,
    GOLDFISH_POISON_TO_LOSE,
    GOLDFISH_SEED,
)
from manamap.pilot import manabase
from manamap.pilot.common import (
    deck_dir, deck_file, front_field, load_deck_cards)


_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "x": 0,
}

# Token types that are NOT creatures. `_TOKEN_RE` matches "create ... token"
# generically, so without this list a Treasure scores as a body — measured on
# ur-dragon, that was 37% of the reported turn-six board.
_NONCREATURE_TOKENS = ("treasure", "clue", "food", "blood", "gold", "powerstone",
                       "map", "incubator", "junk", "shard")

_TOKEN_RE = re.compile(r"create (\w+)(?: [\w/+-]+)* tokens?", re.IGNORECASE)
# A TAP-FOR-MANA ABILITY, WRITTEN THREE WAYS, AND THE FIRST CUT SAW ONE.
# The old pattern was `\{T\}: Add ((?:\{[WUBRGC0-9]\})+)` — an explicit symbol
# list and nothing else. So `{T}: Add {C}{C}` parsed and `{T}: Add one mana of
# any color` did not, which is **Arcane Signet, Birds of Paradise, Relic of
# Legends and Sanctum Weaver**: 71 of the fleet's 110 tap-for-mana cards, 65%,
# reading zero. ur-dragon's model could see 2 of its 11 non-land mana, and
# turn-seven mana came out ~19% low on every deck measured.
#
# It is NOT a stated assumption — the module's assumption list says rituals and
# cost reducers are unmodelled and says nothing about rocks, because nobody
# knew. A silent half-working regex is the most expensive kind: it produces a
# number, the number is plausible, and it is wrong by a fifth.
#
# `[^:\n]*` lets a cost precede the tap (`{1}, {T}: Add …`) while refusing to
# cross a colon or a line, so a `{T}` in one ability cannot bind to an `: Add`
# in another. The `{T}` requirement is load-bearing and stays: Phyrexian Altar
# is `Sacrifice a creature: Add one mana`, which is not free repeatable mana and
# must not be counted as a rock.
_TAP_ADD_RE = re.compile(r"\{T\}[^:\n]*: ?Add ([^.\n]+)", re.IGNORECASE)
#: A COST THAT CONSUMES THE PERMANENT IS NOT A RATE. Widening the pattern to
#: catch "Add one mana of any color" also caught **Jeweled Lotus**, whose
#: ability reads `{T}, Sacrifice this artifact: Add three mana` — the model
#: would have collected three mana from it every turn, forever. Same for
#: Kaleidostone, Lotus Bloom and Transmogrant Altar. `produced_mana` answers
#: "per turn, repeatably", so an ability that eats its own source, exiles or
#: discards is worth zero here and belongs to a one-shot channel that does not
#: exist. A mana cost in the activation ({1}, {T}: …) is fine — filters are
#: real rocks.
_CONSUMING_COST = re.compile(r"sacrifice|exile|discard", re.IGNORECASE)
#: Mana that can only be spent on some things. See the meta note in `run`.
_RESTRICTED_MANA_RE = re.compile(r"Spend this mana only", re.IGNORECASE)
#: Any card that draws beyond the draw step. The COUNT — 12 on edgar-vampires,
#: against a modelled 0 for the first year this file existed.
_DRAW_RE = re.compile(r"\bdraw (a|two|three|four|X|that many) card", re.I)

# ── Card draw ─────────────────────────────────────────────────────────────
#
# WHY THIS ARRIVED LATE AND WHAT IT IS FOR. `card_advantage` reported
# `{"cards_that_draw": 12, "modelled": 0}` and the loop drew exactly one card a
# turn whatever the list said, so two decks differing by twelve draw spells
# goldfished identically. The pilot's most-repeated table failure — "vampires on
# board, nothing in hand, no way to rebuild" — was the one thing the model was
# structurally incapable of seeing.
#
# THE SWEEP IS WHY THE TIERS ARE WHERE THEY ARE. 3,942 corpus cards draw. Sorted
# by how the text words it:
#
#     other, not modelled     2031   death/attack/discard-triggered, conditional
#     activated, not modelled 1001   "{1}{B}, {T}: Draw a card" — needs a policy
#     ETB, modelled            348   "When ~ enters, you draw a card"
#     X-based, not modelled     302   "draw X cards where X is..." — board-dependent
#     spell, modelled           187   an instant or sorcery that draws N
#     recurring, modelled        73   "at the beginning of your upkeep, draw"
#     arrival, modelled          33   "whenever a creature you control enters, draw"
#
# So 641 of 3,942 are priced and 3,301 are NAMED. That ratio is the honest state
# of it and `draw_not_modelled` carries the names per deck, the same contract
# `treasure_sources_not_modelled` and `combat_effects_not_modelled` already keep.
# Measured on edgar-vampires the ratio is brutal and is a FINDING rather than a
# defect: of its twelve, exactly ONE (Night's Whisper) is unconditional.
#
# THE ARRIVAL CHANNEL IS THE ONE THAT EARNS ITS KEEP. It rides the same single
# door onto the battlefield the ETB damage payoffs use, so "bodies convert into
# cards" — Welcoming Vampire, Caretaker's Talent, Tocasia's Welcome — becomes a
# measurable claim instead of a hope.
_ETB_DRAW_RE = re.compile(
    r"when(?:ever)? (?:this creature|this artifact|this enchantment|"
    r"[A-Z][\w' ,-]{2,30}) enters[^.]{0,60}?,? (?:you )?draw "
    r"(a|one|two|three|four|five) cards?", re.I)
#: ENTERS OR ATTACKS (2026-12-14, Archon of Cruelty: "Whenever Archon of Cruelty enters or
#: attacks, target opponent sacrifices a creature or planeswalker, discards a card, and loses 3
#: life. You draw a card and gain 3 life."). The drain and the draw sit in the trigger's own
#: sentences, the draw in the second, which `_ETB_DRAW_RE` (one sentence) and the ETB drain
#: (a "when ... enters" clause) both missed: Meren returned it 394 times in 2,000 games for
#: nothing. Read on ENTRY only; the attack half needs an attack-trigger channel and is a floor.
_ENTERS_OR_ATTACKS_DRAIN_DRAW_RE = re.compile(
    r"whenever [^.]{2,40}? enters or attacks, [^.]*?\b(?:target|each) opponent[^.]*?loses "
    r"(\w+) life\. you draw (a|one|two|three) cards? and gain (\w+) life", re.I)
_RECURRING_DRAW_RE = re.compile(
    r"at the beginning of (?P<whose>your|each player's) (?:upkeep|draw step|end step)[^.]{0,80}?,? "
    r"(?P<who>you |that player |each player |each opponent )?(?:may )?draws? "
    r"(?P<n>a|one|two|three|an additional|two additional) cards?", re.I)
#: A CONDITION A GOLDFISH ALWAYS MEETS (2026-12-13): nothing taps Howling Mine or its kin,
#: so "if this artifact is untapped" holds every turn and is not a reason to refuse.
_UNTAPPED_SELF_RE = re.compile(
    r"\bif (?:this|it) (?:artifact|permanent|creature|enchantment)? ?is untapped,\s*", re.I)
#: Anchored to a SENTENCE START, and the SUBJECT decides whose draw it is
#: (2026-10-18, corpus sweep of 35 newly matched cards read one by one):
#:   "your <step>, (you) draw"          -> ours            (Phyrexian Arena, Midnight Oil)
#:   "your <step>, each player draws"   -> ours AND theirs (Scrawling Crawler, Stormfist Crusader)
#:   "your <step>, each opponent draws" -> theirs only     (Master of the Feast)
#:   "each player's <step>, that player draws" -> ours AND theirs (Fevered Visions,
#:                                        Kami of the Crescent Moon, Font of Mythos)
#: `recurring_each_player_draw` carries the opponents' half so the taxes on
#: their draws fire. "target player draws" stays unread (whose hand is a
#: choice), "may draw" and every "if"/"unless" stay unread, "draws …, then
#: discards" is a loot this path cannot pay, and a card that discards your hand
#: at end step (Grafted Skullcap, Avaricious Dragon) is refused whole rather
#: than read for its draw alone.
_RECURRING_WORDS = {"an additional": 1, "two additional": 2}
# DRAW EQUAL TO THE GREATEST POWER (Rishkar's Expertise, Return of the
# Wildspeaker): seven corpus cards, none of them read until 2026-09-11 because
# `_DRAW_RE` wants a number word. Resolved at cast against the board.
_DRAW_GREATEST_POWER_RE = re.compile(
    r"draw cards equal to (?:the greatest power among (?:creatures|other creatures|"
    r"non-Human creatures) you control|(?:the|that creature's|its) power"
    r"(?: of target creature you control)?)", re.I)
# DRAW EQUAL TO THE GREATEST MANA VALUE (Rush of Knowledge, 2026-11-04): read as drawing
# nothing, silently, on the branch that added it to fix a deck with no pure draw.
_DRAW_GREATEST_MV_RE = re.compile(
    r"draw cards equal to the greatest mana value among permanents you control", re.I)
# MANA INTO CARDS OFF A LIFE GAIN (Well of Lost Dreams): a chain, not a rate. Each {1}
# draws a card, and with a card that gains life per draw (Shabraz) that draw arms the
# next trigger, so the spare mana is the budget. See the turn loop for the policy.
_LIFE_PAID_DRAW_RE = re.compile(
    r"whenever you gain life, you may pay \{X\}[^.]{0,70}\. If you do, draw X cards", re.I)
# NO MAXIMUM HAND SIZE: a standing fact on a permanent, or a sorcery for the rest of the
# game. Not a one-turn or conditional grant, which is why the sentence is read as a whole.
_NO_MAX_HAND_RE = re.compile(r"(?:^|[.\n]\s*)((?:you|players) have no maximum hand size[^.\n]*)",
                             re.I)


#: A DISCARD REDIRECTED TO THE TOP OF THE LIBRARY (2026-11-25, Library of Leng): "If an effect
#: causes you to discard a card, discard it, but you may put it on top of your library instead
#: of into your graveyard." The discard still happens -- Brallin is paid -- and a wheel's draw then
#: takes the hand back first.
_DISCARD_TO_TOP_RE = re.compile(
    r"discard it, but you may put it on top of your library instead of into your graveyard", re.I)


def discard_to_top(card):
    """Does this permanent let a discarded card go to the top of the library instead?"""
    return bool(_DISCARD_TO_TOP_RE.search(_REMINDER_RE.sub(" ", card.get("oracle_text") or "")))


#: KRANG, THE ALL-POWERFUL (2026-11-25): "If a player drawing a card causes a triggered ability of a
#: permanent you control to trigger, that ability triggers an additional time." Every draw-caused
#: payoff of ours fires twice: Shabraz's counter and life, Tithe, Sphinx, the second-draw triggers.
_DRAW_TRIGGER_DOUBLER_RE = re.compile(
    r"if a player drawing a card causes a triggered ability of a permanent you control to trigger, "
    r"that ability triggers an additional time", re.I)


def draw_trigger_doubler(card):
    """Does this permanent make our draw-caused triggers fire an additional time?"""
    return bool(_DRAW_TRIGGER_DOUBLER_RE.search(card.get("oracle_text") or ""))


def no_max_hand(card):
    """Does having this card out switch the cleanup discard off for good? (CR 514.1)"""
    text = _REMINDER_RE.sub(" ", card.get("oracle_text") or "")
    m = _NO_MAX_HAND_RE.search(text)
    if not m or "until end of turn" in m.group(1).lower():
        return False
    is_spell = any(t in (card.get("type_line") or "") for t in ("Instant", "Sorcery"))
    return "for the rest of the game" in m.group(1).lower() if is_spell else True


# RIELLE, THE EVERWISE, read at last (2026-11-04): "one or more ... for the first time each
# turn, draw that many". A wheel under her draws the whole hand again. She read as unmodelled,
# a body with no value, and a sweep scored her below a blank; the pilot caught it.
_FIRST_DISCARD_DRAW_RE = re.compile(
    r"whenever you discard one or more cards for the first time each turn, draw that many cards",
    re.I)
#: A DRAW THE SIZE OF THE HAND (2026-11-27, Live Long and Prosper; Sea Gate Restoration "plus
#: one"): "Draw cards equal to the number of cards in your hand". Ancient Excavation's ", then
#: discard a card for each card drawn" is card-neutral and stays out.
_DRAW_HAND_RE = re.compile(
    r"draw cards equal to the number of cards in your hand(?: plus (?P<plus>one|two))?(?!, then discard)",
    re.I)
#: "You have no maximum hand size until your next turn" -- one turn's cleanup, not a standing fact.
_NO_MAX_HAND_ONE_TURN_RE = re.compile(r"you have no maximum hand size until your next turn", re.I)
# A DRAW NO CHANNEL READS, so it is NAMED rather than scored a silent zero.
_DRAW_UNREAD_RE = re.compile(r"\bdraws? cards\b", re.I)
# DRAW A CARD FOR EACH <TYPE> ON ENTRY (Earthshaker Dreadmaw): ten corpus
# cards. `_ETB_DRAW_RE` read the "draw a card" and priced it at ONE.
_ETB_DRAW_PER_TYPE_RE = re.compile(
    r"when (?:this creature|this artifact|this enchantment|[A-Z][\w' ,-]{2,30}) "
    r"enters, draw a card for each (?:other )?([A-Z][a-z]+) you control", re.I)
#: CHAMPION OF DUSK (2026-11-24): "When this creature enters, you draw X cards and you lose X
#: life, where X is the number of Vampires you control" -- itself included (no "other").
_ETB_DRAW_X_TYPE_RE = re.compile(
    r"when (?:this creature|[A-Z][\w' ,-]{2,30}) enters, (?:you )?draw X cards[^.]*?"
    r"where X is the number of ([A-Z][a-z]+?)s you control", re.I)
#: `\.\s+`, NOT `\.\s` — AND THE PLUS IS LOAD-BEARING. `_REMINDER_RE` replaces
#: a parenthetical with a SPACE, so a card whose reminder text sits between the
#: period and the draw clause arrives here as ".  Draw a card" with two spaces,
#: and a single-`\s` anchor cannot match it. OPT and CONSIDER were in that set:
#: two of the most-played cantrips in the game, read by this model as drawing
#: NOTHING, on every deck in the fleet.
#:
#: Corpus sweep 2026-09-25, all 7,754 instants and sorceries: 37 newly matched,
#: ZERO newly dropped — it is strictly widening, and a pure whitespace defect
#: rather than a change of meaning. The tail read card by card is all true
#: positives: Opt, Consider, Crash Through, Quicken, Crimson Wisps, Aphotic
#: Wisps, Nighthaze — the cantrip-with-a-rider family, where the rider carries
#: the reminder.
#:
#: NOT WIDENED TO "if you do, draw N" (21 further cards, Witch's Mark and Fire
#: Prophecy among them). That clause is a draw you BUY with a discard or a
#: bottomed card, and crediting the draw without pricing the cost overstates:
#: Witch's Mark would read +2 when it is net +1. It needs the paired discard
#: read in the same commit, which is a modelling change, not a regex fix.
_SPELL_DRAW_RE = re.compile(
    r"(?:^|\.\s+|^\s*)(?:you )?draw (a|one|two|three|four) cards?", re.I)
#: "Scry 2, then draw two cards" (Read the Bones) -- the draw is the second
#: clause of its sentence and the sentence-anchored pattern above never saw
#: it. Corpus sweep 2026-09-10: 34 instants and sorceries, ONE of which was
#: read; a card-advantage branch on ingris-infect added Read the Bones and
#: the draw axis did not move. Locked by test.
_SCRY_THEN_DRAW_RE = re.compile(
    r"(?:scry|surveil) \d+, then draw (a|one|two|three) cards?", re.I)
#: "At the beginning of your upkeep, reveal the top card of your library and
#: put that card into your hand" -- Dark Confidant, Dark Tutelage, Darkstar
#: Augur: a recurring draw that never says "draw". Three cards; locked.
_UPKEEP_REVEAL_RE = re.compile(
    r"at the beginning of your upkeep, reveal the top card of your library"
    r"(?: and)? (?:and )?put (?:that card|it) into your hand", re.I)
#: THE BODIES-INTO-CARDS FAMILY. 33 cards, and the qualifier between "you
#: control" and "enters" is load-bearing in BOTH directions: Welcoming Vampire
#: draws off a 1/1 token ("power 2 or less") and Garruk's Uprising must not
#: ("power 4 or greater"). Reading the trigger and ignoring its condition would
#: hand every token deck a draw engine it does not have.
_ARRIVAL_DRAW_RE = re.compile(
    r"whenever (?:this creature or )?(?:another |a |one or more )?"
    r"(?:other )?(?:nontoken )?([\w' ]{0,28}?)you control"
    r"([^.,]{0,44}?)enters?[^.]{0,60}?,\s*(?P<counter>put a \+1/\+1 counter on (?:it|that creature) and )?"
    r"(?:you )?draw (a|one|two) cards?", re.I)
#: ^ THE COUNTER FORM (2026-11-29, The Great Henge): "Whenever a nontoken creature you control
#: enters, put a +1/+1 counter on it and draw a card" missed the comma-then-draw shape and fell to
#: `_ETB_DRAW_RE`, which read it as ONE card when Henge itself lands. Corpus sweep: Henge alone is
#: newly matched, nothing dropped. The draw-count group is group 4 now (the counter form is 3).
#: CAST-TRIGGERED DRAW — THE ENCHANTRESS CHANNEL, and it read as NOTHING.
#:
#: "Whenever you cast an enchantment spell, you may draw a card" matched no
#: pattern in this file: not `_ETB_DRAW_RE` (needs "enters"), not
#: `_RECURRING_DRAW_RE` (needs an upkeep), not `_ARRIVAL_DRAW_RE` (needs "you
#: control … enters"), and not `_SPELL_DRAW_RE`, which only runs on instants and
#: sorceries. So Mesa Enchantress — the single most-included card in the Zur,
#: Eternal Schemer meta at 72.6% of ~6,703 decks — was `unmodelled` on a list
#: with 44 enchantments, and adding it to a branch measured as a LOSS.
#:
#: The first diagnosis was wrong and is recorded because it was expensive: the
#: "you may" in its text looked like the culprit, since `_DRAW_CONDITIONAL_RE`
#: rejects it. Deleting "you may" from the oracle text and re-profiling still
#: read nothing. There was no channel at all.
#:
#: CORPUS SWEEP 2026-09-09 — 68 cards, and the TYPE GATE is load-bearing in both
#: directions: Beast Whisperer must not draw off an enchantment and Mesa
#: Enchantress must not draw off a creature. By gate:
#:
#:   19 (any)   11 creature   8 instant-or-sorcery   5 enchantment   4 artifact
#:    3 aura     3 noncreature  2 legendary  2 historic  and 12 one-offs
#:      (druid, doctor, hero, loud, kicked, multicolored, blue permanent,
#:       dragon-or-omen, adventure, eldrazi creature, spirit-or-arcane)
#:
#: ONLY FOUR GATES ARE MODELLED, and the rule is not "which can I write a regex
#: for" but WHICH ONES DOES THIS MODEL SEE EVERY CAST OF. A cast trigger fires
#: in this simulation at the two places a non-land permanent joins the
#: battlefield, so a gate whose spells are permanents is counted completely.
#: `(any)`, `noncreature` and `instant or sorcery` are NOT modelled even though
#: their regex is trivial, because this model casts few instants and sorceries
#: and would under-report those engines by an unknown amount — a wrong number
#: rather than an absent one. `legendary`, `historic` and the twelve tribal and
#: mechanic gates go to `unmodelled` because the type line does not settle them.
#: 23 of 68 modelled, 45 named and refused.
_CAST_DRAW_RE = re.compile(
    r"whenever you cast (?:a|an|another) ([\w' -]{0,28}?)spell[^.]{0,50}?,\s*"
    r"(?:you may )?draw (a|one|two|three) cards?", re.I)
#: gate -> the substring that must appear in the CAST card's type line.
SPELL_CAST_GATE = "instant or sorcery"
#: VALERIA RICHARDS (2026-11-25): "Whenever you cast your first noncreature spell each turn, draw a
#: card." Like SPELL_CAST_GATE, no type line contains it, so only `_note_cast` fires it -- once a
#: turn, on the first noncreature cast.
FIRST_NONCREATURE_GATE = "first noncreature"
_FIRST_NONCREATURE_DRAW_RE = re.compile(
    r"whenever you cast your first noncreature spell each turn, draw (a|one|two) cards?", re.I)
_CAST_DRAW_GATES = {"enchantment": "Enchantment", "creature": "Creature",
                    "artifact": "Artifact", "aura": "Aura",
                    # ARCHMAGE OF RUNES (2026-11-06). Not a type-line substring on purpose: no
                    # permanent's type line contains it, so the permanent-cast sites never fire
                    # it, and `_note_cast` fires it for every instant or sorcery CAST (never a copy).
                    "instant or sorcery": SPELL_CAST_GATE}
#: "Draw N cards, then put two cards from your hand on top of your library" (Brainstorm,
#: Brainsurge). The draw is real and every card of it pays Shabraz; the hand keeps N - 2.
_DRAW_UNPAYABLE_PRICE_RE = re.compile(r"discard the rest|skip your next turn", re.I)
_DRAW_PUT_BACK_RE = re.compile(
    r"then put (a|one|two|three) cards? from your hand on top of your library", re.I)
_DRAW_POWER_MAX_RE = re.compile(r"power (\d+) or less", re.I)
_ARRIVAL_POST_POWER_RE = re.compile(
    r"draw (?:a|one|two) cards? if (?:its|that creature's) power is (\d+) or (greater|less)", re.I)
_ARRIVAL_ELSE_COUNTERS_RE = re.compile(
    r"\.\s*Otherwise, put (one|two|three|a) \+1/\+1 counters? on it", re.I)
_DRAW_POWER_MIN_RE = re.compile(r"power (\d+) or greater", re.I)
_DRAW_ONCE_RE = re.compile(r"once each turn", re.I)
#: A qualifier this model cannot evaluate. Named, never guessed: "with defender",
#: "of the chosen type", "named Gladewalker Ritualist", "with mana value 3 or
#: less". Firing on these would invent a draw engine; ignoring them silently
#: would hide one.
#: "WITH MANA VALUE 3 OR LESS" joined the readable qualifiers on 2026-10-19
#: (Tocasia's Welcome): a token's mana value is 0 and a cast body's is its cost,
#: both known at the one door, so the gate is honoured rather than refused.
_DRAW_QUALIFIER_OK_RE = re.compile(
    r"^\s*(?:with (?:power \d+ or (?:less|greater)|mana value \d+ or less)\s*)?$", re.I)
_DRAW_MV_MAX_RE = re.compile(r"mana value (\d+) or less", re.I)
#: A DRAW THIS MODEL CANNOT PROMISE. 39 of the 348 ETB-draw matches carry a
#: condition inside the trigger itself — "if you control an artifact", "if
#: you've cast two or more spells this turn", "you MAY draw" — and Selvala's is
#: not even your draw ("its controller may draw a card"). Reading the trigger
#: and ignoring its gate is the same defect the ETB life-loss channel above was
#: built to avoid, one clause further in. They go to `unmodelled`.
_DRAW_CONDITIONAL_RE = re.compile(r"\b(?:if|unless|you may|its controller)\b", re.I)
#: A COST THIS MODEL CANNOT PAY. 39 instants and sorceries word their draw as
#: "As an additional cost to cast this spell, sacrifice a creature. Draw two
#: cards" — Village Rites, Deadly Dispute, Altar's Reap, Costly Plunder. The
#: sentence-anchored spell pattern reads the second sentence and sees a free
#: draw-2. There is no sacrifice in this model and no discard, so the cost is
#: unpayable and the card is `unmodelled`, not free. Caught on the FIRST branch
#: measured with the draw model on: edgar-vampires' drain refactor adds both
#: Village Rites and Deadly Dispute, and they are precisely the cards whose
#: whole point is that they COST a body.
_DRAW_ADDITIONAL_COST_RE = re.compile(
    r"as an additional cost to cast", re.I)
_DRAW_WORDS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
#: The one additional cost the draw path can pay: a discard, and nothing else.
_DISCARD_COST_RE = re.compile(
    r"as an additional cost to cast this spell, discard (a|one|two|three) cards?\.", re.I)
_RUMMAGE_RE = re.compile(r"discard up to (two|three) cards, then draw that many cards", re.I)
#: A LOOT ON A MODE: "• Draw two cards, then discard two cards." (Izzet Charm) and "• Target
#: player draws two cards, then discards two cards." (Prismari Command, the target being us).
#: `_SPELL_DRAW_RE` anchors to a sentence, so a bullet read as nothing. Sweep 2026-11-04: seven
#: corpus cards, all charms and commands whose other modes want a target a goldfish lacks.
_MODE_LOOT_RE = re.compile(
    r"\u2022 (?:target player draws|draw) (a|one|two|three) cards?, then discards? (a|one|two|three) cards?",
    re.I)
_GAIN_HAND_RE = re.compile(r"you gain life equal to the number of cards in your hand", re.I)
#: Burning Inquiry: "Each player draws three cards, then discards three cards at
#: random." Ours is a draw and a discard; theirs is an opponent draw.
_EACH_DRAWS_THEN_DISCARDS_RE = re.compile(
    r"each player draws (two|three) cards, then discards (two|three) cards", re.I)

# ── Discard: wheels, loots, and the triggers that pay on a discard or a draw ──
#
# THE SIX WHEELS IN sharknado WERE INVISIBLE, NOT DARK. `_DRAW_RE` wants a
# written-out "draw N card"; Wheel of Fortune says "draws seven cards" and
# Windfall "draws cards equal to the greatest number", so both returned an
# all-zero profile with `unmodelled` still None -- the one value that means
# "nothing to see" -- and no casting loop ever selected them. The artifact read
# `cards_that_draw: 35, modelled: 2` on a deck whose plan is drawing. Corpus
# sweep 2026-09-10: 11 "each player discards their hand, then draws"; 24
# "discard your hand, then draw N".
#: WIDENED 2026-10-11: "Target player discards all the cards in their hand"
#: (Collective Defiance's mode, the target being us), "Each friend discards all
#: cards from their hand" (Khorvath's Fury, us as the only friend), a bullet
#: opening a mode, and EXILE (Hex Magic), which empties the hand without a
#: discard exactly as a shuffle does. Group numbers are unchanged; who the wheel
#: hits is read from the start of the match (`wheel_symmetric`).
_WHEEL_RE = re.compile(
    r"(?:each player |you |target player |each friend |^|\. |\u2022 )"
    r"(?:may )?(discards?|shuffles?|exiles?) (?:all the cards in |all the cards from |all cards from |the cards from )?(?:their|your) hand"
    r"(?: and graveyard)?(?: into (?:their|your) librar(?:y|ies))?(?:, then| and) draws? "
    r"(seven|six|five|four|three|two|a|one|X|that many|cards equal to the greatest number)",
    re.I)
#: A ONE-SIDED WHEEL THAT COUNTS AN OPPONENT'S HAND (2026-11-04): Borrowed Knowledge, whose other mode
#: counts your own. "Cards equal to" never matched `_WHEEL_RE`, so it read as nothing at all. The
#: pilot takes the bigger of the two, which `wheel_greatest` already says; only the caster draws.
#: SMUGGLER'S SHARE (2026-11-25): "At the beginning of each end step, draw a card for each opponent
#: who drew two or more cards this turn". Our wheels make every opponent draw seven.
#: A {T} COPY OF A SPELL WHOSE PRICE IS ITS MANA VALUE (2026-11-26, League Guildmage): "{X}{R},
#: {T}: Copy target instant or sorcery spell you control with mana value X." Group 1 is the
#: coloured part of the cost.
#: A SACRIFICE THAT REGROWS A SPELL (2026-11-26, Professor Zei; also Scribe of the Mindful,
#: Pillardrop Warden, Spellkeeper Weird): "{1}, {T}, Sacrifice ~: Return target instant or sorcery
#: card from your graveyard to your hand." Group 1 is the generic cost.
#: AN ENTRY THAT REDRAWS YOUR OWN HAND (2026-11-26, Whirlpool Warrior, Rider and Drake): "When this
#: creature enters, shuffle the cards from your hand into your library, then draw that many cards."
_ETB_HAND_REDRAW_RE = re.compile(
    r"when [^.]{0,40}? enters, shuffle the cards from your hand into your library, then draw that "
    r"many cards", re.I)
_SAC_REGROW_SPELL_RE = re.compile(
    r"\{(\d+)\},\s*\{t\},\s*sacrifice [^:.]+:\s*return target instant or sorcery card from your "
    r"graveyard to your hand", re.I)
_SPELL_COPY_X_RE = re.compile(
    r"\{x\}((?:\{[wubrg]\})*),\s*\{t\}:\s*copy target instant or sorcery spell you control "
    r"with mana value x", re.I)
_END_STEP_OPP_TWO_DRAWS_RE = re.compile(
    r"at the beginning of each end step, draw a card for each opponent who drew two or more cards "
    r"this turn", re.I)
#: A WHEEL'S FLASHBACK GRANT (2026-11-25, Will of the Jeskai): "Each instant and sorcery card in
#: your graveyard gains flashback until end of turn", with both modes only "if you control a
#: commander as you cast this spell".
_GRANT_FLASHBACK_RE = re.compile(
    r"each instant and sorcery card in your graveyard gains flashback until end of turn", re.I)
_BOTH_WITH_COMMANDER_RE = re.compile(
    r"if you control a commander as you cast this spell, you may choose both", re.I)
_WHEEL_OPP_HAND_RE = re.compile(
    r"discard your hand, then draw cards equal to the number of cards in target opponent's hand", re.I)
#: The LOOT rider on a spell's own draw: "Draw two cards, then discard two
#: cards" (Faithless Looting). The X-path riders (`_X_DRAW_DISCARD_*`) do not
#: match it -- they know "a card" and "X cards" -- so Looting read +2 and
#: discarded nothing.
_DRAW_THEN_DISCARD_RE = re.compile(
    r"then discards? (a|one|two|three) cards?", re.I)
#: The triggers. 19 corpus cards say "whenever you discard a card", 11 "one or
#: more cards"; 48 say "whenever you draw a card"; 54 "your second card each
#: turn". Parsed, not declared: well past the "one card, no pattern" line that
#: makes an ability a per-deck declaration.
_EVENT_TRIGGER_RE = re.compile(
    r"whenever (?:you (?P<you>discard a card|discard one or more cards|"
    r"draw a card|draw your second card each turn)"
    r"|(?:an opponent|a player) (?P<opp>draws a card|"
    r"draws their second card each turn))"
    r"\b,?(?P<effect>[^.\n]*(?:\.[^.\n]*)?)", re.I)
#: THE OTHER HALF OF A WHEEL. Every trigger above keyed on what WE do, so a
#: card that taxes an OPPONENT's draw returned an all-zero profile with
#: `unmodelled` unset -- the silent zero this file exists to stop producing.
#: On sharknado that was Rhystic Study, Mind's Eye and Smothering Tithe, three
#: cards in a 99 whose plan is refilling the whole table, plus every candidate
#: the search turned up for the job. Corpus sweep 2026-09-14: 18 cards say
#: "whenever an opponent draws a card", 5 "their second card each turn", 3
#: "whenever a player draws" -- 31 in all, well past the line where an ability
#: is declared per deck rather than parsed.
#:
#: THE DAMAGE IS WORDED AT THE DRAWER, not at the table, so `_EVENT_DAMAGE_RE`
#: cannot see it: Razorkin Needlehead "deals 1 damage to them", Scrawling
#: Crawler "that player loses 1 life".
#: AN EFFECT YOU HAVE TO PAY FOR IS NOT A RATE. Mind's Eye reads "whenever an
#: opponent draws a card, you may pay {1}. If you do, draw a card" -- and a
#: wheel hands the opponent seven draws, so an unguarded read gives this deck
#: seven free cards off one artifact it never paid for. The same refusal the
#: X-draw path makes for an additional cost, and the same one `land_colors`
#: makes for a coloured mode that costs extra mana. Refused whole and NAMED,
#: never half-read.
_EVENT_PAID_RE = re.compile(r"\bpay \{", re.I)
#: A PAID DRAW OFF THEIR DRAW, BUDGETED (2026-10-11): Mind's Eye, "you may pay
#: {1}. If you do, draw a card". Refused whole until the turn loop could pay it;
#: it now pays from the mana left untapped at the end of OUR turn, a floor.
_EVENT_PAID_DRAW_RE = re.compile(
    r"you may pay \{(\d+)\}\. if you do, draw (a|two) cards?", re.I)
#: THEIR CASTS: Rhystic Study, "whenever an opponent casts a spell, you may draw
#: a card unless that player pays {1}". The cast count is MEASURED
#: (`config.OPPONENT_CASTS_PER_TURN`); the tax is TITHE_PAY_RATE, authored.
#: AND A NONCREATURE SPELL (2026-11-04): Mystic Remora said "casts a noncreature spell" and
#: read as a blank that the coverage report called seen. `OPPONENT_NONCREATURE_SHARE` is
#: what thins the cast count. Sweep: Remora and Nezahal gain; Rhystic and its white twin hold.
#: ESPER SENTINEL'S SHAPE TOO (2026-11-06): "Whenever an opponent casts THEIR FIRST noncreature
#: spell EACH TURN, draw a card unless that player pays {X}, where X is this creature's power."
#: At most one trigger per opponent a turn (`first`). The {X} tax is paid at the same authored
#: TITHE_PAY_RATE as a fixed one.
_OPP_CAST_DRAW_RE = re.compile(
    r"whenever an opponent casts (?:a (?P<noncreature>noncreature )?spell"
    r"|their (?P<first>first) (?P<noncreature_first>noncreature )?spell each turn), "
    r"(?:you may )?draw (?P<n>a|two) cards?"
    r"(?P<tax> unless that player pays \{(?:\d+|X)\})?", re.I)
_TENTH_COUNTER_DRAW_RE = re.compile(
    r"when the tenth \+1/\+1 counter is put on [^,.]{1,40}, you draw (\w+) cards?"
    r"(?: and gain (\d+) life)?", re.I)
_EVENT_OPP_DAMAGE_RE = re.compile(
    r"deals (\d+) damage to (?:them|that player|that opponent)"
    r"|that (?:player|opponent) loses (\d+) life", re.I)
#: "deals N damage to each opponent" (Brallin), "deals N damage to any target"
#: (Niv-Mizzet, Irencrag -- one opponent, which is all this model tracks) and
#: "each opponent loses N life" (Psychosis Crawler -- life loss is damage
#: against one seat at 40, the convention the arrival channel already uses).
_EVENT_DAMAGE_RE = re.compile(
    r"deals (\d+) damage to (?:each opponent|any target|each opponent and each)"
    r"|each opponent loses (\d+) life", re.I)
_EVENT_COUNTER_RE = re.compile(r"put a \+1/\+1 counter on", re.I)
_EVENT_COUNTER_TARGET_RE = re.compile(r"put a \+1/\+1 counter on target creature", re.I)
#: "PUT THAT MANY +1/+1 COUNTERS ON" (2026-11-04): Marauding Mako and Scrounging Skyray, the
#: only two corpus cards. Read as `unmodelled` until now. One card, one counter; one EVENT
#: for a replacement to add to, which is what `per_discard_counter_batch` carries.
_EVENT_THAT_MANY_COUNTERS_RE = re.compile(r"put that many \+1/\+1 counters on", re.I)
#: Mary Read and Anne Bonny: "Whenever you discard an Island, Pirate, or Vehicle card, create a
#: tapped Treasure token." The one corpus shape; a tapped Treasure is spendable next turn.
_DISCARD_TYPED_TREASURE_RE = re.compile(
    r"whenever you discard an? ([A-Za-z, ]+?) card, create a tapped Treasure token", re.I)
#: A DISCARD PAYOFF WITH ONE-A-TURN MODES (2026-11-04): Monument to Endurance. Its "Draw a card." read
#: as a draw on EVERY discard, and its Treasure and life loss not at all.
_DISCARD_MODES_RE = re.compile(
    r"whenever you discard a card, choose one that hasn't been chosen this turn", re.I)
_MODE_LIFE_RE = re.compile(r"each opponent loses (\d+) life", re.I)
#: Cumulative upkeep {N}, read for a card whose payoff the model reads (Mystic Remora).
_CUMULATIVE_UPKEEP_RE = re.compile(r"\bCumulative upkeep \{(\d+)\}", re.I)
#: DAMAGE ON THEIR TURN, FROM A PERMANENT (2026-10-18). "At the beginning of each
#: player's / each opponent's <step>, ~ deals N damage to that player" — Sulfuric
#: Vortex, Lavaborn Muse, Ebony Owl Netsuke, and Fevered Visions' second
#: sentence. Corpus sweep: 19 cards word a step-triggered damage at that player
#: or each opponent; those that hang on "unless" (Mogis) or an "if" this model
#: cannot check stay unread and NAMED. The one condition it CAN check is a hand
#: size — "has four or more cards in hand" — against the authored OPPONENT_HAND
#: (4; 7 on a turn a wheel refilled them), and `try` says so beside the figure.
#: One seat, like every damage here: N per turn, not N per opponent.
_TURN_DAMAGE_STEP_RE = re.compile(
    r"at the beginning of each (?:player's|opponent's) (?:upkeep|draw step|end step)\b", re.I)
_TURN_DAMAGE_RE = re.compile(r"deals (\d+) damage to (?:that player|each opponent)", re.I)
_TURN_DAMAGE_HAND_RE = re.compile(
    r"\bif (?:that player|the player is your opponent and) has (\w+) or more cards in hand,", re.I)
_HAND_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}


def _turn_damage(text):
    """(damage, hand_min) for a step-triggered damage at the opponent, or (0, 0)."""
    m = _TURN_DAMAGE_STEP_RE.search(text)
    if not m:
        return 0, 0
    rest = text[m.end():]
    first, _, after = rest.partition(".")
    window = first
    nxt = after.lstrip()
    hand = _TURN_DAMAGE_HAND_RE.match(nxt) or _TURN_DAMAGE_HAND_RE.search(first)
    if hand and _TURN_DAMAGE_HAND_RE.match(nxt):
        window += ". " + nxt.partition(".")[0]
    if re.search(r"\bunless\b", window, re.I):
        return 0, 0
    stripped = _TURN_DAMAGE_HAND_RE.sub("", window)
    if re.search(r"\bif\b", stripped, re.I):
        return 0, 0
    d = _TURN_DAMAGE_RE.search(window)
    if not d:
        return 0, 0
    hmin = 0
    if hand:
        w = hand.group(1).lower()
        hmin = int(w) if w.isdigit() else _HAND_WORDS.get(w, 0)
        if not hmin:
            return 0, 0
    return int(d.group(1)), hmin
#: A GAIN ON A DRAW OR A DISCARD (2026-10-11). "you gain N life" was refused here
#: because nothing could use it: there is no own life total. The drain pillar
#: counts GAIN EVENTS, though, and Shabraz gains one on every draw — so each card
#: drawn is a gain event for Archangel of Thune and Marauding Blight-Priest.
_EVENT_GAIN_RE = re.compile(r"\byou gain (\d+|one|two|three) life", re.I)
#: "deals that much damage to each opponent" on a "one or more cards" trigger:
#: Magmakin Artillerist. That much IS the number of cards, so the total is the
#: per-card figure exactly; what differs is that it is ONE damage instance per
#: batch, which matters only to a +N replacement (Torbran). `per_discard_batch`
#: carries that, and is set only where the damage is (2026-10-11).
#: "any target" is one opponent, the seat this model tracks (Spider-Man, New
#: Champion, 2026-10-18 — the one corpus card with that wording; the sweep gained
#: it and dropped nothing).
_EVENT_THAT_MUCH_RE = re.compile(r"deals that much damage to (?:each opponent|any target)", re.I)
_EVENT_DRAW_RE = re.compile(r"\bdraw (a|two) cards?", re.I)
_EVENT_TOKEN_RE = re.compile(r"create an? (\d+)/(\d+) [^.]*?creature token", re.I)
#: Conditional and self-damaging: the lowest chooser does not wheel at all.
#: Wheels the widened "may discard ... and draw" reading (2026-11-25) must NOT read as plain wheels:
#: a die roll (Strategy, Schmategy), a draw sized by energy paid (Wheel of Potential), and a vote
#: the opponents can carry (Sail into the West). The sweep found them; each would be an over-credit.
_WHEEL_EXCLUDED = frozenset({"Wheel of Misfortune", "Strategy, Schmategy", "Wheel of Potential",
                             "Sail into the West"})
#: A wheel is cast only when the hand is this thin (nonland cards) or a discard
#: payoff is already on the battlefield. AUTHORED: without it the draw loop,
#: cheapest first, wheels away six good cards on turn three.
WHEEL_MIN_HAND = 3

#: THE WHEEL THAT IS NOT A SPELL, AND IS NOT CAST AGAIN TO BE USED AGAIN.
#:
#: `draw_profile` credits `wheel_draws` on an Instant or a Sorcery only, which
#: is right: a permanent carrying the same sentence carries it as the effect of
#: an ACTIVATED ABILITY, paid for every time. Three such cards sat in sharknado
#: -- a deck whose plan is wheeling -- and all three read as vanilla bodies.
#: Jace's Archivist is the one that matters: `{U}, {T}` wheels the table EVERY
#: TURN, forever, and a model that cannot see it is reading a 2/2 Vedalken
#: Wizard with no text on the card the deck is built around.
#:
#: CORPUS SWEEP 2026-09-13, 34,814 cards. 43 say a player empties their hand;
#: 8 of those do it from an ACTIVATED ability, 7 are read and 1 is refused. The
#: repeatable/one-shot split is the whole design:
#:
#:   REPEATABLE  Jace's Archivist        {U}, {T}
#:               Queen Kayla bin-Kroog   {4}, {T}
#:   ONE-SHOT    Magus of the Wheel      {1}{R}, {T}, Sacrifice this creature
#:               Whirlpool Warrior       {R}, Sacrifice this creature
#:               Vindictive Flamestoker  {6}{R}, Sacrifice this creature
#:               Jack of Hearts          Power-up -- {4}{R}{R}   ("only once")
#:               Immortus                Power-up -- {5}{U}{U}   ("only once")
#:   REFUSED     Runehorn Hellkite       {5}{R}, Exile this card from your GRAVEYARD
#:
#: Runehorn's ability is activated from the GRAVEYARD, a zone this model does
#: not have. Reading it and firing it off the battlefield would be a free
#: seven-card refill the card cannot actually give, so the cost is inspected
#: and the card refused -- it is NAMED in `draw_not_modelled`, which is the
#: honest place for it, rather than returned as the all-zero profile it used to
#: be. The two Jar effects (Magus of the Jar, Memory Jar) EXILE a hand rather
#: than discard it, so `_WHEEL_RE` never matches them and no discard trigger is
#: credited; and Dragon Mage and Sensation Gorger wheel off a TRIGGER, which
#: has no cost to pay and no colon in front of it. All four fall out of the
#: pattern rather than being special-cased.
#:
#: The cost segment is the longest run before the colon that is made ONLY of
#: mana symbols and the additional costs this family uses. A sentence that
#: merely contains a colon cannot be read as an activation cost, because a
#: word is not in the token set.
#:
#: IT IS DELIBERATELY NOT ANCHORED TO A LINE BREAK, and that is not a detail.
#: Scryfall separates a card's abilities with newlines, `cards.json` keeps them
#: and `cards.csv` does not -- so an anchored pattern read Runehorn Hellkite one
#: way in a deck and the other way in a corpus sweep, which is the one thing a
#: sweep exists to prevent. The token set does the work the anchor was doing.
#: WIDENED 2026-09-14 TO READ A DISCARD IN THE COST, which is what a Blood
#: token's whole ability is: "{1}, {T}, Discard a card, Sacrifice this token:
#: Draw a card". Without the `Discard a card` alternative the match died on the
#: D and the ability read as nothing at all.
#:
#: THE SWEEP, because this regex is shared with `activated_wheel` and widening a
#: pattern that something else already reads is how a silent regression ships.
#: Across all 34,890 cards: OLD matched 7,974 costs, NEW matches 8,186 —
#: **212 newly matched, 0 newly dropped**, and **0 cards whose `activated_wheel`
#: reading changes in any field**, checked by running `draw_profile` under both
#: regexes and diffing the six wheel keys plus `unmodelled`. The gain is the
#: looter family the cost alternation could not spell: Anje Falkenrath, Aquamoeba,
#: Advanced Stitchwing, Birgi // Harnfel, and every Blood token in the corpus.
_ACTIVATED_COST_RE = re.compile(
    r"((?:\{[^}]{1,5}\}|Pay (?:\d+|one|two|three|X) life|Sacrifice this [a-z]+"
    r"|Exile this card from your graveyard"
    r"|Discard your hand|Discard (?:a|an|one|two|three|four|X) cards?"
    r"|, |\s)+): ", re.I)
#: How many cards an activation COSTS. Distinct from the effect's own discard:
#: this one is paid before anything resolves, and it is the half that triggers
#: Brallin.
_ACTIVATED_DISCARD_COST_RE = re.compile(
    r"discard (a|an|one|two|three|four|X) cards?", re.I)
#: A cost that consumes its own source cannot be paid twice.
_ACTIVATED_ONE_SHOT_RE = re.compile(r"sacrifice this|exile this", re.I)
_ACTIVATED_SAC_SELF_RE = re.compile(r"sacrifice this", re.I)
#: WHAT CANNOT BE PAID TWICE. Immortus's power-up reminder was the first case
#: and for a while the only one, which is how "only once" came to be spelled as
#: narrowly as the single card that needed it. Reading the tail of the
#: `activated_draw` sweep found two more shapes, both reading as REPEATABLE
#: draw engines: Surge Engine ("{4}{U}{U}: Draw three cards. Activate only if
#: this creature is blue and only once.") and every EXHAUST ability, whose
#: reminder text is "Activate each exhaust ability only once" — Loot, the
#: Pathfinder draws three for {U} and would have recurred every turn forever.
_ACTIVATE_ONLY_ONCE_RE = re.compile(
    r"activate each power-up ability only once"
    r"|activate (?:each [a-z]+ ability )?only once"
    r"|and only once", re.I)
#: A COST THIS MODEL CANNOT PRICE, and both halves overstate in the dangerous
#: direction if read as zero.
#:
#: ENERGY is a resource the goldfish does not have. "Pay six {E}, Sacrifice this
#: enchantment: Draw three cards" (Era of Innovation) and "{T}, Pay {E}{E}{E}:
#: Draw a card" (Bespoke Battlewagon) both read as FREE — a three-card draw for
#: nothing, and a repeatable one-card draw for nothing.
#:
#: {X} IN AN ACTIVATION is not the {X} in a spell's mana cost. `_activation_mana`
#: scores it zero, which matches Scryfall's `cmc` and is right for a card you
#: CAST; for an ability you ACTIVATE it turns Bargaining Table's "{X}, {T}: Draw
#: a card. X is the number of cards in an opponent's hand" into a free
#: repeatable draw engine. Refused and NAMED rather than priced at a number
#: nobody measured.
_ACTIVATED_UNPRICEABLE_RE = re.compile(r"\{E\}|\{X\}", re.I)
#: REMINDER TEXT DESCRIBES A TOKEN'S ABILITY, NOT THE CARD'S, and reading it
#: hands the card an ability it does not have. Every Clue maker says "(It's an
#: artifact with "{2}, Sacrifice this token: Draw a card.")" and every Blood
#: maker says the same with a discard in it — so Voldaren Epicure read as
#: drawing a card itself, and would have been counted TWICE: once here and once
#: as the Blood token it makes. Found by reading the 520-card sweep diff rather
#: than by thinking about it, which is what the sweep is for.
#:
#: Parenthesised text in an oracle is always reminder text, so stripping it is
#: safe and is done for the ACTIVATED readers only — a card's real abilities are
#: never in brackets.
_REMINDER_RE = re.compile(r"\([^)]*\)")
#: The loot rider on an ACTIVATED draw: "{T}: Draw a card, then discard a card"
#: (Thought Courier, The Harvester, Bonded Fetch). The discard is in the EFFECT
#: rather than the cost, and to this model both are the same event — a card
#: leaves the hand — which is the whole of what Brallin charges for. Summed with
#: the cost discard rather than kept apart: no corpus card has both, and a
#: reader who has to add two fields to learn "how many cards leave my hand" will
#: eventually add only one.
_ACTIVATED_THEN_DISCARD_RE = re.compile(
    r"then discards? (a|an|one|two|three|four) cards?", re.I)
#: The zone the ability is activated FROM, when it is not the battlefield.
_ACTIVATED_ELSEWHERE_RE = re.compile(r"from your (graveyard|library|exile)", re.I)


def _activation_mana(cost):
    """Total mana in an activation cost.

    `{T}` and `{Q}` are not mana; `{X}` is zero, which is the same reading
    Scryfall's `cmc` takes and the same one `draw_profile`'s X path corrects
    for separately. Everything else is one mana unless it is a number.
    """
    total = 0
    for symbol in re.findall(r"\{([^}]+)\}", cost or ""):
        inner = symbol.upper()
        if inner.isdigit():
            total += int(inner)
        elif inner in ("T", "Q", "E", "X", "S"):
            continue
        else:
            total += 1
    return total


def activated_wheel(text):
    """The cost and the effect of a wheel that is an ACTIVATED ABILITY.

    Returns `(cost_text, wheel_match, refused)` or None. The effect must begin
    at the colon -- a later sentence that happens to contain a wheel is a
    TRIGGER, not this ability, and Dragon Mage and Sensation Gorger are exactly
    that.

    `refused` names the zone when the ability is activated from somewhere this
    model does not have. It is returned rather than swallowed because the
    caller has to NAME the card: a refusal that reads as an all-zero profile is
    indistinguishable from a card with no draw on it, which is the silent zero
    this whole function exists to stop producing.
    """
    for m in _ACTIVATED_COST_RE.finditer(text or ""):
        cost = m.group(1)
        if "{" not in cost:
            continue
        wheel = _WHEEL_RE.match(text[m.end():])
        if not wheel:
            continue
        elsewhere = _ACTIVATED_ELSEWHERE_RE.search(cost)
        return cost, wheel, (elsewhere.group(1).lower() if elsewhere else None)
    return None


#: A DRAW DOUBLER: "if you would draw a card ... draw two cards instead".
#:
#: EIGHT CARDS IN THE CORPUS, five of them legal in a Jeskai deck — Teferi's
#: Ageless Insight, Bard King of Dale, Thought Reflection, The Value Knight,
#: Vnwxt — which is a family rather than a one-off and so is parsed, per the
#: rule that decides between parsing and declaring.
#:
#: THE EXCEPTION IS IN THE CARD AND IT MATTERS: "except the first one you draw
#: in each of your draw steps". The draw step is the one draw this does NOT
#: double, and in `goldfish_turn` the draw step takes its card directly off the
#: deck rather than through `draw_n` — so multiplying inside `draw_n` models the
#: exception exactly, by construction rather than by a counter somebody has to
#: keep right.
#:
#: THE HELLBENT ONES ARE NOT READ. Blood Scrivener and Phial of Galadriel double
#: only "while you have no cards in hand", a condition this model tracks but
#: which is true at exactly the moment a wheel deck is about to refill — reading
#: them as unconditional would be the most flattering possible error on the deck
#: most likely to run them.
_DRAW_DOUBLER_RE = re.compile(
    r"if you would draw a card(?! while you have no cards in hand)"
    r"[^.\n]{0,80}?draw (two|three) cards? instead", re.I)


#: The EFFECT of an activated draw, anchored at the colon. A later sentence
#: that happens to draw is a TRIGGER, not this ability — the same rule
#: `activated_wheel` states and for the same reason.
#: "EACH PLAYER DRAWS" (2026-11-04): Faerie Mastermind's {3}{U} and Gleaming Splendor's {2}{W}
#: ("Two target players each draw") were unparsed, so the deck's draw-into-Tithe line was
#: invisible. "A card FOR EACH" is refused here: a count this reader does not have.
_ACTIVATED_DRAW_RE = re.compile(
    r"(?P<who>each player |two target players each |target player |you and target opponent each )?"
    r"draws? (a|one|two|three|four|five|six|seven|X) cards?"
    r"(?! for each)", re.I)
#: A LIFE PAYMENT IS A COST (2026-12-14, Griselbrand: "Pay 7 life: Draw seven cards." read as no
#: draw at all and was not named unmodelled; Stirge's "{1}{B}, Pay 1 life, Sacrifice this" lost
#: its mana, the cost read from "Sacrifice this" on).
_ACTIVATED_LIFE_RE = re.compile(r"pay (\d+|one|two|three) life", re.I)
_DRAW_REWRITTEN_RE = re.compile(r"skip your draw step|if you would draw a card, exile", re.I)
#: A CONDITION ON THE ACTIVATION. "Attacking" is one a goldfish can check (Glint-Horn);
#: anything else is refused and named, or the land door would read Arch of Orazca as a
#: free draw every turn.
_ACTIVATE_ONLY_IF_RE = re.compile(r"\s*activate only if ([^.\n]*)", re.I)
_ATTACKING_RE = re.compile(r"\bthis creature is attacking\b", re.I)


def activated_draw(text):
    """The cost and the size of a draw that is an ACTIVATED ABILITY.

    Returns `(cost_text, draw_match, refused)` or None. This is the channel
    behind "{1}, {T}, Sacrifice this artifact: Draw a card" — Mind Stone,
    Commander's Sphere, and every Blood token in the corpus.

    WHY IT WAS WORTH BUILDING. `draw_profile` wants a draw attached to an ETB,
    a cast, an upkeep or a wheel; a draw you BUY by sacrificing the permanent
    matched none of those, so the whole family returned an all-zero profile
    with `unmodelled` still None — the one value that means "nothing to see
    here". Measured across the corpus before this existed: **405 cards carry a
    sacrifice-gated draw and `draw_profile` read zero draw for 400 of them, 99%**.
    Two of the eight replacements priced for sharknado's Goblin Engineer slot
    were in that 400, which is why that sweep could not answer its own question.

    DISJOINT FROM `activated_wheel` BY CONSTRUCTION, not by an `elif` somebody
    can break: a cost whose effect is a wheel is skipped here outright. The two
    channels cost differently — a wheel empties the hand, this draws N — and a
    card read as both would be paid for twice.

    A COST WITH NO MANA SYMBOL IS ALLOWED, unlike `activated_wheel`'s. Commander's
    Sphere is exactly "Sacrifice this artifact: Draw a card" and is real; what is
    refused instead is a cost that is only whitespace, which `_ACTIVATED_COST_RE`
    can match and which would hand every card in the corpus a free draw.
    """
    text = _REMINDER_RE.sub(" ", text or "")
    for m in _ACTIVATED_COST_RE.finditer(text):
        cost = m.group(1)
        # A REAL COST, or nothing. Mana, a sacrifice, an exile, or a discard.
        if ("{" not in cost
                and not _ACTIVATED_ONE_SHOT_RE.search(cost)
                and not _ACTIVATED_DISCARD_COST_RE.search(cost)
                and not _ACTIVATED_LIFE_RE.search(cost)):
            continue
        rest = text[m.end():]
        # BELT AND BRACES, AND LABELLED AS SUCH. Today this is unreachable: a
        # wheel's effect always begins "each player discards" or "you shuffle",
        # and `_ACTIVATED_DRAW_RE` is anchored on "draw", so no text can satisfy
        # both. It was written believing it was load-bearing and the proof-by-
        # re-introduction found otherwise — deleting it turned no test red. It
        # stays because the disjointness it guards is an assumption about
        # TEMPLATING rather than about code, and a future "…: Draw seven cards,
        # then discard your hand" would break it silently. The corpus-wide
        # assertion in the tests is what actually holds the property.
        if _WHEEL_RE.match(rest):
            continue
        drew = _ACTIVATED_DRAW_RE.match(rest)
        if not drew:
            continue
        # REFUSED AND NAMED, never priced at zero. See `_ACTIVATED_UNPRICEABLE_RE`:
        # energy and {X} both read as FREE through `_activation_mana`, which turns
        # a six-energy draw-three and an X-cost draw engine into gifts.
        # AN {X} THAT IS THE DRAW (2026-12-13, Folio of Fancies: "{X}{X}, {T}: Each player
        # draws X cards") is priced: X is bought with what the turn left. Any other {X} or
        # energy stays refused.
        _x_draw = (drew.group(2).upper() == "X" and "{E}" not in cost.upper()
                   and "{X}" in cost.upper())
        if _ACTIVATED_UNPRICEABLE_RE.search(cost) and not _x_draw:
            return cost, drew, "an unpriceable cost"
        _only = _ACTIVATE_ONLY_IF_RE.match(rest[rest.find(".", drew.end()) + 1:]) \
            if "." in rest[drew.end():] else None
        if _only and not _ATTACKING_RE.search(_only.group(1)) \
                and not _ACTIVATE_ONLY_ONCE_RE.search(_only.group(0)):
            return cost, drew, "a condition"
        # A DRAW THAT IS PAID BACK FROM THE HAND (Arcane Artisan, "then exiles a card from their
        # hand"): card-neutral, and not a discard, so it is refused and named, never a free card.
        if re.match(r"[^.]*, then exiles? a card from (?:their|your) hand", rest[drew.end():], re.I):
            return cost, drew, "an exile from hand"
        # A DRAW THAT PUTS ITSELF BACK ON TOP (2026-12-14, Sensei's Divining Top: "{T}: Draw a
        # card, then put this artifact on top of its owner's library"): the next draw is the
        # card itself, so it is card-neutral. Priced, it read as a free card every turn (about
        # one extra card by T8 on Heliod). Refused and named; its look-and-find for Approach is
        # the window's `top`, read elsewhere. The only card in the corpus of this shape.
        if re.match(r"[^.]*, then put (?:this \w+|[^.,]*?) on top of its owner's library",
                    rest[drew.end():], re.I):
            return cost, drew, "puts itself back on top (card-neutral)"
        elsewhere = _ACTIVATED_ELSEWHERE_RE.search(cost)
        return cost, drew, (elsewhere.group(1).lower() if elsewhere else None)
    return None


#: A BLOOD TOKEN IS A STOCKPILE, the way a Treasure is, and `blood_profile` is
#: deliberately shaped like `treasure_profile` beside it — `(count, trigger)`,
#: with `unmodelled` for a trigger this model has no event for.
#:
#: WHAT A BLOOD IS, in one line: "{1}, {T}, Discard a card, Sacrifice this
#: token: Draw a card". It is CARD-NEUTRAL — one leaves the hand, one arrives —
#: so it generates no card advantage at all. What it generates is EVENTS, and a
#: deck whose commanders charge for a discard and for a draw is paid twice for
#: each one. `_NONCREATURE_TOKENS` has always listed "blood", so the model knew
#: not to count it as a body; it simply had nothing else to do with it.
#: THE COUNT ALTERNATION STOPPED AT "four" AND ACCEPTED NO DIGITS, which is a
#: narrowness rather than a decision — `_NUMBER_WORDS` beside it goes to ten,
#: and Magic writes counts as words on cards and as digits nowhere in this
#: corpus but everywhere in a hand-written sensitivity. Found by a ceiling run
#: whose three arms came back byte-identical because "create 3 Blood tokens",
#: "create 5 Blood tokens" and "create 1 Blood token" all failed to match and
#: fell through to the same `unmodelled` bucket.
_BLOOD_CREATE_RE = re.compile(
    r"creates? (a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+"
    r"|X|that many|a number of) (?:\w+ )?Blood tokens?", re.I)
#: THE SECOND HALF OF "DOES THIS CARD MAKE BLOOD AT ALL", and it exists because
#: reading all 44 Blood cards in the corpus card by card found two the create
#: pattern could not spell: Lacerate Flesh ("create a number of Blood tokens
#: equal to the amount of excess damage") and Transmutation Font ("{T}: Create
#: your choice of a Blood token, a Clue token, or a Food token"). Both returned
#: `(0, None)` — the value that means NO BLOOD TEXT — when the truth is "makes
#: Blood, through a channel this model has no event for". That is the silent
#: zero this whole file exists to stop producing, so anything mentioning a
#: created Blood that the count pattern misses lands in `unmodelled` instead.
_BLOOD_LOOSE_RE = re.compile(r"creates?[^.\n]{0,60}Blood token", re.I)
#: "a Blood token for each opponent" — three in a four-player pod, which is the
#: table this model's damage is already reported against.
_BLOOD_PER_OPPONENT_RE = re.compile(r"Blood token for each opponent", re.I)
#: ONE SENTENCE BOUNDARY IS ALLOWED, and Voldaren Epicure is why: "When this
#: creature enters, it deals 1 damage to each opponent. Create a Blood token."
#: The create is a second SENTENCE and still part of the same triggered
#: ability's resolution — standard templating — so a pattern that stops at the
#: first full stop reads the best one-mana Blood maker in the corpus as
#: `unmodelled`. Same shape as `_EVENT_TRIGGER_RE`'s optional second clause.
_BLOOD_ETB_RE = re.compile(
    r"when(?:ever)? (?:this|[\w,' ]{0,30}?) enters"
    r"[^.\n]{0,80}(?:\.[^.\n]{0,80})?creates? [^.\n]{0,30}Blood", re.I)
_BLOOD_COMBAT_RE = re.compile(
    r"deals combat damage to a player[^.]{0,60}creates? [^.]{0,30}Blood", re.I)


def blood_profile(card):
    """How this card makes Blood tokens, and whether a goldfish can see it.

    Returns `(per_event, trigger)` where trigger is `etb` (once, on arrival),
    `per_opponent` (an ETB scaled by the pod), `combat` or `unmodelled`.
    A card with no Blood text returns `(0, None)`.

    `combat` is REPORTED AND NOT ACTED ON unless `model_combat` is also set,
    because a Blood made by connecting is a Blood a blocker can prevent, and
    this model has no blockers — the same reason the whole combat pillar is
    opt-in.
    """
    text = card.get("oracle_text") or ""
    if not _BLOOD_CREATE_RE.search(text):
        # NAMED, NOT ZEROED. See `_BLOOD_LOOSE_RE`: a card that plainly creates
        # Blood in a shape the count pattern cannot read is `unmodelled`, which
        # `meta` surfaces; `(0, None)` would file it with the vanilla bears.
        return (1, "unmodelled") if _BLOOD_LOOSE_RE.search(text) else (0, None)
    if _BLOOD_PER_OPPONENT_RE.search(text):
        # One Blood per opponent at the table (`GOLDFISH_OPPONENTS`).
        return GOLDFISH_OPPONENTS, "per_opponent"
    match = _BLOOD_CREATE_RE.search(text)
    word = (match.group(1) or "a").lower()
    count = int(word) if word.isdigit() else _NUMBER_WORDS.get(word, 1) or 1
    # ETB IS CHECKED FIRST BECAUSE A CARD CAN BE BOTH, and when it is, the ETB
    # half is the one that is GUARANTEED. Ivora, Insatiable Heir reads "When
    # Ivora enters and whenever it deals combat damage to a player, create a
    # Blood token" — one trigger clause, two conditions. Filing her under
    # `combat` would put her whole contribution behind `model_combat`, which is
    # off for most decks, and understate a Blood that arrives on turn two
    # whatever the board does.
    if _BLOOD_ETB_RE.search(text):
        return count, "etb"
    if _BLOOD_COMBAT_RE.search(text):
        return count, "combat"
    # A SPELL MAKES ITS BLOOD ON RESOLUTION, which is the same event as casting
    # it — the shape `treasure_profile` already calls `cast`. Six corpus cards
    # are this and nothing else (Grisly Ritual, Vampire's Kiss, Syphon Essence,
    # Pointed Discussion, Bloody Betrayal, Vampires' Vengeance); three are legal
    # in sharknado's identity. Left as `unmodelled` they would be a permanent
    # blind spot in a channel built for exactly this deck.
    if "Instant" in (card.get("type_line") or "") or "Sorcery" in (card.get("type_line") or ""):
        return count, "spell"
    return count, "unmodelled"


#: A PAYOFF WHEN AN ARTIFACT LEAVES THE BATTLEFIELD, which is the event a Blood
#: token creates every time it is cracked.
#:
#: PARSED, NOT DECLARED, and the repo's own rule is what decides that: "an
#: ability only one card in the corpus has is DECLARED per deck; one a handful
#: share is parsed after a sweep." Jaws, Relentless Predator was the card that
#: raised it — "Whenever a noncreature artifact is sacrificed or destroyed, Jaws
#: deals 1 damage to each opponent" — and its exact wording IS a corpus of one.
#: The FAMILY is not: **48 cards** pay for an artifact or a Blood token leaving
#: the battlefield, in four shapes this model already has words for — damage to
#: each opponent, a +1/+1 counter, a card, and a life-loss that is the same
#: event wearing different prose.
#:
#: Both halves of the trigger are read because Magic writes it both ways:
#: "whenever you sacrifice an artifact" (Crime Novelist) and "whenever an
#: artifact is put into a graveyard from the battlefield" (Disciple of the
#: Vault) are the same event to this model, which has no graveyard and no
#: destruction — only sacrifice.
#: THREE WORDINGS, ONE EVENT. Magic writes this trigger as "whenever you
#: sacrifice an artifact" (Crime Novelist), "whenever an artifact is put into a
#: graveyard from the battlefield" (Disciple of the Vault) and "whenever a
#: noncreature artifact is sacrificed or destroyed" (Jaws, Relentless Predator).
#: The first cut spelled only two of them and Jaws — the card the whole channel
#: was built for — read as nothing at all.
_ARTIFACT_SAC_TRIGGER_RE = re.compile(
    r"whenever (?:you sacrifice (?:a|an|one or more|another)"
    r"|(?:a|an|another|one or more)?[^,.]{0,40}?(?:is|are) put into a graveyard"
    r"|(?:a|an|another|one or more)?[^,.]{0,40}?(?:is|are) sacrificed)"
    r"[^.\n]{0,60}?(?P<effect>[^.\n]{0,120})", re.I)
#: The subject has to be an artifact or a Blood token, and the clause the
#: trigger opens is where that noun lives — the lesson `_TOKEN_CREATED_TRIGGER_RE`
#: records about a `.*` sitting where the subject should be.
_ARTIFACT_SAC_SUBJECT_RE = re.compile(r"artifact|Blood token", re.I)
#: "target opponent loses 1 life" — one seat, not the table.
_ARTIFACT_SAC_ONE_OPPONENT_RE = re.compile(
    r"(?:target |that )?(?:opponent|player) loses? (\d+) life", re.I)


def artifact_sac_payoffs(card):
    """What this card pays when an artifact you control is sacrificed.

    Shaped exactly like `event_payoffs` beside it — a FLAT amount per EVENT —
    because it is the same kind of claim about the same kind of trigger, and a
    second shape would need a second reader in the turn loop.

    ONLY THE OPPONENT-FACING HALF OF A LIFE SWING IS READ. "Each opponent loses
    1 life" is damage this model has a number for; "you gain 5 life" is not,
    because the model has no life total of its own and a field nothing applies
    is the silent zero this file exists to stop producing.
    """
    text = card.get("oracle_text", "") or ""
    out = {"per_artifact_sac_damage": 0, "per_artifact_sac_counter": 0,
           "per_artifact_sac_draw": 0, "unmodelled": None}
    hit = False
    for m in _ARTIFACT_SAC_TRIGGER_RE.finditer(text):
        clause = text[m.start():m.end()]
        if not _ARTIFACT_SAC_SUBJECT_RE.search(clause):
            continue
        hit = True
        effect = m.group("effect") or ""
        dmg = _EVENT_DAMAGE_RE.search(effect)
        if dmg:
            out["per_artifact_sac_damage"] += int(dmg.group(1) or dmg.group(2))
        else:
            # THE SAME EVENT IN THE OTHER VOICE. `_EVENT_DAMAGE_RE` knows "each
            # opponent loses N life"; this family more often says "target
            # opponent loses N life" (Disciple of the Vault), which is ONE
            # opponent rather than the table. Counted as one, which understates
            # against a pod of three and is the direction this file always
            # errs — never as the "each opponent" number, which would treble it.
            single = _ARTIFACT_SAC_ONE_OPPONENT_RE.search(effect)
            if single:
                out["per_artifact_sac_damage"] += int(single.group(1))
        if _EVENT_COUNTER_RE.search(effect):
            out["per_artifact_sac_counter"] += 1
        drw = _EVENT_DRAW_RE.search(effect)
        if drw:
            out["per_artifact_sac_draw"] += _DRAW_WORDS[drw.group(1).lower()]
    if hit and not any(v for k, v in out.items() if k != "unmodelled"):
        out["unmodelled"] = card.get("name")
    return out


def event_payoffs(card):
    """What this card pays on a discard or a draw, and the shape of each.

    Keyed like the drain pillar's `payoff_fixed`: a FLAT amount per EVENT.
    `second_draw_*` fires once per turn on the second draw. A payoff that
    DRAWS on a draw (Curiosity-class loops) is deliberately not read: a
    goldfish with no cap would draw its whole library and call it steam.
    """
    # REMINDER TEXT IS NOT THE CARD'S OWN EFFECT, and here it was being read as
    # one. `activated_draw` learned this on 2026-09-14 and this function did not:
    # Magmakin Artillerist is "Whenever you discard one or more cards, this
    # creature deals that much damage to each opponent. Cycling {1}{R} ({1}{R},
    # Discard this card: Draw a card.)" — and the parenthesised CYCLING reminder
    # fell inside the trigger's effect window, so the card read as
    # `per_discard_draw: 1` and NO DAMAGE AT ALL. It is a per-discard damage
    # source on a deck whose one declared single point of failure is "a second
    # per-discard damage source" at 39.5%, and it was invisible on exactly that
    # axis while claiming a draw it does not have.
    #
    # THE SWEEP: three corpus cards change when reminder text is stripped, and
    # all three change correctly — Magmakin gains its damage and loses the
    # phantom draw; Marauding Mako and Scrounging Skyray lose a phantom draw
    # each. Parenthesised text in an oracle is always reminder text, so the
    # strip is safe by construction.
    #
    # A FACE BOUNDARY ENDS A TRIGGER'S WINDOW. Defacing Duskmage's front face says
    # "whenever an opponent draws their second card each turn, this creature
    # becomes prepared" and its spell face says "Draw two cards"; joined by " // "
    # the window ran across the boundary and the trigger read as drawing two
    # (2026-10-04, found when GOLDFISH_OPPONENTS tripled it). As a line break the
    # window stops there, and a trigger printed on a back face still matches.
    text = _REMINDER_RE.sub(" ", card.get("oracle_text", "") or "").replace(" // ", "\n")
    # OMINOUS SEAS IS A COUNTER ENGINE, NOT A TOKEN PER DRAW (2026-11-27): its "Whenever you draw a
    # card, put a foreshadow counter ... Remove eight ...: Create an 8/8" read here as an 8/8 per
    # card drawn. `engine_profile`'s `draw_counter_token` reads it; this reader does not see it.
    text = _DRAW_COUNTER_TOKEN_RE.sub(" ", text)
    out = {"per_discard_damage": 0, "per_discard_counter": 0,
           "per_discard_draw": 0, "per_discard_token_power": 0,
           "first_discard_draw": bool(_FIRST_DISCARD_DRAW_RE.search(text)),
           "per_draw_damage": 0, "per_draw_counter": 0,
           # Iron Man, Armored Avenger (2026-11-25): the per-draw counter goes on TARGET
           # creature -- a pilot aims it at the commander, not the card that made it.
           "per_draw_counter_target": False,
           "per_draw_token_power": 0,
           "second_draw_damage": 0, "second_draw_token_power": 0,
           # THE TAX ON THE OTHER HALF OF A WHEEL: what an OPPONENT drawing
           # pays us. `_our_draw` is safe where the same field on our own draws
           # is refused as a Curiosity loop -- our draws do not cause theirs,
           # so it terminates by construction.
           "per_opponent_draw_damage": 0, "per_opponent_draw_our_draw": 0,
           "opponent_second_draw_damage": 0, "opponent_second_draw_our_draw": 0,
           "per_discard_batch": False, "per_discard_counter_batch": False,
           "per_discard_typed_treasure": (), "cumulative_upkeep": 0, "per_discard_modes": None,
           "per_opponent_cast_noncreature": False,
           "per_draw_gain": 0, "per_discard_gain": 0, "token_colors": [],
           "per_opponent_draw_paid_draw": 0, "per_opponent_draw_paid_cost": 0,
           "per_opponent_cast_draw": 0, "per_opponent_cast_taxed": False,
           "per_opponent_cast_first": False,
           "tenth_counter_draw": 0, "tenth_counter_gain": 0,
           # DAMAGE ON THEIR TURN (Fevered Visions, Sulfuric Vortex): N a turn
           # against the one seat, when its hand meets `_hand_min` (0 = always).
           "per_opponent_turn_damage": 0, "per_opponent_turn_damage_hand_min": 0,
           # IMPULSE ON A DISCARD (2026-11-25, Inti): the top card exiled, playable until the
           # next end step -- not a draw, so no per-draw payoff sees it.
           "per_discard_impulse": 0,
           "unmodelled": None}
    if _DISCARD_IMPULSE_RE.search(text):
        out["per_discard_impulse"] = 1
    _td, _tmin = _turn_damage(text)
    if _td:
        out["per_opponent_turn_damage"] = _td
        out["per_opponent_turn_damage_hand_min"] = _tmin
    hit = False
    for m in _EVENT_TRIGGER_RE.finditer(text):
        hit = True
        effect = m.group("effect") or ""
        if m.group("opp"):
            kind = m.group("opp").lower()
            prefix = ("opponent_second_draw" if "second" in kind
                      else "per_opponent_draw")
            if _EVENT_PAID_RE.search(effect):
                pd = _EVENT_PAID_DRAW_RE.search(effect)
                if pd and prefix == "per_opponent_draw":
                    out["per_opponent_draw_paid_draw"] += _DRAW_WORDS[pd.group(2).lower()]
                    out["per_opponent_draw_paid_cost"] = int(pd.group(1))
                continue        # any other paid shape falls through to `unmodelled`
            odmg = _EVENT_OPP_DAMAGE_RE.search(effect)
            if odmg:
                out[prefix + "_damage"] += int(odmg.group(1) or odmg.group(2))
            odrw = _EVENT_DRAW_RE.search(effect)
            if odrw:
                out[prefix + "_our_draw"] += _DRAW_WORDS[odrw.group(1).lower()]
            continue
        kind = m.group("you").lower()
        prefix = ("per_discard" if kind.startswith("discard")
                  else "second_draw" if "second" in kind else "per_draw")
        dmg = _EVENT_DAMAGE_RE.search(effect)
        # "THAT MUCH" FIRST: in the flattened corpus text Magmakin's effect
        # window runs on into its cycling sentence ("it deals 1 damage to each
        # opponent"), so a numbered match there would read the right total by
        # accident and the wrong instance count. Both text forms read the same.
        if prefix == "per_discard" and kind.startswith("discard one or more") \
                and _EVENT_THAT_MUCH_RE.search(effect):
            out["per_discard_damage"] += 1
            out["per_discard_batch"] = True
        elif dmg:
            out[prefix + "_damage"] += int(dmg.group(1) or dmg.group(2))
        if prefix != "second_draw":
            if _EVENT_COUNTER_RE.search(effect):
                out[prefix + "_counter"] += 1
                if prefix == "per_draw" and _EVENT_COUNTER_TARGET_RE.search(effect):
                    out["per_draw_counter_target"] = True
            elif prefix == "per_discard" and _EVENT_THAT_MANY_COUNTERS_RE.search(effect):
                out["per_discard_counter"] += 1
                out["per_discard_counter_batch"] = True
            # "you gain N life" IS read since 2026-10-11, as GAIN EVENTS the
            # drain pillar counts (it has no own life total, and needs none).
            g = _EVENT_GAIN_RE.search(effect)
            # An intervening "if" (Starving Revenant's descend 8) is a
            # condition this model cannot check; read it and it fires always.
            if g and not re.match(r"\s*if\b", effect, re.I):
                w = g.group(1).lower()
                out[prefix + "_gain"] += int(w) if w.isdigit() else _DRAW_WORDS[w]
            drw = _EVENT_DRAW_RE.search(effect)
            if drw and prefix == "per_discard":
                out["per_discard_draw"] += _DRAW_WORDS[drw.group(1).lower()]
        tok = _EVENT_TOKEN_RE.search(effect)
        if tok:
            out[prefix + "_token_power"] += int(tok.group(1))
            # THE TOKEN'S COLOURS, for a damage replacement that asks (The
            # Locust God's Insects are blue AND red, so Torbran boosts them).
            out["token_colors"] = sorted(_COLOUR_WORD[w] for w in _COLOUR_WORD
                                         if re.search(rf"\b{w}\b", tok.group(0), re.I))
    oc = _OPP_CAST_DRAW_RE.search(text)
    if oc:
        out["per_opponent_cast_draw"] += _DRAW_WORDS[oc.group("n").lower()]
        out["per_opponent_cast_taxed"] = bool(oc.group("tax"))
        out["per_opponent_cast_noncreature"] = bool(oc.group("noncreature")
                                                    or oc.group("noncreature_first"))
        out["per_opponent_cast_first"] = bool(oc.group("first"))
    # SHANG-CHI'S TENTH COUNTER (2026-11-06): one trigger, once, when the payoff's own
    # counters reach ten. The counters are the per-draw ones read above.
    _tc = _TENTH_COUNTER_DRAW_RE.search(text)
    if _tc:
        out["tenth_counter_draw"] = _DRAW_WORDS.get(_tc.group(1).lower(), 0)
        out["tenth_counter_gain"] = int(_tc.group(2) or 0)
    _dtt = _DISCARD_TYPED_TREASURE_RE.search(text)
    if _dtt:
        out["per_discard_typed_treasure"] = tuple(
            w.strip() for w in re.split(r",|\bor\b", _dtt.group(1)) if w.strip())
    if _DISCARD_MODES_RE.search(text):
        _life = _MODE_LIFE_RE.search(text)
        out["per_discard_draw"] = out["per_discard_damage"] = 0
        out["per_discard_modes"] = {"draw": bool(re.search(r"\u2022 draw a card", text, re.I)),
                                    "treasure": bool(re.search(r"\u2022 create a treasure", text, re.I)),
                                    "life": int(_life.group(1)) if _life else 0}
    if hit and not any(v for k, v in out.items() if k != "unmodelled"):
        out["unmodelled"] = card.get("name")
    # READ LAST, so a card with the upkeep and no read payoff is not a payoff.
    _cu = _CUMULATIVE_UPKEEP_RE.search(text)
    if _cu and any(v for k, v in out.items() if k != "unmodelled"):
        out["cumulative_upkeep"] = int(_cu.group(1))
    return out


def has_event_payoff(profile):
    return any(v for k, v in (profile or {}).items() if k != "unmodelled")


# ── Sacrifice and death ───────────────────────────────────────────────────
#
# THE HOLE THIS FILLS IS THE BIGGEST ONE THIS MODEL HAS EVER HAD. Nothing died
# here: no blockers, no removal, no sacrifice outlets. So every death-triggered
# card in a deck was priced at exactly zero, and on edgar-vampires' drain
# refactor that is TWENTY OF NINETY-NINE CARDS — Blood Artist, Zulaport
# Cutthroat, Cruel Celebrant, Bastion of Remembrance, Viscera Seer, Ashnod's
# Altar, Phyrexian Tower, Skullclamp, Woe Strider. The deck's entire stated
# engine, contributing nothing to any published figure.
#
# WHAT IS MODELLED: a FREE, repeatable sacrifice outlet converting creature
# TOKENS into whatever the death payoffs in play pay out — life loss (which is
# damage here, same as the arrival channel), a card, or a Treasure.
#
# WHAT IS NOT, AND WHY THE POLICY IS THE HARD PART. A real pilot sacrifices in
# response to a wipe or for lethal, and this model has neither. Any fixed rule
# is wrong somewhere: keep every token and the drain never fires; sacrifice
# every token and the board never grows. So the rule is stated rather than
# tuned, and the two extremes BRACKET the truth — a run without the flag is the
# floor, a run with it is the ceiling, and the deck's real value is between.
#
#   THE POLICY: after combat has swung, sacrifice creature TOKENS to a free
#   outlet while any death payoff is in play. Nontoken creatures are never
#   sacrificed — a pilot does not feed Blood Artist to the Altar.
#
# Sacrificing after `attackers` is snapshotted is what makes it a conversion of
# a token that has ALREADY attacked rather than a trade against this turn's
# swing.
#: THE ANCHOR TAKES A BARE LINE BREAK (2026-11-24). It was `[.\n] `, a period OR a newline
#: and then a space, so "Flying, lifelink\nSacrifice a creature: ..." (Vish Kal, Blood Arbiter)
#: was no outlet at all; only a card whose outlet opened its text, or followed ". ", matched.
#: A LIFE PAYMENT IS NOT MANA (2026-12-14, the pilot: "fix Yawgmoth"): "Pay 1 life, Sacrifice
#: another creature:" is as free as an outlet gets in a goldfish with no attacker. The sweep
#: found six creature outlets (Yawgmoth, Razaketh, The Multifaceted Phyrexian, Susur Secundi,
#: Warren Soultrader, Ellie, Vengeful Hunter); Strands of Night eats a Swamp and stays out.
_FREE_SAC_OUTLET_RE = re.compile(
    r"(?:^|\.\s|\n)(?:pay (?:\d+|one|two) life, )?sacrifice (?:a|another) "
    r"(?:creature|creature or artifact|artifact or creature)[^:.\n]{0,20}:",
    re.IGNORECASE)
#: A COSTED OUTLET IS NOT A FREE ONE. 180 corpus cards put mana or a tap symbol
#: in front of the colon — Phyrexian Tower, Indulgent Aristocrat, Acolyte of
#: Aclazotz — and a tap symbol also caps it at once a turn. Counting those as
#: free would hand this deck an engine it has to pay for; they are NAMED in
#: `meta.sacrifice` instead. 48 outlets in the corpus are genuinely free.
_COSTED_SAC_OUTLET_RE = re.compile(
    r"(?:\{[^}]+\}|\{T\})[^:.\n]{0,40}?sacrifice (?:a|an|another)[^:.\n]{0,30}:",
    re.IGNORECASE)
#: "Whenever [this creature or] another creature you control dies". The self-only
#: form ("When THIS creature dies") is deliberately not read: this model only
#: sacrifices tokens, and a token is never the card carrying the trigger.
#:
#: TWO IDIOMS THIS MISSED, and both were on the deck that exposed the whole gap:
#:
#: 1. A CARD THAT NAMES ITSELF. Pashalik Mons reads "Whenever Pashalik Mons or
#:    another Goblin you control dies" — the oracle text uses the card's own name
#:    where other cards say "this creature", so the alternation could not reach
#:    "or another". `[A-Z][\w' ,-]{2,30}? or another` is that form.
#:
#: 2. "IS PUT INTO A GRAVEYARD FROM THE BATTLEFIELD" IS WHAT "DIES" MEANS
#:    (CR 700.4). Boggart Shenanigans spells it out longhand, and so do the older
#:    cards generally — the short word was introduced later. Reading only "dies"
#:    made a death trigger's age decide whether the model could see it.
#: 3. THE PLURAL (2026-10-19). "Whenever one or more other creatures DIE, draw a
#:    card. This ability triggers only once each turn" — Morbid Opportunist,
#:    Vraan, Executioner Thane, Scavenger's Talent, Sengir Connoisseur: twenty
#:    corpus cards word the trigger in the plural, and "dies" cannot reach "die".
#:    On edgar-vampires' mean-v1 two of the five adds read as NOTHING for it, and
#:    the pilot's draw axis measured as a loss on cards bought for draw. Sweep:
#:    +20 triggers, all creatures dying, none a self-death.
_DEATH_TRIGGER_RE = re.compile(
    r"whenever (?:this creature or another|[A-Z][\w' ,-]{2,30}? or another"
    r"|another|a|one or more)"
    r"[\w' ]{0,26}?(?:you control )?"
    r"(?:dies\b|die\b|is put into a graveyard from the battlefield)", re.IGNORECASE)
#: "THIS ABILITY TRIGGERS ONLY ONCE EACH TURN" is a cap on the whole trigger, so
#: it is read on the trigger, not per payload: Vraan drains once a turn however
#: many tokens the sweep converts. The arrival channel keeps its own
#: `_DRAW_ONCE_RE`; the two idioms differ in wording.
_DEATH_ONCE_RE = re.compile(r"triggers only once each turn|once each turn", re.IGNORECASE)
#: A PAYOFF BEHIND A CHOICE OR A PRICE IS NOT A PAYOFF THIS MODEL CAN PROMISE.
#: Erebos, Bleak-Hearted ("you may pay 2 life. If you do, draw a card"),
#: Crossway Troublemakers, Harvester of Souls ("you may draw"), Taborax — fifteen
#: corpus cards were credited a free draw per death on a clause the text gates.
#: The same contract `_DRAW_CONDITIONAL_RE` keeps for ETB draw, one channel over:
#: a gated payload is NAMED in `unreadable`, never assumed on. A bare "you may"
#: is NOT a gate here: "you may have Boggart Shenanigans deal 1 damage to
#: target player" and Harvester of Souls' "you may draw a card" are free choices
#: a pilot always takes — the gate is a PRICE ("may pay") or a CONDITION.
_DEATH_CONDITIONAL_RE = re.compile(r"\b(?:if|unless|may pay)\b", re.IGNORECASE)
#: A SUBJECT THAT IS NOT A CREATURE. Widening the trigger to read "is put into a
#: graveyard from the battlefield" (CR 700.4's own words for "dies") also admits
#: the permanents that are not creatures, and the corpus sweep is what said so:
#: four cards fired on a creature death that trigger on an ENCHANTMENT or an
#: ARTIFACT reaching the graveyard — Wicked Visitor, Urza's Miter, Ashiok's Reaper
#: and Femeref Enchantress, four of the ten this widening first appeared to gain.
#:
#: A GUARD BESIDE THE PATTERN RATHER THAN A LOOKAHEAD INSIDE IT. The subject slot
#: holds anything from "nontoken creature" to "colorless creature" to a bare
#: creature type ("Goblin"), so a negative lookahead tight enough to reject
#: "enchantment" kept rejecting those too. "creature" anywhere in the subject wins
#: — "another creature or artifact you control" is a creature death as well.
_NON_CREATURE_SUBJECT_RE = re.compile(
    r"\b(?:land|artifact|enchantment|permanent|planeswalker|token)s?\b", re.I)


def _subject_is_a_creature(matched):
    """Does this death trigger fire on a CREATURE dying?"""
    if re.search(r"creature", matched, re.I):
        return True
    return not _NON_CREATURE_SUBJECT_RE.search(matched)


#: "TARGET OPPONENT loses 2 life" (Vein Ripper) is the same drain as "target
#: player" to a goldfish with one opponent; it was `unreadable` (2026-10-19).
_DEATH_DRAIN_RE = re.compile(
    r"each opponent loses (\d+) life|target player loses (\d+) life"
    r"|target opponent loses (\d+) life",
    re.IGNORECASE)
_DEATH_DRAW_RE = re.compile(r"(?:you )?draw (a|one|two) cards?", re.IGNORECASE)
_DEATH_TREASURE_RE = re.compile(r"create a treasure token", re.IGNORECASE)
#: RETIRED 2026-09-13 (#34). It was `SAC_LIMIT_PER_TURN = 20`, a cap on how many
#: tokens one turn could sacrifice, described as "a runaway guard, the same shape
#: as `ETB_CHAIN_LIMIT`".
#:
#: The hazard it named is real — a death payoff that makes a token is a loop —
#: and no payoff in the model does it: they drain, draw and make Treasure, none
#: of which is a battlefield entry. The sweep iterates a SNAPSHOT of a list it
#: never appends to, so it terminates structurally and the number was guarding
#: nothing.
#:
#: What it DID was truncate. Edgar reaches twenty tokens on turn ten under
#: eminence with Anointed Procession and Mondrak; measured, a busy game converts
#: THIRTY-ONE, and the cap stopped it at twenty while reporting the truncation
#: as a runaway. `goldfish_turn` now asserts the battlefield does not GROW
#: during the sweep, which is the loop stated as itself.


#: EMINENCE THAT MINTS A BODY, and the reason this file existed for a year
#: without it: `command_zone_reduction` reads the commander for COST REDUCTION
#: (The Ur-Dragon's eminence), and Edgar Markov's eminence does something else
#: entirely — "whenever you cast another Vampire spell, if Edgar is in the
#: command zone or on the battlefield, create a 1/1 black Vampire creature
#: token". It is live from turn one, it cannot be removed, and it is the deck's
#: whole token engine. Unmodelled, every one of those tokens was missing: the
#: bodies, the arrival-damage payoffs they fire, the arrival DRAW they fire, and
#: the fuel the sacrifice model eats. `deck-audit`'s engine brief describes it in
#: prose and the simulation could not see it.
#:
#: 92 corpus cards carry this shape and exactly ONE is a commander on this
#: bench, so implementing it moves edgar-vampires and no other deck.
_CAST_TOKEN_RE = re.compile(
    r"whenever you cast (?:another |a |an )?([\w' ]{0,20}?)spell[^.]{0,80}?"
    r"create (a|two|three) ([\w/+\- ]{0,40}?)creature token", re.IGNORECASE)
_PT_RE = re.compile(r"(\d+)/(\d+)")


#: A TOKEN DOUBLER, FOR CREATURE TOKENS. `treasure_doubler` has existed since
#: the Treasure model and its own comment calls the shape "Procession-style xN"
#: — but it was only ever applied to Treasures, so Anointed Procession, Parallel
#: Lives, Doubling Season and Mondrak doubled nothing that fights.
#:
#: On edgar-vampires that is THREE cards (Anointed Procession, Elspeth Storm
#: Slayer, Mondrak) and it compounds with the commander's eminence, which mints
#: a token on every other Vampire cast. `deck-audit`'s engine brief for this deck
#: says it in one line — "eminence mints a free body every time you cast a
#: Vampire and the doublers turn one mint into four" — and neither half of that
#: sentence was in the simulation.
#:
#: 11 corpus cards match; the six TRIPLERS ("three times that many") are left
#: alone rather than read as x2, and two conditional matches are excluded: Kaya,
#: Geist Hunter doubles only "until end of turn" off a -2, and Hosting Season is
#: gated on a calendar date.
_TOKEN_DOUBLER_RE = re.compile(
    r"if (?:an effect would create )?one or more tokens would be created"
    r"[^.]{0,80}?twice that many|if an effect would create one or more tokens"
    r"[^.]{0,80}?twice that many", re.IGNORECASE)
#: A GRANT THAT WEARS OFF. Named for the effect rather than for the token
#: doubler that needed it first, because the damage multiplier needs the very
#: same test and a second copy of this list is a second copy that drifts.
_TEMPORARY_EFFECT_RE = re.compile(
    r"until end of turn|this turn|while it's", re.IGNORECASE)


#: A TRIGGER THAT COMES ROUND AGAIN. "Whenever a Dragon you control attacks, it
#: gains double strike until end of turn" wears off every turn and is re-applied
#: every turn, so to a model that attacks every turn it is permanent. This is
#: what separates Atarka from Cleaver Riot, whose identical clause fires once.
_RECURRING_TRIGGER_RE = re.compile(r"whenever|at the beginning of", re.I)


def _permanent_damage_multiplier(text, type_line=""):
    """Does this card double the team's damage FOR GOOD, or for a turn?

    THE CONDITION IS SCOPED TO THE CLAUSE IT ATTACHES TO — the lesson
    `token_doubler` below already records, applied to the channel that did not
    have it. `_TEAM_DOUBLE_STRIKE_RE` matched any "creatures you control ...
    gain double strike" anywhere in the oracle, so a ONE-TURN pump read as a
    permanent x2 on everything the deck would ever deal.

    MEASURED ON sharknado: Elesh Norn // The Argent Etchings carried
    `team_damage_multiplier: 2` off its SAGA BACK FACE, chapter II — "Creatures
    you control get +1/+1 and gain double strike until end of turn" — a single
    turn, on a face reachable only by paying {2}{W} and sacrificing three other
    creatures. The deck's damage at turn eight was being doubled by a card that
    had done nothing. Cutting it read as -2.2 damage and would have been
    reported as a reason to keep it.

    The window runs from 90 characters before the match to the end of that
    sentence: "until end of turn" follows the grant rather than preceding it,
    which is why looking backwards alone (as the token doubler does, for a
    phrase that reads the other way) is not enough here.
    """
    return permanent_damage_scale(text, type_line)[0] > 1


#: WHAT A DOUBLER REACHES (2026-11-04). The model had one multiplier and every doubler fed
#: it, so Blade Historian doubled Brallin's noncombat pings and Gratuitous Violence ("if a
#: CREATURE you control would deal damage") doubled spell burn and Psychosis Crawler's life
#: loss. The scopes, each read from the subject of the sentence:
#:   strike      a double strike grant: one more strike for an attacker, combat only, and
#:               a second grant adds nothing (double strike does not stack)
#:   power       power doubled: combat only
#:   combat      "would deal combat damage": combat only
#:   creature    a creature you control: combat AND a creature's noncombat damage
#:   any         a source: all damage
#:   noncombat   "noncombat damage" (Solphim): noncombat only
#: LIFE LOSS IS NOT DAMAGE and no scope reaches it. Sweep of the doubler wording: 27 corpus
#: cards. Newly read: Fiery Emancipation and City on Fire ("triple"). Newly refused:
#: Lightning, Army of One ("until your next turn", off a combat trigger).
def _doubler_scope(text, match):
    start = max(text.rfind(".", 0, match.start()), text.rfind("\n", 0, match.start())) + 1
    subject = text[start:match.start()].lower()
    said = match.group(0).lower()
    if "noncombat" in said:
        return "noncombat"
    if "combat damage" in said:
        return "combat"
    if "source" in subject and not re.search(r"\b[a-z]+ source\b", subject.replace("a source", "")
                                             .replace("any source", "")):
        return "any"
    return "creature"


def permanent_damage_scale(text, type_line=""):
    """`(times, scope)` of the standing multiplier this card is, or `(1, None)`."""
    text, type_line = text or "", type_line or ""
    for pattern, scope in ((_DAMAGE_DOUBLER_RE, None), (_TEAM_DOUBLE_STRIKE_RE, "strike"),
                           (_TEAM_POWER_DOUBLE_RE, "power")):
        match = pattern.search(text)
        if not match:
            continue
        times = 3 if "triple" in match.group(0).lower() else 2
        scope = scope or _doubler_scope(text, match)
        stop = text.find(".", match.end())
        window = text[max(0, match.start() - 90):(stop if stop != -1 else len(text))]
        # A LOYALTY ABILITY AND A STAGGER LAST "until your next turn", and that is no
        # standing multiplier either.
        if re.search(r"until your next turn", window, re.I):
            continue
        if not _TEMPORARY_EFFECT_RE.search(window):
            return times, scope         # a static grant; plainly permanent
        # IT WEARS OFF — SO DOES IT COME BACK? A one-shot is a combat trick; a
        # grant re-applied by a trigger the permanent carries is a multiplier
        # the model will see every single turn.
        if "Instant" in type_line or "Sorcery" in type_line:
            continue                    # Cleaver Riot, Savage Beating: once
        if "Saga" in type_line:
            # A CHAPTER FIRES ONCE AND THE SAGA IS DONE. Elesh Norn // The
            # Argent Etchings is the case that found this whole defect: chapter
            # II grants the team double strike for ONE turn, on a face reachable
            # only by paying {2}{W} and sacrificing three other creatures, and
            # it was doubling every point of damage the deck dealt.
            continue
        if _RECURRING_TRIGGER_RE.search(window):
            return times, scope         # Atarka, Thrakkus: every combat
        continue
    return 1, None


#: A DEATH-TRIGGER DOUBLER (2026-11-11): "If a creature dying causes a triggered ability
#: of a permanent you control to trigger, that ability triggers an additional time."
#: Corpus sweep at the time: exactly two cards, Teysa Karlov and Drivnod, Carnage
#: Dominus. The Masamune is narrower ("of this creature or an emblem") and is left out.
_DEATH_TRIGGER_DOUBLER_RE = re.compile(
    r"if a creature dying causes a triggered ability of a permanent you control to "
    r"trigger, that ability triggers an additional time", re.IGNORECASE)


def death_trigger_doubler(card):
    """Does this permanent make every death trigger of ours fire an additional time?"""
    return bool(_DEATH_TRIGGER_DOUBLER_RE.search(card.get("oracle_text", "") or ""))


#: A LIFE-LOSS DOUBLER ON OUR TURN (2026-11-11): Bloodletter of Aclazotz, "If an opponent
#: would lose life during your turn, they lose twice that much life instead." Damage causes
#: life loss (CR 120.3a), so combat, ping and drain alike. Corpus sweep: one card; Selenia's
#: doubling is a Curse token made on her death and is not read.
_LIFE_LOSS_DOUBLER_RE = re.compile(
    r"if an opponent would lose life during your turn, they lose twice that much life "
    r"instead", re.IGNORECASE)


def life_loss_doubler(card):
    """Does this permanent double every opponent's life loss during our turn?"""
    return bool(_LIFE_LOSS_DOUBLER_RE.search(card.get("oracle_text", "") or ""))


def token_doubler(card):
    """Does this permanent double every token you create, for good?"""
    text = card.get("oracle_text", "") or ""
    m = _TOKEN_DOUBLER_RE.search(text)
    if not m:
        return False
    # The condition is scoped to the clause, the same lesson the ETB life-loss
    # channel records: a -2 that doubles "until end of turn" is not a doubler.
    window = text[max(0, m.start() - 90):m.end()]
    return not _TEMPORARY_EFFECT_RE.search(window)


#: A COUNTER REPLACEMENT (2026-10-11). Lae'zel, Vlaakith's Champion read as a
#: vanilla 3/3: "If you would put one or more counters on a creature or
#: planeswalker you control or on yourself, put that many plus one … instead".
#: On sharknado every Shabraz draw and Brallin discard is its own counter event,
#: so the card doubles the pair's growth and the model priced it at nothing.
#: Two shapes, and conflating them is wrong the way it is for Treasure: Hardened
#: Scales and Lae'zel ADD one per event; Doubling Season, Corpsejack Menace and
#: Branching Evolution DOUBLE it. Read per SENTENCE, scoped to permanents YOU
#: control, so a doubler of an opponent's counters is not ours.
_COUNTER_MOD_SENTENCE_RE = re.compile(r"[^.\n]*counters?[^.\n]*would[^.\n]*|"
                                      r"[^.\n]*would[^.\n]*counters?[^.\n]*", re.I)
#: Symmetric wordings count: Primal Vigor ("on a creature") and Vorinclex ("on a
#: permanent or player") double OUR counters too. A sentence naming an opponent
#: is refused in `counter_mod`, since that is the half that is not ours.
_COUNTER_MOD_SCOPE_RE = re.compile(
    r"on (?:a|an|each|one or more) (?:creature|permanent|artifact or creature|"
    r"creature or planeswalker|nonland permanent)s?\b", re.I)
_COUNTER_PLUS_RE = re.compile(r"that many plus (one|two)", re.I)
_COUNTER_TIMES_RE = re.compile(r"(twice|three times) that many[^.\n]{0,40}?counters", re.I)


def counter_mod(card):
    """`{"plus": N, "times": M}` — what a permanent does to every counter event
    on a creature you control. Identity is `{"plus": 0, "times": 1}`.

    The player orders replacement effects (CR 616.1), so where both apply the
    turn loop adds before it multiplies: (n + plus) × times, the larger result.
    """
    text = _REMINDER_RE.sub(" ", card.get("oracle_text", "") or "")
    out = {"plus": 0, "times": 1}
    # A CLASS OR A ROOM IS REFUSED, as in `damage_bonus`: Innkeeper's Talent
    # doubles counters on its LEVEL 3, and nothing here buys a level, so the
    # first sweep read it as a doubler the turn its level 1 resolved.
    if re.search(r"\b(?:Class|Room)\b", card.get("type_line") or ""):
        return out
    for m in _COUNTER_MOD_SENTENCE_RE.finditer(text):
        s = m.group(0)
        # Zabaz, the Glimmerwasp scopes its +1 to "a modular triggered ability";
        # a replacement bound to one SOURCE is not a replacement on every event.
        if not _COUNTER_MOD_SCOPE_RE.search(s) or _TEMPORARY_EFFECT_RE.search(s) \
                or "opponent" in s.lower() \
                or re.search(r"\bif an? [^,]*?(?:ability|spell) would", s, re.I):
            continue
        if "token" in s.lower() and "counter" not in s.lower().split("token")[0]:
            continue
        p = _COUNTER_PLUS_RE.search(s)
        if p:
            out["plus"] += 1 if p.group(1).lower() == "one" else 2
        t = _COUNTER_TIMES_RE.search(s)
        if t:
            out["times"] *= 2 if t.group(1).lower() == "twice" else 3
    return out


#: A DAMAGE REPLACEMENT THAT ADDS (2026-10-11). Torbran, Thane of Red Fell read
#: as a vanilla 2/4: "If a red source you control would deal damage to an
#: opponent or a permanent an opponent controls, it deals that much damage plus
#: 2 instead." It is +N per damage INSTANCE, not on a total — Brallin's one-a-
#: discard ping becomes three a discard — so it is applied where each instance
#: is counted, before any multiplier (CR 616.1, the controller's best order).
#: Sweep 2026-10-11 (oracle cards with "would … plus … damage"): Torbran,
#: Jaya, Embermaw Hellion and Mechanized Warfare (red; Warfare's "or artifact"
#: half is not read), Thor and Far Fortune (any), Tor Wauki, Aether Revolt and
#: Spiked Corridor (noncombat). Refused and named: Pyromancer's Gauntlet and
#: Sulfuric Vapors (red SPELLS only), Fated Firepower and Hawkeye (plus X),
#: Valley Flamecaller (creature types), Akki Lavarunner (any player's red
#: source), Goblin Bowling Team (a die roll), and Artist's Talent (a Class).
_DAMAGE_BONUS_RE = re.compile(
    r"if (?:an?|another) (red |black |white |blue |green )?(?:or artifact )?source you "
    r"control would deal (noncombat )?damage to (?:an opponent|a permanent or player)"
    r"[^.\n]*?that much damage plus (\d+|one|two|three)\b", re.I)


def damage_bonus(card):
    """`{"amount": N, "scope": "red" | "noncombat" | "any"}`, or amount 0.

    A CLASS IS REFUSED, and named: Artist's Talent prints the same sentence on
    its level 3, and nothing here buys a level, so reading it would grant the
    bonus the turn a two-mana level 1 resolves.
    """
    out = {"amount": 0, "scope": None}
    # A ROOM is refused for the same reason: Spiked Corridor's +2 is printed on
    # the Torture Pit door, and an unopened door grants nothing.
    if re.search(r"\b(?:Class|Room)\b", card.get("type_line") or ""):
        return out
    m = _DAMAGE_BONUS_RE.search(card.get("oracle_text", "") or "")
    if not m or _TEMPORARY_EFFECT_RE.search(m.group(0)):
        return out
    colour, noncombat, n = m.group(1), m.group(2), m.group(3).lower()
    out["amount"] = int(n) if n.isdigit() else _NUMBER_WORDS[n]
    out["scope"] = (colour.strip().lower() if colour
                    else "noncombat" if noncombat else "any")
    return out


def damage_source(card):
    """What a damage-dealing permanent IS, for a damage replacement to ask:
    its colours, and whether its text DEALS damage (a life loss is not damage,
    and the event fields fold "each opponent loses N life" in beside it)."""
    text = card.get("oracle_text", "") or ""
    colours = card.get("colors") or []
    # "DEALS DAMAGE EQUAL TO" IS DAMAGE (2026-11-04): Fateful Showdown read as dealing none,
    # so a red spell got no Torbran bonus. `creature` is which doublers reach it.
    return {"colors": sorted(colours),
            "creature": "Creature" in (card.get("type_line") or ""),
            "deals": bool(re.search(r"\bdeals? (?:\d+ |that much |X )?damage", text, re.I))}


def bonus_for(source, bonuses, combat=False):
    """The +N a damage instance from `source` gets under `bonuses`
    (`[(amount, scope), …]`). A source that does not DEAL damage gets none."""
    if not source or not source.get("deals"):
        return 0
    total = 0
    for amount, scope in bonuses:
        if scope == "any" or (scope == "noncombat" and not combat):
            total += amount
        elif scope in _COLOUR_WORD and _COLOUR_WORD[scope] in source.get("colors", ()):
            total += amount
    return total


_COLOUR_WORD = {"white": "W", "blue": "U", "black": "B", "red": "R", "green": "G"}


#: DAMAGE A SPELL DEALS TO A PLAYER (2026-10-11). There was no such channel: a
#: Lava Spike read as a blank, and so did the face half of every modal card the
#: sharknado package added — Collective Defiance's 3, Incendiary Command's 4,
#: Fateful Showdown's hand-size. In a goldfish the only target is the opponent's
#: face, so "any target" counts. A CHOOSE-ONE card whose other mode is already
#: read keeps that mode (Boros Charm stays a double-strike pump); "choose two"
#: and "one or more" (escalate) add the face mode beside it.
_FACE_FIXED_RE = re.compile(
    r"deals (\d+) damage to (?:any target|target player|target opponent|each opponent)"
    r"(?! and each creature)", re.I)
_FACE_HAND_RE = re.compile(
    r"deals damage to any target equal to the number of cards in your hand", re.I)
_FACE_OPP_HAND_RE = re.compile(
    r"deals damage to each foe equal to the number of cards in their hand", re.I)
_CHOOSE_ONE_RE = re.compile(r"\bchoose one\b(?! or more)", re.I)
#: ESCALATE IS A PRICE (2026-11-04): Collective Defiance dealt its 3 at {1}{R}{R} with its
#: wheel mode, when the second mode costs {1} more.
_ESCALATE_RE = re.compile(r"\bEscalate \{(\d+)\}", re.I)
#: CHOOSE TWO OF THREE READ MODES IS A CHOICE (Prismari Command: loot, Treasure, 2 damage).
#: The face mode gives way to the two that feed the engine; named in the channel table.
_CHOOSE_TWO_RE = re.compile(r"\bchoose two\b", re.I)


def spell_face_damage(card):
    """`{"kind": "fixed"|"hand"|"opp_hand"|None, "amount": N}` for an Instant or
    a Sorcery. `hand` is our hand size at cast (Fateful Showdown, before its
    own discard); `opp_hand` is the opponent's, the authored OPPONENT_HAND."""
    out = {"kind": None, "amount": 0, "choose_one": False, "escalate": 0}
    tl = card.get("type_line") or ""
    if "Instant" not in tl and "Sorcery" not in tl:
        return out
    text = _REMINDER_RE.sub(" ", card.get("oracle_text", "") or "")
    out["choose_one"] = bool(_CHOOSE_ONE_RE.search(text))
    _esc = _ESCALATE_RE.search(text)
    out["escalate"] = int(_esc.group(1)) if _esc else 0
    if _CHOOSE_TWO_RE.search(text) and _MODE_LOOT_RE.search(text) and _SPELL_TREASURE_RE.search(text):
        return out
    m = _FACE_FIXED_RE.search(text)
    if m:
        out["kind"], out["amount"] = "fixed", int(m.group(1))
    elif _FACE_HAND_RE.search(text):
        out["kind"] = "hand"
    elif _FACE_OPP_HAND_RE.search(text):
        out["kind"] = "opp_hand"
    return out


def apply_counter_mod(n, plus, times):
    """Counters one event places once every replacement has applied. Zero stays
    zero: a replacement modifies an event, it does not create one."""
    return (n + plus) * times if n > 0 else 0


#: Gates that name a CARD TYPE rather than a creature subtype. Same four as
#: `_CAST_DRAW_GATES`, for the same reason: a cast trigger fires in this model at
#: the two doors a non-land PERMANENT joins the battlefield, so a permanent-type
#: gate is counted completely. A gate the type line does not settle stays a
#: SUBTYPE gate and keeps the old behaviour.
_CAST_TOKEN_TYPE_GATES = {"enchantment": "Enchantment", "creature": "Creature",
                          "artifact": "Artifact", "aura": "Aura"}
#: A TOKEN WHOSE SIZE THIS MODEL CANNOT PRICE. Hallowed Haunting mints a Spirit
#: whose power and toughness each equal "the number of SPIRITS you control" — a
#: self-referential snowball, since the only Spirits in the list are the ones it
#: has already made. Nothing here tracks a creature-type count, so the token is
#: priced at its FLOOR of 1/1 and the understatement is NAMED in the metrics
#: rather than guessed at. An absent figure beats a wrong one; a floor beats
#: both when the direction is known.
_CAST_TOKEN_SCALES_RE = re.compile(
    r"power and toughness are each equal to the number of", re.I)


_TOKEN_COLOUR_WORDS = {"white", "blue", "black", "red", "green", "colorless", "and",
                       "legendary", "tapped", "attacking", "artifact", "enchantment", "snow"}


def cast_token_profile(card):
    """A "cast an X spell -> make a token" trigger, or None.

    Returns `{subtype, gate_kind, bodies, power, scales}`.

    THIS WAS COMMANDER-ONLY AND SUBTYPE-ONLY, and that hid the enchantment
    archetype's entire payoff. `subtype` was matched against a cast card's
    `subtypes` — creature types like Vampire, for Edgar Markov's eminence — so a
    gate naming a CARD TYPE could never fire, and the profile was computed only
    for the commander, so a card in the 99 was never even asked.

    Sigil of the Empty Throne ("whenever you cast an enchantment spell, create a
    4/4 white Angel creature token with flying") parsed CORRECTLY here the whole
    time and was thrown away twice over. On a list of 44 enchantments that is
    a 4/4 flier per cast, worth nothing to the model.

    CORPUS SWEEP 2026-09-09: 93 cards in the family; 2 are gated on enchantment
    spells (Sigil, Hallowed Haunting) and 17 more on another permanent type.
    """
    text = card.get("oracle_text", "") or ""
    m = _CAST_TOKEN_RE.search(text)
    if not m:
        return None
    subtype = (m.group(1) or "").strip()
    if not subtype:
        return None
    pt = _PT_RE.search(m.group(3) or "")
    gate = _CAST_TOKEN_TYPE_GATES.get(subtype.lower())
    # THE TOKEN'S OWN CREATURE TYPE (2026-11-24): "a 1/1 black Vampire creature token" is a
    # Vampire, and it entered with no type line, so Malakir Bloodwitch, Sanctum Seeker and
    # Edgar's attack counters never saw the deck's fodder. The last word before "creature".
    _words = [w for w in re.findall(r"[A-Za-z]+", m.group(3) or "")
              if w.lower() not in _TOKEN_COLOUR_WORDS]
    return {"subtype": gate or subtype,
            "gate_kind": "type" if gate else "subtype",
            "bodies": _DRAW_WORDS[m.group(2).lower()],
            "power": int(pt.group(1)) if pt else 1,
            "token_type": _words[-1] if _words else None,
            "scales": bool(_CAST_TOKEN_SCALES_RE.search(text))}


#: BLACK MARKET CONNECTIONS (2026-11-24): "At the beginning of your first main phase, choose
#: one or more -- a Treasure, a card, a 3/2 changeling" (life 1, 2, 3). A STATED POLICY: every
#: mode, every turn, from the turn after it lands (its own first main phase has passed). The
#: six life a turn is not tracked -- this model keeps no life total of ours.
_FIRST_MAIN_MODES_RE = re.compile(
    r"at the beginning of your first main phase, choose one or more", re.I)


def first_main_modes_profile(card):
    """{treasure, draw, token_power, token_toughness} or None."""
    text = card.get("oracle_text", "") or ""
    if not _FIRST_MAIN_MODES_RE.search(text):
        return None
    tail = text[_FIRST_MAIN_MODES_RE.search(text).end():]
    tok = re.search(r"create an? (\d+)/(\d+)[^.]*?creature token", tail, re.I)
    return {"treasure": 1 if re.search(r"create an? treasure token", tail, re.I) else 0,
            "draw": 1 if re.search(r"\bdraw a card\b", tail, re.I) else 0,
            "token_power": int(tok.group(1)) if tok else 0,
            "token_toughness": int(tok.group(2)) if tok else 0}


def sac_outlet_profile(card):
    """Is this a FREE repeatable sacrifice outlet, a costed one, or neither."""
    text = card.get("oracle_text", "") or ""
    if _FREE_SAC_OUTLET_RE.search(text):
        return "free"
    if _COSTED_SAC_OUTLET_RE.search(text):
        return "costed"
    return None


#: THE MANA A FREE OUTLET MAKES PER CREATURE (2026-11-24, Edgar: "tokens into value").
#: "Sacrifice a creature: Add {C}{C}" (Ashnod's Altar) is 2; "Add one mana of any color"
#: (Phyrexian Altar) is 1. Read only off a FREE outlet's own ability -- a costed one has
#: already been paid for, and a tap outlet is once a turn. 0 when the outlet makes no mana.
_SAC_MANA_RE = re.compile(
    r"(?:^|\.\s|\n)sacrifice (?:a|another) "
    r"(?:creature|creature or artifact|artifact or creature)[^:.\n]{0,20}:\s*"
    r"add ((?:\{[WUBRGC]\})+|one mana of any (?:one )?colou?r|two mana)",
    re.IGNORECASE)


#: CONSOLIDATION (2026-11-24, the pilot: "ways to convert fodder vampires to consolidate into
#: other creatures"): "Sacrifice a creature: Put X +1/+1 counters on Vish Kal, where X is the
#: sacrificed creature's power." A free outlet that grows its own body by what it eats.
_SAC_CONSOLIDATE_RE = re.compile(
    r"sacrifice (?:a|another) creature: put X \+1/\+1 counters on [^,.]{2,40}, where X is the "
    r"sacrificed creature's power", re.I)


def sac_consolidate_profile(card):
    """True when a free outlet puts the eaten creature's power on itself as counters."""
    return bool(_SAC_CONSOLIDATE_RE.search(card.get("oracle_text", "") or ""))


#: A COSTED SACRIFICE THAT PAYS (2026-11-24, Edgar: "tokens into value"). Mana, then a
#: sacrifice of a creature (or a Blood token), for a drain or a card: Anje, Maid of Dishonor
#: ("{2}, Sacrifice another creature or a Blood token: Each opponent loses 2 life and you gain
#: 2 life"), Skullport Merchant and Dockside Chef ("{1}{B}, Sacrifice ...: Draw a card"). No
#: tap symbol, so it repeats while mana and fodder last. A typed sacrifice (Kalitas: "another
#: Vampire or Zombie") and a counters-only payoff (Edgar, Ancient Bloodlord) are not read here.
_COSTED_SAC_RE = re.compile(
    r"(?:^|\n|[.)\"]\s)((?:\{[0-9WUBRGC]\})+|pay (?:\d+|one|two) life), sacrifice (?:another|a|an) "
    r"(?:creature|artifact or creature|creature or artifact)"
    r"(?P<alt> or an? (?:blood|treasure)(?: token)?)?(?: or planeswalker)?: ([^\n]*)", re.I)


def costed_sac_profile(card):
    """{cost, pips, life, drain, gain, draw, blood_ok} for a repeatable paid-sacrifice payoff.

    The cost is mana ({1}{B}: Skullport Merchant) or life (Pay 1 life: Yawgmoth, Thran
    Physician, 2026-12-14): a life cost is `cost` 0 and `life` N.
    """
    m = _COSTED_SAC_RE.search(card.get("oracle_text", "") or "")
    if not m:
        return None
    effect = m.group(3)
    # A payoff behind a condition ("Draw a card if the sacrificed creature was red", Lyzolda)
    # is not one the model can promise, and a loot ("Discard a card, then draw", Drowned
    # Rusalka) is no card at all: the same contracts the death and draw channels keep.
    if re.search(r"\bif\b|\bunless\b|\bdiscard\b", effect, re.I):
        return None
    drain = re.search(r"each opponent loses (\d+) life", effect, re.I)
    gain = re.search(r"you gain (\d+) life", effect, re.I)
    draw = re.search(r"\bdraw (a|one|two) cards?", effect, re.I)
    if not (drain or draw):
        return None
    syms = re.findall(r"\{([0-9WUBRGC])\}", m.group(1))
    _life = re.match(r"pay (\d+|one|two) life", m.group(1), re.I)
    return {"cost": sum(int(x) if x.isdigit() else 1 for x in syms),
            "life": (_NUMBER_WORDS.get(_life.group(1).lower()) or int(_life.group(1)))
                    if _life else 0,
            "pips": tuple(frozenset({x}) for x in syms if not x.isdigit() and x != "C"),
            "drain": int(drain.group(1)) if drain else 0,
            "gain": int(gain.group(1)) if gain else 0,
            "draw": _NUMBER_WORDS.get(draw.group(1).lower(), 1) if draw else 0,
            "blood_ok": bool(m.group("alt") and "blood" in m.group("alt").lower())}


#: A SACRIFICE THAT DRAWS THE BODY'S POWER (2026-12-14, the pilot: "Tom, Bert, and William...
#: great for card draw and works with Meren"). "{1}, Sacrifice another creature: Draw cards equal
#: to the sacrificed creature's power, then discard a card." Corpus sweep: Tom, Bert, and William
#: and Greater Good (free, discard three); Susur Secundi's ({T}, life, a planar gate) is not read.
_POWER_SAC_DRAW_RE = re.compile(
    r"(?:^|\n|[.)\"]\s)((?:\{[0-9WUBRGC]\})*)(?:, )?sacrifice (another|a) creature: draw cards "
    r"equal to the sacrificed creature's power(?:, then discard (a|one|two|three) cards?)?\.", re.I)


#: AND THE ONE THAT DRAINS IT (2026-12-14, Jarad, Golgari Lich Lord, the corpus's only one):
#: "{1}{B}{G}, Sacrifice another creature: Each opponent loses life equal to the sacrificed
#: creature's power." Spent by the same policy, with a drain in place of a draw.
_POWER_SAC_DRAIN_RE = re.compile(
    r"(?:^|\n|[.)\"]\s)((?:\{[0-9WUBRGC]\})*)(?:, )?sacrifice (another|a) creature: each opponent "
    r"loses life equal to the sacrificed creature's power\.", re.I)


def power_sac_draw_profile(card):
    """{cost, pips, discard, another, effect} for a repeatable sacrifice paid in the body's
    power: `effect` "draw" (Tom, Bert, and William) or "drain" (Jarad)."""
    text = card.get("oracle_text", "") or ""
    m = _POWER_SAC_DRAW_RE.search(text)
    effect = "draw"
    if not m:
        m, effect = _POWER_SAC_DRAIN_RE.search(text), "drain"
    if not m:
        return None
    syms = re.findall(r"\{([0-9WUBRGC])\}", m.group(1) or "")
    return {"cost": sum(int(x) if x.isdigit() else 1 for x in syms),
            "pips": tuple(frozenset({x}) for x in syms if not x.isdigit() and x != "C"),
            "discard": (_NUMBER_WORDS.get((m.group(3) or "").lower(), 0)
                        if effect == "draw" else 0),
            "another": m.group(2).lower() == "another",
            "effect": effect}


#: A BLOOD WHEN ONE OF A TYPE ARRIVES (2026-11-24, Anje: "Whenever Anje and/or one or more other
#: Vampires you control enter, create a Blood token. This ability triggers only once each turn").
_BLOOD_ARRIVAL_RE = re.compile(
    r"whenever [^.]{0,40}?one or more other ([A-Z][a-z]+?)s you control enter, create a blood "
    r"token\. this ability triggers only once each turn", re.I)


def blood_arrival_profile(card):
    """The creature type whose arrival makes one Blood a turn, or None."""
    m = _BLOOD_ARRIVAL_RE.search(card.get("oracle_text", "") or "")
    return m.group(1) if m else None


#: A PAID DRAW ON A SMALL ARRIVAL (2026-11-24, Mentor of the Meek: "Whenever another creature
#: with power 2 or less you control enters, you may pay {1}. If you do, draw a card").
_PAID_ARRIVAL_DRAW_RE = re.compile(
    r"whenever another creature (?:you control )?with power (\d+) or less (?:you control )?enters"
    r"(?: the battlefield under your control)?, you may pay \{(\d+)\}\. if you do, draw a card",
    re.I)


def paid_arrival_draw_profile(card):
    """{power_max, cost} or None."""
    m = _PAID_ARRIVAL_DRAW_RE.search(card.get("oracle_text", "") or "")
    return {"power_max": int(m.group(1)), "cost": int(m.group(2))} if m else None


#: TOKENS WHEN THIS DIES, AND A COUNTER ON EVERY DEATH (2026-11-24, Elenda, the Dusk Rose:
#: "Whenever another creature dies, put a +1/+1 counter on Elenda. When Elenda dies, create X
#: 1/1 white Vampire creature tokens with lifelink, where X is Elenda's power"; Carrier Thrall:
#: "When this creature dies, create a 1/1 colorless Eldrazi Scion creature token").
_SELF_DEATH_TOKENS_RE = re.compile(
    r"when (?:this creature|[A-Z][\w' ,-]{2,30}?) dies, create (X|a|an|one|two|three|\d+) "
    r"(\d+)/(\d+) [a-z ]*?([A-Z][a-z]+) creature tokens?", re.I)
#: A NAMED TOKEN (2026-12-13, Ozox, the Clattering King: "When Ozox dies, create Jumblebones, a
#: legendary 2/1 black Skeleton creature token with ... "When Jumblebones leaves the battlefield,
#: return target card named Ozox, the Clattering King from your graveyard to your hand.""): one
#: token, and whether it brings its maker back to hand.
_SELF_DEATH_NAMED_TOKEN_RE = re.compile(
    r"when (?:this creature|[A-Z][\w' ,-]{2,30}?) dies, create ([A-Z][\w'-]+(?: [A-Z][\w'-]+)*), "
    r"an? (?:legendary )?(\d+)/(\d+) [a-z ]*?([A-Z][a-z]+) creature token", re.I)
_GROWS_ON_DEATH_RE = re.compile(
    r"whenever (?:another|a) creature dies, put a \+1/\+1 counter on (?:this creature|[A-Z][\w' ,-]{2,30}?)\.",
    re.I)


#: ITS OWN DEATH DRAINS (2026-12-14). "When Kokusho dies, each opponent loses 5 life. You gain
#: life equal to the life lost this way." and Junji's first mode ("When Junji dies, choose one —
#: • Each opponent discards two cards and loses 2 life."): the death hook paid tokens and a
#: Hulk's fetch and never a drain, so Meren sacrificing and returning Kokusho read nothing. The
#: subject is the card itself; "another creature" is the aristocrat channel, not this one.
_SELF_DEATH_DRAIN_RE = re.compile(
    r"when (?:this creature|[A-Z][\w' ,-]{2,30}?) dies, [^.]*?each opponent "
    r"(?:discards \w+ cards? and )?loses (\w+) life(?:\. you gain life equal to the life lost"
    r"|(?: and you gain (\w+) life))?", re.I)


def self_death_drain_profile(card):
    """`{drain, gain}` when this creature's own death drains each opponent, else None. A modal
    death (Junji) reads its drain mode: the other mode is not read, so it is a floor."""
    text = card.get("oracle_text", "") or ""
    m = _SELF_DEATH_DRAIN_RE.search(text)
    if not m or re.match(r"when another\b", m.group(0), re.I):
        return None
    if m.group(1).upper() == "X":      # "X is its power" (Faerie Bladecrafter): not read
        return None
    n = _life_amount(m.group(1))
    if not n:
        return None
    gain = n if "life equal to the life lost" in m.group(0).lower() else (
        _life_amount(m.group(2)) if m.group(2) else 0)
    return {"drain": n, "gain": gain}


def self_death_tokens_profile(card):
    """{n ("X" = its power), power, toughness, type} for the tokens it leaves, or None."""
    text = card.get("oracle_text", "") or ""
    m = _SELF_DEATH_TOKENS_RE.search(text)
    if not m:
        nm = _SELF_DEATH_NAMED_TOKEN_RE.search(text)
        if not nm:
            return None
        name = (card.get("name") or "").split(" // ")[0]
        _typ = nm.group(4)
        if _typ.lower() in ("artifact", "enchantment"):     # "Goblin Golem artifact creature"
            _w = re.findall(r"[A-Z][a-z]+", nm.group(0)[:nm.start(4) - nm.start(0)])
            _typ = _w[-1] if _w else _typ
        return {"n": 1, "power": int(nm.group(2)), "toughness": int(nm.group(3)),
                "type": _typ, "named": nm.group(1),
                "returns_self": bool(name) and re.search(
                    r"return target card named " + re.escape(name)
                    + r" from your graveyard to your hand", text, re.I) is not None}
    w = m.group(1)
    n = "X" if w.upper() == "X" else (int(w) if w.isdigit() else _NUMBER_WORDS.get(w.lower(), 1))
    return {"n": n, "power": int(m.group(2)), "toughness": int(m.group(3)), "type": m.group(4)}


def grows_on_death_profile(card):
    """True when this creature takes a +1/+1 counter whenever ANY other creature dies."""
    return bool(_GROWS_ON_DEATH_RE.search(card.get("oracle_text", "") or ""))


#: A SPELL THAT COSTS A BODY (2026-11-24). `_DRAW_ADDITIONAL_COST_RE` above left Village Rites,
#: Deadly Dispute and Altar's Reap unread because the model had no sacrifice to pay with; under
#: `model_sacrifice` it has one now. "As an additional cost to cast this spell, sacrifice a
#: creature [or artifact]. Draw two cards [and create a Treasure token]."
_SAC_COST_SPELL_RE = re.compile(
    r"as an additional cost to cast this spell, sacrifice an? "
    r"(?:creature|artifact or creature|creature or artifact)\.\s*([^\n]*)", re.I)


def sac_cost_spell_profile(card):
    """{draw, treasure} for an instant or sorcery whose extra cost is a body, or None."""
    m = _SAC_COST_SPELL_RE.search(card.get("oracle_text", "") or "")
    if not m or not re.search(r"\b(?:Instant|Sorcery)\b", card.get("type_line") or ""):
        return None
    effect = m.group(1)
    if re.search(r"\bif\b|\bunless\b|\bdiscard\b", effect, re.I):
        return None
    d = re.search(r"\bdraw (a|one|two|three) cards?", effect, re.I)
    t = re.search(r"create an? treasure token", effect, re.I)
    if not (d or t):
        return None
    return {"draw": _NUMBER_WORDS.get(d.group(1).lower(), 1) if d else 0, "treasure": 1 if t else 0}


def sac_mana_profile(card):
    """Mana a free sacrifice outlet adds for each creature it eats, or 0."""
    m = _SAC_MANA_RE.search(card.get("oracle_text", "") or "")
    if not m:
        return 0
    got = m.group(1).lower()
    if got.startswith("{"):
        return got.count("{")
    return 2 if got.startswith("two") else 1


#: DEATHS A CARD CAUSES AMONG ITS OWN CONTROLLER'S CREATURES (2026-11-07), for Meren of
#: Clan Nel Toth's experience: "whenever another creature you control dies" pays for every
#: one, and until now the model let a creature die only through a free outlet. Three shapes,
#: each read from the card's own text:
#:   self_sac    an activated ability whose COST sacrifices the creature itself (Sakura-Tribe
#:               Elder, Spore Frog: "Sacrifice this creature: ...")
#:   self_edict  "When this creature enters, each player sacrifices a creature" (Plaguecrafter):
#:               mandatory, so one of OUR creatures dies too, possibly itself
#:   clamp       an Equipment that kills an X/1 and pays on the death (Skullclamp: +1/-1,
#:               "whenever equipped creature dies, draw two cards", Equip {1})
#: What the self-sacrifice EFFECT does (Elder's land, Frog's fog) is not read here.
_SELF_SAC_RE = re.compile(
    r"(?:^|\n)(?:[^\n:]*,\s*)?sacrifice this creature\s*(?:,[^\n:]*)?:", re.IGNORECASE)
_SELF_EDICT_RE = re.compile(
    r"when this creature enters,(?:[^.\n]{0,40}each player sacrifices| sacrifice) (?:a|one) creature",
    re.IGNORECASE)
#: CARDS THAT FEED MEREN ON THEIR OWN (2026-11-23, study 010: "bodies with built in sac
#: outlets solve for the early engine assembly problem"). Each needs no second piece:
#:   dies_on_entry   "When this creature enters, sacrifice it unless ..." (Phyrexian Dreadnought),
#:                   or a printed 0/0 that "enters with X +1/+1 counters" and costs only X
#:                   (Hangarback Walker, Walking Ballista) cast at X=0: it dies at once (CR 704.5f)
#:   exploit         "Exploit (When this creature enters, you may sacrifice a creature.)", and its
#:                   payoff's card draw (Fell Stinger, Vulturous Aven); a tutor payoff (Sidisi) is
#:                   not read
#:   self_sac_tokens the tokens it makes sacrifice themselves (Eldrazi Spawn and Scion, or a token
#:                   granted "Sacrifice this token/creature: ..."), so they are their own outlet
_DIES_ON_ENTRY_RE = re.compile(r"when this creature enters, sacrifice it unless", re.IGNORECASE)
_ENTERS_WITH_X_RE = re.compile(r"enters with X \+1/\+1 counters", re.IGNORECASE)
_EXPLOIT_RE = re.compile(
    r"\bexploit \(when this creature enters, you may sacrifice a creature", re.IGNORECASE)
_EXPLOIT_DRAW_RE = re.compile(
    r"when (?:this creature|[^.\n]{0,40}) exploits a creature,[^.\n]*?draws? (\w+) cards?",
    re.IGNORECASE)
_SELF_SAC_TOKEN_RE = re.compile(
    r"create[^.\n]*?(?:eldrazi (?:spawn|scion)[^.\n]*?tokens?|tokens?[^.\n]*?"
    r"\"sacrifice this (?:token|creature)[:,])", re.IGNORECASE)
_CLAMP_TOUGH_RE = re.compile(r"equipped creature gets [+-]\d+/-(\d+)", re.IGNORECASE)
_CLAMP_DRAW_RE = re.compile(r"whenever equipped creature dies, draw (\w+) cards?", re.IGNORECASE)
_CLAMP_EQUIP_RE = re.compile(r"(?:^|\n)equip \{(\d+)\}", re.IGNORECASE)


#: HOGAAK, ARISEN NECROPOLIS (2026-11-07): "You can't spend mana to cast this spell. Convoke,
#: delve." The only card in the corpus with the first sentence; it must never be hard-cast.
_NO_MANA_RE = re.compile(r"you can't spend mana to cast this spell", re.IGNORECASE)
#: MAZIREK, KRAUL DEATH PRIEST: "Whenever a player sacrifices another permanent, put a +1/+1
#: counter on each creature you control" -- the only card in the corpus with this trigger.
_SAC_TEAM_COUNTER_RE = re.compile(
    r"whenever (?:a player|you) sacrifices? (?:another|a) (?:permanent|creature)[^.\n]*?"
    r"put a \+1/\+1 counter on each creature you control", re.IGNORECASE)


#: AN X TEAM PUMP (2026-11-07): "creatures you control gain trample and get +X/+X, where X is
#: the number of creatures you control | the greatest power among creatures you control" --
#: Craterhoof Behemoth (on entering), Overwhelming Stampede (a sorcery), Pathbreaker Ibex (on
#: attacking): the corpus's three.
_TEAM_PUMP_X_RE = re.compile(
    r"(When[^.]*?enters|Whenever[^.]*?attacks|Until end of turn)?,? creatures you control gain "
    r"trample and get \+X/\+X(?: until end of turn)?, where X is (the number of creatures you "
    r"control|the greatest power among creatures you control)", re.IGNORECASE)


def team_pump_x(card):
    """{"when": "enters"|"attacks"|"spell", "x": "creatures"|"greatest_power"} or None."""
    m = _TEAM_PUMP_X_RE.search(card.get("oracle_text", "") or "")
    if not m:
        return None
    lead = (m.group(1) or "").lower()
    return {"when": "enters" if "enters" in lead else "attacks" if "attacks" in lead else "spell",
            "x": "creatures" if "number of creatures" in m.group(2).lower() else "greatest_power"}


#: AN ALTERNATE WIN THE GOLDFISH CAN PLAY (2026-11-23, Heliod b3-v1): Approach of the Second
#: Sun -- "If this spell was cast from your hand and you've cast another spell named Approach of
#: the Second Sun this game, you win the game. Otherwise, put Approach into its owner's library
#: seventh from the top and you gain 7 life." Read from the text, so a reprint or a second card
#: of the shape reads the same; the corpus holds one (sweep 2026-11-23).
_APPROACH_WIN_RE = re.compile(r"\byou win the game\b", re.IGNORECASE)
_APPROACH_SEVENTH_RE = re.compile(r"\binto its owner's library seventh from the top\b", re.IGNORECASE)


#: HELIOD'S FLASH WINDOW (2026-11-23): what each card does in the opponents' turns, where the
#: Warped Eclipse's flash and its discount (one per card the opponents drew THIS turn) live.
#: Read from the text, applied only under `model_commander_flash_discount`:
#:   static_extra     "at the beginning of each player's draw step ... that player draws N
#:                    additional card(s)" (Howling Mine) -- the active opponent's extra draw
#:   fruition         "whenever an opponent casts a spell, that player draws N cards" (Forced
#:                    Fruition), sized by FRUITION_OPPONENT_SPELLS_PER_TURN
#:   folio            "{X}{X}, {T}: Each player draws X cards" (Folio of Fancies)
#:   spell_each_draw  an instant or sorcery whose sentence is "Each player draws N cards" (Vision
#:                    Skeins); the X ones (Prosperity) are read by the draw channel
#:   scroll_rack      "exile any number of cards from your hand ... put that many cards from the
#:                    top of your library into your hand" -- a card as deep as the hand is big
#:   top              Sensei's Divining Top: look at the top three, "{T}: Draw a card. Put ... on
#:                    top of its owner's library"
#:   dig              "Look at the top N cards of your library. Put two of them into your hand"
#:                    (Dig Through Time), with delve
#:   tutor_dest       where a tutor puts the card: "top", "third", "hand"
_WIN_STATIC_EXTRA_RE = re.compile(
    r"at the beginning of each player's draw step,[^.]*\bthat player draws (an|one|two|three) "
    r"additional cards?", re.IGNORECASE)
_WIN_FRUITION_RE = re.compile(
    r"whenever an opponent casts a spell, that player draws (\w+) cards", re.IGNORECASE)
_WIN_FOLIO_RE = re.compile(r"\{X\}\{X\}, \{T\}: each player draws X cards", re.IGNORECASE)
_WIN_EACH_DRAW_RE = re.compile(r"(?:^|\n|\. )each player draws (\w+) cards\.", re.IGNORECASE)
#: THE TABLE'S HALF WITHOUT OURS (2026-12-14, heliod@clash-v1). A spell that makes the opponents
#: draw a number and us another, which `_WIN_EACH_DRAW_RE` read as nothing (Wheel and Deal was a
#: cantrip, its 21 cards invisible to the discount):
#:   Wheel and Deal  "Any number of target opponents each discard their hands, then draw seven
#:                   cards. Draw a card." -- every opponent named, their hands thrown away first
#:   Cut a Deal      "Each opponent draws a card, then you draw a card for each opponent who drew
#:                   a card this way." -- ours is one per seat
#: `spell_each_draw` is then the OPPONENTS' count and `spell_self_draw` / `spell_self_per_opp`
#: ours; for "each player draws N" the two are the same N.
_WIN_OPP_WHEEL_RE = re.compile(
    r"any number of target opponents each discard their hands, then draw (\w+) cards\.\s*"
    r"draw (a|one|two|three) cards?\.", re.IGNORECASE)
_WIN_EACH_OPP_DRAW_RE = re.compile(
    r"(?:^|\n|\. )each opponent draws (a|one|two|three) cards?(?:\.\s*|, )then you draw a card for each "
    r"opponent who drew a card this way", re.IGNORECASE)
_WIN_SCROLL_RE = re.compile(
    r"exile any number of cards from your hand face down\. put that many cards from the top of "
    r"your library into your hand", re.IGNORECASE)
_WIN_TOP_RE = re.compile(r"\{T\}: draw a card(?:,|\.) (?:then )?put [^.]* on top of its owner's library",
                         re.IGNORECASE)
_WIN_DIG_RE = re.compile(
    r"look at the top (\w+) cards of your library\. put two of them into your hand", re.IGNORECASE)
_WIN_NUM = {"an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10}
#: "Target player draws N | X | 2ˣ cards" on an instant or sorcery (Archmage's Charm's mode,
#: Blue Sun's Zenith, Stroke of Genius, Mathemagics): in the window the target is an opponent.
_WIN_TARGET_DRAW_RE = re.compile(r"\btarget player draws (two|three|four|X|2ˣ) cards", re.IGNORECASE)


def window_profile(card):
    """What this card does in Heliod's flash window (see above); every key falsy if nothing."""
    text = card.get("oracle_text", "") or ""
    tl = card.get("type_line", "") or ""
    spell = "Instant" in tl or "Sorcery" in tl
    m_ex, m_fr = _WIN_STATIC_EXTRA_RE.search(text), _WIN_FRUITION_RE.search(text)
    m_each, m_dig = _WIN_EACH_DRAW_RE.search(text), _WIN_DIG_RE.search(text)
    m_ow, m_eo = _WIN_OPP_WHEEL_RE.search(text), _WIN_EACH_OPP_DRAW_RE.search(text)
    _num = lambda w: _WIN_NUM.get({"a": "one"}.get(w.lower(), w.lower()), 0)
    if not spell:
        m_ow = m_eo = None
    each = (_num(m_each.group(1)) if (spell and m_each) else _num(m_ow.group(1)) if m_ow
            else _num(m_eo.group(1)) if m_eo else 0)
    self_draw = _num(m_ow.group(2)) if m_ow else 0 if m_eo else each
    low = text.lower()
    dest = ("third" if "third from the top" in low else "top" if re.search(
        r"\bon top\b|on top of your library", low) else "hand" if "into your hand" in low else None)
    return {"static_extra": _WIN_NUM.get(m_ex.group(1).lower(), 0) if m_ex else 0,
            "fruition": _WIN_NUM.get(m_fr.group(1).lower(), 0) if m_fr else 0,
            "folio": bool(_WIN_FOLIO_RE.search(text)),
            "spell_each_draw": each,
            "spell_self_draw": self_draw,
            "spell_self_per_opp": 1 if m_eo else 0,
            "scroll_rack": bool(_WIN_SCROLL_RE.search(text)),
            "top": bool(_WIN_TOP_RE.search(text)),
            "dig": _WIN_NUM.get(m_dig.group(1).lower(), 0) if (spell and m_dig) else 0,
            # "x", "pow2" or a fixed count: an opponent made to draw (2026-11-23)
            "target_draw": (lambda g: None if g is None else "pow2" if g == "2ˣ" else "x"
                            if g.lower() == "x" else _WIN_NUM.get(g.lower(), 0))(
                m_td.group(1) if spell and (m_td := _WIN_TARGET_DRAW_RE.search(text)) else None),
            "delve": bool(re.search(r"\bdelve\b", text, re.IGNORECASE)),
            # A MANA SINK THAT KILLS (Walking Ballista): with infinite mana, counters become damage
            "x_pinger": bool(re.search(r"\{\d+\}: put a \+1/\+1 counter on this creature\.\s*remove a "
                                       r"\+1/\+1 counter from this creature: it deals 1 damage to any "
                                       r"target", text, re.IGNORECASE)),
            # A SPELL BACK TO HAND (2026-11-23): Remand's "put it into its owner's hand instead",
            # Venser's "return target spell or permanent to its owner's hand" -- aimed at our own
            # Approach of the Second Sun, the first cast counts and the second wins.
            "self_bounce": bool(re.search(
                r"return target spell(?: or (?:nonland )?permanent)? to its owner's hand"
                r"|if that spell is countered this way, put it into its owner's hand", text, re.I)),
            "bounce_draws": 1 if re.search(r"put it into its owner's hand[^.]*\.\s*draw a card",
                                           text, re.I) else 0,
            # how many {X} the cost holds (Walking Ballista's {X}{X}: two per counter)
            "x_count": (card.get("mana_cost") or "").count("{X}"),
            # TRISKAIDEKAPHILE: "if you have exactly thirteen cards in your hand, you win the game"
            "trisk": bool(re.search(r"if you have exactly thirteen cards in your hand, you win the game",
                                    text, re.I)),
            "tutor_dest": dest}


def approach_profile(card):
    """True for an Approach-shaped alternate win: cast once (it goes seventh from the top),
    cast again from hand, win."""
    text = card.get("oracle_text", "") or ""
    return bool(_APPROACH_WIN_RE.search(text) and _APPROACH_SEVENTH_RE.search(text))


#: "Sacrifice this creature: Search your library for a basic land card, put that card onto the
#: battlefield" -- what follows the self-sacrifice's colon, when it fetches lands to the battlefield.
_SELF_SAC_LAND_RE = re.compile(
    r"\s*Search your library for (up to (?:one|two|three)|an?|one|two) basic land cards?[^.]*?"
    r"put (?:it|them|that card|those cards) onto the battlefield", re.I)


def own_death_profile(card):
    """The deaths this card causes among its controller's own creatures (see above), and two
    neighbours read with them: a spell no mana may pay for, and a counter on every sacrifice."""
    text = card.get("oracle_text", "") or ""
    tl = card.get("type_line", "") or ""
    is_creature = "Creature" in tl
    clamp = None
    if "Equipment" in tl:
        tough, draw, equip = (_CLAMP_TOUGH_RE.search(text), _CLAMP_DRAW_RE.search(text),
                              _CLAMP_EQUIP_RE.search(text))
        # PAID ON THE DEATH, or it is an Equipment for stats: the sweep (2026-11-07) matched
        # Barbed Battlegear (+4/-1, no death clause) beside Skullclamp, the one real clamp.
        if tough and equip and draw:
            clamp = {"toughness_minus": int(tough.group(1)),
                     "draw": _DRAW_WORDS.get(draw.group(1).lower(), 0),
                     "equip": int(equip.group(1))}
    sac = _SELF_SAC_RE.search(text) if is_creature else None
    # The mana in front of the sacrifice (Haywire Mite's {G}, Cankerbloom's {1}) is paid.
    sac_cost = sum(int(t) if t.isdigit() else 1 for t in re.findall(r"\{([^}]+)\}", sac.group(0))
                   if t not in ("T", "Q")) if sac else 0
    return {"no_mana": bool(_NO_MANA_RE.search(text)),
            "convoke": bool(re.search(r"\bconvoke\b", text, re.IGNORECASE)),
            "delve": bool(re.search(r"\bdelve\b", text, re.IGNORECASE)),
            # Hogaak again: "You may cast this card from your graveyard."
            "cast_from_yard": bool(re.search(r"you may cast this card from your graveyard",
                                             text, re.IGNORECASE)),
            "sac_team_counter": bool(_SAC_TEAM_COUNTER_RE.search(text)),
            "team_pump_x": team_pump_x(card),
            "self_sac": bool(sac), "self_sac_cost": sac_cost,
            # THE LAND IT FETCHES (2026-12-16, R&D Q064): Sakura-Tribe Elder's basic, Burnished
            # Hart's two, onto the battlefield; a landfall each.
            "self_sac_lands": (_LAND_RAMP_N[_l.group(1).lower()]
                               if sac and (_l := _SELF_SAC_LAND_RE.match(text[sac.end():]))
                               else 0),
            "self_edict": bool(is_creature and _SELF_EDICT_RE.search(text)),
            "dies_on_entry": bool(is_creature and (
                _DIES_ON_ENTRY_RE.search(text)
                or (str(card.get("toughness")) == "0" and _ENTERS_WITH_X_RE.search(text)
                    and re.fullmatch(r"(?:\{X\})+", card.get("mana_cost") or "")))),
            "exploit": ({"draw": _DRAW_WORDS.get(_m.group(1).lower(), 0)
                         if (_m := _EXPLOIT_DRAW_RE.search(text)) else 0}
                        if is_creature and _EXPLOIT_RE.search(text) else None),
            "self_sac_tokens": bool(_SELF_SAC_TOKEN_RE.search(text)),
            "clamp": clamp}


#: BODIES THAT COME BACK EVERY TURN (2026-11-07), for Meren: the supply of things to kill,
#: which is what bounds her experience once the outlets are there. Read from the text:
#:   upkeep     "At the beginning of your|each upkeep, [if you control no X,] [... and] create
#:              N P/T ... creature token" (Bitterblossom, Ophiomancer) -- 40 corpus cards
#:   end_step   the same at your end step (Jadar's decayed Zombie) -- 18
#:   return     "{cost}: Return this card from your graveyard to the battlefield"
#:              (Reassembling Skeleton, Teacher's Pest) -- 28; or on landfall (Bloodghast) -- 1
_RECUR_N = r"(a|an|one|two|three|four)"
_UPKEEP_TOKEN_RE = re.compile(
    r"at the beginning of (your|each) upkeep, (if you control no [^,]+, )?"
    r"(?:[^.\n]{0,30}? and )?create " + _RECUR_N + r" (\d+)/(\d+)[^.\n]*?creature tokens?",
    re.IGNORECASE)
_END_TOKEN_RE = re.compile(
    r"at the beginning of your end step, (if you control no [^,]+, )?create " + _RECUR_N
    + r" (\d+)/(\d+)[^.\n]*?creature tokens?", re.IGNORECASE)
_RETURN_MANA_RE = re.compile(
    r"(?:^|\n)((?:\{[^}]+\})+): return this card from your graveyard to the battlefield",
    re.IGNORECASE)
_RETURN_LANDFALL_RE = re.compile(
    r"whenever a land you control enters, (?:you may )?return this card from your graveyard"
    r" to the battlefield", re.IGNORECASE)
_RECUR_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4}
#: OATHSWORN VAMPIRE (2026-12-13): cast again from the graveyard on a turn we gained life. The
#: one corpus card with this condition; "if a creature died this turn" (Ebondeath, Undead
#: Sprinter) is a different condition and stays unread.
_CAST_IF_GAINED_RE = re.compile(
    r"you may cast this card from your graveyard if you gained life this turn", re.IGNORECASE)


def recurring_body_profile(card):
    """What this card adds to the board every turn, or how it comes back (see above)."""
    text = card.get("oracle_text", "") or ""
    out = {"upkeep": None, "end_step": None, "return_cost": None, "return_landfall": False,
           "cast_if_gained": False}
    m = _UPKEEP_TOKEN_RE.search(text)
    if m:
        out["upkeep"] = {"each": m.group(1).lower() == "each", "only_if_none": bool(m.group(2)),
                         "n": _RECUR_WORDS[m.group(3).lower()], "power": int(m.group(4)),
                         "toughness": int(m.group(5))}
    m = _END_TOKEN_RE.search(text)
    if m:
        out["end_step"] = {"only_if_none": bool(m.group(1)), "n": _RECUR_WORDS[m.group(2).lower()],
                           "power": int(m.group(3)), "toughness": int(m.group(4))}
    if "Creature" in (card.get("type_line") or ""):
        m = _RETURN_MANA_RE.search(text)
        if m:
            out["return_cost"] = sum(int(t) if t.isdigit() else 1
                                     for t in re.findall(r"\{([^}]+)\}", m.group(1)))
        out["return_landfall"] = bool(_RETURN_LANDFALL_RE.search(text))
        out["cast_if_gained"] = bool(_CAST_IF_GAINED_RE.search(text))
    return out


#: THE GRAVEYARD HALF OF A REANIMATOR (2026-11-07), for Meren's big bodies:
#:   to_yard    "search your library for <a card | up to three creature cards> ... put
#:              <that card | them> into your graveyard" (Entomb, Buried Alive, Vile Entomber's
#:              ETB). These matched the TUTOR pattern and went to HAND, which is the opposite
#:              of what they do.
#:   reanimate  "return|put target creature card from a|your graveyard to|onto the
#:              battlefield" (Reanimate, Dread Return, Footsteps of the Goryo) or Animate
#:              Dead's "return enchanted creature card to the battlefield"
#:   temporary  ... "sacrifice it|that creature at the beginning of the next end step"
#: Living Death (a mass swap that kills Meren too) and Reanimate's life loss are not read.
_TO_YARD_RE = re.compile(
    r"search your library for (?:a|an|up to (\w+)) ([\w' -]{0,40}?)cards?\b[^.]{0,40}?"
    r"put (?:that card|them|it|those cards) into your graveyard", re.IGNORECASE)
#: "nonlegendary" and "with mana value N or less" are LIMITS on the target, read and kept
#: (Persist, Unearth): the corpus sweep took the family 127 -> 164 and a cap ignored would let
#: Unearth return an eight-drop.
_REANIMATE_RE = re.compile(
    r"(?:return|put) target (nonlegendary )?creature card (?:with mana value (\d+) or less )?"
    r"from (?:a|your) graveyard (?:to|onto) the battlefield"
    r"|return enchanted creature card to the battlefield", re.IGNORECASE)
#: A DISCARD-A-CREATURE TUTOR (Survival of the Fittest, Fauna Shaman -- the only two in the
#: corpus, 2026-11-07): each activation puts a creature card from hand into the graveyard
#: and fetches another, which is a reanimator's loader.
_DISCARD_TUTOR_RE = re.compile(
    r"(?:^|\n)((?:\{[^}]+\}(?:,\s*)?)*)discard (?:a|another) creature card: search your "
    r"library for (?:a|an) [\w' -]{0,30}?creature card[^.]*?into your hand", re.IGNORECASE)
#: ONE TO HAND, THE OTHER TO THE GRAVEYARD (Jarad's Orders, Final Parting).
_TO_YARD_SPLIT_RE = re.compile(
    r"search your library for (?:up to )?two ([\w' -]{0,30}?)cards[^.]*\.\s*"
    r"put one into your hand and the other into your graveyard", re.IGNORECASE)
#: VICTIMIZE, the corpus's only one (2026-11-07): two creature cards back, for a sacrifice.
_REANIMATE_TWO_RE = re.compile(
    r"choose (two|three) target creature cards in your graveyard\. sacrifice a creature\. "
    r"if you do, return the chosen cards to the battlefield", re.IGNORECASE)
_REANIMATE_TEMP_RE = re.compile(
    r"sacrifice (?:it|that creature) at the beginning of the next end step", re.IGNORECASE)


#: THE EXPERIENCE ECONOMY (2026-11-08). Experience counters are the PLAYER'S, and Meren's X
#: is "the number of experience counters you have", so every source and every proliferate
#: raises her ceiling, not only a death. The model paid experience on deaths alone, which
#: steered a whole session's search to death enablers; the pilot found Toph and the
#: proliferate family himself. Read here, applied under `model_commander_recursion` only.
_LANDFALL_EXP_RE = re.compile(
    r"\bwhenever (?:a|one or more) lands? (?:you control )?enters?\b[^.]*\byou get an? "
    r"experience counter", re.I)
_PLAYER_PLUS_RE = re.compile(
    r"\byou would get one or more counters\b[^.]*\bthat many plus (one|two)\b", re.I)
_PLAYER_TIMES_RE = re.compile(
    r"(?:\bon a permanent or player\b|\byou would get one or more counters\b)[^.]*"
    r"\b(twice|three times) that many\b", re.I)
#: "Forest or Island card" is a land card on a land's own text (Misty Rainforest), so the
#: card noun is enough once the type line says Land.
_FETCH_RE = re.compile(
    r"\bsacrifice\b[^:]*:\s*search your library for [^.]*\bcards?\b[^.]*\bonto the battlefield\b",
    re.I)


_EARTHBEND_RE = re.compile(r"\bwhenever you attack\b[^.]*\bearthbend (X|\d+)\b", re.I)


def _activation_cost(cost):
    """An activated ability's cost as the turn loop can pay it, or None when it asks for
    something the loop cannot price (a sacrifice, exiling, removing counters)."""
    low = cost.lower()
    if re.search(r"\bsacrifice\b|\bexile\b|\bremove\b|\breturn\b", low):
        return None
    generic, pips = 0, []
    for sym in re.findall(r"\{([^}]+)\}", cost):
        if sym.isdigit():
            generic += int(sym)
        elif sym.upper() in "WUBRG":
            pips.append(sym.upper())
        elif sym.upper() == "C":
            generic += 1
    life = re.search(r"\bpay (\d+) life\b", low)
    return {"generic": generic, "pips": pips, "tap": "{t}" in low,
            "discard": bool(re.search(r"\bdiscard (?:a|one) card\b", low)),
            "life": int(life.group(1)) if life else 0}


def experience_profile(card):
    """`{landfall_experience, player_plus, player_times, proliferate, fetch_landfall}`.

    `proliferate` names WHEN the card proliferates — "landfall", "etb", "activated",
    "cast" or "other" — or None; the turn loop applies landfall and etb, and the rest
    stay unread (Yawgmoth's {B}{B}-and-discard, a removal spell the loop never casts).
    `fetch_landfall`: a fetchland is two landfall events (it, then what it finds).
    """
    text = _REMINDER_RE.sub(" ", card.get("oracle_text", "") or "")
    type_line = card.get("type_line") or ""
    out = {"landfall_experience": 0, "player_plus": 0, "player_times": 1,
           "proliferate": None, "proliferate_cost": None, "fetch_landfall": False,
           "earthbend": None}
    # A CLASS OR A ROOM IS REFUSED, as `counter_mod` refuses it: Innkeeper's Talent doubles
    # on its level 3, and nothing here buys a level.
    if re.search(r"\b(?:Class|Room)\b", type_line):
        return out
    if _LANDFALL_EXP_RE.search(text):
        out["landfall_experience"] = 1
    m = _PLAYER_PLUS_RE.search(text)
    if m:
        out["player_plus"] = 1 if m.group(1).lower() == "one" else 2
    m = _PLAYER_TIMES_RE.search(text)
    if m:
        out["player_times"] = 2 if m.group(1).lower() == "twice" else 3
    for line in text.splitlines():
        if not re.search(r"\bproliferate\b", line, re.I):
            continue
        low = line.lower()
        if re.search(r"\blandfall\b|whenever a land (?:you control )?enters", low):
            kind = "landfall"
        elif re.search(r"\bwhen (?:this \w+|[^,]{1,40}) enters\b", low) and ":" not in low.split("proliferate")[0]:
            kind = "etb"
        elif ":" in low.split("proliferate")[0]:
            kind = "activated"
        elif re.search(r"\b(?:Instant|Sorcery)\b", type_line):
            kind = "cast"
        else:
            kind = "other"
        out["proliferate"] = kind
        if kind == "activated":
            out["proliferate_cost"] = _activation_cost(line.split(":")[0])
        break
    # EARTHBEND X on attack (Toph, 2026-11-08): "Whenever you attack, earthbend X, where X is
    # the number of experience counters you have" — a land becomes a 0/0 haste creature with
    # X +1/+1 counters. A fixed N is read too.
    m = _EARTHBEND_RE.search(text)
    if m:
        out["earthbend"] = "experience" if m.group(1).upper() == "X" and re.search(
            r"experience counters", text[m.end():m.end() + 80], re.I) else (
            int(m.group(1)) if m.group(1).isdigit() else None)
    if "Land" in type_line.split("//")[0] and _FETCH_RE.search(text):
        out["fetch_landfall"] = True
    return out


def graveyard_profile(card):
    """What this card puts into the graveyard, or brings back from it (see above)."""
    text = card.get("oracle_text", "") or ""
    m = _TO_YARD_RE.search(text)
    split = _TO_YARD_SPLIT_RE.search(text)
    n = 0
    if m:
        n = _RECUR_WORDS.get((m.group(1) or "a").lower(), 1) if m.group(1) else 1
    elif split:
        n = 1
    _words = ((m.group(2) if m else split.group(1) if split else "") or "").lower()
    # Oriq Loremage: "{T}: Search your library ... into your graveyard" -- every turn, not once.
    _line = next((ln for ln in text.split("\n") if m and m.group(0)[:30] in ln), "")
    tap = bool(m and re.search(r"\{T\}[^:]*:\s*search your library", _line, re.IGNORECASE))
    r = _REANIMATE_RE.search(text)
    two = _REANIMATE_TWO_RE.search(text)
    d = _DISCARD_TUTOR_RE.search(text)
    return {"discard_tutor": ({"cost": sum(int(t) if t.isdigit() else 1 for t in
                                           re.findall(r"\{([^}]+)\}", d.group(1)) if t != "T"),
                               "taps": "{T}" in d.group(1)} if d else None),
            "to_yard": n,
            "to_yard_creatures_only": "creature" in _words,
            "to_yard_nonlegendary": "nonlegendary" in _words,   # Unmarked Grave
            "to_yard_tap": tap,
            "to_yard_also_hand": bool(split),
            "reanimate": bool(r or two),
            "reanimate_n": _RECUR_WORDS[two.group(1).lower()] if two else 1,
            "reanimate_sac": bool(two),
            "reanimate_nonlegendary": bool(r and r.group(1)),
            "reanimate_max_mv": int(r.group(2)) if r and r.group(2) else None,
            "temporary": bool(_REANIMATE_TEMP_RE.search(text))}


#: "Whenever a creature an opponent controls dies, you gain N life" — the
#: Meathook's third ability, and the one that makes somebody else's removal
#: spell into our damage. Separate from `_DEATH_TRIGGER_RE`, which is about OUR
#: creatures dying.
_OPPONENT_DEATH_GAIN_RE = re.compile(
    r"whenever a creature an opponent controls dies, you gain (\d+) life", re.I)


#: DEATH-TRIGGERED DAMAGE TO A PLAYER, the half `_DEATH_DRAIN_RE` does not read.
#:
#: `death_drain` matches only "each opponent loses N life" / "target player loses
#: N life" — the Blood Artist idiom. A death trigger that DEALS DAMAGE instead
#: had no channel at all, so Pashalik Mons and Boggart Shenanigans contributed
#: nothing to any figure on a Goblin deck whose whole conversion is bodies dying.
#:
#: THE IDIOM DISTRIBUTION, enumerated rather than guessed. Three attempts at this
#: pattern found nothing or too little — `deals` alone misses "have this
#: enchantment DEAL", and "each opponent|any target" alone misses "target player
#: or planeswalker", which is five cards. So every damage clause following a
#: death trigger in the corpus was counted first (45 clauses):
#:
#:     9  deals N damage to any target                 Omnath, Locus of Rage
#:     5  ... to each opponent                         Syr Konrad, the Grim
#:     5  ... to target player or planeswalker         Spiteful Prankster
#:     3  ... to that player                           Pain Distributor
#:     3  ... to each opponent and you gain            Vindictive Vampire
#:     1  ... to target opponent                       The Great Goblin
#:     3  ... to target creature                       EXCLUDED — not a player
#:     2  ... to each creature                         EXCLUDED — not a player
#:     2  ... to that creature's controller            EXCLUDED — when OUR
#:     1  ... to that land's controller                creature dies that is US
#:
#: The five player-facing idioms are matched and the five creature-facing or
#: self-facing ones are not, because this model has one opponent at 40 life and
#: no creatures to shoot. `deals?` covers the "have this enchantment deal" voice.
_DEATH_DAMAGE_RE = re.compile(
    r"deals? (\d+) damage to "
    r"(?:any target|each opponent|target player or planeswalker|that player"
    r"|target opponent)", re.I)


#: WHOSE CREATURE (2026-11-24). A death trigger whose subject says "you control" (Zulaport,
#: Bastion) pays on ours only; one that does not (Blood Artist, Falkenrath Noble: "another
#: creature dies") pays on the opponents' as well.
_OWN_SUBJECT_RE = re.compile(r"\byou control\b|\byou own\b|\bopponent", re.I)
#: KALITAS (2026-11-24): "If a nontoken creature an opponent controls would die, instead exile
#: that card and create a tapped 2/2 black Zombie creature token." A replacement: the creature
#: never dies, so no death trigger sees it, and the token is ours.
_OPP_DEATH_REPLACE_RE = re.compile(
    r"if a nontoken creature an opponent controls would die, instead exile (?:that card|it)"
    r"[^.]*?create an? (?:tapped )?(\d+)/(\d+) [a-z ]*?([A-Z]\w+) creature token", re.I)


def death_profile(card):
    """What fires when ANOTHER creature you control dies.

    `unreadable` marks a card that clearly has a death trigger whose effect this
    parser cannot price — surfaced in the metrics rather than silently zero, the
    same contract the Treasure and combat models keep.
    """
    text = card.get("oracle_text", "") or ""
    out = {"death_drain": 0, "death_draw": 0, "death_treasure": 0,
           "death_damage": 0,
           "gain_on_opponent_death": 0, "unreadable": None,
           "nontoken_only": False,
           "death_any_controller": False,
           # Kalitas: an opponent's creature is exiled instead and we get the token.
           "opp_death_token": None,
           # "This ability triggers only once each turn" — a cap on the trigger.
           "death_once": False}
    _k = _OPP_DEATH_REPLACE_RE.search(text)
    if _k:
        out["opp_death_token"] = {"power": int(_k.group(1)), "toughness": int(_k.group(2)),
                                  "type": _k.group(3)}
    # THE OTHER HALF OF THE MEATHOOK. "Whenever a creature an OPPONENT controls
    # dies, you gain 1 life" is a separate trigger from the one above, and in a
    # deck that turns life gained into life lost it means every removal spell
    # anyone casts is damage from us. Parsed independently because the two
    # clauses can appear alone.
    m_opp = _OPPONENT_DEATH_GAIN_RE.search(text)
    if m_opp:
        out["gain_on_opponent_death"] = int(m_opp.group(1))
    m = _DEATH_TRIGGER_RE.search(text)
    if not m:
        return out
    # An enchantment or artifact hitting the graveyard is not a creature dying,
    # and this model's death events are all creatures. See the sweep above.
    if not _subject_is_a_creature(m.group(0)):
        return out
    # "Whenever a NONTOKEN creature you control dies" (Midnight Reaper,
    # High-Society Hunter). The sacrifice sweep converts TOKENS only, so a
    # payoff scoped like this must never fire there — it did, and credited
    # Reaper with +0.14 to +0.21 extra cards its text rules out (found by the
    # edgar skeptic, 2026-10-05). It still fires on the measured own-death
    # rate, where the creature that dies to removal is a real one.
    out["nontoken_only"] = bool(re.search(r"\bnontoken\b", m.group(0), re.I))
    # ANY CREATURE, NOT ONLY OURS (2026-11-24): "Whenever Blood Artist or another creature
    # dies" pays on an opponent's creature too; "another creature YOU CONTROL" does not.
    # A typed subject ("another Zombie dies") cannot be checked against an opponent's creature,
    # and a payoff that goes to "that creature's controller" (Fecundity) is theirs, not ours.
    out["death_any_controller"] = bool(
        not _OWN_SUBJECT_RE.search(m.group(0))
        and re.search(r"\bcreatures?\b", re.sub(r"this creature or ", "", m.group(0), flags=re.I), re.I)
        and not re.search(r"that creature's controller", text[m.start():m.start() + 170], re.I))
    clause = text[m.start():m.start() + 170]
    out["death_once"] = bool(_DEATH_ONCE_RE.search(clause))
    # THE PAYLOAD IS THE FIRST SENTENCE AFTER THE TRIGGER, and a choice or a
    # price between the trigger and the payoff gates it: "you may pay 2 life. If
    # you do, draw a card" is not a draw per death. A gated clause credits
    # nothing and names the card below, the contract the ETB draw channel keeps.
    payload = clause[m.end() - m.start():]
    sentence = payload.split(".")[0]
    if _DEATH_CONDITIONAL_RE.search(sentence):
        out["unreadable"] = card.get("name")
        return out
    drain = _DEATH_DRAIN_RE.search(clause)
    if drain:
        out["death_drain"] = int(next(g for g in drain.groups() if g))
    # DAMAGE, NOT LIFE LOSS. Kept as its own field rather than folded into
    # `death_drain`: they are the same number to a goldfish with one opponent at
    # 40 life, but they are NOT the same to a table — life loss ignores damage
    # prevention and hits through a Platinum Angel, and a figure that conflated
    # them could not be corrected later without re-reading every card.
    hit = _DEATH_DAMAGE_RE.search(clause)
    if hit:
        out["death_damage"] = int(hit.group(1))
    draw = _DEATH_DRAW_RE.search(clause)
    if draw:
        out["death_draw"] = _DRAW_WORDS[draw.group(1).lower()]
    if _DEATH_TREASURE_RE.search(clause):
        out["death_treasure"] = 1
    if not any((out["death_drain"], out["death_draw"], out["death_treasure"],
                out["death_damage"], out["gain_on_opponent_death"])):
        out["unreadable"] = card.get("name")
    return out


def is_death_engine(prof):
    """One predicate, one home — the same lesson `is_etb_engine` records."""
    return bool(prof["death_drain"] or prof["death_draw"] or prof["death_treasure"]
                or prof["death_damage"] or prof["gain_on_opponent_death"])


#: X-SPELL DRAW — the class this model reads as NOTHING, on decks built out of it.
#:
#: Measured on heliod, a deck whose entire card-advantage plan is X spells:
#: of 28 instants and sorceries the model had a reason to cast FOUR, and the
#: 24 it could not see included Braingeyser, Stroke of Genius, Prosperity and
#: Skyscribing. `mean_extra_cards_drawn_by_turn` read 0.428 by turn eight on a
#: deck that draws for a living. `net_change`'s own caveat already named the
#: class — "X-based draw is unmodelled" — so this closes a gap the harness was
#: honest about rather than one it hid.
#:
#: CORPUS SWEEP: 33 X-cost instants and sorceries that draw X. Four shapes and
#: they all give the CASTER the cards, which is why one rule covers them:
#:     13  Draw X cards
#:      6  Target player draws X cards
#:      3  Each player draws X cards
#:     11  the same with a rider (lose X life, discard, mill)
#:
#: THE FIXED COST IS ALREADY `cmc`. Scryfall counts {X} as zero, so
#: Stroke of Genius at {X}{2}{U} has cmc 3 and Braingeyser at {X}{U}{U} has 2 —
#: the number to subtract before dividing. `x_draw_multiplier` is how many {X}
#: symbols the cost carries, because {X}{X} buys one card per TWO mana.
_X_DRAW_RE = re.compile(
    r"(?:you|target player|each player)?\s*draws? X cards?", re.I)
#: NET, NOT GROSS. Read the Runes draws X and discards X — a filter, not card
#: advantage, and crediting it X would have made the worst card in the family
#: read as the best. Pull from Tomorrow discards ONE, so it is X-1.
_X_DRAW_DISCARD_X_RE = re.compile(
    r"discards? X cards?|discard that many"
    # Read the Runes writes the same clause the long way round: "Draw X cards.
    # For each card drawn this way, discard a card unless you sacrifice a
    # permanent." Crediting it X would have made the worst card in the family
    # read as one of the best, at {X}{U} — the cheapest fixed cost of all 33.
    r"|for each card drawn this way, discard", re.I)
_X_DRAW_DISCARD_ONE_RE = re.compile(r"then discard a card", re.I)
#: "You may pay {2}{U} rather than pay this spell's mana cost" — under the
#: alternative cost X is zero, and the model has no way to choose.
_X_DRAW_ALT_COST_RE = re.compile(
    r"rather than pay this spell's mana cost", re.I)


#: A SPELL A COMMANDER-COPY ABILITY CAN MULTIPLY. Zada, Hedron Grinder is the
#: only card in the corpus with the ability ("whenever you cast an instant or
#: sorcery spell that targets only Zada, copy that spell for each other creature
#: you control that the spell could target"), so the ability is DECLARED per
#: deck — but which spells FEED it is mechanical and belongs here.
#:
#: THE GATE IS "ONLY", and it is what makes this narrow. The spell must target a
#: single creature and nothing else: one more target of any kind and the ability
#: never triggers. So this rejects every plural shape, everything that divides
#: damage, and everything carrying a second target of another type.
#:
#: IT ALSO REJECTS A SPELL AIMED AT SOMEONE ELSE'S BOARD. "Target creature an
#: opponent controls" cannot name your own commander, so it cannot trigger the
#: ability however cheap it is — and a removal spell that CAN name her
#: ("destroy target creature") is excluded for a different reason: copied across
#: your own board it destroys it. Only spells whose effect is one you want on
#: every body you control are fodder.
#: A CHOOSABLE TARGET COUNT IS STILL "TARGETS ONLY", and rejecting it was wrong.
#: Zada triggers on a spell that "targets only Zada" — so a spell reading "up to
#: two target creatures each get +1/+0" cast on Zada ALONE targets only Zada and
#: copies for the whole board. Strive cards are the cleanest case: "costs {2}{R}
#: more for each target beyond the first" means one target is the base price.
#:
#: Corpus sweep 2026-09-25: 313 instants and sorceries have a choosable creature
#: target count, 302 once "divided as you choose" is excluded, 44 of those in
#: mono-red — Coordinated Assault, Rouse the Mob, Twinflame and Nahiri's
#: Stoneblades among them. Every one was being rejected.
#:
#: "DIVIDED AS YOU CHOOSE" STAYS REJECTED, and for a different reason than the
#: rest: the split is fixed as you cast, so each copy applies the same split to
#: another creature. On a board of 1/1 tokens that is your own sweeper.
#: CHOOSABLE versus MANDATORY, and the difference decides fodder.
#:   "up to two target creatures"  -> you may pick ONE: targets only Zada. FODDER.
#:   "two target creatures"        -> you MUST pick two: never only Zada. NOT.
#: Stripping the choosable forms first leaves only the mandatory ones, which is
#: exact rather than a pile of fixed-width lookbehinds. The first version of this
#: widening dropped the mandatory case with the choosable one and a test caught
#: it: "Target creatures you control get +1/+1" read as fodder.
_CHOOSABLE_TARGETS_RE = re.compile(
    r"(?:up to|one or more|any number of)\s+(?:one|two|three|four|five|X|\d+)?"
    r"\s*(?:other\s+)?target creatures?", re.I)
_MANDATORY_PLURAL_RE = re.compile(
    r"(?:two|three|four|five|X|\d+)\s+target creatures|target creatures", re.I)
_COPY_FODDER_PLURAL_RE = re.compile(
    r"each creature|divided as you choose|"
    # A SECOND, SEPARATE target — not a choosable count of the same one.
    # Monstrous Step reads "target creature gets +7/+7 … Up to one other
    # target creature gets +1/+1": two independent targets, so never "only".
    r"other target|another target|second target|"
    r"target player|target opponent|any target|target permanent|"
    r"creature an opponent controls|creatures? you don't control|"
    r"creature an opponent|target attacking|target blocking", re.I)
#: A TOKEN COPY IN STRIVE'S WORDING — Twinflame, "Choose any number of target
#: creatures you control. For each of them, create a token that's a copy of
#: that creature, except it has haste." The single-target clause
#: ("…a copy of target creature") cannot see it, because the target is named a
#: sentence earlier, so Twinflame read as a DEAD card: -0.14 damage@T10 swapped
#: in for Howlsquad Heavy on goblin-storm, while its single-target cousins
#: priced +0.11..+0.15.
#:
#: HOW STRIVE IS MODELLED: cast for its BASE cost with ONE target. That is the
#: line a Zada pilot plays — one target is Zada alone, which is what lets the
#: commander copy it once per other creature, so the breadth comes from the
#: copies and never from strive's {2}{R} per extra target. Uncopied it is the
#: same one hasty token as Heat Shimmer, which UNDERSTATES a deck without a copy
#: commander that could pay for a second target. That direction is deliberate.
#:
#: "YOU CONTROL" IS REQUIRED, and it is the guard that matters: Hate Mirage
#: ("Choose up to two target creatures you don't control. For each of those
#: creatures…") copies an opponent's board, and Hunted by The Family hands the
#: copy to a villainous choice. Neither matches `spell_token_copy`.
#:
#: THIS PARAGRAPH USED TO SAY THE SAME OF `copy_fodder`, AND IT WAS FALSE. The
#: plural exclusion read "creature you don't control" in the singular, so "target
#: creatureS you don't control" slipped past it, the choosable count stripped the
#: plural, and Hate Mirage's "can't block" whitelisted it: an opponent-targeting
#: spell scored as Zada fodder. The exclusion is `creatures?` since 2026-10-11.
#: SWEEP (34,888 corpus names): copy_fodder 899 -> 898, Hate Mirage the only card
#: dropped, nothing gained.
#:
#: CORPUS SWEEP 2026-10-10 (34,964 cards), old vs new, BOTH predicates:
#:   spell_token_copy  newly matched: Twinflame. Newly dropped: none.
#:   copy_fodder       newly matched: Twinflame. Newly dropped: none.
#: The near-misses read and deliberately NOT widened to, each a different card:
#:   Kindred Charge      no target at all ("Choose a creature type"); a Zada-
#:                       style ability never copies it — the existing exclusion.
#:   Tempt with Reflections  "Choose target creature you control. Create a token
#:                       that's a copy of that creature." — single-target and
#:                       real, but opponents may copy too; a separate decision.
#:   March of Progress   artifact creatures only, with an overload mode.
#:   Hate Mirage, Hunted by The Family  creatures you DON'T control.
_STRIVE_TOKEN_COPY = (
    r"choose any number of target creatures you control\. for each of them, "
    r"create a token that.s a copy of that creature")


#: The effect has to be one you want on THIRTY bodies, not one body. A pump, an
#: evasion grant, haste, an untap, a counter — and the draw, which is the whole
#: reason the archetype exists. "Destroy", "exile" and "sacrifice" are the
#: opposite of fodder and are absent on purpose.
_COPY_FODDER_EFFECT_RE = re.compile(
    r"gains? (?:haste|trample|flying|first strike|double strike|hexproof|"
    r"indestructible|menace|deathtouch|lifelink|vigilance|protection)|"
    r"gets? \+\d+/\+\d+|each get \+\d+/\+\d+|gets? \+X/\+X|can't block|untap target creature|"
    r"put a \+1/\+1 counter|becomes? (?:red|a copy)|draw (?:a|one|two) cards?|"
    # A TOKEN COPY. Without this the effect is modelled and never multiplied:
    # `copy_fodder` is the predicate that decides whether the commander's
    # ability fires at all, so a whitelist that omits the effect leaves the
    # channel switched on and unreachable — a flag the model sets and never acts
    # on, which `test_metric_hygiene` exists to catch.
    r"create a token that.s a copy of target|"
    # THE STRIVE WORDING OF THE SAME EFFECT — Twinflame. It names the target in
    # the sentence before ("Choose any number of target creatures you
    # control.") and copies "that creature", so the clause above never saw it.
    # Shared with `_SPELL_TOKEN_COPY_RE`; see `_STRIVE_TOKEN_COPY` for the sweep.
    + _STRIVE_TOKEN_COPY,
    re.I)


#: THE ABILITY, so a declaration cannot lie about it. One card in the corpus:
#: Zada, Hedron Grinder. Agrus Kos, Eternal Soldier is the near-miss and is
#: deliberately NOT matched — it copies for each other creature "that's a
#: Warrior or a Soldier", a typed subset this model does not track, and reading
#: it as an untyped board copy would overstate every Agrus deck.
#: THE NEGATIVE LOOKAHEAD IS THE WHOLE DIFFERENCE. Both cards read "...copy
#: that spell for each other creature you control"; Agrus Kos then narrows it
#: with "that's a Warrior or a Soldier" and Zada does not. Without the lookahead
#: this matched both, and the first version of it did — the test for Agrus is
#: what said so.
_COMMANDER_COPY_RE = re.compile(
    r"whenever you cast an instant or sorcery spell that targets only "
    r"[A-Z][\w' ,-]{2,30}?, copy that spell for each other creature you control"
    r"(?! that's )", re.I)


def commander_copies_spells(card):
    """Does this card copy a single-target spell across your own board?

    Gates `model_commander_copy`: the flag is a per-deck opt-in, but the model
    reads the commander's text to confirm the ability is really there rather
    than trusting the declaration. A deck that sets the flag on a commander
    without it gets a DeclarationError, not a silent multiplier.
    """
    return bool(_COMMANDER_COPY_RE.search(
        _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or ""))))


def copy_fodder(card):
    """Can a Zada-style ability copy this spell, and is copying it good?

    Returns True only for an instant or sorcery that targets ONE creature,
    carries no second target, and whose effect is something you want on every
    creature you control. `draw_profile`'s `spell_draw` is what the copy
    multiplies; this predicate decides whether the multiplication happens.
    """
    type_line = str(card.get("type_line", "") or "")
    if "Instant" not in type_line and "Sorcery" not in type_line:
        return False
    text = _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or ""))
    # "TARGET ARTIFACT OR CREATURE" IS STILL ONE TARGET, and requiring the
    # literal "target creature" missed it. Molten Duplication — "create a token
    # that's a copy of target artifact or creature you control" — is the single
    # best card for a Zada-style commander in mono-red and read as uncopyable
    # for as long as this predicate existed, because its target clause names the
    # artifact first. You choose Zada; the spell then targets only Zada.
    #
    # CORPUS SWEEP for the widening, 2026-09-26 (34,890 cards): 855 -> 872
    # matches, NOTHING DROPPED. The effect whitelist is what keeps it tight —
    # "destroy target artifact or creature" names one target too and matches no
    # effect, so removal stays out. The 17 gained, read card by card:
    #   2 token-copy spells   Molten Duplication, Stolen Identity — the point.
    #   1 X-token copy        Devastating Onslaught, matched on its haste grant
    #                         rather than the copy, which this model does not
    #                         price; the haste is real and the copies are not
    #                         counted, so it understates.
    #   6 protection grants   Apostle's Blessing, Loran's Escape, Shields Up!,
    #                         Reroute Systems, Bofur // Concerted Care and
    #                         Three Steps Ahead's Spree mode.
    #   3 "gain control"      Hijack, Sibling Rivalry, Systems Override. Copied
    #                         onto your OWN creature the control change is a
    #                         no-op, and what the model credits is the clause
    #                         after it — "untap it, it gains haste" — which is
    #                         exactly right for a creature that entered this
    #                         turn. Deliberately kept for that reason.
    #   5 type/stat changes   I Am Iron Man, Majestic Metamorphosis, Mind
    #                         Transfer Protocol, Lorehold Charm, Mental
    #                         Modulation, each matched on a whitelisted clause
    #                         (flying, a draw) rather than the type change.
    if not re.search(r"target (?:artifact or )?creature", text, re.I):
        return False
    if _COPY_FODDER_PLURAL_RE.search(text):
        return False
    # A MANDATORY plural target count can never be "only Zada".
    if _MANDATORY_PLURAL_RE.search(_CHOOSABLE_TARGETS_RE.sub(" ", text)):
        return False
    return bool(_COPY_FODDER_EFFECT_RE.search(text))


#: DISCOVER N (CR 701.57): exile from the top until a nonland card with mana
#: value N or less, cast it free OR PUT IT INTO YOUR HAND, the rest to the
#: bottom in a random order. THE FLOOR READING takes the hand half: the hit is
#: cast later at full cost, so the channel errs LOW, the documented safe
#: direction. The free cast is the follow-up, not this commit.
#:
#: A FIXED N ONLY, AND ONLY ON AN INSTANT OR SORCERY — the spell resolves when it
#: is cast, which is the one door this reading wires. The reminder text is
#: stripped first so Hit the Mother Lode's "(To discover 10, …" cannot count.
#:
#: CORPUS SWEEP 2026-10-11 (34,888 names). 35 cards say "discover" at all; 21 say
#: "discover <N>"; THREE are instants or sorceries and are read here:
#:   Daring Discovery        discover 4; "up to three target creatures can't
#:                           block" — copy_fodder, so a Zada copy discovers too.
#:                           The only discover card that is.
#:   Hit the Mother Lode     discover 10; its Treasure for the difference is not
#:                           read (a floor).
#:   Walk with the Ancestors discover 4; its graveyard return is not read.
#: NAMED AND OUT OF SCOPE, each a door this reading does not open:
#:   the five Hidden lands (Hidden Volcano et al.) — a sacrifice ability;
#:   permanents that discover on entry, death, attack or an activation —
#:   Geological Appraiser, Trumpeting Carnosaur, Etali's Favor, Primordial
#:   Gnawer, Digsite Conservator, Zoetic Glyph, Caparocti Sunborn, Chimil,
#:   Franklin Richards, Quintorius Kand, Long-Range Sensor, Swashbuckler's
#:   Whip, Buried Treasure;
#:   "discover X" (14 cards: Ashaya's Enduring Bond, Contest of Claws, Hurl into
#:   History, Pantlaza, Monstrous Vortex, …) — X is a count this reader has no
#:   board to resolve, the refusal it makes for X pumps.
_DISCOVER_RE = re.compile(r"\bdiscover (\d+)\b", re.I)


def discover_n(card):
    """N for an instant or sorcery that says "Discover N", else 0."""
    type_line = str(card.get("type_line", "") or "")
    if "Instant" not in type_line and "Sorcery" not in type_line:
        return 0
    m = _DISCOVER_RE.search(_REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or "")))
    return int(m.group(1)) if m else 0


#: CASCADE (CR 702.85): "When you cast this spell, exile cards from the top of
#: your library until you exile a nonland card whose mana value is LESS than
#: this spell's. You may cast it without paying its mana cost. Put the exiled
#: cards on the bottom of your library in a random order." Multiple instances
#: trigger separately, so the count is returned: Maelstrom Wanderer is 2,
#: Apex Devastator 4.
#:
#: THE CARD'S OWN KEYWORD ONLY. The corpus frame flattens line breaks to
#: spaces, so a "keyword line" cannot be read; instead each occurrence of the
#: word in the reminder-stripped text is tested on both sides:
#:   BEFORE it, back to the last sentence boundary (. : ; — or a line break),
#:   no "have/has/gain(s)/with/you/your" — the words a GRANT ("spells you cast
#:   ... have cascade"), a condition ("this spell has cascade as long as") or a
#:   rider ("As you cascade") is spelled with;
#:   AFTER it, no lowercase word — a NAME ("Plasma Cascade deals 3 damage")
#:   and "has cascade as long as" both continue the sentence.
#: A keyword is followed by the end, a comma, a brace or the next ability's
#: capital letter, and preceded only by other keywords.
#:
#: CORPUS SWEEP 2026-10-11 (34,888 names): 56 cards contain the word "cascade";
#: 38 carry the keyword themselves and are read here (Bloodbraid Elf, Shardless
#: Agent, Violent Outburst, Maelstrom Wanderer x2, Apex Devastator x4, ...; the
#: list is pinned in tests/test_goldfish_free_cast.py). NAMED AND OUT OF SCOPE:
#:   GRANTS (13) — Abaddon the Despoiler, Bigger on the Inside, Dark Apostle,
#:   Flamekin Herald, Maelstrom Nexus, Sloppity Bilepiper,
#:   Smoldering Stagecoach, TARDIS, Wild-Magic Sorcerer, Wildsear, Yidris,
#:   Zhulodok, and the grant halves of Imoti / Quandrix / The First Sliver
#:   (their own cascade IS read);
#:   CONDITIONAL — Bloodbraid Marauder (delirium);
#:   ABOUT cascade, not having it — Averna, Aurora Phoenix's recursion, The
#:   First Doctor, Myntasha; and Plasma Cascade, a name.
_CASCADE_WORD_RE = re.compile(r"\bcascade\b", re.I)
_CASCADE_BOUNDARY_RE = re.compile(r"[.:;\n—]")
_CASCADE_GRANT_RE = re.compile(r"\b(?:have|has|gains?|with|you|your)\b", re.I)
_CASCADE_CONTINUES_RE = re.compile(r"\s*[a-z]")


#: RAIN OF RICHES (2026-11-25), the one grant read: "The first spell you cast each turn that mana
#: from a Treasure was spent to cast has cascade."
_TREASURE_CASCADE_RE = re.compile(
    r"the first spell you cast each turn that mana from a treasure was spent to cast has cascade",
    re.I)


def treasure_cascade_grant(card):
    """1 if this permanent gives the turn's first Treasure-paid spell cascade (Rain of Riches)."""
    return 1 if _TREASURE_CASCADE_RE.search(str(card.get("oracle_text", "") or "")) else 0


def cascade_n(card):
    """How many instances of cascade this card has itself (0 if none)."""
    text = _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or ""))
    n = 0
    for m in _CASCADE_WORD_RE.finditer(text):
        before = _CASCADE_BOUNDARY_RE.split(text[:m.start()])[-1]
        if _CASCADE_GRANT_RE.search(before):
            continue
        if _CASCADE_CONTINUES_RE.match(text, m.end()):
            continue
        n += 1
    return n


def draw_profile(card):
    """How many cards this card draws, and through which channel.

    `unmodelled` is set when the card clearly draws but through a channel this
    model has no event for. Those are surfaced in `meta.draw_not_modelled`
    rather than silently scoring zero — the whole reason this function exists is
    that a silent zero was indistinguishable from a deck with no draw in it.
    """
    text = card.get("oracle_text", "") or ""
    # Belladonna Took's ladder is read by `engine_profile` (token_entry_ladder), not here.
    text = _TOKEN_ENTRY_LADDER_RE.sub(" ", text)
    type_line = card.get("type_line", "") or ""
    out = {"etb_draw": 0, "spell_draw": 0, "recurring_draw": 0,
           # THE OPPONENTS' HALF of a symmetric engine ("each player's draw
           # step, that player draws"): their extra draw a turn, so the taxes
           # on their draws (Needlehead, Nekusar, Tithe) have the event.
           "recurring_each_player_draw": 0,
           "spell_draw_greatest_power": False, "etb_draw_per_type": None,
           "etb_draw_per_type_self": False,
           "spell_draw_greatest_mv": False, "life_gain_paid_draw": False,
           "first_discard_draw": False,
           "arrival_draw": 0, "arrival_draw_once": False, "arrival_else_counters": 0,
           "arrival_power_min": None, "arrival_power_max": None,
           "arrival_mv_max": None,
           "cast_draw": 0, "cast_draw_gate": None,
           "cast_draw_gate_mv": 0, "cast_draw_cost": 0,
           "x_draw_multiplier": 0, "x_draw_discard": 0,
           # Prosperity, Fascination: the table draws X too (2026-11-04).
           "x_draw_each_player": False,
           # A WHEEL: discard the hand, draw `wheel_draws` (-1 = as many as
           # were discarded). A LOOT: `spell_discard` cards leave hand after
           # the spell's own draw. Both are ACTED ON only under model_discard.
           "wheel_draws": 0, "wheel_shuffles": False, "spell_discard": 0,
           # THE SAME EFFECT, PAID FOR REPEATEDLY. `activated_wheel` is the
           # wheel a PERMANENT carries: it costs `activated_wheel_cost` mana
           # and `activated_wheel_pips` colours every use, and unless
           # `activated_wheel_once` it fires again next turn. See
           # `_ACTIVATED_COST_RE` for the sweep and the four exclusions.
           "activated_wheel": 0, "activated_wheel_shuffles": False,
           "activated_wheel_cost": 0, "activated_wheel_pips": [],
           "activated_wheel_once": False, "activated_wheel_sacs_self": False,
           # A DRAW YOU BUY, rather than one a wheel hands you. "{1}, {T},
           # Sacrifice this artifact: Draw a card" — Mind Stone, Commander's
           # Sphere, and every Blood token. `activated_draw_discards` is the
           # discard paid as part of the COST, which is a real discard event and
           # is what makes a Blood token worth anything to a discard deck.
           # EVERY DRAW AFTER THE DRAW STEP, TIMES THIS. 1 when the card is
           # not a doubler, so the turn loop multiplies unconditionally and
           # there is no flag to forget.
           "draw_multiplier": 1,
           "wheel_symmetric": False, "wheel_plus": 0, "spell_each_player_draws": 0,
           "activated_draw": 0, "activated_draw_cost": 0, "activated_draw_life": 0,
           "activated_draw_pips": [], "activated_draw_once": False,
           "activated_draw_discards": 0, "activated_draw_sacs_self": False,
           # 2026-11-04: whether the OPPONENTS draw too ("each" = every seat, "two" = the
           # one you target beside yourself), whether it costs {T}, and whether it may
           # only be used by an attacker.
           "activated_draw_players": None, "activated_draw_taps": False, "activated_draw_x": 0,
           "activated_draw_needs_attack": False,
           # A "greatest number" wheel takes the bigger of the two hands; a "that many"
           # wheel gives each player their own count back.
           "wheel_greatest": False, "activated_wheel_greatest": False,
           "activated_wheel_taps": False,
           # An ADDITIONAL COST is paid at cast, BEFORE the draw, from the other cards.
           "spell_discard_is_cost": False,
           # Heartwarming Redemption: "You gain life equal to the number of cards in your hand."
           "spell_gain_hand": False,
           # Brainstorm, Brainsurge: cards put back on top after the draw (2026-11-06).
           "spell_put_back": 0,
           # Will of the Jeskai: the wheel also grants flashback -- "commander" when both modes
           # need a commander out, "always" when the grant rides on the wheel unconditionally.
           "grant_flashback": None,
           # Smuggler's Share: a card at an end step per opponent who drew two or more that turn.
           "end_step_opp_two_draws": 0,
           # Live Long and Prosper (2026-11-27): a spell that draws the hand's size, plus N; None
           # when it does not. And a one-turn lift of the maximum hand size.
           "spell_draw_hand": None, "spell_no_max_hand_one_turn": False,
           # League Guildmage: {X}+these pips, {T}: copy an instant or sorcery of mana value X.
           # None when the card has no such ability; a (possibly empty) list of pips when it does.
           "spell_copy_x_pips": None,
           # Professor Zei: {N}, {T}, sacrifice it: an instant or sorcery back to hand. N, or None.
           "sac_regrow_spell": None,
           # Whirlpool Warrior: on entry, the hand shuffled away and redrawn (no discard).
           "etb_hand_redraw": False,
           "unmodelled": None}
    if _END_STEP_OPP_TWO_DRAWS_RE.search(text):
        out["end_step_opp_two_draws"] = 1
    if "Instant" in type_line or "Sorcery" in type_line:
        _dh = _DRAW_HAND_RE.search(text)
        if _dh:
            out["spell_draw_hand"] = {"one": 1, "two": 2}.get((_dh.group("plus") or "").lower(), 0)
        out["spell_no_max_hand_one_turn"] = bool(_NO_MAX_HAND_ONE_TURN_RE.search(text))
    out["etb_hand_redraw"] = bool(_ETB_HAND_REDRAW_RE.search(text))
    _srg = _SAC_REGROW_SPELL_RE.search(text)
    if _srg:
        out["sac_regrow_spell"] = int(_srg.group(1))
    _scx = _SPELL_COPY_X_RE.search(text)
    if _scx:
        out["spell_copy_x_pips"] = cast_pips(_scx.group(1)) if _scx.group(1) else []
    _dd = _DRAW_DOUBLER_RE.search(text)
    if _dd:
        out["draw_multiplier"] = 3 if _dd.group(1).lower() == "three" else 2
    _w = _WHEEL_RE.search(text)
    # A wheel with NO MANA COST (Wheel of Fate, suspend only) would be cast
    # for nothing by a loop that spends what a card costs; excluded.
    if _w and card.get("name") not in _WHEEL_EXCLUDED and str(card.get("mana_cost") or "") \
            and ("Instant" in type_line or "Sorcery" in type_line):
        _word = _w.group(2).lower()
        out["wheel_greatest"] = _word.startswith("cards equal")
        out["spell_gain_hand"] = bool(_GAIN_HAND_RE.search(text))
        out["wheel_draws"] = (-1 if _word.startswith("cards equal") or _word in ("x", "that many")
                              else _DRAW_WORDS.get(_word, {"seven": 7, "six": 6}.get(_word, 7)))
        # A SHUFFLE WHEEL (Echo of Eons, Time Reversal, Molten Psyche) empties
        # the hand without a discard: no discard trigger fires.
        out["wheel_shuffles"] = _w.group(1).lower().startswith(("shuffle", "exile"))
        # WHO IT HITS (2026-10-11). Every wheel was counted as refilling the
        # opponent too, so "Discard your hand, then draw three" paid Smothering
        # Tithe and Razorkin Needlehead for draws nobody else made. Only "each
        # player" is symmetric; "you", "target player" (us), "each friend" (us)
        # and a bare imperative are ours alone.
        out["wheel_symmetric"] = _w.group(0).lstrip(". \u2022").lower().startswith("each player")
        if _GRANT_FLASHBACK_RE.search(text):
            out["grant_flashback"] = "commander" if _BOTH_WITH_COMMANDER_RE.search(text) else "always"
        # Khorvath's Fury: "draws that many cards plus one".
        out["wheel_plus"] = 1 if re.match(r" cards? plus one", text[_w.end():], re.I) else 0
    elif _WHEEL_OPP_HAND_RE.search(text) and ("Instant" in type_line or "Sorcery" in type_line):
        out["wheel_draws"], out["wheel_greatest"] = -1, True
    # THE PERMANENT'S COPY OF THE SAME SENTENCE. Deliberately NOT gated on the
    # type line: a Sorcery cannot carry an activated ability, so the two paths
    # are disjoint by construction rather than by an `elif` somebody can break.
    _aw = activated_wheel(text)
    if _aw and _aw[2]:
        # REFUSED, AND NAMED. Runehorn Hellkite's wheel is activated from the
        # graveyard; firing it off the battlefield would be a seven-card refill
        # the card cannot give, and returning zero without saying so would put
        # it in the one state that means "nothing to see here".
        out["unmodelled"] = card.get("name")
    elif _aw and card.get("name") not in _WHEEL_EXCLUDED:
        _cost, _wm, _ = _aw
        _word = _wm.group(2).lower()
        out["activated_wheel_greatest"] = _word.startswith("cards equal")
        out["activated_wheel_taps"] = "{T}" in _cost.upper()
        out["activated_wheel"] = (
            -1 if _word.startswith("cards equal") or _word in ("x", "that many")
            else _DRAW_WORDS.get(_word, {"seven": 7, "six": 6}.get(_word, 7)))
        out["activated_wheel_shuffles"] = _wm.group(1).lower().startswith("shuffle")
        out["activated_wheel_cost"] = _activation_mana(_cost)
        out["activated_wheel_pips"] = cast_pips(_cost)
        out["activated_wheel_once"] = bool(
            _ACTIVATED_ONE_SHOT_RE.search(_cost)
            or _ACTIVATE_ONLY_ONCE_RE.search(text))
        out["activated_wheel_sacs_self"] = bool(_ACTIVATED_SAC_SELF_RE.search(_cost))
    # DISJOINT FROM THE WHEEL ABOVE BY CONSTRUCTION — `activated_draw` skips a
    # cost whose effect is a wheel — so this is deliberately not an `elif`. A
    # permanent may carry both abilities and be read for both.
    _ad = activated_draw(text)
    # A DRAW THE CARD ITSELF REWRITES (2026-12-14, the life-cost sweep): Asmodeus exiles what it
    # draws until it is bought back, Yawgmoth's Bargain skips the draw step. Named, not read.
    if _ad and _DRAW_REWRITTEN_RE.search(text):
        out["unmodelled"] = card.get("name")
    elif _ad and _ad[2]:
        # Activated from a zone this model does not have. NAMED rather than
        # zeroed, for the reason the wheel path above states.
        out["unmodelled"] = card.get("name")
    elif _ad:
        _cost, _dm, _ = _ad
        _word = _dm.group(2).lower()
        out["activated_draw"] = _DRAW_WORDS.get(_word, _NUMBER_WORDS.get(_word, 1)) or 1
        _who = (_dm.group("who") or "").strip().lower()
        # "TARGET PLAYER" IS US (2026-11-27, Cephalid Broker): a goldfish points its own loot at
        # itself, so it is our draw, not a seat's.
        out["activated_draw_players"] = ("each" if _who.startswith("each")
                                         else None if _who.startswith("target player")
                                         else "two" if _who else None)
        out["activated_draw_taps"] = "{T}" in _cost.upper()
        # {X} per X drawn, bought from what the turn left (Folio of Fancies, 2026-12-13).
        out["activated_draw_x"] = _cost.upper().count("{X}") if _word == "x" else 0
        out["activated_draw_needs_attack"] = bool(
            _ATTACKING_RE.search(_REMINDER_RE.sub(" ", text)[text.index(_cost) if _cost in text else 0:]))
        out["activated_draw_cost"] = _activation_mana(_cost)
        _lf = _ACTIVATED_LIFE_RE.search(_cost)
        out["activated_draw_life"] = (int(_lf.group(1)) if _lf.group(1).isdigit()
                                      else _NUMBER_WORDS[_lf.group(1).lower()]) if _lf else 0
        out["activated_draw_pips"] = cast_pips(_cost)
        out["activated_draw_sacs_self"] = bool(_ACTIVATED_SAC_SELF_RE.search(_cost))
        out["activated_draw_once"] = bool(
            _ACTIVATED_ONE_SHOT_RE.search(_cost)
            or _ACTIVATE_ONLY_ONCE_RE.search(text))
        _dc = _ACTIVATED_DISCARD_COST_RE.search(_cost)
        if _dc:
            _dw = _dc.group(1).lower()
            out["activated_draw_discards"] = (
                _DRAW_WORDS.get(_dw, _NUMBER_WORDS.get(_dw, 1)) or 1)
        # The loot rider, from the EFFECT rather than the cost. Read off the
        # same de-reminded text the cost came from, or a Clue's "{2}, Sacrifice
        # this token: Draw a card" would contribute a phantom discard.
        _td = _ACTIVATED_THEN_DISCARD_RE.search(
            _REMINDER_RE.sub(" ", text)[text.index(_cost) if _cost in text else 0:])
        if _td:
            _tw = _td.group(1).lower()
            out["activated_draw_discards"] += (
                _DRAW_WORDS.get(_tw, _NUMBER_WORDS.get(_tw, 1)) or 1)
    # BEFORE the `_DRAW_RE` guard, which wants a WRITTEN-OUT quantity ("draw
    # two cards") and does not recognise "draws X cards" — so every card in
    # this family returned here with an all-zero profile and, worse, with
    # `unmodelled` still None, which is the one value that means "nothing to
    # see". Braingeyser read as a card with no draw on it at all.
    _mc = str(card.get("mana_cost") or "")
    if (("Instant" in type_line or "Sorcery" in type_line)
            and "{X}" in _mc
            # A SPLIT CARD'S `cmc` IS BOTH HALVES (CR 202.3d), so the fixed part
            # this rule subtracts is wrong for it by the other half's cost.
            # Expansion // Explosion is the only one in the family; excluded
            # rather than guessed at.
            and "//" not in _mc
            and _X_DRAW_RE.search(text)
            and not _X_DRAW_DISCARD_X_RE.search(text)
            # X IS NOT ALWAYS BOUGHT WITH MANA. Skeletal Scrying exiles X cards
            # from a graveyard this model does not have, and Ingenious Mastery
            # has an alternative cost under which X is 0. Both would have been
            # credited the whole remaining pool. The additional-cost pattern is
            # the one `spell_draw` already uses, for the same reason.
            and not _DRAW_ADDITIONAL_COST_RE.search(text)
            and not _X_DRAW_ALT_COST_RE.search(text)):
        out["x_draw_multiplier"] = _mc.count("{X}")
        out["x_draw_each_player"] = bool(re.search(r"each player draws? X cards?", text, re.I))
        out["x_draw_discard"] = 1 if _X_DRAW_DISCARD_ONE_RE.search(text) else 0

    if _UPKEEP_REVEAL_RE.search(text):
        out["recurring_draw"] = 1
    if (("Instant" in type_line or "Sorcery" in type_line)
            and _DRAW_GREATEST_POWER_RE.search(text)
            and not _DRAW_ADDITIONAL_COST_RE.search(text)):
        out["spell_draw_greatest_power"] = True
    if (("Instant" in type_line or "Sorcery" in type_line)
            and _DRAW_GREATEST_MV_RE.search(text)):
        out["spell_draw_greatest_mv"] = True
    if _LIFE_PAID_DRAW_RE.search(text):
        out["life_gain_paid_draw"] = True
    if _FIRST_DISCARD_DRAW_RE.search(text):
        out["first_discard_draw"] = True
    per_type = _ETB_DRAW_PER_TYPE_RE.search(text)
    if per_type:
        out["etb_draw_per_type"] = per_type.group(1)
    _xt = _ETB_DRAW_X_TYPE_RE.search(text)
    if _xt and not out["etb_draw_per_type"]:
        out["etb_draw_per_type"] = _xt.group(1)
        out["etb_draw_per_type_self"] = True
    # THE WINDOW'S TABLE DRAWS (2026-12-14): Wheel and Deal's "Draw a card." is the small half of
    # a spell `window_profile` reads whole; read here too it was a four-mana cantrip cast in the
    # main phase, its 21 cards to the table invisible. Like Vision Skeins, it is the window's.
    if _WIN_OPP_WHEEL_RE.search(text) or _WIN_EACH_OPP_DRAW_RE.search(text):
        return out
    if (not _DRAW_RE.search(text) and not out["wheel_draws"]
            and not out["activated_wheel"]
            and not out["recurring_draw"] and not out["spell_draw_greatest_power"]
            and not out["spell_draw_greatest_mv"] and not out["life_gain_paid_draw"]
            and not out["first_discard_draw"]
            and out["spell_draw_hand"] is None
            # "Each player draws three cards" never says "draw N card".
            and not _EACH_DRAWS_THEN_DISCARDS_RE.search(text)
            # "• Target player draws two cards, then discards two" never does either.
            and not _MODE_LOOT_RE.search(text)
            # "each player's draw step, that player DRAWS" never does either
            # (2026-10-18): the recurring path below reads it.
            and not out["recurring_each_player_draw"]
            and not _RECURRING_DRAW_RE.search(text)):
        # NOT A SILENT ZERO (2026-11-04). "draw cards equal to ..." missed `_DRAW_RE`, so
        # the card read as not drawing at all, and a branch report said nothing was blind.
        if _DRAW_UNREAD_RE.search(text) and power_sac_draw_profile(card) is None:
            out["unmodelled"] = card.get("name")
        return out

    m = _ARRIVAL_DRAW_RE.search(text)
    if m and _DRAW_QUALIFIER_OK_RE.match(m.group(2) or ""):
        out["arrival_draw"] = _DRAW_WORDS[m.group(4).lower()]
        out["arrival_draw_once"] = bool(_DRAW_ONCE_RE.search(text))
        lo = _DRAW_POWER_MIN_RE.search(m.group(2) or "")
        hi = _DRAW_POWER_MAX_RE.search(m.group(2) or "")
        out["arrival_power_min"] = int(lo.group(1)) if lo else None
        out["arrival_power_max"] = int(hi.group(1)) if hi else None
        mv = _DRAW_MV_MAX_RE.search(m.group(2) or "")
        out["arrival_mv_max"] = int(mv.group(1)) if mv else None
        # THE CONDITION AFTER THE DRAW (2026-12-15, Tribute to the World Tree: "draw a card if its
        # power is 3 or greater. Otherwise, put two +1/+1 counters on it."). The qualifier above
        # reads only what sits before "enters", so Tribute drew off every creature, Birds
        # included. Corpus sweep: the one card says it this way.
        _post = _ARRIVAL_POST_POWER_RE.search(text, m.start())
        if _post:
            if _post.group(2).lower() == "greater":
                out["arrival_power_min"] = int(_post.group(1))
            else:
                out["arrival_power_max"] = int(_post.group(1))
            _else = _ARRIVAL_ELSE_COUNTERS_RE.match(text, _post.end())
            if _else:
                out["arrival_else_counters"] = _DRAW_WORDS.get(_else.group(1).lower(), 0) or 0

    _fn = _FIRST_NONCREATURE_DRAW_RE.search(text)
    if _fn:
        out["cast_draw"] = _DRAW_WORDS[_fn.group(1).lower()]
        out["cast_draw_gate"] = FIRST_NONCREATURE_GATE
    cast = _CAST_DRAW_RE.search(text)
    if cast:
        gate = _CAST_DRAW_GATES.get((cast.group(1) or "").strip().lower())
        if gate:
            out["cast_draw"] = _DRAW_WORDS[cast.group(2).lower()]
            out["cast_draw_gate"] = gate
    mv = _CAST_DRAW_MV_RE.search(text)
    if mv:
        out["cast_draw"] = 1
        out["cast_draw_gate_mv"] = int(mv.group(1))
    if _CAST_DRAW_PAY_RE.search(text):
        out["cast_draw"] = 1
        out["cast_draw_gate"] = "Creature"
        out["cast_draw_cost"] = 1

    etb = _ETB_DRAW_RE.search(text)
    # The counter-form arrival (Henge) is not a draw when the permanent itself enters.
    _counter_arrival = bool(m and m.group("counter") and out["arrival_draw"])
    # ...AND THE ARRIVAL SENTENCE IS NOT ALSO ITS OWN ENTRY DRAW (2026-12-15): Tribute's "Whenever a
    # creature you control enters, draw a card if ..." matched both readers, a draw when the
    # enchantment itself entered.
    _same_sentence = bool(m and out["arrival_draw"] and etb
                          and etb.start() < m.end() and etb.end() > m.start())
    if etb and not _DRAW_CONDITIONAL_RE.search(etb.group(0)) and not out["etb_draw_per_type"] \
            and not _counter_arrival and not _same_sentence:
        out["etb_draw"] = _DRAW_WORDS[etb.group(1).lower()]
    _eoa = _ENTERS_OR_ATTACKS_DRAIN_DRAW_RE.search(text)
    if _eoa and not out["etb_draw"]:
        out["etb_draw"] = _DRAW_WORDS[_eoa.group(2).lower()]
    rec = _RECURRING_DRAW_RE.search(text)
    # "EACH PLAYER MAY DRAW" (The Second Doctor, 2026-12-13) is read as every player drawing:
    # the pilot does, and the table is assumed to take the card (AUTHORED). Any other "may"
    # stays unread.
    _rg = _UNTAPPED_SELF_RE.sub("", rec.group(0)) if rec else ""
    if rec and not _DRAW_CONDITIONAL_RE.search(_rg) \
            and not re.search(r"\bmay\b", re.sub(r"each player may draw", "", _rg, flags=re.I), re.I) \
            and not re.match(r"\s*,\s*then discards?\b", text[rec.end():rec.end() + 24], re.I) \
            and not re.search(r"discard your hand", text, re.I) \
            and not re.search(r"\bLevel \d\b", text):      # a Class level is bought, never free
        _w = rec.group("n").lower()
        _n = _RECURRING_WORDS.get(_w) or _DRAW_WORDS[_w]
        _whose = rec.group("whose").lower()
        _who = (rec.group("who") or "").strip().lower()
        if _whose == "your" and _who in ("", "you"):
            out["recurring_draw"] = _n
        elif _whose == "your" and _who == "each player":
            out["recurring_draw"] = out["recurring_each_player_draw"] = _n
        elif _whose == "your" and _who == "each opponent":
            out["recurring_each_player_draw"] = _n
        elif _whose.startswith("each") and _who == "that player":
            out["recurring_draw"] = out["recurring_each_player_draw"] = _n
    if ("Instant" in type_line or "Sorcery" in type_line) and not out["etb_draw"]:
        # REMINDER TEXT SITS BETWEEN THE PERIOD AND THE DRAW CLAUSE, and this
        # match is sentence-anchored, so the parenthetical has to go first or
        # the anchor lands on ".)" and fails. Crimson Wisps arrives here as
        # "…until end of turn. (It can attack and {T} this turn.)\nDraw a card."
        # Stripping is exact rather than heuristic: parentheses in oracle text
        # are always reminder text, the same reasoning `manabase.land_colors`
        # records for the Treasure-maker family. Local to this one match on
        # purpose — every other pattern in this function reads raw `text`, and
        # changing that globally is a different commit with its own sweep.
        _sentences = _REMINDER_RE.sub(" ", text)
        sp = _SPELL_DRAW_RE.search(_sentences) or _SCRY_THEN_DRAW_RE.search(text)
        # A DISCARD IS A COST THIS MODEL CAN NOW PAY (2026-10-11): Big Score,
        # Thrill of Possibility, Cathartic Reunion. The refusal above was for
        # costs with no event here ("no sacrifice … and no discard"); a discard
        # has one, and it pays Brallin. Only a cost that is EXACTLY a discard is
        # read; a sacrifice or anything else keeps the refusal.
        _dc = _DISCARD_COST_RE.search(text)
        # A PRICE THIS MODEL CANNOT CHARGE (2026-11-06, the draw-four sweep): Breakthrough
        # keeps X and discards the rest; Meditate skips your next turn. Read as a plain draw
        # both were free card advantage. Left unread, and named by the guard below.
        if sp and _DRAW_UNPAYABLE_PRICE_RE.search(text):
            sp = None
        if sp and (not _DRAW_ADDITIONAL_COST_RE.search(text) or _dc):
            out["spell_draw"] = _DRAW_WORDS[sp.group(1).lower()]
            _pb = _DRAW_PUT_BACK_RE.search(text)
            if _pb:
                out["spell_put_back"] = _DRAW_WORDS[_pb.group(1).lower()]
            td = _DRAW_THEN_DISCARD_RE.search(text)
            if td:
                out["spell_discard"] = _DRAW_WORDS[td.group(1).lower()]
            elif _dc:
                out["spell_discard"] = _DRAW_WORDS[_dc.group(1).lower()]
                out["spell_discard_is_cost"] = True
        _ml = _MODE_LOOT_RE.search(_sentences)
        if _ml and not out["spell_draw"]:
            out["spell_draw"] = _DRAW_WORDS[_ml.group(1).lower()]
            out["spell_discard"] = _DRAW_WORDS[_ml.group(2).lower()]
        # A RUMMAGE MODE: Cathartic Pyre, "Discard up to two cards, then draw
        # that many cards" — read at its full size, the pilot's choice.
        _rm = _RUMMAGE_RE.search(_sentences)
        if _rm and not out["spell_draw"]:
            out["spell_draw"] = out["spell_discard"] = _DRAW_WORDS[_rm.group(1).lower()]
        _ed = _EACH_DRAWS_THEN_DISCARDS_RE.search(_sentences)
        if _ed and not out["spell_draw"]:
            out["spell_draw"] = out["spell_each_player_draws"] = _DRAW_WORDS[_ed.group(1).lower()]
            out["spell_discard"] = _DRAW_WORDS[_ed.group(2).lower()]

    # EVERY CHANNEL THAT READS A DRAW BELONGS IN THIS TUPLE. It is the guard
    # that decides whether the card gets named as unreadable, so a channel
    # missing from it reads its card correctly AND reports it as unmodelled at
    # the same time — which is worse than either, because `meta` then lists a
    # card the model is in fact acting on and a reader cuts it. `activated_draw`
    # was exactly that for the length of one commit.
    if not any((out["etb_draw"], out["spell_draw"], out["recurring_draw"],
                out["arrival_draw"], out["cast_draw"],
                out["x_draw_multiplier"], out["wheel_draws"],
                out["activated_wheel"], out["activated_draw"],
                out["draw_multiplier"] > 1,
                out["spell_draw_greatest_power"], out["etb_draw_per_type"],
                out["spell_draw_greatest_mv"], out["life_gain_paid_draw"],
                out["first_discard_draw"], out["spell_draw_hand"] is not None,
                # a paid sacrifice that draws (Skullport Merchant, Yawgmoth) is read by the
                # turn's costed-sacrifice loop, not here (2026-12-14: it was flagged as well)
                bool((costed_sac_profile(card) or {}).get("draw")),
                power_sac_draw_profile(card) is not None)):
        out["unmodelled"] = card.get("name")
    return out


#: Written-out quantities. `X` is board-dependent (Sanctum Weaver counts
#: enchantments, Selvala reads a power), so it takes the conservative 1 — the
#: same call `treasure_profile` makes for "for each" and "equal to".
_MANA_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "x": 1}

# Deliberately the SAME pattern as ROLE_PATTERNS["tutor:unrestricted"] in
# config.py. A second definition of "what is a tutor" would let the sim and the
# role histogram disagree about the same 99, which is the class of bug this repo
# has paid for before. Narrow tutors ("search your library for a LAND card") are
# excluded on purpose — they cannot fetch a missing combo half.
_TUTOR_RE = re.compile(r"search your library for a card", re.IGNORECASE)
#: A TYPED TUTOR IS STILL A TUTOR, and `_TUTOR_RE`'s literal "a card" matched
#: none of them. Sarkhan's Triumph ("a Dragon creature card"), Worldly Tutor ("a
#: creature card") and Enlightened Tutor ("an artifact or enchantment card") all
#: read as `tutor: False`, so ur-dragon's `*_assisted` figures were computed as
#: if it ran ZERO tutors while `model_assumptions` said tutors were modelled — a
#: number produced, plausible and wrong.
#:
#: THREE GUARDS, each bought by the corpus sweep. Widening naively took 114
#: cards to 881:
#:   `\A`          the tutor must be the SPELL'S OWN EFFECT, not an activated
#:                 ability, ETB or death trigger. Without it Birthing Pod, Academy
#:                 Rector and Amrou Scout become free wildcards, which they are
#:                 not — the model treats a tutor as "drawn and affordable".
#:   instant/sorcery  same reason, from the other side.
#:   not a land    482 of the 767 new matches were land fetches. Cultivate and
#:                 Farseek are RAMP, and pricing them belongs in the land-ramp
#:                 channel, not here. Counting them as wildcards would let a
#:                 basic-land search fill an engine component.
#: Net: 114 -> 165.
_TYPED_TUTOR_RE = re.compile(
    r"\Asearch your library for (?:a|an|up to \w+) [\w' -]{0,30}?card",
    re.IGNORECASE)
#: A PERMANENT'S OWN TUTOR, to hand, on entry or on a Saga's first chapter (2026-11-26). Group 1 is
#: what it searches for, which must not be a land.
_PERMANENT_TUTOR_RE = re.compile(
    r"(?:\bwhen [^.]{0,60}? enters, |(?:^|[\n.)]\s*)I(?:, II)?(?:, III)? \u2014 )search your library for "
    r"(?:a|an) ([\w' ,-]{0,60}?card)[^.]{0,60}?(?:put it into your hand|put that card into your hand)",
    re.I)
_TUTOR_LAND_RE = re.compile(
    r"\b(land|Plains|Island|Swamp|Mountain|Forest|basic)\b", re.IGNORECASE)


def is_tutor(card):
    """Does casting this card fetch a card the deck was missing?"""
    text = (card.get("oracle_text") or "").strip()
    if _TUTOR_RE.search(text):
        return True
    type_line = card.get("type_line") or ""
    if not ("Instant" in type_line or "Sorcery" in type_line):
        # A PERMANENT THAT TUTORS AS IT ARRIVES (2026-11-26): The Seriema's "When The Seriema
        # enters, search your library for a legendary creature card", War of the Last Alliance's
        # chapter I. Read as one fetch when it is cast -- a Saga's second chapter is not modelled.
        # NOT a tutor when the search is narrowed by something the filter cannot hold (Imperial
        # Recruiter's "power 3 or less", Frostpyre Arcanist's "the same name"), or when the list
        # of what it finds did not parse (Invasion of Theros): read as a tutor, each reached
        # everything.
        got = _PERMANENT_TUTOR_RE.search(text)
        return (bool(got) and not _TUTOR_LAND_RE.search(got.group(1))
                and tutor_filter(card) is not None
                and not re.search(r"\bwith (?:power|toughness|the same name|mana value)",
                                  got.group(0), re.I))
    # A creature searched ONTO THE BATTLEFIELD is a tutor (Savage Order,
    # Natural Order); the typed pattern wants the search at the start of the
    # text and Savage Order opens with its additional cost.
    if _TUTOR_TO_BATTLEFIELD_RE.search(text):
        return True
    got = _TYPED_TUTOR_RE.match(text)
    if not got:
        return False
    return not _TUTOR_LAND_RE.search(text[:got.end() + 20])
# Vampiric Tutor and Insatiable Avarice fetch to the TOP of the library, not to
# hand: the card arrives on the next draw, so the wildcard lands a turn later.
# The printed wording is "put that card on top." with no "of your library", so
# match the bare phrase — an "on top of" pattern silently matches neither.
_TUTOR_TO_TOP_RE = re.compile(r"\bon top\b", re.IGNORECASE)
# Spree/modal tutors ("+ {2} — Search your library for a card") charge the mode
# cost ON TOP of the card's mana value. Insatiable Avarice is cmc 1 but cannot
# tutor for less than 3, and billing it at 1 would overstate how early the
# wildcard is live.
_TUTOR_MODE_COST_RE = re.compile(r"\+\s*\{(\d+)\}[^\n]{0,4}—[^\n]{0,40}search your library for a card",
                                 re.IGNORECASE)
# Diabolic Intent's additional cost. A tutor you cannot pay for is not a wildcard.
_TUTOR_SAC_RE = re.compile(r"as an additional cost.{0,40}sacrifice a creature",
                           re.IGNORECASE | re.DOTALL)


# ── Treasures ─────────────────────────────────────────────────────────────
#
# A Treasure is NOT a mana rock and modelling it as one is the whole trap: a
# rock produces every turn forever, a Treasure produces once and is gone. The
# stockpile below is spent only when lands and rocks come up short, which is
# both how it is played and what makes a hoard-counting payoff measurable.
#
# **Only triggers this simulation can honestly see are modelled.** There is no
# combat here and there are no opponents, so "whenever this creature deals
# combat damage to a player" (Old Gnawbone, Cavern-Hoard Dragon) and "whenever
# an opponent draws a card" (Smothering Tithe) produce NOTHING — and that is a
# finding rather than a shortcoming. Measured across the fleet, 16 of the 19
# Treasure sources in the nine decks are combat- or opponent-gated; a naive
# "create a Treasure token" match would hand eight decks free mana they never
# get, turning a deliberately conservative model optimistic. Unmodelled sources
# are NAMED in the output so a low number is legible instead of mysterious.
_TREASURE_RE = re.compile(r"creates?\s+(?:[\w\-]+\s+)*?Treasure tokens?", re.IGNORECASE)
_TREASURE_N_RE = re.compile(
    r"creates?\s+(a|an|one|two|three|four|five|X|\d+)\s+(?:[\w\-]+\s+)*?Treasure",
    re.IGNORECASE)
# Recurring, and free at the point of use.
_TRE_UPKEEP_RE   = re.compile(r"at the beginning of your upkeep", re.IGNORECASE)
#: TREASURE OFF AN OPPONENT'S DRAW (2026-10-04). Swept on the dump: Smothering
#: Tithe (a tax the drawer may pay) and Gleaming Splendor (each opponent's second
#: draw) are the two worded plainly. Hullbreacher REPLACES the draw, Tataru Taru
#: fires only off-turn and a Consecrated Sphinx variant chooses a mode — those
#: three stay `unmodelled` and named.
_TRE_OPP_DRAW_TAX_RE = re.compile(
    r"whenever an opponent draws a card, that player may pay \{\d+\}\. "
    r"if the player doesn't, you create (?:a|one) treasure", re.IGNORECASE)
_TRE_OPP_SECOND_RE = re.compile(
    r"whenever an opponent draws their second card each turn, you create (?:a|one) treasure",
    re.IGNORECASE)
_TRE_LANDFALL_RE = re.compile(r"whenever a land you control enters|landfall", re.IGNORECASE)
_TRE_CAST_RE     = re.compile(r"whenever you cast", re.IGNORECASE)
# A Saga adds a lore counter "after your draw step" every turn, so a Saga whose
# chapters make Treasures IS a recurring engine — The Misty Mountains Cold makes
# one on each of four chapters. Modelled as recurring and NOT sacrificed at IV:
# the chapter payout is the mana question, and the 6/6 Dragon it converts into is
# a body the bodies series would need to know about. Slightly generous after turn
# four on that one card, and stated here rather than hidden.
_TRE_SAGA_RE     = re.compile(r"Enchantment — Saga|add a lore counter", re.IGNORECASE)
# One-shot, on resolution.
_TRE_ETB_RE      = re.compile(r"when (?:this creature|this artifact|[A-Z][\w' ,-]{2,30}) enters",
                              re.IGNORECASE)
# TWO KINDS OF MULTIPLIER, AND CONFLATING THEM IS WRONG IN BOTH DIRECTIONS.
# Xorn and Jolene ADD one Treasure to every Treasure event; Anointed Procession,
# Parallel Lives, Doubling Season and Mondrak DOUBLE whatever the event makes.
# They coincide only when the event makes exactly one, which is why an additive
# stand-in for doubling reads almost right and is not.
#
# These are PUBLIC because `assess._MULTIPLIER` is the other reader of the same
# concept and the two had diverged silently: this module matched one wording and
# assess matched five, so the goldfish priced 2 of the 8 multipliers ur-dragon's
# treasure branch DECLARES and counted the other 6 as drawn-and-inert. That is
# the `front_field` defect one subsystem over — two halves of one idea drifting
# because nothing made them share a definition. They live here rather than in
# config because this module owns the Treasure model; config owns the frozen,
# model-facing vocabulary and adding to it invalidates a trained net.
TREASURE_BONUS_RE = re.compile(r"instead create those tokens plus an additional Treasure",
                               re.IGNORECASE)
#: "it creates twice that many of those tokens instead" and Mondrak's inversion
#: of the same sentence. Deliberately keyed on TOKENS — Panharmonicon doubles
#: ETB TRIGGERS and Academy Manufactor converts Clue/Food events into Treasure
#: ones; both are real multipliers for a deck and neither is this one, so they
#: stay blind and get NAMED rather than folded in where they would read as right.
TOKEN_DOUBLER_RE = re.compile(
    r"creates twice that many of those tokens|twice that many of those tokens are created|(?:twice|three times) that many (?:of those )?(?:creature )?tokens are created",
    re.IGNORECASE)
#: Kept so the old private name still resolves for anything reading it.
_TRE_EXTRA_RE = TREASURE_BONUS_RE


def treasure_profile(card):
    """How this card makes Treasures, and whether a goldfish can see it.

    Returns `(per_event, trigger)` where trigger is one of `upkeep`,
    `landfall`, `cast` (recurring), `etb` (once), `opponent_draw_tax` (each
    opponent draw, unless they pay — Smothering Tithe), `opponent_second_draw`,
    or `unmodelled`.
    A card with no Treasure text returns `(0, None)`.
    """
    text = card.get("oracle_text") or ""
    if not _TREASURE_RE.search(text):
        return 0, None
    match = _TREASURE_N_RE.search(text)
    word = (match.group(1).lower() if match else "a")
    # "X Treasures" is opponent- or board-dependent every time it appears in
    # this corpus, so it is counted as one rather than guessed at.
    count = int(word) if word.isdigit() else _NUMBER_WORDS.get(word, 1) or 1
    saga = _TRE_SAGA_RE.search(card.get("type_line", "") or "") or _TRE_SAGA_RE.search(text)
    if saga:
        return count, "upkeep"
    if _TRE_OPP_DRAW_TAX_RE.search(text):
        return 1, "opponent_draw_tax"
    if _TRE_OPP_SECOND_RE.search(text):
        return 1, "opponent_second_draw"
    for trigger, pattern in (("upkeep", _TRE_UPKEEP_RE),
                             ("landfall", _TRE_LANDFALL_RE),
                             ("cast", _TRE_CAST_RE),
                             ("etb", _TRE_ETB_RE)):
        if pattern.search(text):
            return count, trigger
    return count, "unmodelled"


# ── Combat ────────────────────────────────────────────────────────────────
#
# OPT-IN, for exactly the reason `model_treasures` is: switching combat on
# changes `mean_bodies_by_turn` for every deck that makes non-creature tokens
# (all nine of them), and those figures are quoted in published prose on five
# decks and in one `engine.json` carrying a critic verdict. A deck opts in when
# it is next re-baselined deliberately.
#
# The discipline is the same as the Treasure model's: model only what can be
# read honestly, and NAME what cannot. What this buys is the class of card the
# resource model priced at exactly zero — attack triggers (Savage Ventmaw's
# {R}{R}{R}{G}{G}{G}, Old Gnawbone's Treasures, Smaug's ping), additional combat
# phases (Scourge of the Throne, Aggravated Assault), and therefore the
# combat-gated Treasure sources that `treasure_profile` returns `unmodelled` for.
# On ur-dragon that was nine of fourteen sources and both halves of the deck's
# only verified win line.

# OWN haste is a KEYWORD -- "Haste", "Flying, haste" -- and not a mention. This
# read `\bhaste\b` anywhere in the text until 2026-09-11, so a creature that
# GRANTS haste without having it (Regisaur Alpha, Ogre Battledriver) or whose
# riot reminder text merely names it (Spider-Punk) attacked the turn it landed.
# A conditional own haste ("has haste as long as", Markov Crusader) is now read
# as none, which is the honest floor. Sweep locked in
# tests/test_pilot_goldfish_combat.py.
_KEYWORD_NOT_GRANTED = (r"(?<!have )(?<!has )(?<!gain )(?<!gains )(?<!or )(?<!with )"
                        r"(?<!lose )(?<!loses )(?<!without )(?<!and )")
_HASTE_RE = re.compile(_KEYWORD_NOT_GRANTED + r"\bhaste\b", re.IGNORECASE)
# A LAND-MANA BONUS: "whenever you tap a land for mana, add one mana" (Mirari's
# Wake, Zendikar Resurgent, Vorinclex, Nikya) -- four corpus cards, read as
# nothing until 2026-09-11 on a big-mana Dinosaur deck whose whole plan is
# eight mana on turn five.
_LAND_MANA_BONUS_RE = re.compile(
    r"whenever you tap a land for mana(?: while you're the monarch)?, add (?:an additional )?"
    r"(one|two) (?:additional )?mana", re.I)
# REGAL BEHEMOTH (2026-12-15): "Whenever you tap a land for mana while you're the monarch, add an
# additional one mana" -- the one corpus card with the monarch clause. Read as always the monarch:
# the goldfish has no attacker to take it, so this is a ceiling like every unblocked figure.
# AN ATTACK TOKEN AS BIG AS YOUR BEST ATTACKER (Ghalta and Mavren): the one
# corpus card. `_TOKEN_PT_RE` cannot read "a tapped and attacking X/X".
#: MANA AT THE START OF THE FIRST MAIN PHASE (2026-12-15, Hulking Raptor: "At the beginning of
#: your first main phase, add {G}{G}"), read as a rock of that size from next turn -- the same
#: cadence as a mana creature, with no tap and so no summoning sickness to wait out. Corpus
#: sweep: five fixed-symbol cards; Smoky Lounge, Karolina Dean and Abstract Paintmage restrict
#: the mana ("Spend this mana only" / "can't be spent") and stay unread, Hulking Raptor and
#: Gloin the Mighty are read. Counters, charge counters and copies (Black Market, Altar of
#: Shadows, Elemental Resonance) are not this shape and stay unread.
_PHASE_MANA_RE = re.compile(
    r"at the beginning of your (?:first|precombat) main phase, add ((?:\{[WUBRGC]\})+)\."
    r"(?!\s*(?:Spend this mana only|This mana can't be spent))", re.I)


#: A LAND AURA THAT ADDS MANA (2026-12-15, the pilot: "fix the Wild Growth and Utopia Sprawl
#: blind spot"): "Whenever enchanted land/Forest is tapped for mana, its controller adds an
#: additional {G}" -- one more mana from a land already in play, read as a rock of that size and
#: colour from the next turn (an aura on an untapped land pays the same turn: a floor). Corpus
#: sweep, 15 cards: 13 read (Wild Growth, Utopia Sprawl, Fertile Ground, Overgrowth, Dawn's
#: Reflection, Market Festival, ...); Runaway Growth (intensity) and Elvish Guidance (per Elf)
#: are variable and stay unread. "Enchant Forest" is assumed to find a Forest (a ceiling on a
#: deck with none). The aura dies with its land: no land removal in the goldfish.
_LAND_AURA_MANA_RE = re.compile(
    r"enchanted (?:land|Forest|Plains|Mountain|Island|Swamp) is tapped for mana, its controller "
    r"adds? (?:an )?additional (?P<what>(?:\{[WUBRGC]\})+|one mana of (?:any|the chosen) color|"
    r"two mana in any combination of colors)\.", re.I)


def land_aura_mana(card):
    """(mana, colours) a land aura adds each turn, or (0, frozenset())."""
    if "Aura" not in (card.get("type_line") or ""):
        return 0, frozenset()
    m = _LAND_AURA_MANA_RE.search(card.get("oracle_text") or "")
    if not m:
        return 0, frozenset()
    what = m.group("what")
    syms = re.findall(r"\{([WUBRGC])\}", what)
    if syms:
        return len(syms), frozenset(c for c in syms if c != "C")
    return (2 if what.lower().startswith("two") else 1), frozenset("WUBRG")


def phase_mana(card):
    """Mana a card adds at the start of each first main phase, unrestricted, else 0."""
    m = _PHASE_MANA_RE.search(card.get("oracle_text") or "")
    return len(re.findall(r"\{[WUBRGC]\}", m.group(1))) if m else 0


#: SELVALA'S X (2026-12-15): "{G}, {T}: Add X mana ..., where X is the greatest power among
#: creatures you control". `net_produced_mana` credits a board-dependent X its conservative 1;
#: the turn reads the board instead (`goldfish_turn`), net of the {G}. Corpus sweep: Selvala,
#: Heart of the Wilds and The Legend of Kyoshi // Avatar Kyoshi (a Saga front; not a tap ability
#: of the permanent that matches, so `_TAP_ADD_RE` never credits it and the flag is inert there).
_X_GREATEST_POWER_MANA_RE = re.compile(
    r"\{T\}: Add X mana[^.]{0,60}where X is the greatest power among creatures you control",
    re.I)


def x_power_mana(card):
    """True for a tap ability that adds X, X the greatest power among our creatures."""
    return bool(_X_GREATEST_POWER_MANA_RE.search(card.get("oracle_text") or ""))


#: A CREATURE-ONLY RAINBOW LAND (2026-12-15): "Add one mana of any color. Spend this mana only to
#: cast a creature spell" (Ancient Ziggurat) -> "any"; "... a creature spell of the chosen type"
#: (Cavern of Souls, Secluded Courtyard, Unclaimed Territory) -> "chosen". `manabase.land_colors`
#: keeps them colourless, rightly, for everything else; the turn makes them wildcards for a
#: creature's pips. Corpus sweep: eleven cards say it; seven are not lands (Heirlooms, Pillar of
#: Origins, Beastcaller Savant, Humble Naturalist, Inga and Esika) and are not read here.
_CREATURE_WILD_RE = re.compile(
    r"add one mana of any color\. spend this mana only to cast a creature spell"
    r"(?P<chosen> of the chosen type)?", re.I)


#: A LEGENDARY-ONLY RAINBOW SOURCE (2026-12-15): "Add one mana of any color. Spend this mana only
#: to cast a legendary spell" (Delighted Halfling, Plaza of Heroes). Corpus sweep: those two.
_LEGENDARY_WILD_RE = re.compile(
    r"add one mana of any color\. spend this mana only to cast a legendary spell", re.I)


def legendary_wild(card):
    """True for a source whose rainbow mana pays only a legendary spell's pips."""
    return bool(_LEGENDARY_WILD_RE.search(card.get("oracle_text") or ""))


def creature_wild(card):
    """"any" | "chosen" for a creature-only rainbow LAND, else None."""
    if "Land" not in (card.get("type_line") or ""):
        return None
    m = _CREATURE_WILD_RE.search(card.get("oracle_text") or "")
    return None if not m else ("chosen" if m.group("chosen") else "any")


def _land_mana_bonus(text):
    """Extra mana per land tapped: 1 for "one", 2 for "two", else 0."""
    m = _LAND_MANA_BONUS_RE.search(text or "")
    if not m:
        return 0
    return 2 if m.group(1).lower() == "two" else 1


_ATTACK_TOKEN_SCALES_RE = re.compile(
    r"create an? (?:tapped and attacking )?X/X[^.]*?where X is the greatest power",
    re.I)
_FLYING_KW_RE = re.compile(_KEYWORD_NOT_GRANTED + r"\bflying\b", re.IGNORECASE)
# TEAM HASTE, the grant the pilot's log asked for by name ("granting ur dragon
# haste is nice"). Four shapes, one profile key `team_haste` whose value is
# WHO gets it: "all" (Fervor, Temur Ascendancy, Urabrask, Concordant
# Crossroads), "nontoken" (Rhythm of the Wild's riot, read as always choosing
# haste -- the pilot's choice, stated), "flying" (Dragon Tempest's enters
# trigger) or a creature TYPE (Karrthus: Dragon; Goblin Chieftain: Goblin;
# Regisaur Alpha: Dinosaur). Not read, and named in COMBAT_ASSUMPTIONS: a
# grant from the graveyard (Anger), an activated grant (Crashing Drawbridge),
# a grant conditional on the board ("as long as"), a lowercase class
# ("outlaws"), and the two lands whose mana carries haste (Hall of the Bandit
# Lord, Arena of Glory) -- the goldfish taps no particular land.
_TEAM_HASTE_RE = re.compile(
    # "artifact creatures", "multicolored creatures", "equipped creatures": a
    # class this board has no key for, so the grant is left unread and NAMED
    # in the sweep rather than widened to the team.
    r"(?:all creatures|(?:[Oo]ther )?(?<!artifact )(?<!multicolored )(?<!equipped )"
    r"(?<!legendary )(?<!face-down )(?<!tapped )(?<!attacking )(?<!enchanted )"
    r"creatures you control) have "
    r"(?:[a-z]+(?:, [a-z]+)* and )?haste\b", re.IGNORECASE)
_TYPED_HASTE_RE = re.compile(
    r"(?:^|[.)]\s|haste\s)(?:[Oo]ther )?(nontoken |flying )?([A-Z][a-z]+?)s? (?:creatures? )?you control "
    r"(?:get \+\d/\+\d and )?have (?:[a-z]+(?:, [a-z]+)* and )?haste\b")
_ENTERS_HASTE_RE = re.compile(
    r"whenever (?:a|another) (?:nontoken )?creature you control( with flying)? enters, "
    r"(?:that creature|it) (?:gets \+\d/\+\d and )?gains haste", re.IGNORECASE)
_RIOT_TEAM_RE = re.compile(r"(?:nontoken )?creatures you control have riot", re.IGNORECASE)
_GRANT_CONDITIONAL_RE = re.compile(r"as long as|\bif\b|during (?:your|each)", re.IGNORECASE)


def _sentence_around(text, pos):
    """The sentence holding `pos`; a newline ends one as a period does, since
    cards.json keeps oracle newlines and cards.csv flattens them to spaces."""
    start = max(text.rfind(". ", 0, pos), text.rfind("\n", 0, pos))
    start = 0 if start < 0 else start + 1
    end = min((i for i in (text.find(".", pos), text.find("\n", pos)) if i >= 0), default=-1)
    return text[start:] if end < 0 else text[start:end]


def _static_grant(text, m):
    """Unconditional and not the effect of an activation or a loyalty ability
    (Barbarian Class's level 3, Ellywick's emblem) -- what a permanent does by
    being in play."""
    return (not _GRANT_CONDITIONAL_RE.search(_sentence_around(text, m.start()))
            and not _inside_activation(text, m.start()))


def team_haste_grant(text):
    """Who a card gives haste to: None, "all", "nontoken", "flying" or a type."""
    # TYPED FIRST: "Other Dragon creatures you control have haste" contains
    # "creatures you control have haste", so the team pattern alone read
    # Karrthus as a grant to everything.
    m = _TYPED_HASTE_RE.search(text)
    if m and _static_grant(text, m):
        if m.group(1):
            return m.group(1).strip().lower()
        word = m.group(2)
        if word == "Flying":
            return "flying"
        if word == "Nontoken":
            return "nontoken"
        # `or ()` — the accessor returns None with no corpus BY DESIGN (see its
        # docstring), and `x in None` raises. Two of its four call sites guarded
        # and two did not, which is 99 of CI's 242 failures: every corpus-free
        # environment crashed here instead of falling back.
        if word in (_corpus_creature_types() or ()):
            return word
        if word not in ("Other", "Creature", "All"):
            return None       # "Legendary creatures you control": a class this model has no key for
    m = _TEAM_HASTE_RE.search(text)
    if m and _static_grant(text, m):
        return "all"
    if _RIOT_TEAM_RE.search(text):
        return "nontoken"
    m = _ENTERS_HASTE_RE.search(text)
    if m:
        return "flying" if m.group(1) else "all"
    return None
# "create a 1/1 red Dragon creature token", "create two 2/2 ... tokens"
_TOKEN_PT_RE = re.compile(r"create (\w+) ([\dX]+)/([\dX]+)([^.]*?)tokens?", re.IGNORECASE)
_ATTACK_DISCOVER_RE = re.compile(
    r"^[^.]*attacks?,(?: you may tap (\w+) untapped (?:artifacts and/or creatures|creatures|"
    r"artifacts) you control\. If you do,)? discover (\d+)\.", re.I)
_ATTACKS_RE = re.compile(
    r"whenever you attack\b|whenever (?:this creature|[A-Z][\w' ,-]{2,30}|one or more [\w ]+ you control) attacks"
    # SOKKA (2026-11-06): "Whenever Sokka and at least one other creature attack" -- `attack`,
    # plural verb, so the alternative above never saw it. Gated on company in the turn loop.
    r"|whenever (?:this creature|[A-Z][\w' ,-]{2,30}?) and at least (?P<company>one|two) other creatures? attack\b",
    re.IGNORECASE)
#: DRAW THAT MANY, ON ANY CREATURE'S HIT (2026-12-07, Starwinder, sharknado study 059):
#: "Whenever a creature you control deals combat damage to a player, you may draw that many
#: cards." The count is the combat damage dealt, so it is paid at the settlement that knows it,
#: not with the flat `attack_draw`. Corpus sweep 2026-12-07: 15 cards draw "that many" on a
#: combat hit; Starwinder is the only one keyed to ANY creature. The other 14 ("this creature",
#: "equipped creature") still read no draw -- a floor, named in the channel table.
#: A MODAL ENTRY THAT GIVES ITSELF HASTE (2026-12-15, Kogla and Yidaro, Ravenous Sailback): "When
#: this creature enters, choose one — • It gains [trample and ]haste until end of turn. • ...".
#: The goldfish has nothing to fight and nothing to destroy, so the haste mode is the one chosen.
#: Corpus sweep: those two.
_ENTRY_MODE_HASTE_RE = re.compile(
    r"enters, choose one —\s*• (?:It|This creature) gains (?P<trample>trample and )?haste "
    r"until end of turn", re.I)
#: Corpus sweep 2026-12-15: Quartzwood Crasher alone.
_TRAMPLE_DAMAGE_TOKEN_RE = re.compile(
    r"whenever one or more creatures you control with trample deal combat damage to a player, "
    r"create an X/X", re.I)
#: Corpus sweep 2026-12-15: six cards grant it unconditionally (Archetype of Aggression, Garruk's
#: Uprising, Legion of Clay, Ajani's Anguish, Gruul War Plow, Primal Rage).
_TEAM_TRAMPLE_RE = re.compile(r"(?:^|\. )Creatures you control have trample\b", re.M)
#: TRAMPLE GRANTED FOR A TURN (2026-12-17, Glarb's Q093): "creatures you control [get +X/+X and]
#: gain [vigilance and] trample" (Overrun, Craterhoof, Overwhelming Stampede, Triumph of the
#: Hordes, End-Raze Forerunners). On a cast or an entry: an attack trigger's grant (Pathbreaker
#: Ibex) is read where it attacks, and "target creature" grants are not this.
_TEAM_TRAMPLE_GRANT_RE = re.compile(
    r"creatures you control (?:get [+-][^.]{0,30}? and )?gain (?:\w+ and )?trample\b", re.I)


def grants_team_trample(text, type_line=""):
    """Does a cast or an entry grant every creature we control trample this turn? Only an
    instant or sorcery's own effect (not a modal "choose" spell, whose mode is not read) or a
    "When ... enters" entry: an activated ability, a loyalty ability or another trigger is not a
    cast, and an attack trigger (Pathbreaker Ibex) is read where it attacks instead."""
    text = (text or "").split(" // ")[0]      # the front face: what casting the card does
    tl = (type_line or "").split("//")[0]
    spell = "Instant" in tl or "Sorcery" in tl
    if spell and re.search(r"\bchoose\b", text, re.I):
        return False
    for m in _TEAM_TRAMPLE_GRANT_RE.finditer(text):
        start = max(text.rfind(". ", 0, m.start()), text.rfind("\n", 0, m.start())) + 1
        lead = text[start:m.start()].lower()
        # a condition (Centaur Chieftain's threshold) or a saga chapter (a back face's) is not
        # the cast's own effect
        if "as long as" in lead or re.search(r"\b(?:i|ii|iii|iv|v)\s*—", lead):
            continue
        if spell and not re.search(r"\bwhen|\bwhenever|\bat the beginning|:", lead):
            return True
        if not spell and re.search(r"\bwhen [^.:]*\benters\b", lead) and "attacks" not in lead:
            return True
    return False
_TEAM_COMBAT_DRAW_RE = re.compile(
    r"whenever a creature you control deals combat damage to a player, (?:you may )?"
    r"draw that many cards", re.I)
_COMBAT_DMG_RE = re.compile(
    # "TO AN OPPONENT" IS "TO A PLAYER" WITH NO BLOCKERS AND ONE SEAT (2026-11-06): Willie
    # Lumpkin. The goldfish only ever damages an opponent, so the two read the same here.
    r"whenever (?:this creature|[A-Z][\w' ,-]{2,30}) deals combat damage to (?:a player|an opponent)",
    re.IGNORECASE)
#: AN EQUIPMENT'S COMBAT TRIGGER WAITS FOR ITS EQUIP (2026-11-06). "Whenever equipped creature
#: deals combat damage" read as a free engine from the turn the artifact landed, with no
#: creature carrying it and the equip never paid. The turn loop pays the equip once.
_EQUIPPED_TRIGGER_RE = re.compile(r"whenever equipped creature (?:deals combat damage|attacks)", re.I)
#: "Equipped creature gets +2/+2" -- power only, the goldfish's currency. A "for each"
#: or "X" bonus is board-dependent and not read (the `\d` requires a printed number).
#: A bonus that LOWERS toughness (Skullclamp's +1/-1) is not one a pilot hangs on a commander:
#: Skullclamp is played for its death draw. Plus-plus only.
_EQUIP_GETS_RE = re.compile(r"equipped creature gets \+(\d+)/\+\d+(?! for each)", re.I)
#: Sentence-anchored: a grant behind "As long as ..." is a condition this reader cannot check
#: (Gavel of the Righteous needs four counters), so it is not read as a standing grant.
_EQUIP_DOUBLE_STRIKE_RE = re.compile(
    r"equipped creature (?:gets [^.]*? and )?has [^.]*?\bdouble strike\b", re.I)


def _standing_equip_double_strike(text):
    """A double-strike grant with no "as long as" ahead of it in its own sentence."""
    for m in _EQUIP_DOUBLE_STRIKE_RE.finditer(text):
        start = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start())) + 1
        end = text.find(".", m.end())
        sentence = text[start:end if end >= 0 else len(text)]
        # The condition may sit before the grant (Gavel) or after it (Brass Knuckles).
        if not re.search(r"\bas long as\b", sentence, re.I):
            return True
    return False
#: Embercleave: "When Embercleave enters, attach it to target creature you control."
_ATTACH_ON_ENTER_RE = re.compile(
    r"when (?:this equipment|[A-Z][\w' ,-]{2,30}) enters, attach it to target creature you control",
    re.I)
#: Mask of Memory: "you may draw two cards. If you do, discard a card."
_ATTACK_DRAW_THEN_DISCARD_RE = re.compile(
    r"draw (?:\w+) cards?\.? (?:if you do, |then )?discard (a|one|two) cards?", re.I)
# POISON. Infect makes every point of damage a source deals to a player a poison
# counter instead (CR 702.90b) — combat or not — and ten counters lose the game
# (704.5c). Toxic N adds N counters when the creature deals COMBAT damage, on top
# of the damage. The keyword sits at the start of a line, alone or after a
# comma-separated keyword list ("Flying\nInfect (…)", "Deathtouch\nToxic 1");
# a GRANT ("has infect", "gains infect until end of turn") is lower-case mid-
# sentence and is deliberately not matched here — it is priced at nothing and
# named in the commit that added this, the way Vector Asp and Grafted
# Exoskeleton read. Corpus sweep 2026-09-10: 32 infect creatures, 32 toxic
# cards, 9 grants, and the counts are locked by a test.
# The keyword is CAPITALISED when it heads a line and lower-case after a comma
# in a keyword list; a grant is lower-case after "has" / "gains" / "have". The
# anchor accepts a space as well as a newline because `cards.csv` flattens
# oracle newlines to spaces while `cards.json` keeps them, and the first
# version of this pattern, anchored on the newline alone, missed Phyrexian
# Crusader and Skithiryx in the corpus while reading them in a deck.
_INFECT_KW_RE = re.compile(r"(?:(?:^|\n| )Infect\b|, infect\b)(?! until)")
_TOXIC_KW_RE = re.compile(r"(?:(?:^|\n| )Toxic|, toxic) (\d+)\b")
# A PING PER ATTACKER, dealt BY THE ATTACKER: "Whenever a creature you control
# attacks, that creature deals 1 damage to each opponent" (Ingris Stingerquill,
# Reality Fracture). Because the creature is the source, an infect attacker's
# ping is a poison counter to every opponent, before blocks. Zero cards in the
# 2026-08 corpus carry this shape; the first is a commander whose set is not
# yet released, so this is parsed from the deck's own cards.json rather than
# declared, and the sweep test asserts the corpus count so the day a second
# one prints it is read on purpose.
_ATTACK_PING_EACH_RE = re.compile(
    r"whenever a creature you control attacks, (?:that creature|it) deals (\d+) damage to each opponent",
    re.IGNORECASE)
_EXTRA_COMBAT_RE = re.compile(r"additional combat phase", re.IGNORECASE)
_ATTACK_DRAIN_TYPED_RE = re.compile(
    r"whenever an? ([A-Z]\w+) you control attacks, each opponent loses (\d+) life"
    r"(?: and you gain (\d+) life)?", re.I)
#: "Whenever you attack, you may discard a card. When you do, put a +1/+1 counter on target
#: attacking creature" (2026-11-25, Inti, Seneschal of the Sun): a discard on every swing, paid
#: with a counter on one attacker.
_ATTACK_COPIES_PER_DISCARD_RE = re.compile(
    r"whenever [^.]{1,40} attacks, for each card you've discarded this turn, create a token "
    r"that's a copy of", re.I)
_ATTACK_DISCARD_COUNTER_RE = re.compile(
    r"whenever you attack, you may discard a card\. when you do, put (a|an|one|two|\d+) "
    r"\+1/\+1 counters? on target attacking creature", re.I)
#: "Whenever you discard one or more cards, exile the top card of your library. You may play
#: that card until your next end step." (2026-11-25, Inti)
_DISCARD_IMPULSE_RE = re.compile(
    r"whenever you discard one or more cards, exile the top card of your library\. you may play "
    r"that card (?:until your next end step|this turn)", re.I)
_ATTACK_COUNTERS_TYPED_RE = re.compile(
    # A qualifier after "you control" ("that's a token or a Rabbit", Finneas) narrows the team:
    # not read rather than over-read.
    r"put (a|an|one|two|three|\d+) \+1/\+1 counters? on each (?:other )?([A-Z]\w+) you control"
    r"(?! that| with| who)",
    re.I)
# An ACTIVATED extra combat (Aggravated Assault's {3}{R}{R}), as opposed to a
# triggered one (Scourge of the Throne). The cost decides whether it is a free
# repeat button or one you have to buy every turn.
# Sentence-crossing on PURPOSE. Aggravated Assault reads "{3}{R}{R}: Untap all
# creatures you control. After this main phase, there is an additional combat
# phase" — a `[^.]` bound stops at that period, the cost never binds, and the
# deck's only verified win line silently becomes unmodelled. Caught by test.
_ACTIVATED_COMBAT_RE = re.compile(
    r"((?:\{[WUBRGC0-9]\})+)\s*:.{0,160}?additional combat phase",
    re.IGNORECASE | re.DOTALL)
_DMG_EQUAL_TREASURE_RE = re.compile(
    r"deals damage equal to the number of Treasures", re.IGNORECASE)


# "{T}:", "{3}{R}:", "{1}, Sacrifice a creature:" — a cost that opens an
# activated ability. Bounded so a mana symbol inside an effect ("add {R}") is
# not read as one.
# A planeswalker's loyalty ability ("+1:", "−3:", "0:") is an activation too —
# Huatli, Poet of Unity's Dinosaur was the fleet's one instance.
# GRANTED loyalty abilities print in brackets inside quotes — `has "[−8]: Create
# an 8/8 …"` — so the cost may open on a quote or bracket and close on a bracket.
# Reality Fracture prints that form on ~34 cards; before 2026-10-02 it credited
# Kiora of Salt and Sand, Way of the Wildspeaker, Way of the Healer and Elspeth's
# Talent with free bodies, and those four were the whole corpus sweep's delta.
# Way of the Deathbringer still reads 1: its token follows a period inside the
# granted ability, and `_inside_activation` bounds on the sentence.
# A COST NEED NOT BE MANA (2026-10-11). "Remove eight foreshadow counters from
# this enchantment: Create an 8/8 blue Kraken" opens on a verb, not a symbol, so
# Ominous Seas was credited its Kraken the turn the two-mana enchantment was
# cast \u2014 a free 8/8 on sharknado that read as +1.2 damage@T10 it never earned.
# The third alternative is a non-mana cost verb opening the ability.
_ACTIVATION_COST_RE = re.compile(
    r"(?:\{[^}]+\}[^:.\n]{0,60}|(?:^|[\s\"\u201c])\[?[+\-\u2212]?\d+\]?"
    r"|(?:^|[\s\"\u201c])(?:Remove|Sacrifice|Discard|Exile|Tap|Untap|Pay|Return"
    r"|Put|Mill|Reveal|Collect|Forage)\b[^:.\n]{0,100}):")


def _inside_activation(text, pos):
    """Is `pos` inside the effect of an activated ability?

    The ability is the stretch from the last sentence end (or line start)
    before `pos`; if it opens with a cost, the effect is bought, not triggered.
    Works on `cards.json` (real newlines) and on `cards.csv` (flattened to
    spaces) alike, because it bounds on the period rather than the line.
    """
    start = max(text.rfind(".", 0, pos), text.rfind("\n", 0, pos)) + 1
    return bool(_ACTIVATION_COST_RE.search(text[start:pos]))


def _mana_pips(cost_string):
    """How much generic-equivalent mana a '{3}{R}{R}' style string costs."""
    total = 0
    for sym in re.findall(r"\{([WUBRGC0-9])\}", cost_string or ""):
        total += int(sym) if sym.isdigit() else 1
    return total


def _stat(value):
    """Power/toughness as an int; '*' and None become 0 (conservative)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


#: AN X/X TOKEN WHOSE X THE CHANNEL SIZES (2026-11-04): Shark Typhoon's sentence on a cast and
#: its cycling read as two 0/0 tokens the card made on arrival. Sweep: 44 corpus cards make an
#: X/X token outside an activation. These trigger-sized three are read by `engine_profile`; the
#: other 41 stay a 0-power body, a floor on what they make, and are named in the channel table.
_TRIGGER_X_TOKEN_RE = re.compile(
    r"(?:that spell's mana value|when you cycle this card)", re.I)


def _is_trigger_x_token(text, pos):
    """Is the token created at `pos` an X/X sized by a trigger the channel reads?"""
    if not re.match(r"create \w+ X/X", text[pos:pos + 16], re.I):
        return False
    stop = text.find(".", pos)
    start = text.rfind(".", 0, pos) + 1
    return bool(_TRIGGER_X_TOKEN_RE.search(text[start:stop if stop != -1 else len(text)]))


def creature_body_count(card):
    """Bodies counting CREATURES only — a Treasure token is not a blocker.

    This is `body_count` with the non-creature tokens removed. It is reached
    only under `model_combat` so that a deck which has not opted in keeps the
    number it published.
    """
    text = card.get("oracle_text", "") or ""
    bodies = 1 if "Creature" in card.get("type_line", "") else 0
    for match in _TOKEN_RE.finditer(text):
        clause = text[match.start():match.end() + 60].lower()
        if any(k in clause for k in _NONCREATURE_TOKENS) or _is_trigger_x_token(text, match.start()):
            continue
        word = match.group(1).lower()
        bodies += int(word) if word.isdigit() else _NUMBER_WORDS.get(word, 1)
    return bodies


#: THE ENTERS-THE-BATTLEFIELD PAYOFF, which this model had no channel for at
#: all. ETB was read for Treasure and nothing else (`_TRE_ETB_RE`), so a deck
#: whose stated win condition is "ETB and attack-trigger burn" had the ETB half
#: measured at ZERO: Terror of the Peaks and Scourge of Valkas read as vanilla
#: bodies and Dragon Tempest read as nothing whatever.
#:
#: The trigger, then four payloads read from a window after it — the same shape
#: `_ATTACKS_RE` and its window already use, so there is one idiom here and not
#: two.
#: The `(?!lands?\b)` is what the corpus sweep bought. Without it the lazy noun
#: run swallowed "land ", so every LANDFALL payoff — Omnath, Rampaging Baloths,
#: Titania, Zektar Shrine Expedition — read as a creature-entering payoff and
#: would have fired on each creature cast. A landfall trigger is a different
#: event and this channel must not claim it.
#: THE LOOKAHEAD BLOCKS THE WORD "land" AND ALSO EVERY LAND TYPE, and the
#: second half arrived 2026-08-28 with its own sweep. `(?!lands?\b)` was written
#: for "whenever a land you control enters" and let "whenever a MOUNTAIN you
#: control enters" straight through, so a landfall trigger named by basic type
#: read as a creature-arrival payoff. Fourteen corpus cards, and two of them
#: were actively scoring: Dread Presence billed 2 damage per CREATURE arrival
#: off a Swamp trigger, and Koth, Fire of Resistance — a PLANESWALKER — billed 4
#: off an emblem's Mountain trigger. Both surfaced in a candidate search for
#: this channel, which is how they were found.
#:
#: The sweep only NARROWS: 438 matches to 424, nothing newly matched, and all
#: fourteen read one by one as genuine landfall.
_ETB_TRIGGER_RE = re.compile(
    r"whenever (?:this creature or )?(?:another|a|one or more)\s+"
    r"(?:nontoken\s+)?(?!lands?\b|mountains?\b|swamps?\b|plains\b|islands?\b"
    r"|forests?\b|gates?\b|caves?\b|deserts?\b|towns?\b|spheres?\b)"
    r"[\w ]{0,24}?you control enters",
    re.IGNORECASE)
# THE SUBJECT OF AN ENTRY TRIGGER. `_ETB_TRIGGER_RE` throws the noun away, so
# Dragon Tempest ("whenever a Dragon you control enters") fired on a Bird of
# Paradise and Lathliss made a token for a mana dork. 28 of 72 entry engines
# in the corpus name a type (sweep 2026-09-11). The gate is read here and
# checked at the one door; TOKENS carry no type line in this model and pass
# the gate, which keeps Lathliss's Dragons firing Tempest (stated).
_ETB_SUBJECT_RE = re.compile(
    r"whenever (?:this creature or )?(?:another|a|an|one or more)\s+(?:nontoken\s+)?"
    r"([A-Z][a-z]+)\s+(?:creature\s+)?(?:you control\s+)?enters", re.IGNORECASE)
# MOLTEN ECHOES: a copy of every nontoken creature of the CHOSEN type entering.
_ETB_CHOSEN_TYPE_COPY_RE = re.compile(
    r"whenever a nontoken creature you control of the chosen type enters, "
    r"create a token that's a copy", re.IGNORECASE)
# CHANDRA'S IGNITION: a creature you control deals its power to each opponent.
_SPELL_DAMAGE_POWER_RE = re.compile(
    r"target creature you control deals damage equal to its power to each "
    r"(?:other creature and each )?opponent", re.IGNORECASE)
# SARKHAN'S UNSEALING: damage on casting a creature of at least this power.
_CAST_DAMAGE_POWER_RE = re.compile(
    r"whenever you cast a creature spell with power (\d)(?:, \d)*,? or \d, "
    r"[^.]*?deals (\d+) damage", re.IGNORECASE)
# UP THE BEANSTALK: draw on casting a spell of at least this mana value.
_CAST_DRAW_MV_RE = re.compile(
    r"whenever you cast a spell with mana value (\d) or greater, (?:you may )?draw a card",
    re.IGNORECASE)
# LIFECRAFTER'S BESTIARY: draw on a creature cast, for one mana.
_CAST_DRAW_PAY_RE = re.compile(
    r"whenever you cast a creature spell, you may pay \{[WUBRG]\}\. if you do, draw a card",
    re.IGNORECASE)
# SAVAGE ORDER, NATURAL ORDER: a creature searched straight onto the battlefield.
_TUTOR_TO_BATTLEFIELD_RE = re.compile(
    r"search your library for an? (?:([A-Z][a-z]+) )?creature card, put it onto the battlefield",
    re.IGNORECASE)
#: Terror of the Peaks — damage equal to the ENTERING creature's power.
_ETB_DMG_POWER_RE = re.compile(
    r"damage equal to (?:that creature'?s?|its) power", re.IGNORECASE)
#: A FIXED AMOUNT PER ARRIVAL — Impact Tremors, Purphoros, Warleader's Call.
#: All three read as nothing until this existed, and the tell was four
#: candidates returning byte-identical 55.44 alongside a control card the model
#: openly does not read.
#:
#: "each opponent" IS COUNTED ONCE. This model has one opponent at 40 life, so a
#: card that hits each of three seats is understated threefold here — the same
#: direction every other choice in this file takes, and stated rather than
#: silently corrected.
_ETB_DMG_FIXED_RE = re.compile(
    r"deals (\d+) damage to (?:each opponent|any target|that player)",
    re.IGNORECASE)
#: Scourge of Valkas and Dragon Tempest — X damage where X counts a board.
_ETB_DMG_COUNT_RE = re.compile(
    r"deals? X damage[^.\n]{0,60}?where X is the number of", re.IGNORECASE)
#: "another NONTOKEN Dragon you control enters" — Lathliss and Miirym both say
#: it, and it is what stops the board exploding: their own token copies do not
#: re-trigger them. Without this the first cut produced 67,000 damage by turn
#: six, because a copy made a copy made a copy. The rules already had the
#: brake; the model just had to read it.
_ETB_NONTOKEN_RE = re.compile(r"another nontoken", re.IGNORECASE)
#: "EACH OPPONENT LOSES N LIFE" IS THE SAME QUANTITY AS DAMAGE HERE, and until
#: this existed it read as ZERO. The gate was the literal word "damage": Impact
#: Tremors ("deals 1 damage to each opponent") was priced and Corpse Knight
#: ("each opponent loses 1 life") — the same event, the same 1, the same
#: per-arrival cadence — was worth nothing. Measured on edgar-vampires, where
#: the pilot's stated engine is exactly this: `combat_profile` read four of the
#: deck's payoffs and returned NOTHING READ for six, so `damage_8` scored the
#: combat plan the pilot wants to CUT and was blind to the drain plan they want
#: to DEEPEN. A branch aimed at that axis would have been graded on the wrong
#: half of the deck.
#:
#: The two are NOT the same in the rules — lifelink, damage prevention and
#: "whenever an opponent loses life" all tell them apart — and this model has
#: none of those. It has one opponent at 40 life and asks how fast it reaches 0.
#: The field is kept separate from `etb_damage_fixed` rather than folded into it
#: so that a later model which does care can tell the channels apart.
_ETB_LIFE_LOSS_RE = re.compile(
    r"each opponent loses (\d+) life", re.IGNORECASE)
#: A Saga chapter that drains only "this turn" is not a per-arrival engine.
#: One card in the sweep (Thunder of Unity) and it would have been over-read.
_ETB_THIS_TURN_RE = re.compile(r"\bthis turn\b", re.IGNORECASE)
#: WHERE THE CLAUSE THE TRIGGER INTRODUCES ENDS. The life-loss payload is read
#: from HERE and not from the 220-char window the damage payloads use, and the
#: corpus sweep is the whole argument for the asymmetry — the uniform fix is
#: worse in one direction or the other whichever one you pick:
#:
#:   life loss, 220-char window -> 12 matched, 2 of them WRONG. Elas il-Kor
#:     ("...enters, you gain 1 life. Whenever another creature you control DIES,
#:     each opponent loses 1 life") would have drained on every arrival, and
#:     Underworld Coinsmith's is an ACTIVATED ability behind {W}{B} and 1 life.
#:   life loss, clause-scoped -> 10 matched, and all ten read correctly card by
#:     card. Minus Thunder of Unity above: 9.
#:   damage, clause-scoped -> would LOSE 3 of 16 that are correct today.
#:     Crossbones ("...enters, put a +1/+1 counter on Crossbones. He deals 2
#:     damage to each opponent.") puts the payload in a SECOND SENTENCE, which
#:     is the shockland lesson exactly: the idiom spans the boundary.
#:
#: So the scope belongs to the payload, not to the module. This is the same
#: finding `manabase.enters_tapped_unconditionally` recorded when sentence
#: scoping flagged all ten shocklands.
_ETB_CLAUSE_END_RE = re.compile(
    r"(?:\.\s|\bwhenever\b|\bat the beginning\b|\bwhen )", re.IGNORECASE)
_ETB_CLAUSE_HEAD_RE = re.compile(r"enters[^,]{0,40},", re.IGNORECASE)
#: MIRKWOOD BATS, and in the whole 34,900-card corpus it is the only one. The
#: trigger is token CREATION rather than a permanent entering, so
#: `_ETB_TRIGGER_RE` never saw it — and it is a named member of edgar-vampires'
#: kill leg, priced by checker-passed stack 011. A channel for one card is worth
#: it when the card is load-bearing and the alternative is scoring it zero; the
#: count is stated here so nobody has to guess how wide it is.
#:
#: Bats says "create OR SACRIFICE a token" and this model has no sacrifice, so
#: only the creation half is read — an understatement, the same direction every
#: other choice in this file takes. It also fires on NONCREATURE tokens (a Blood
#: token counts) and the model only makes creature tokens, which understates it
#: again.
_TOKEN_CREATED_TRIGGER_RE = re.compile(
    r"whenever you create (?:or sacrifice )?(?:one or more |a |an |another )?"
    r"[\w ]{0,20}?tokens?", re.IGNORECASE)
_TOKEN_CLAUSE_HEAD_RE = re.compile(r"tokens?[^,]{0,40},", re.IGNORECASE)


def _etb_clause(text, start, head=_ETB_CLAUSE_HEAD_RE):
    """The clause one trigger introduces, from `start` to the next trigger.

    Skips past the trigger's own subject (up to the comma that ends it) so that
    a boundary word inside the CONDITION — "whenever another creature you
    control enters" — does not end the clause before the effect begins.
    """
    rest = text[start:]
    m = head.search(rest)
    end = _ETB_CLAUSE_END_RE.search(rest, m.end() if m else 0)
    return rest[:end.start()] if end else rest
#: A COPY EFFECT USUALLY CHARGES FOR ITSELF, and the first cut charged nothing.
#: Flameshadow Conjuring and Minion Reflector both say "you MAY PAY {R}" / "{2}"
#: per trigger; firing them free reported 130.91 damage at turn ten against a
#: 56.43 baseline, which is a plausible number and wrong twice over.
_ETB_OPTIONAL_COST_RE = re.compile(
    r"you may pay ((?:\{[WUBRGC0-9]\})+)", re.IGNORECASE)
#: AND A COPY IS LEGENDARY UNLESS THE CARD SAYS OTHERWISE. Miirym says "except
#: the token isn't legendary" and is played for exactly that; Flameshadow does
#: not, so a copy of any of the 12 legendary creatures in this deck dies to the
#: legend rule before it does anything. Modelling the copy without the rule
#: hands a five-colour legendary deck a doubled board it never gets.
_ETB_COPY_NONLEGENDARY_RE = re.compile(
    r"(?:except )?(?:the token |it )?(?:isn't|is not) legendary", re.IGNORECASE)
#: Miirym — a token that is a COPY of the creature that entered.
_ETB_COPY_RE = re.compile(r"token that'?s? a copy of", re.IGNORECASE)

#: A board that makes tokens that make damage that makes tokens terminates, but
#: only because this says so. Miirym's copy is itself a Dragon entering, which
#: fires Scourge and Tempest again — that is the deck working, not a bug, so the
#: guard has to be a stated depth rather than a silent one. Same shape as the
#: `phases > 20` runaway guard on extra combats.
ETB_CHAIN_LIMIT = 12

#: THE FREE-CAST CHAIN GUARD (Discover / Cascade hits cast without paying,
#: 2026-10-11). A free-cast discover spell discovers again, and each Zada copy
#: of it does too; nothing in the rules ends that chain short of the library.
#: Cascade ends on its own (mana value strictly falls), so this binds discover
#: only in practice. Eight nested free casts is past any line a real deck plays;
#: the hit it refuses takes the not-cast path, and refusals are reported.
FREE_CAST_DEPTH_LIMIT = 8

#: DAMAGE MULTIPLICATION, WHICH THIS MODEL COULD NOT SEE AT ALL. Three different
#: rules produce one measured effect, and every one of them was landing in
#: `combat_effects_not_modelled`:
#:
#:   Twinflame Tyrant  "If a source you control would deal damage to an opponent
#:                     … it deals double that damage instead" — a replacement
#:                     effect on EVERYTHING you deal.
#:   Atarka            "Whenever a Dragon you control attacks, it gains double
#:                     strike" — the team swings twice.
#:   Thrakkus          "double the power of each Dragon you control" — the team
#:                     hits twice as hard.
#:
#: They STACK MULTIPLICATIVELY by the real rules: double the power, swing twice,
#: then double the damage dealt is eight times, not four. So the model multiplies
#: rather than adds.
#:
#: THE APPROXIMATION, SAID OUT LOUD: a grant worded "each Dragon you control"
#: is treated as applying to the whole team. That is exact in a deck whose
#: attackers are Dragons and generous in one where they are not — so it is
#: recorded in `model_assumptions` rather than hidden, and a deck without the
#: flag is byte-identical.
#: `(?:\w+ )?` is Solphim, Mayhem Dominus: "would deal NONCOMBAT damage to an
#: opponent". One adjective was the whole difference between a doubler the model
#: prices and one it reads as a vanilla body.
_DAMAGE_DOUBLER_RE = re.compile(
    r"would deal (?:\w+ )?damage to[^.\n]{0,80}?(?:opponent|player|permanent)"
    r"[^.\n]{0,80}?deals? (?:double|triple) that damage", re.IGNORECASE)
_TEAM_DOUBLE_STRIKE_RE = re.compile(
    r"(?:creatures?|dragons?)[^.\n]{0,60}?you control[^.\n]{0,60}?"
    r"(?:gains?|have|has) double strike", re.IGNORECASE)
_TEAM_POWER_DOUBLE_RE = re.compile(
    r"double the power of each[^.\n]{0,40}?you control", re.IGNORECASE)
#: The keyword on the card itself — its own damage counts twice, and nobody
#: else's. A different scope from the three above and kept separate for it.
#: THE KEYWORD, NOT THE WORDS (2026-11-04). "target creature gains double strike" matched,
#: so Shu Yun, the Silent Tempest swung for free double every turn on a trigger that costs
#: {R/W}{R/W}. `_KEYWORD_NOT_GRANTED` is the rule haste and flying already learned.
_SELF_DOUBLE_STRIKE_RE = re.compile(
    _KEYWORD_NOT_GRANTED + r"(?:^|(?<=[\s,;(]))double strike(?! counter)", re.IGNORECASE)


#: WHAT MAKES A CARD AN ETB ENGINE. Listed twice in the loop before this
#: existed — once for a cast creature, once for a cast noncreature — so adding a
#: payoff channel meant remembering both, and the two new drain channels are
#: exactly the change that would have been made in one place and not the other.
_ETB_ENGINE_FIELDS = ("etb_damage_self_power", "etb_damage_count",
                      "etb_damage_fixed", "etb_life_loss_fixed",
                      "token_created_life_loss", "etb_token_bodies", "etb_copy")


def is_etb_engine(combat):
    """Does this card fire on something arriving? One predicate, one home."""
    return any(combat[f] for f in _ETB_ENGINE_FIELDS)


# ── drain: the pillar the model could not see ───────────────────────────────
#
# THREE CARDS IN zur-enchantress CONVERT LIFE GAINED INTO DAMAGE DEALT, and
# until 2026-09-04 this model scored every one of them as its body and nothing
# else. Vito, Thorn of the Dusk Rose read as `power 1`. Sanctum of Stone Fangs
# fed NO channel at all. There was no drain metric anywhere in a metrics
# document — the only occurrence of the word was the LABEL of an assembly
# target, which measures whether the cards were DRAWN.
#
# The consequence was worse than a missing figure. `kill_by_turn_rate` was
# combat-only, so any change trading a body for a drain effect could ONLY ever
# measure as a loss, and the model kept reporting that the deck's declared third
# pillar was worthless.
#
# ONE TRACKED OPPONENT. `opponent_life` is a single pool, so "target opponent
# loses that much" credits the full amount and "each opponent loses N" credits N
# — the other seats' losses are real but do not help kill the one being tracked.
# That is a single-opponent clock, deliberately, and it is the same convention
# the combat half already uses.

#: Written-out quantities, as elsewhere in this module.
_LIFE_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
               "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}

#: "whenever you gain life, ..." — the payoff half. The corpus sweep on
#: 2026-09-04 found exactly THREE distinct clause shapes across 12 cards, which
#: is why this is a narrow pattern rather than a general one:
#:     6 cards  whenever you gain life, each opponent loses 1 life.
#:     5 cards  whenever you gain life, target opponent loses that much life.
#:     1 card   whenever you gain life this turn, each opponent loses that much life.
_DRAIN_EQUAL_RE = re.compile(
    r"whenever you gain life[^.]*?, (?:target|each) opponent loses that much life", re.I)
_DRAIN_FIXED_RE = re.compile(
    r"whenever you gain life[^.]*?, each opponent loses (\w+) life", re.I)
#: COUNTERS ON A GAIN EVENT (2026-10-11). Archangel of Thune: "Whenever you gain
#: life, put a +1/+1 counter on each creature you control." Shabraz gains a life
#: on every draw, so on sharknado each card drawn grows the whole board. Per
#: EVENT, like `payoff_fixed`. The self-only shape (Ajani's Pridemate, Exemplar
#: of Light) puts it on the card itself. NAMED, not read: Nykthos Paragon's
#: "that many … once each turn" and Dawn of Hope's paid draw.
_GAIN_TEAM_COUNTER_RE = re.compile(
    r"whenever you gain life[^.]*?, put an? \+1/\+1 counter on each creature you control",
    re.I)
#: The self shape names its own card ("on this creature", "on it", "on Tigra");
#: the target is captured and checked against the card's NAME, because a
#: case-insensitive name pattern matched "each Angel you control" (Lyra) and
#: "target creature" (Spider-Man) in the first sweep. Type-scoped team counters
#: (Lyra's Angels, Minwu's Clerics, Citizen V's Villains) and one-target shapes
#: are named by the sweep and left unread.
_ATTACK_PUMP_OWN_COUNTERS_RE = re.compile(
    r"whenever [^.]{1,40} attacks, other attacking creatures you control get \+X/\+0 until end of "
    r"turn, where X is the number of counters on", re.I)
_GAIN_SELF_COUNTER_RE = re.compile(
    r"whenever you gain life[^.]*?, put an? \+1/\+1 counter on ([^.]+?)\.", re.I)

#: Constellation and its plain-language twin. In a deck of forty enchantments
#: with a commander that puts one onto the battlefield on every attack, this is
#: the largest single drain source in the list and it was entirely unread.
#: TWO IDIOMS FOR THE SAME EVENT. Theros wrote "Constellation — Whenever this
#: creature or another enchantment you control enters"; Duskmourn writes
#: "Eerie — Whenever an enchantment you control enters and whenever you fully
#: unlock a Room". They are the same trigger and the first pattern read only the
#: older one, so Balemurk Leech — chosen precisely because it is a second Grim
#: Guardian at mana value 2 — scored as a 2-power body and drained nothing.
#:
#: Corpus sweep 2026-09-04: 23 cards use the Theros wording and 37 the plain
#: one, with 2 and 1 of them draining respectively. The clause between the
#: trigger and the effect is skipped with `[^.]*?` because the Room half sits
#: there, and it is bounded to the SENTENCE so a later unrelated clause cannot
#: be captured.
_ENCHANTMENT_ENTERS = (
    r"whenever (?:this (?:creature|enchantment) or another enchantment you control"
    r"|an(?:other)? enchantment(?: you control)?) enters[^.]*?, ")
_CONSTELLATION_DRAIN_RE = re.compile(
    _ENCHANTMENT_ENTERS + r"each opponent loses (\w+) life", re.I)
_CONSTELLATION_GAIN_RE = re.compile(
    _ENCHANTMENT_ENTERS + r"you gain (\w+) life", re.I)
#: A PERMANENT ANTHEM ON THE WHOLE TEAM. "Put X +1/+1 counters on each
#: creature you control, where X is the number of Shrines you control" — with
#: six Shrines out that is +6/+6 on every body, and the model scored Southern
#: Air Temple at ZERO, which made the entire Shrine package measure worse than
#: it is. Its second half puts one more counter on everything each time another
#: Shrine lands, so it COMPOUNDS with the count it reads.
#:
#: Corpus sweep 2026-09-05: 126 cards put +1/+1 counters on each creature you
#: control — 107 of them one at a time, 5 of them an X. Counters are permanent,
#: so this is modelled as a standing bonus to every creature rather than a
#: one-shot pump; a "until end of turn" effect is a DIFFERENT card and is not
#: matched here.
#: MASS ANIMATION — the free, static, board-wide version of the commander's
#: {1}{W}. Unread, it fed NO channel at all, so it was also never cast: the
#: sixth instance of that class.
#:
#: Parsed rather than declared because, unlike the commander's ability, this is
#: a card that may or may not be in any given 99 and the deck should not have to
#: announce it.
#:
#: CORPUS SWEEP 2026-09-09, and it corrected this comment. It used to read "ONE
#: CARD in the corpus — Starfield of Nyx". There are TWO, and the second is the
#: unconditional one:
#:
#:   Starfield of Nyx  "As long as you control five or more enchantments, each
#:                      other non-Aura enchantment YOU CONTROL is a creature…"
#:   Opalescence       "Each other non-Aura enchantment is a creature…"
#:
#: The broad pattern `enchantment…is a creature | enchantments…are creatures`
#: returns exactly those two across 34,890 cards. Bello, Bard of the Brambles
#: is deliberately NOT matched: it makes a flat 4/4 rather than a body whose
#: power is its mana value, which is a different effect and would need its own
#: field, and it is Gruul so no WUB list can run it.
#:
#: OPALESCENCE HAS NO CONDITION, so it is stored as threshold 1 rather than 0 —
#: `0` is the sentinel for "this card does not mass-animate" and the consumer
#: gates on `ench >= threshold`, which is always true once Opalescence itself is
#: on the battlefield. It is the strictly stronger card in a deck that runs 44
#: enchantments and was worth exactly nothing to this model.
#:
#: The one difference the model cannot see: Opalescence animates EVERY other
#: non-Aura enchantment, including opponents', where Starfield is "you control"
#: only. A goldfish has no opponents, so the two collapse here. At a real table
#: they do not, and Opalescence hands the pod bodies too.
_MASS_ANIMATE_RE = re.compile(
    r"as long as you control (\w+) or more enchantments, each other non-Aura "
    r"enchantment you control is a creature", re.I)
#: The unconditional form. Kept as its own pattern rather than folded into the
#: one above with an optional group, because the two differ in WHAT they animate
#: and a later model that cares will need to tell them apart.
_MASS_ANIMATE_ALWAYS_RE = re.compile(
    r"each other non-Aura enchantment is a creature", re.I)

_TEAM_COUNTER_ETB_RE = re.compile(
    r"(?:when|whenever)[^.]*?enters[^.]*?, put (a|X|one|two|three) \+1/\+1 "
    r"counters? on each creature you control", re.I)
_TEAM_COUNTER_ON_TYPE_RE = re.compile(
    r"whenever another ([A-Z][a-z]+) you control enters, put (a|X|one|two) "
    r"\+1/\+1 counters? on each creature you control", re.I)

_CONSTELLATION_TOKEN_RE = re.compile(
    _ENCHANTMENT_ENTERS + r"create a (\d+)/(\d+)[^.]*?creature token", re.I)

#: Recurring, on a phase this model has a turn for.
_RECURRING_GAIN_RE = re.compile(
    r"at the beginning of your (?:upkeep|first main phase|end step)[^.]*?,"
    r" you gain (\w+) life", re.I)
_RECURRING_DRAIN_RE = re.compile(
    r"at the beginning of your (?:upkeep|first main phase|end step)[^.]*?,"
    r" each opponent loses (\w+) life", re.I)

#: "each opponent loses X life and you gain X life" — the Shrine shape, which is
#: a drain AND a lifegain, so with a payoff on the battlefield it fires twice.
#: Matched on the SENTENCE, because Bastion of Remembrance uses the identical
#: wording on a DEATH trigger and nothing dies in this simulation — scoring it
#: as recurring would have invented a drain engine out of a card that cannot
#: fire here at all.
#: RECURRING ONLY. The first version matched the clause anywhere in a sentence,
#: so Northern Air Temple's ONE-SHOT ETB — "When Northern Air Temple enters,
#: each opponent loses X life and you gain X life" — was scored as a drain that
#: fires EVERY TURN. Caught 2026-09-05 by the poh-procedures agent, which read
#: the card and said the deck has no first-main-phase trigger except Sanctum of
#: Stone Fangs. It was right; the model had been inflating the drain figure
#: since the channel shipped, and the Shrine package's measured value rested
#: partly on it.
_SYMMETRIC_DRAIN_GAIN_RE = re.compile(
    r"(at the beginning of[^.]*?each opponent loses (\w+) life and you gain "
    r"(?:\w+) life[^.]*)\.", re.I)
#: The one-shot version of the same clause: pays once, on entry.
#: TARGET OPPONENT TOO (2026-12-14, Vampire Sovereign: "When this creature enters, target
#: opponent loses 3 life and you gain 3 life."). Damage is measured against ONE seat, so one
#: opponent losing 3 reads exactly as each opponent losing 3 does here.
_SYMMETRIC_DRAIN_GAIN_ETB_RE = re.compile(
    r"(when [^.]*?enters[^.]*?, (?:each|target) opponent loses (\w+) life and you gain "
    r"(?:\w+) life[^.]*)\.", re.I)
#: DEVOTION (2026-12-14, Gray Merchant of Asphodel: "each opponent loses X life, where X is
#: your devotion to black. You gain life equal to the life lost this way."). One per symbol of
#: the colour among permanents you control, itself included, counted where it lands.
_ETB_DRAIN_DEVOTION_RE = re.compile(
    r"when [^.]*?enters[^.]*?, each opponent loses x life, where x is your devotion to "
    r"(white|blue|black|red|green)\. you gain life equal to the life lost", re.I)
#: And the per-type version: "whenever another Shrine you control enters, each
#: opponent loses 1 life and you gain 1 life" — the half that makes a Shrine
#: count compound.
_SYMMETRIC_DRAIN_GAIN_PER_TYPE_RE = re.compile(
    r"whenever another ([A-Z][a-z]+) you control enters, each opponent loses "
    r"(\w+) life and you gain (?:\w+) life", re.I)

#: Lifelink the card HAS, or grants to a creature it will keep — not a pump that
#: expires and not a token it makes. Corpus sweep 2026-09-04: a naive
#: `\blifelink\b` matches 737 cards; stripping these two forms and re-testing
#: keeps 607 and drops 130, every one of them a temporary grant ("gains lifelink
#: until end of turn") or a token-maker. The strip-then-test shape matters: a
#: scoped positive pattern dropped Behemoth Sledge ("has trample AND lifelink")
#: and Fear of Infinity ("Flying, lifelink"), both of which do have it.
#: A STATIC GRANT OF LIFELINK TO A WHOLE TYPE. Zur, Eternal Schemer says
#: "Enchantment creatures you control have deathtouch, lifelink, and hexproof",
#: which in a deck of twenty-odd enchantment creatures turns EVERY body into a
#: drain source — this list converts life gained into life lost three ways.
#: Read per-card lifelink only, the commander contributed nothing.
#:
#: Corpus sweep 2026-09-06: 7 cards grant lifelink to a named type this way.
#: Narrow, so the subject is taken as the WORD BEFORE "creatures" rather than a
#: general noun phrase — "Flying Enchantment creatures" must yield Enchantment.
_LIFELINK_GRANT_TYPE_RE = re.compile(
    r"(\w+) creatures you control have (?:[^.]*?\b)?lifelink", re.I)

#: "Creature tokens you control have vigilance and lifelink" (Teysa Karlov; corpus sweep
#: 2026-11-11: one card). The subject is a token, not a type, so it gets its own sentinel.
_LIFELINK_GRANT_TOKENS_RE = re.compile(
    r"creature tokens you control have (?:[^.]*?\b)?lifelink", re.I)
LIFELINK_TO_TOKENS = "<tokens>"

#: A grant to tokens is not the card's own lifelink either (Teysa Karlov read as a 2/4
#: lifelinker off "Creature tokens you control have vigilance and lifelink", 2026-11-11).
_LIFELINK_NOT_SELF_RE = re.compile(
    r"gains? lifelink|token[^.]*?with lifelink|creature tokens you control have [^.]*?lifelink"
    r"|attacking [A-Z][a-z]+s you control have [^.]*?lifelink",
    re.I)
#: CROSSWAY TROUBLEMAKERS (2026-11-24): "Attacking Vampires you control have deathtouch and
#: lifelink" -- a grant to a TYPE in the plural, which `_LIFELINK_GRANT_TYPE_RE` ("Vampire
#: creatures you control") could not reach, so the card read as one lifelinker. Deathtouch is
#: not read: the goldfish has no blockers for it to matter against.
_LIFELINK_GRANT_PLURAL_RE = re.compile(
    r"(?:attacking )?([A-Z][a-z]+?)s you control have (?:[^.]*?\b)?lifelink")
_LIFELINK_RE = re.compile(r"\blifelink\b", re.I)

#: Per-creature-arrival gain (Daxos).
_ARRIVAL_GAIN_RE = re.compile(
    r"whenever another creature you control enters[^.]*?, you gain (\w+) life", re.I)


#: "where X is the number of <SUBJECT> you control" — the subjects this model
#: can actually COUNT on its battlefield, mapped to the word that identifies one
#: in a type line. A CLOSED SET on purpose.
#:
#: Corpus sweep 2026-09-04: 250 cards use the phrasing at all, but only 24 use
#: it to scale a drain or a gain, and their subjects split cleanly. These seven
#: are plain type or subtype counts. The rest — "colors among permanents",
#: "basic land types among lands", "different color pairs among permanents",
#: "creatures with defender", "artifact tokens" — are not counts of a type and
#: keep the conservative 1 rather than getting a wrong number. Land-based
#: subjects ("swamps", "nonbasic lands") are absent because this model tracks
#: lands as a COUNT and not as permanents with type lines.
_X_SUBJECTS = {
    "creatures": "Creature", "artifacts": "Artifact", "zombies": "Zombie",
    "shrines": "Shrine", "knights": "Knight", "auras": "Aura",
    "enchantments": "Enchantment",
}
_X_SCALES_RE = re.compile(
    r"where X is the number of ([A-Za-z' ]+?) you control", re.I)


def _life_amount(word):
    """`X` and `that many` are board-dependent, so they take the conservative 1
    — the same call `treasure_profile` makes for "for each" and "equal to". It
    UNDERSTATES a Shrine whose X is the Shrine count, and that is the direction
    to be wrong in."""
    if word is None:
        return 0
    return _LIFE_WORDS.get(word.strip().lower(), 1)


#: AN EFFECT THAT MAKES ATTACKING FREE. Narrow on purpose: a bare
#: "can't be blocked" matches 1306 cards in the corpus, most of them about
#: somebody else's creature or a conditional restriction. Scoped to an effect
#: attached to a creature I control, plus the one card that removes an
#: attacker from combat, it matches 57 — of which 40 are Esper-legal at mana
#: value 3, including every one of zur-enchantress's own six.
#:
#: This exists because the tutor rate was a CONSTANT once it was measured, so
#: no deck change could move it and "make the commander swing more often" was
#: not a question the model could answer. With an enabler on the battlefield
#: there is no combat cost to attacking, so the rate rises.
_ATTACK_ENABLER_RE = re.compile(
    r"enchanted creature[^.]*?can't be blocked"
    r"|enchanted creature[^.]*?protection from creatures"
    r"|equipped creature[^.]*?can't be blocked"
    r"|remove target attacking creature you control from combat", re.I)


#: AN ENTRY DRAIN SCALED BY A COUNT, both halves (2026-11-11): Malakir Bloodwitch,
#: "When this creature enters, each opponent loses life equal to the number of Vampires
#: you control. You gain life equal to the life lost this way." Corpus sweep at the time:
#: one card (Throne of the God-Pharaoh shares the noun phrase on an end-step trigger and
#: no gain, and is not matched). The subject is a plural creature type, singularised to
#: the word a type line carries; the existing `scales_with` count does the rest.
_ETB_DRAIN_EQUAL_COUNT_RE = re.compile(
    r"when [^.]*?enters[^.]*?, each opponent loses life equal to the number of "
    r"([A-Za-z]+?)s you control\. you gain life equal to the life lost this way", re.I)


def drain_profile(card):
    """How this card turns life into damage, and how it gains life to do it.

    `unmodelled` is set when a card clearly drains through a channel with no
    event here — death triggers above all, since nothing dies in this
    simulation — so the gap is surfaced rather than silently scoring zero.
    """
    text = card.get("oracle_text", "") or ""
    out = {"payoff_equal": False, "payoff_fixed": 0,
           "gain_recurring": 0, "gain_per_enchantment": 0, "gain_per_creature": 0,
           "drain_recurring": 0, "drain_per_enchantment": 0,
           "drain_etb": 0, "gain_etb": 0,
           "drain_per_type": 0, "gain_per_type": 0, "per_type": None,
           "lifelink": False, "grants_lifelink_to": None,
           "gain_team_counters": 0, "gain_self_counter": 0,
           # Qala, Ajani's Pridemate (2026-11-25): "Whenever Qala attacks, other attacking
           # creatures you control get +X/+0 ..., where X is the number of counters on Qala."
           "attack_pump_own_counters": False,
           "scales_with": None, "devotion": None, "unmodelled": None}
    if not re.search(r"gain .*life|loses? .*life|lifelink", text, re.I):
        return out

    # A CLASS buys its levels; Gourmand's Talent and Cleric Class print these
    # lines on levels nothing here purchases.
    _levelled = bool(re.search(r"\bClass\b", card.get("type_line") or "")) or \
        bool(re.search(r"\{[^}]+\}: Level \d", text))
    _sm = _GAIN_SELF_COUNTER_RE.search(text)
    _own = (card.get("name") or "").split(" // ")[0]
    if _levelled:
        pass
    elif _GAIN_TEAM_COUNTER_RE.search(text):
        out["gain_team_counters"] = 1
    elif _sm and (_sm.group(1).lower() in ("this creature", "it")
                  or (_own and _own.lower().startswith(_sm.group(1).lower()))):
        out["gain_self_counter"] = 1
    if out["gain_self_counter"] and _ATTACK_PUMP_OWN_COUNTERS_RE.search(text):
        out["attack_pump_own_counters"] = True
    if _DRAIN_EQUAL_RE.search(text):
        out["payoff_equal"] = True
    m = _DRAIN_FIXED_RE.search(text)
    if m:
        out["payoff_fixed"] = _life_amount(m.group(1))

    # THE SHRINE SHAPE FIRST, because it sets BOTH halves off one trigger and
    # the individual patterns below would otherwise claim the drain and leave
    # the gain at zero — which is exactly what Sanctum of Stone Fangs did on the
    # first pass, scoring a drain-and-gain card as a drain only.
    m = _SYMMETRIC_DRAIN_GAIN_RE.search(text)
    if m and "dies" not in m.group(1).lower():
        n = _life_amount(m.group(2))
        out["drain_recurring"] = out["gain_recurring"] = n
    m = _SYMMETRIC_DRAIN_GAIN_ETB_RE.search(text)
    if m and "dies" not in m.group(1).lower():
        n = _life_amount(m.group(2))
        out["drain_etb"] = out["gain_etb"] = n
    m = _ENTERS_OR_ATTACKS_DRAIN_DRAW_RE.search(text)
    if m and not out["drain_etb"]:
        out["drain_etb"] = _life_amount(m.group(1))
        out["gain_etb"] = _life_amount(m.group(3))
    m = _SYMMETRIC_DRAIN_GAIN_PER_TYPE_RE.search(text)
    if m:
        out["per_type"] = m.group(1)
        out["drain_per_type"] = out["gain_per_type"] = _life_amount(m.group(2))

    for rx, key in ((_CONSTELLATION_GAIN_RE, "gain_per_enchantment"),
                    (_ARRIVAL_GAIN_RE, "gain_per_creature"),
                    (_RECURRING_GAIN_RE, "gain_recurring")):
        m = rx.search(text)
        if m and not out[key]:
            out[key] = _life_amount(m.group(1))

    for rx, key in ((_CONSTELLATION_DRAIN_RE, "drain_per_enchantment"),
                    (_RECURRING_DRAIN_RE, "drain_recurring")):
        m = rx.search(text)
        if m and not out[key]:
            out[key] = _life_amount(m.group(1))

    out["lifelink"] = bool(_LIFELINK_RE.search(text)) and bool(
        _LIFELINK_RE.search(_LIFELINK_NOT_SELF_RE.sub("", text)))

    m = _LIFELINK_GRANT_TYPE_RE.search(text)
    _mp = _LIFELINK_GRANT_PLURAL_RE.search(text)
    if m:
        out["grants_lifelink_to"] = m.group(1).capitalize()
    elif _mp and _mp.group(1) not in ("Creature", "Token"):
        _ty = _mp.group(1)
        out["grants_lifelink_to"] = _ty[:-2] + "y" if _ty.endswith("ie") else _ty   # Allies
    elif _LIFELINK_GRANT_TOKENS_RE.search(text):
        # Teysa Karlov (2026-11-11): every creature TOKEN, whatever its type. A sentinel the
        # turn loop reads off each body's token flag, not off its type line.
        out["grants_lifelink_to"] = LIFELINK_TO_TOKENS

    # X IS A COUNT, AND SCORING IT AS 1 MAKES A SCALING CARD UNABLE TO SCALE.
    # Sanctum of Stone Fangs drains "X, where X is the number of Shrines you
    # control" — with the flat 1 the model could never show a second Shrine
    # doing anything, which is precisely the question the pilot asked of them.
    m = _X_SCALES_RE.search(text)
    if m:
        out["scales_with"] = _X_SUBJECTS.get(m.group(1).strip().lower())

    m = _ETB_DRAIN_EQUAL_COUNT_RE.search(text)
    if m:
        out["drain_etb"] = out["gain_etb"] = 1
        out["scales_with"] = m.group(1).strip().capitalize()
    m = _ETB_DRAIN_DEVOTION_RE.search(text)
    if m:
        out["drain_etb"] = out["gain_etb"] = 1
        out["devotion"] = frozenset({_DEVOTION_COLOURS[m.group(1).lower()]})

    if not any((out["payoff_equal"], out["payoff_fixed"], out["gain_recurring"],
                out["gain_per_enchantment"], out["gain_per_creature"],
                out["drain_recurring"], out["drain_per_enchantment"],
                out["drain_etb"], out["drain_per_type"], out["lifelink"],
                out["gain_team_counters"], out["gain_self_counter"])):
        # A card that plainly drains but through an event this model has none
        # of. Death triggers are the big class: nothing dies here.
        if re.search(r"each opponent loses|target opponent loses", text, re.I) \
                and (power_sac_draw_profile(card) or {}).get("effect") != "drain":
            out["unmodelled"] = card.get("name")
    return out


#: A PUMP FROM A SPELL, and the POWER half is the only half that matters here:
#: this model has no blockers, so toughness changes nothing. Read as a
#: ONE-TURN effect and applied as one — `team_anthem` is permanent and a pump
#: must never join it. That distinction is the documented trap: a saga back
#: face lasting one turn read as a permanent damage doubler and cutting it
#: measured as a LOSS.
#:
#: Corpus sweep 2026-09-25, all 7,754 instants and sorceries:
#:   408  single-target "target creature gets +N/+N"
#:   133  team-wide    "creatures you control get +N/+N"
#:    46  X-based      "+X/+0" or "+X/+X" — NOT read, because X is a count this
#:                     function has no board to resolve (the same reason
#:                     `land_colors` refuses a fetch without a pool, and the
#:                     same safe direction: understate).
#: The single-target bonus clusters at +2/+2 (96), +1/+1 (57) and +1/+0 (51);
#: the tail is Might of Oaks and Enlarge at +7/+7, read card by card and all
#: true positives.
#:
#: WHY SINGLE-TARGET IS THE INTERESTING ONE. Alone it pumps one creature. Copied
#: by a Zada-style ability it pumps EVERY creature you control, which is how a
#: go-wide deck built on cantrips actually kills — and it was invisible: 44
#: fields on this profile and not one read a pump, so Haze of Rage and Goblin
#: Bushwhacker, both sleeved in goblin-storm since it was built, contributed
#: nothing to any damage figure.
_SPELL_PUMP_SINGLE_RE = re.compile(
    r"target creature (?:you control )?gets \+(\d+)/\+\d+", re.I)
_SPELL_PUMP_TEAM_RE = re.compile(
    r"creatures you control get \+(\d+)/\+\d+", re.I)
#: Overwhelming Stampede, the one card (2026-11-27): "creatures you control gain trample and get
#: +X/+X, where X is the greatest power among creatures you control."
_SPELL_PUMP_TEAM_GREATEST_RE = re.compile(
    r"creatures you control (?:gain trample and )?get \+X/\+X,? where X is the greatest power "
    r"among creatures you control", re.I)


#: A TREASURE THE SPELL ITSELF MAKES, and the reason this needed its own reader:
#: `treasure_profile` already returns (1, "unmodelled") for Reckless Ransacking —
#: it SEES the token and the turn loop has no event to create it on, because every
#: other treasure trigger in this model hangs off a permanent entering, dying or
#: attacking. A Treasure made by an instant resolving matched none of them.
#:
#: WHY IT MATTERS MORE THAN THE COUNT SUGGESTS. Copied by a Zada-style ability the
#: token is created by EVERY copy: one {1}{R} spell on a board of eight creatures
#: is +24 power AND EIGHT TREASURES. That is the difference between a pump and a
#: pump that pays for the follow-up, and the pilot's own playgroup named it before
#: the model could see it.
#:
#: Corpus sweep 2026-09-25, all 7,754 instants and sorceries: 48 create a Treasure
#: on resolution, 7 of those are copy fodder, 5 in mono-red — Ancestors' Aid
#: (already sleeved in goblin-storm), Reckless Ransacking, Sudden Breakthrough,
#: Furnace Reins and Involuntary Employment.
_SPELL_TREASURE_RE = re.compile(
    r"(?:\bcreate|target player creates) (a|one|two|three) treasure tokens?", re.I)


#: +1/+1 COUNTERS FROM A SPELL, and they are PERMANENT — which is the whole point
#: and the reason this is not `spell_pump`. Brute Force gives +3/+3 that evaporates
#: at end of turn; Kick in the Door gives +1/+1 that STAYS, and copied across eight
#: creatures that is eight permanent counters on a board that then compounds for
#: the rest of the game. In a deck that gets ten turns, the smaller permanent
#: number beats the larger temporary one.
#:
#: `team_counters_etb` already reads a PERMANENT that hands out counters as it
#: enters. This is the SPELL form, single-target, which nothing read: Kick in the
#: Door's profile was `{}` apart from the fodder flag.
#:
#: Corpus sweep 2026-09-25, all 7,754 instants and sorceries: 132 put +1/+1
#: counters on one target creature, 66 of those are copy fodder, 3 in mono-red —
#: Kick in the Door {R}, Explosive Entry {1}{R}, Flame On! {4}{R}.
#:
#: X IS NOT READ, the same refusal as the X-based pump: X is a count this function
#: has no board to resolve. Understating is the documented safe direction.
_SPELL_COUNTERS_RE = re.compile(
    r"put (a|one|two|three) \+1/\+1 counters? on (?:up to one )?target creature", re.I)


#: THE FOUR EFFECTS THAT ACTUALLY KILL SOMEBODY, and every one of them read as
#: NOTHING until this commit. Five channels were built for this deck before these,
#: and they price draw, Treasure, counters, flat pump and per-cast damage — the
#: five WEAKEST tiers. Ranked by EDHREC inclusion, the cards those channels could
#: see sit around rank 4,000; the cards below sit at 480 to 1,635. The instrument
#: was defining the search, so the search returned what the instrument could see.
#:
#: Corpus sweeps 2026-09-25 over all 7,754 instants and sorceries:
#:   double strike granted to one creature      14   (9 mono-red)
#:   power DOUBLED on one creature               7   (2)
#:   one creature deals its power to EACH        4   (2)
#:   an additional combat phase                 11   (6)
#:
#: WHY THEY MATTER MORE THAN A PUMP. Copied across eight creatures: double strike
#: doubles the whole board's combat damage; doubling beats +3/+3 the moment average
#: power exceeds 3; Chandra's Ignition has every creature deal its power to every
#: opponent at once; and an extra combat multiplies all of it again.
_SPELL_DOUBLE_STRIKE_RE = re.compile(
    r"target creature (?:you control )?gains? (?:trample and )?double strike", re.I)
#: THE WHOLE TEAM, FOR ONE TURN, uncopied (2026-11-04): Akroma's Will. The pattern above is
#: single-target only, so she read as a protection spell with no combat half at all.
_SPELL_TEAM_DOUBLE_STRIKE_RE = re.compile(
    r"creatures you control gain [^.\n]{0,40}?double strike[^.\n]{0,40}?until end of turn", re.I)
_SPELL_POWER_DOUBLE_RE = re.compile(
    r"double (?:target creature's|the power (?:and toughness )?of target creature)", re.I)
_SPELL_POWER_TO_EACH_RE = re.compile(
    r"target creature you control deals damage equal to its power to each", re.I)
_SPELL_EXTRA_COMBAT_RE = re.compile(r"there is an additional combat phase", re.I)


#: AN UNTAP ON ONE CREATURE, WHICH A COPY ABILITY TURNS INTO AN UNTAP-ALL. This
#: is the card that makes an additional combat phase worth anything: Seize the
#: Day queues the phases and an untapper spends them. Every mono-red instance is
#: an Act of Treason variant — "gain control of target creature until end of
#: turn. Untap that creature." — and on your OWN creature the control half does
#: nothing while the untap half unlocks another attack.
#:
#: Corpus sweep 2026-09-26: 16 mono-red copy-fodder spells untap their target,
#: from Claim the Firstborn at {R} through Act of Treason and Mark of Mutiny.
_SPELL_UNTAP_RE = re.compile(r"untap (?:target creature|that creature|it)\b", re.I)


def spell_untap(card):
    """Does this spell untap the creature it targets?"""
    type_line = str(card.get("type_line", "") or "")
    if "Instant" not in type_line and "Sorcery" not in type_line:
        return False
    return bool(_SPELL_UNTAP_RE.search(
        _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or ""))))


def spell_combat_effects(card):
    """The four board-wide combat effects a single-target spell can grant.

    All four are ONE TURN and all four are multiplied by a copy ability, which is
    the whole reason they are worth reading on this deck.
    """
    type_line = str(card.get("type_line", "") or "")
    out = {"double_strike": False, "power_multiplier": 1, "team_double_strike": False,
           "power_to_each_opponent": False, "extra_combat": 0}
    if "Instant" not in type_line and "Sorcery" not in type_line:
        return out
    text = _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or ""))
    out["double_strike"] = bool(_SPELL_DOUBLE_STRIKE_RE.search(text))
    out["team_double_strike"] = bool(_SPELL_TEAM_DOUBLE_STRIKE_RE.search(text))
    if _SPELL_POWER_DOUBLE_RE.search(text):
        out["power_multiplier"] = 2
    out["power_to_each_opponent"] = bool(_SPELL_POWER_TO_EACH_RE.search(text))
    if _SPELL_EXTRA_COMBAT_RE.search(text):
        out["extra_combat"] = 1
    return out


#: A SPELL THAT TOKEN-COPIES ONE TARGET CREATURE — Molten Duplication, Heat
#: Shimmer, Electroduplicate. On its own it is one extra body for a turn. Under
#: a Zada-style ability it is the highest-ceiling card in the deck: each copy
#: targets a different creature, so a board of N gets N token copies of ITSELF,
#: all with haste, and every arrival payoff fires once per token.
#:
#: THE APOSTROPHE IS A WILDCARD on purpose. Scryfall's oracle text uses a curly
#: right single quote, and an ASCII `'` in this pattern matches nothing — my
#: first two sweeps for this category returned a confident `0 of 34,890` for
#: exactly that reason.
#:
#: WHAT IS DELIBERATELY EXCLUDED, each with the card that forced it:
#:   - `of each creature`      Kindred Charge. Not a single target, so a
#:                             Zada-style ability never copies it, and it is a
#:                             different (larger) effect this does not model.
#:   - `card in your graveyard` Feldon of the Third Path. A graveyard copy is a
#:                             recursion effect, not a board doubler.
#:   - anything not an Instant or Sorcery, which drops Kiki-Jiki, The Fire
#:     Crystal and Mirrorpool: an ACTIVATED ability is not a cast spell, so no
#:     commander-copy trigger sees it and this model's spell channels never fire.
_SPELL_TOKEN_COPY_RE = re.compile(
    r"create(?:s)? a token that.s a copy of target (?:artifact or )?creature"
    r"(?! card in your graveyard)"
    # Twinflame's strive wording; modelled as ONE target at the base cost — see
    # `_STRIVE_TOKEN_COPY` for why, and for its corpus sweep.
    r"|" + _STRIVE_TOKEN_COPY, re.I)


def spell_token_copy(card):
    """Does this spell create a token copy of ONE target creature?

    Returns the number of tokens per resolution (1 for every card in the corpus
    that matches; the count is returned rather than a bool so a future card that
    makes two does not need a second channel).

    CORPUS SWEEP, 2026-09-26 (34,890 cards): 38 instants and sorceries match,
    of which 4 are castable on a mono-red identity — Molten Duplication {1}{R},
    Electroduplicate {2}{R} (flashback {2}{R}{R}), Heat Shimmer {2}{R} and
    Kindle the Inner Flame {3}{R}. NONE of the 38 had any channel before this,
    so every one of them measured as a dead card, which is why seven passes of
    `candidates` sweeps on a Zada deck never promoted one: the instrument
    ranked the deck's best card at zero.

    RE-SWEPT 2026-10-10 (34,964 cards) for the strive widening: 24 -> 25, the
    one card gained Twinflame, nothing dropped. See `_STRIVE_TOKEN_COPY`.
    """
    type_line = str(card.get("type_line", "") or "")
    if "Instant" not in type_line and "Sorcery" not in type_line:
        return 0
    text = _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or ""))
    return 1 if _SPELL_TOKEN_COPY_RE.search(text) else 0


def spell_counters(card):
    """How many PERMANENT +1/+1 counters this spell puts on one target creature."""
    type_line = str(card.get("type_line", "") or "")
    if "Instant" not in type_line and "Sorcery" not in type_line:
        return 0
    m = _SPELL_COUNTERS_RE.search(
        _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or "")))
    return {"a": 1, "one": 1, "two": 2, "three": 3}[m.group(1).lower()] if m else 0


def spell_treasure(card):
    """How many Treasures this instant or sorcery creates when it RESOLVES.

    Zero for a permanent: a Treasure made on an ETB, a death or an attack is a
    different trigger and the turn loop already reads those.
    """
    type_line = str(card.get("type_line", "") or "")
    if "Instant" not in type_line and "Sorcery" not in type_line:
        return 0
    m = _SPELL_TREASURE_RE.search(
        _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or "")))
    return {"a": 1, "one": 1, "two": 2, "three": 3}[m.group(1).lower()] if m else 0


def spell_pump(card):
    """(single_target_power, team_power) a spell grants for ONE turn.

    Both are power only. `single` is multipliable by a commander-copy ability;
    `team` already hits the whole board and must not be multiplied again.
    """
    type_line = str(card.get("type_line", "") or "")
    if "Instant" not in type_line and "Sorcery" not in type_line:
        return (0, 0)
    text = _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or ""))
    team = _SPELL_PUMP_TEAM_RE.search(text)
    if team:
        # A team pump is not also a single-target pump, even when the wording
        # mentions a target elsewhere in the card.
        return (0, int(team.group(1)))
    single = _SPELL_PUMP_SINGLE_RE.search(text)
    return (int(single.group(1)) if single else 0, 0)


#: THE SPELL COUNT, AND THE THREE CHANNELS THAT RIDE ON IT.
#:
#: None of these could exist before the model counted spells, and it did not:
#: there was no spells-cast-this-turn variable anywhere in the simulator. So
#: STORM — a mechanic defined entirely by that count — was unreadable, and
#: goblin-storm's two actual payoffs (Grapeshot, Empty the Warrens) scored as a
#: 1-damage ping and two 1/1s however many spells preceded them.
#:
#: Corpus sweeps 2026-09-25, all 34,890 cards:
#:   storm                40  (the reminder text is the tell; "has storm" too)
#:   per-cast damage       37  to EACH opponent — 28 at 1 damage, 9 at 2
#:   magecraft             32  "whenever you cast OR COPY an instant or sorcery"
#:
#: MAGECRAFT FIRES ON COPIES AND THAT IS THE WHOLE POINT HERE. Storm-Kiln Artist
#: is already sleeved in goblin-storm: with Zada out and six other bodies, one
#: {R} cantrip is SEVEN magecraft triggers and seven Treasures. Per-cast damage
#: does NOT fire on copies — "whenever you cast" is not "cast or copy", and
#: Guttersnipe, Firebrand Archer and Kessig Flamebreather all say cast. That is
#: a rules fact and the two flags are separate because of it.
_STORM_RE = re.compile(r"\bstorm\b\s*\(|has storm", re.I)
_PER_CAST_DAMAGE_MV_RE = re.compile(
    r"whenever you cast (an instant or sorcery|a noncreature|a spell)[^.]{0,40}?"
    r"deals damage equal to that spell's mana value", re.I)
_ETB_YARD_SPELL_RE = re.compile(
    r"when [^.]{1,40} enters, exile (?:up to one )?target (?:equipment, )?instant(?:,)? or sorcery "
    r"card from your graveyard\. until the end of your next turn, you may (?:play|cast) that card",
    re.I)
_PER_CAST_DAMAGE_RE = re.compile(
    r"whenever you cast (an instant or sorcery|a noncreature|a spell)[^.]{0,60}?"
    r"deals (\d+) damage to each opponent", re.I)
_MAGECRAFT_TREASURE_RE = re.compile(
    r"magecraft\s*[\u2014-]\s*whenever you cast or copy an instant or sorcery "
    r"spell[^.]{0,40}?create a treasure", re.I)
#: ARCHMAGE EMERITUS (2026-11-06): "Magecraft — Whenever you cast or copy an instant or sorcery
#: spell, draw a card." Fired by `_magecraft`, so a copy draws too, which is the rule.
_MAGECRAFT_DRAW_RE = re.compile(
    r"magecraft\s*[\u2014-]\s*whenever you cast or copy an instant or sorcery "
    r"spell, (?:you may )?draw a card", re.I)
_MAGECRAFT_ANY_RE = re.compile(
    r"magecraft\s*[\u2014-]\s*whenever you cast or copy an instant or sorcery", re.I)

#: What a storm COPY does, for the two shapes a red deck has: a copy that deals
#: damage and a copy that makes bodies. A storm spell whose effect is neither
#: still COUNTS as a cast and its copies do nothing — understating, which is the
#: documented safe direction.
_STORM_DAMAGE_RE = re.compile(r"deals (\d+) damage to any target", re.I)
_STORM_TOKENS_RE = re.compile(
    r"create (\w+) (\d+)/(\d+) [^.]{0,40}?creature tokens?", re.I)


#: A FREE CAST FROM THE GRAVEYARD ON ENTRY (2026-11-27, Torrential Gearhulk; Scholar of the Lost
#: Trove): "When this creature enters, you may cast target instant [, sorcery, or artifact] card
#: from your graveyard without paying its mana cost." Group 1 is the list of types.
_ETB_FREE_YARD_CAST_RE = re.compile(
    r"when [^.]{0,40}? enters, you may cast target ((?:instant|sorcery|artifact)(?:,? (?:or )?"
    r"(?:instant|sorcery|artifact))*) card from your graveyard without paying its mana cost", re.I)


def spell_count_profile(card):
    """The spell-count channels: storm, per-cast damage, magecraft.

    `storm_damage` / `storm_token_bodies` are what ONE copy does. `per_cast_*`
    fires on a cast only; `magecraft` fires on a cast OR a copy.
    """
    text = _REMINDER_RE.sub(" ", str(card.get("oracle_text", "") or ""))
    raw = str(card.get("oracle_text", "") or "")
    type_line = str(card.get("type_line", "") or "")
    out = {"storm": False, "storm_damage": 0, "storm_token_bodies": 0,
           "storm_token_power": 0, "per_cast_damage": 0,
           "per_cast_damage_gate": None, "magecraft_treasure": 0,
           "magecraft": False, "magecraft_draw": 0,
           # Thor, God of Thunder (2026-11-25): per-cast damage EQUAL TO THE SPELL'S MANA VALUE,
           # and on entry an instant or sorcery from the graveyard to play until next turn's end.
           "per_cast_damage_mv": False, "etb_yard_spell": False,
           # Torrential Gearhulk (2026-11-27): the spell types it may cast free from the graveyard
           # on entry, or None.
           "etb_free_yard_cast": None}
    if _STORM_RE.search(raw) and ("Instant" in type_line or "Sorcery" in type_line):
        out["storm"] = True
        d = _STORM_DAMAGE_RE.search(text)
        if d:
            out["storm_damage"] = int(d.group(1))
        t = _STORM_TOKENS_RE.search(text)
        if t:
            n = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7}.get(t.group(1).lower())
            if n:
                out["storm_token_bodies"] = n
                out["storm_token_power"] = int(t.group(2)) * n
    _mv = _PER_CAST_DAMAGE_MV_RE.search(text)
    if _mv:
        out["per_cast_damage_gate"] = _mv.group(1).lower()
        out["per_cast_damage_mv"] = True
    if _ETB_YARD_SPELL_RE.search(text):
        out["etb_yard_spell"] = True
    _fyc = _ETB_FREE_YARD_CAST_RE.search(text)
    if _fyc:
        out["etb_free_yard_cast"] = tuple(sorted(
            {w.capitalize() for w in re.findall(r"instant|sorcery|artifact", _fyc.group(1), re.I)}))
    m = _PER_CAST_DAMAGE_RE.search(text)
    if m:
        out["per_cast_damage_gate"] = m.group(1).lower()
        out["per_cast_damage"] = int(m.group(2))
    if _MAGECRAFT_ANY_RE.search(text):
        out["magecraft"] = True
        if _MAGECRAFT_TREASURE_RE.search(text):
            out["magecraft_treasure"] = 1
        if _MAGECRAFT_DRAW_RE.search(text):
            out["magecraft_draw"] = 1
    return out


#: A CREATURE THAT MAY NOT ATTACK, and until 2026-10-04 the goldfish attacked with
#: every one. Defender (315 corpus creatures) swung like any body, and Kefnet the
#: Mindful — "Kefnet can't attack or block unless you have seven or more cards in
#: hand" — read as a freely attacking 5/5 flyer, so cutting him from sharknado
#: cost the model damage he never deals. Swept on the Scryfall dump (line breaks
#: intact; cards.csv flattens them and hides the sentence boundary). The clause
#: must name the card itself ("this creature", "it", its name or the part before
#: the comma), so a card that forbids OTHER creatures from attacking is not read.
_DEFENDER_LINE_RE = re.compile(r"^\s*defender\b", re.I | re.M)
_ATTACK_GATE_RE = re.compile(
    r"(?:^|[.\n]\s*)(?P<who>[^.\n]*?) can't attack(?: or block)?(?P<alone> alone)?"
    r"(?: unless (?P<cond>[^.\n]*))?\.", re.I)
_HAND_GATE_RE = re.compile(r"you have (\w+) or (more|fewer) cards in (?:your )?hand", re.I)


def attack_gate(card):
    """None when the card attacks freely. Else `{"kind", "min_hand"?}`:
    `never` (Defender, or an unconditional "can't attack"), `hand` (attacks only
    with `min_hand` or more cards in hand — checkable here), or `unless` (a
    condition this model cannot evaluate; such a creature is held back, the
    conservative reading, and named by its kind). "Can't attack alone" is not a
    gate: nothing here attacks alone when anything else can."""
    # THE FACE THAT IS CAST. A transformed back face (Ulvenwald Abomination) is
    # not the creature that entered, and this model does not transform.
    text = (card.get("oracle_text") or "").split(" // ")[0]
    if "Creature" not in (card.get("type_line") or "").split(" // ")[0]:
        return None
    if _DEFENDER_LINE_RE.search(text):
        return {"kind": "never", "why": "defender"}
    name = str(card.get("name") or "").split(" // ")[0]
    # Its name, the part before a comma, and the FIRST WORD: the Amonkhet gods
    # print "Kefnet can't attack or block unless …".
    selves = {"this creature", "it", name.lower(), name.split(",")[0].strip().lower(),
              name.split(" ")[0].strip(",").lower()}
    for m in _ATTACK_GATE_RE.finditer(text):
        who = m.group("who").strip().lower()
        if who not in selves:
            continue
        if m.group("alone"):
            return None
        cond = m.group("cond")
        if not cond:
            return {"kind": "never", "why": "can't attack"}
        h = _HAND_GATE_RE.search(cond)
        if h:
            word = h.group(1).lower()
            n = int(word) if word.isdigit() else _NUMBER_WORDS.get(word)
            if n is not None:
                # Kefnet: seven or MORE. Hazoret: one or FEWER.
                key = "min_hand" if h.group(2).lower() == "more" else "max_hand"
                return {"kind": "hand", key: n, "why": cond}
        return {"kind": "unless", "why": cond}
    return None


#: A STATIC LORD OR ANTHEM (2026-10-05). "Other Vampires you control get +1/+1"
#: was a vanilla body to this model: `team_anthem` was fed only by +1/+1 COUNTERS,
#: so cutting Legion Lieutenant for a cheap Vampire read as a GAIN (+0.022
#: damage@T10) and every cut of a lord was understated by exactly its pump.
#:
#: Read SENTENCE BY SENTENCE on the front face, because a static ability is a
#: sentence of its own and the corpus CSV flattens line breaks ("Trample Other
#: Dinosaurs you control get +1/+1"): a leading keyword line is skipped, never
#: read as part of the subject. Accepted subjects: "creatures", "<Type>
#: creatures", "<Types>" and "<Type> and <Type>s", each optionally "Other".
#: REFUSED, conservatively (understating is this file's direction): anything
#: inside a trigger or an activation (When/Whenever/At/a cost and a colon),
#: "until end of turn", "for each", and subjects scoped by colour, tokens,
#: attacking, tapped, equipped or a condition ("During your turn"). Only the
#: POWER half matters: this model has no blockers, so +0/+N is None.
_LORD_SENTENCE_RE = re.compile(
    r"^(?P<other>other )?(?P<subj>[a-z][a-z ]*?) you control get "
    r"\+(?P<n>\d+)/\+\d+(?P<rest>.*)$", re.I)
_LORD_REFUSE_SUBJ = re.compile(
    r"\b(?:white|blue|black|red|green|multicolou?red|colou?rless|monocolou?red|"
    r"tokens?|nontoken|attacking|blocking|tapped|untapped|equipped|enchanted|"
    r"legendary|nonlegendary|commanders?|modified|outlaws?|each|target|your|that|"
    r"with|without|of)\b", re.I)
#: A condition AFTER the pump ("... as long as you control three or more
#: creatures", Jetmir) is a condition this model does not evaluate: refused.
_LORD_REFUSE_REST = re.compile(r"as long as|\bif\b|during|for each|until end of turn", re.I)
_LORD_KEYWORD_PREFIX = re.compile(
    r"^(?:(?:flying|first strike|double strike|deathtouch|lifelink|trample|vigilance|"
    r"haste|menace|reach|flash|defender|indestructible|hexproof|prowess|ward \{[^}]*\}"
    r")(?:, | )?)+(?=(?-i:[A-Z]))", re.I)


def static_lord(card):
    """None, or `{"n": power bonus, "types": [plural words] or None for every
    creature, "other": bool}` for a static "... you control get +N/+M" on the
    face that is cast. `types` are matched against a creature's type line by
    `lord_applies`."""
    text = (card.get("oracle_text") or "").split(" // ")[0]
    front_type = (card.get("type_line") or "").split(" // ")[0]
    if not text or "Instant" in front_type or "Sorcery" in front_type:
        return None
    for raw in re.split(r"(?:\n|(?<=[.)])\s+)", text):
        sentence = _LORD_KEYWORD_PREFIX.sub("", raw.strip())
        m = _LORD_SENTENCE_RE.match(sentence)
        if not m:
            continue
        if _LORD_REFUSE_REST.search(m.group("rest")):
            continue
        subj = m.group("subj").strip()
        if _LORD_REFUSE_SUBJ.search(subj):
            continue
        n = int(m.group("n"))
        if n <= 0:
            continue
        if re.fullmatch(r"creatures", subj, re.I):
            return {"n": n, "types": None, "other": bool(m.group("other"))}
        # "<Type> creatures", "<Types>", "<Types> and <Types>", "Eldrazi Spawn
        # creatures": each PHRASE is one type, matched word by word.
        subj = re.sub(r"\s+creatures$", "", subj, flags=re.I)
        phrases = [ph.split() for ph in re.split(r"\s+and\s+", subj) if ph.strip()]
        if not phrases or not all(w[0].isupper() or w.lower() in ("artifact", "land")
                                  for ph in phrases for w in ph):
            continue
        return {"n": n, "types": [" ".join(ph) for ph in phrases],
                "other": bool(m.group("other"))}
    return None


def lord_applies(lord, type_line):
    """Does `lord` pump a creature with this type line? A plural subject word
    ("Vampires", "Elves", "Wolves", "Aetherborn") matches a type it pluralises."""
    if lord["types"] is None:
        return True
    have = {t.lower() for t in re.split(r"[\s—-]+", type_line or "") if t}

    def word_ok(w):
        w = w.lower()
        return any(w in (t, t + "s", t + "es", t[:-1] + "ves", t[:-1] + "ies")
                   for t in have)
    # A phrase ("Eldrazi Spawn") matches only when EVERY word does.
    return any(all(word_ok(w) for w in phrase.split()) for phrase in lord["types"])


#: RITUALS (2026-10-05). "Rituals are not modeled" was a stated assumption for the
#: life of this file: a spell that adds mana produced 0 and was never cast. Swept
#: on the dump (Commander-legal instants and sorceries whose text adds mana): six
#: FIXED (Dark Ritual, Cabal Ritual, Seething Song, Desperate Ritual, Pyretic
#: Ritual, Channel the Suns) and eleven FOR EACH; of those the model can count
#: creatures you control (Battle Hymn), a creature type you control (Brightstone
#: Ritual's Goblins), cards in your hand (Inner Fire), and — on two AUTHORED rates
#: in config.py — an opponent's hand (Jeska's Will, Rousing Refrain) and their
#: tapped lands (Mana Geyser). The rest stay unmodelled and named.
#: A MODE MAY SIT INLINE (2026-11-27, Jeska's Will): the corpus writes "... instead. • Add {R} for
#: each card in target opponent's hand. • Exile ...", so a bullet starts a mode wherever it is.
_RITUAL_FIXED_RE = re.compile(r"(?:^|• )add ((?:\{[wubrgc]\})+)\.", re.I | re.M)
_RITUAL_EACH_RE = re.compile(r"(?:^|• )add \{([wubrgc])\} for each ([^.]+)\.", re.I | re.M)
#: Refused, not read: a ritual with an ADDITIONAL COST (Infernal Plunge, Culling the
#: Weak sacrifice a creature) or mana it may only spend on some spells (Geosurge).
_RITUAL_REFUSE_RE = re.compile(r"as an additional cost|spend this mana only", re.I)
_RITUAL_IMPULSE_RE = re.compile(r"exile the top (\w+) cards of your library\. "
                                r"you may play them this turn", re.I)


def ritual_profile(card):
    """None, or how much mana this instant/sorcery adds and on what it depends:
    `{"kind", "n"|"type", "colors", "impulse"}`. Kinds: `fixed` (n symbols),
    `creatures`, `typed` (a creature type you control), `hand` (cards in your
    hand), `opp_hand`, `opp_tapped_lands` (the two on authored rates)."""
    tl = (card.get("type_line") or "").split(" // ")[0]
    if "Instant" not in tl and "Sorcery" not in tl:
        return None
    text = (card.get("oracle_text") or "").split(" // ")[0]
    if _RITUAL_REFUSE_RE.search(text):
        return None
    imp = _RITUAL_IMPULSE_RE.search(text)
    impulse = 0
    if imp:
        w = imp.group(1).lower()
        impulse = int(w) if w.isdigit() else (_NUMBER_WORDS.get(w) or 0)
    m = _RITUAL_FIXED_RE.search(text)
    if m:
        syms = re.findall(r"\{([wubrgc])\}", m.group(1), re.I)
        return {"kind": "fixed", "n": len(syms),
                "colors": frozenset(s.upper() for s in syms if s.upper() != "C"),
                "impulse": impulse}
    m = _RITUAL_EACH_RE.search(text)
    if not m:
        return None
    color = frozenset() if m.group(1).upper() == "C" else frozenset({m.group(1).upper()})
    what = m.group(2).strip().lower()
    base = {"colors": color, "impulse": impulse}
    if what == "creature you control":
        return dict(base, kind="creatures")
    t = re.match(r"(\w+) (?:you control|on the battlefield)$", what)
    if t:
        return dict(base, kind="typed", type=t.group(1).capitalize())
    if what == "card in your hand":
        return dict(base, kind="hand")
    if what in ("card in target opponent's hand",):
        return dict(base, kind="opp_hand")
    if what == "tapped land your opponents control":
        return dict(base, kind="opp_tapped_lands")
    return None


#: WHAT A LAND PAYS IN THE GAME (2026-11-04), which is narrower than what `manabase.land_colors`
#: says it can make. That function answers a mana-base question and `mana_analysis` and `mana-fit`
#: read it; it is left alone. Read off the classify audit of sharknado, four shapes this loop was
#: crediting in full from the turn they landed:
#:   one_of      a Pathway is ONE of its faces, chosen as it is played, never both
#:   types       a Verge's second colour needs an Island or a Mountain
#:   artifact    Spire of Industry's five need an artifact
#:   colors      a filter (Rugged Prairie) needs a source of its own colours to run
#: Gemstone Caverns' colours need a luck counter, from an opening hand on the draw and a card
#: exiled: read as {C}, a floor. Corpus sweep of 1,274 lands: 10 Pathways, 10 hybrid filters, 15
#: on a basic type (the seven Verges, the four Tainted lands, Nimbus Maze and kin), Spire, Caverns.
#: A filter's mana past one is not read: a floor.
_LAND_GATED_MODE_RE = re.compile(
    r"\{T\}[^:\n]*: ?Add ([^.\n]+)\.\s*Activate only if you control (an? [^.\n]+)", re.I)
_LAND_FILTER_RE = re.compile(r"\{([WUBRG])/([WUBRG])\}, \{T\}: Add ([^.\n]+)", re.I)


#: A NONLAND ROCK WHOSE ONLY MANA NEEDS A CREATURE TYPE (2026-11-28, Mox Jasper: "{T}: Add one
#: mana of any color. Activate only if you control a Dragon."). It read as a free Arcane Signet
#: from turn one. Corpus sweep of nonland "Add …. Activate only if you control a/an …": three
#: cards. Mox Jasper is gated on a type; Fanatic of Rhonas and Whisperer of the Wilds tap for {G}
#: unconditionally and only their ferocious mode is gated (power 4, not a type), which is unread.
_ROCK_TYPE_GATE_RE = re.compile(
    r"\{T\}[^:\n]*: ?Add ([^.\n]+)\.\s*Activate only if you control an? ([A-Z][a-z]+)\.", re.M)


#: A SPELL THAT PUTS LANDS ONTO THE BATTLEFIELD (2026-11-28, ur-dragon: Farseek, Nature's Lore and
#: Skyshroud Claim read as cards that do nothing -- the tutor reader left land fetches to "the
#: land-ramp channel", which was never built). The spell's OWN effect only (`\A`), an instant or a
#: sorcery. Corpus sweep: 39 cards (Rampant Growth, Cultivate, Kodama's Reach, Explosive
#: Vegetation, Farseek, Nature's Lore, Skyshroud Claim, Three Visits, Nissa's Renewal ...). A land
#: put in tapped (most) pays from the next turn; one put in untapped is read the same way, a floor.
#: Riders (a Clue, a Spawn, bolster, life) are not read.
_LAND_RAMP_RE = re.compile(
    r"\ASearch your library for (up to (?:one|two|three)|an?|one|two) "
    r"((?:basic land|land|Forest|Plains|Island|Swamp|Mountain)[\w ,'/-]{0,80}?)cards?"
    r"(?: with [^,.]{0,40})?(?:,| and)[^.]{0,80}?put (?:it|them|that card|those cards|one of them|both|one) "
    r"onto the battlefield( tapped)?", re.I)
#: Corpus sweep 2026-12-16: four more spells read, Harrow, Entish Restoration (its "power 4 or
#: greater" third land is not read, a floor), Cycle of Renewal, Roiling Regrowth. Springbloom
#: Druid (an entry trigger) and Myriad Landscape (a land's activation) are not read; a land for a
#: land (Crop Rotation, Renewal) gains nothing and is left unread.
_LAND_RAMP_SAC_RE = re.compile(
    r"\A\s*(?:As an additional cost to cast this spell, sacrifice a land|Sacrifice a land)\.\s*",
    re.I)
_LAND_RAMP_N = {"a": 1, "an": 1, "one": 1, "two": 2, "up to one": 1, "up to two": 2, "up to three": 3}
#: A LAND FROM HAND (2026-12-18, Glarb, R&D Q104: Growth Spiral read as a cantrip and nothing
#: else). The spell's own, unconditional sentence: "You may put a land card from your hand onto
#: the battlefield" or "You may play an additional land this turn" -- both are one more land
#: this turn from the hand. Corpus sweep that day, instants and sorceries: Growth Spiral, Eureka
#: Moment, Embrace the Paradox and Lessons from Life (tapped, read the same: a floor), Explore,
#: Urban Evolution, Scale the Heights ("up to one target"), Escape to the Wilds (its exile-play
#: half unread), Summer Bloom ("up to three"). NOT read: a spell that needs a target the goldfish
#: cannot give (Broken Bond, Swell of Growth, Enter the Unknown), a mode (Atarka's Command), a
#: kicker (Joint Exploration), an adventure half (Plant Beans, Till and Tend, Tail the Suspect).
#: The 40-odd permanents that say it (Uro, Arboreal Grazer, Burgeoning, Walking Atlas ...) are a
#: trigger or an activation, not this channel.
_HAND_LAND_RE = re.compile(
    r"(?:\A|[.]\s+)You may (?:put an? (?:basic )?land card from your hand onto the battlefield"
    r"(?: tapped)?|play (an|two|three|up to two|up to three) additional lands? this turn)\.", re.I)
_HAND_LAND_N = {"an": 1, "two": 2, "three": 3, "up to two": 2, "up to three": 3}


def _hand_land(card, text):
    """How many lands the spell puts from hand onto the battlefield, else 0."""
    tl = card.get("type_line") or ""
    if "Creature" in tl or "//" in tl:
        return 0                                   # an adventure half is not the card cast
    if re.search(r"\bchoose (?:one|two)\b|\bkicked\b|\bif this spell was\b", text, re.I):
        return 0
    if re.search(r"\btarget\b", re.sub(r"\bup to one target\b", "", text, flags=re.I), re.I):
        return 0                                   # no target to give it: never castable here
    m = _HAND_LAND_RE.search(text)
    if not m:
        return 0
    return _HAND_LAND_N[m.group(1).lower()] if m.group(1) else 1


def land_ramp(card):
    """`{"bf", "hand", "kind"}` for a land-ramp spell, else None. `kind` is "basic", "land" or a
    tuple of basic land types the search names."""
    if not re.search(r"\b(Instant|Sorcery)\b", card.get("type_line") or ""):
        return None
    text = _REMINDER_RE.sub(" ", card.get("oracle_text") or "")
    # A LAND SACRIFICED FIRST (2026-12-16, R&D Q063/Q064): Harrow's additional cost, or Entish
    # Restoration's opening "Sacrifice a land." Read the search after it; the land it costs
    # leaves the battlefield (`sac_land`).
    sac = _LAND_RAMP_SAC_RE.match(text)
    if sac:
        text = text[sac.end():]
    m = _LAND_RAMP_RE.search(text)
    if not m:
        n_hand = 0 if sac else _hand_land(card, text)
        return ({"bf": 0, "hand": 0, "kind": None, "sac_land": 0, "from_hand": n_hand}
                if n_hand else None)
    n = _LAND_RAMP_N[m.group(1).lower()]
    bf, hand = n, 0
    if re.search(r"put one onto the battlefield[^.]{0,20}? and the other into your hand", text, re.I):
        bf, hand = 1, n - 1
    what = m.group(2)
    types = tuple(t for t in ("Plains", "Island", "Swamp", "Mountain", "Forest") if t in what)
    kind = "basic" if "basic land" in what.lower() else (types or "land")
    if sac and bf <= 1:
        return None     # one land for one (Crop Rotation, Renewal) is not ramp: not cast as ramp
    return {"bf": bf, "hand": hand, "kind": kind, "sac_land": 1 if sac else 0}


#: AN ENTRY TRIGGER FIRES AGAIN (2026-11-28, ur-dragon's Panharmonicon). A creature entering
#: triggers each of our permanents' entry triggers one more time per copy: Scourge of Valkas,
#: Terror of the Peaks, Miirym, Dragon Tempest. Corpus sweep of "entering causes a triggered
#: ability": Panharmonicon, Elesh Norn (Mother of Machines), Virtue of Knowledge, Yarok -- a
#: creature entering counts for all four. Ancient Greenwarden (lands), Naban (Wizards) and Strict
#: Proctor (a tax) are not this. The ENTERING creature's own entry triggers are not doubled here,
#: nor an arrival draw: a floor.
#: ROAMING THRONE (2026-12-16, R&D Q056): "If a triggered ability of another creature you
#: control of the chosen type triggers, it triggers an additional time." Not Panharmonicon:
#: it doubles ANY trigger of a creature of the deck's chosen type -- Gishath's combat reveal,
#: a Dinosaur's entry discover, an entry payoff, an arrival draw -- and nothing else's.
#: "Do this only once each turn" (Pantlaza) and a once-a-turn arrival draw stay once: the
#: second trigger resolves and does nothing. A floor, and stated.
_TYPE_TRIGGER_DOUBLER_RE = re.compile(
    r"If a triggered ability of another creature you control of the chosen type triggers, "
    r"it triggers an additional time", re.I)
_ETB_TRIGGER_DOUBLER_RE = re.compile(
    r"If (?:an artifact or creature|a permanent|a creature) entering causes a triggered ability of "
    r"a permanent you control to trigger, that ability triggers an additional time", re.I)


#: SNEAK ATTACK (2026-11-28, ur-dragon): "{R}: You may put a creature card from your hand onto the
#: battlefield. That creature gains haste. Sacrifice the creature at the beginning of the next end
#: step." Corpus sweep: Sneak Attack alone in this exact form (Through the Breach is a one-shot
#: instant; Kiki-Jiki and Kiki variants copy). Read as its body only: the creature's own text
#: (its entry trigger, its attack trigger, its statics) is not registered, a floor; the entry
#: triggers of what is already out fire.
_SNEAK_ATTACK_RE = re.compile(
    r"\{R\}: You may put a creature card from your hand onto the battlefield\. That creature gains "
    r"haste\. Sacrifice the creature at the beginning of the next end step", re.I)
#: THE DRAGONSTORM CYCLE'S ENTRY (2026-11-28, Breaching Dragonstorm): exile to the first nonland
#: card and cast it free at mana value N or less, else to hand -- read as discover N (the one
#: difference, a card over N goes to hand rather than being passed, does not arise below 9).
#: ETALI, PRIMAL CONQUEROR (2026-11-29, Gishath chimil-v1): "When Etali enters, each player exiles
#: cards from the top of their library until they exile a nonland card. You may cast any number of
#: spells from among the nonland cards exiled this way without paying their mana costs." It read as
#: a vanilla 7/7. OUR half is read: one walk of our library, the hit cast free when the dispatcher
#: can resolve it; a hit it cannot resolve STAYS EXILED (never to hand), and so do the lands above
#: it. The OPPONENTS' halves are not: the goldfish has no opponents' libraries -- a floor, named.
#: Corpus sweep 2026-11-29: Etali alone.
_ETB_EXILE_CAST_EACH_RE = re.compile(
    r"When [^.]{1,40} enters, each player exiles cards from the top of their library until they "
    r"exile a nonland card\. You may cast any number of spells from among the nonland cards exiled "
    r"this way without paying their mana costs", re.I)
_ETB_DISCOVER_ANY_RE = re.compile(
    r"When this \w+ enters, exile cards from the top of your library until you exile a nonland "
    r"card\. You may cast it without paying its mana cost if that spell's mana value is (\d+) or less", re.I)
#: "When a Dragon you control enters, return this enchantment to its owner's hand" -- the
#: Dragonstorm cycle's rebuy. A Dragon TOKEN carries no type line here and does not return it: a floor.
_REBUY_ON_DRAGON_RE = re.compile(
    r"When a Dragon you control enters, return this \w+ to its owner's hand", re.I)


#: TIAMAT (2026-11-28, ur-dragon): "When Tiamat enters, if you cast it, search your library for up to
#: five Dragon cards not named Tiamat that each have different names ... put them into your hand".
#: Corpus sweep of a creature whose entry fetches several cards to hand: Tiamat, and two that fetch
#: lands (Fblthp, Vorinclex -- not this). Each fetch is the tutor policy's pick (the missing colour
#: for Call the Spirit Dragons first), on a CAST only.
_ETB_TUTOR_DRAGONS_RE = re.compile(
    r"When [^.]{0,40}? enters, if you cast it, search your library for up to (\w+) Dragon cards", re.I)
_WORD_N = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def mana_gate(card):
    """The creature type a nonland rock's ONLY mana ability needs, or None."""
    text = _REMINDER_RE.sub(" ", card.get("oracle_text") or "")
    if "Land" in (card.get("type_line") or ""):
        return None
    m = _ROCK_TYPE_GATE_RE.search(text)
    if not m or re.search(r"\bAdd\b", text[:m.start()]):
        return None
    return m.group(2)


def land_gate(card):
    """How this land's colours depend on the board. `None` for a plain land; else
    `{"base", "gated", "types", "artifact", "colors", "one_of"}`."""
    text = _REMINDER_RE.sub(" ", card.get("oracle_text") or "")
    type_line = card.get("type_line") or ""
    if "Land" not in type_line:
        return None
    gate = {"base": frozenset(), "gated": frozenset(), "types": (), "artifact": False,
            "colors": frozenset(), "one_of": False}
    if card.get("layout") == "modal_dfc" and type_line.count("Land") >= 2:
        return dict(gate, one_of=True)
    if re.search(r"luck counter", text, re.I):
        return gate
    _sym = lambda clause: frozenset(c.upper() for c in re.findall(r"\{([wubrg])\}", clause, re.I))
    _any = lambda clause: frozenset("WUBRG") if "any color" in clause.lower() else _sym(clause)
    m = _LAND_GATED_MODE_RE.search(text)
    if m:
        head = text[:m.start()]
        base = _sym(" ".join(re.findall(r"add[^.\n]*", head, re.I)))
        cond = m.group(2)
        if re.search(r"\bartifact\b", cond, re.I):
            return dict(gate, base=base, gated=_any(m.group(1)), artifact=True)
        types = tuple(w for w in re.findall(r"\b(Plains|Island|Swamp|Mountain|Forest)\b", cond))
        if types:
            return dict(gate, base=base, gated=_any(m.group(1)), types=types)
        return None
    f = _LAND_FILTER_RE.search(text)
    if f:
        return dict(gate, gated=_sym(f.group(3)),
                    colors=frozenset((f.group(1).upper(), f.group(2).upper())))
    return None


#: POWER THAT IS READ, NOT PRINTED (2026-11-04). `_stat("*")` is 0, so Psychosis Crawler swung
#: for nothing with seven cards in hand and Rielle stayed at 0 with a full graveyard. Sweep: 17
#: corpus cards word it on the hand, Glamdring and Rielle on the graveyard's spells (Glamdring
#: is an Equipment and is not a creature here).
_POWER_HAND_RE = re.compile(
    r"power (?:and toughness are each|is) equal to the number of cards in your hand", re.I)
_POWER_YARD_SPELLS_RE = re.compile(
    r"gets \+1/\+0 for each instant and sorcery card in your graveyard", re.I)
#: THE GRAVEYARD'S CREATURE CARDS (2026-12-14, the pilot: "Jarad... can get big pretty quick with
#: the right milling/discard"). Sweep: 12 corpus creatures (Jarad, Fiend Artisan, Revenant,
#: Boneyard Wurm, Splinterfright, Wight of the Reliquary ...); a two-faced card is not read (the
#: match on Bloodsworn Squire is its back face).
_POWER_YARD_CREATURES_RE = re.compile(
    r"gets \+1/\+1 for each creature card in your graveyard"
    r"|(?:power and toughness are each|power is) equal to the number of creature cards in your "
    r"graveyard", re.I)
_PROWESS_RE = re.compile(_KEYWORD_NOT_GRANTED + r"\bprowess\b", re.I)
_VIGILANCE_RE = re.compile(_KEYWORD_NOT_GRANTED + r"\bvigilance\b", re.I)
#: Its own trample (2026-12-13), read only where something blocks: a stress test's chump.
_TRAMPLE_RE = re.compile(_KEYWORD_NOT_GRANTED + r"\btrample\b", re.I)


def power_scales(card):
    """What a creature's power counts, or None for printed power."""
    text = card.get("oracle_text", "") or ""
    if _POWER_HAND_RE.search(text):
        return "hand"
    if _POWER_YARD_SPELLS_RE.search(text):
        return "yard_spells"
    if _POWER_YARD_CREATURES_RE.search(text) and " // " not in (card.get("name") or ""):
        return "yard_creatures"
    return None


#: THE PERMANENTS THAT DO THEIR WORK ON A CAST, AN EQUIP OR AN ACTIVATION (2026-11-04). Every
#: one of these was named in a target group, so `model-coverage` called it seen, and no casting
#: loop ever selected it. `engine_profile` holds the readers in one place, because a card that
#: is read here must also be taught to `_engine_permanent` and `never_cast`.
_CYCLING_RE = re.compile(r"(?:^|[\s.])Cycling ((?:\{[^}]+\})+)")
_CYCLE_DAMAGE_RE = re.compile(
    r"when you cycle this card, it deals (\d+) damage to each opponent", re.I)
_FLASHBACK_RE = re.compile(r"\bFlashback ((?:\{[^}]+\})+)")
#: WARP (2026-12-07, Starwinder, sharknado study 059): "You may cast this card from your hand by
#: paying [cost] rather than its mana cost"; the permanent is exiled at the beginning of the next
#: end step and its owner may cast it from exile, for its MANA COST, on a later turn (CR
#: 702.185a). Corpus sweep 2026-12-07: 36 cards, none in the fleet.
_WARP_RE = re.compile(r"(?:^|[\s.])Warp ((?:\{[^}]+\})+)")
_CAST_LOOT_DRAW_FIRST_RE = re.compile(
    r"whenever you cast a noncreature spell, you may draw a card\. if you do, discard a card", re.I)
_CAST_LOOT_DISCARD_FIRST_RE = re.compile(
    r"whenever you cast a noncreature spell, you may discard a card\. if you do, draw a card", re.I)
_CAST_TEAM_PUMP_RE = re.compile(
    r"whenever you cast a noncreature spell, creatures you control get \+(\d+)/\+\d+ until end of turn", re.I)
_CAST_TOKEN_X_RE = re.compile(
    r"whenever you cast (a noncreature|an instant or sorcery) spell, create an X/X [^.]*?creature token"
    r"[^.]*?where X is that spell's mana value", re.I)
_CAST_DOUBLE_STRIKE_RE = re.compile(
    r"whenever you cast a noncreature spell, you may pay ((?:\{[^}]+\})+)\. "
    r"if you do, target creature gains double strike until end of turn", re.I)
_DRAW_PUMP_RE = re.compile(
    r"creatures you control get \+X/\+X, where X is the number of cards you've drawn this turn", re.I)
_EQUIP_HASTE_RE = re.compile(r"equipped creature (?:gets [^.]*? and )?has [^.]*?\bhaste\b", re.I)
#: "Reconfigure {2}" attaches an Equipment creature the same way (Lizard Blades, 2026-11-06).
_EQUIP_COST_RE = re.compile(r"\b(?:Equip|Reconfigure) ((?:\{[^}]+\})+)")
_COPY_ENTRY_RE = re.compile(
    r"you may have this (?:artifact|enchantment|creature) enter as a copy of any "
    r"(artifact or enchantment|nonland permanent)", re.I)
#: CALL THE SPIRIT DRAGONS (2026-11-27): "At the beginning of your upkeep, for each color, put a
#: +1/+1 counter on a Dragon you control of that color. If you put +1/+1 counters on five Dragons
#: this way, you win the game."
_SPIRIT_DRAGONS_WIN_RE = re.compile(
    r"for each colou?r, put a \+1/\+1 counter on a Dragon you control of that colou?r\. If you put "
    r"\+1/\+1 counters on five Dragons this way, you win the game", re.I)
#: OCELOT PRIDE (2026-11-27), the only card with either clause: "At the beginning of your end step,
#: if you gained life this turn, create a 1/1 white Cat creature token. Then if you have the city's
#: blessing, for each token you control that entered this turn, create a token that's a copy of it."
#: CHIMIL, THE INNER SUN (2026-11-27), the one card: "At the beginning of your end step, discover 5."
#: AN EXTRA LAND DROP (2026-11-27, Wayward Swordtooth; also Exploration, Azusa (two), Oracle of
#: Mul Daya, Dryad of the Ilysian Grove...): "You may play an additional land on each of your
#: turns." A Class's later levels are cut off before the read.
#: OMINOUS SEAS (2026-11-27), the one card: "Whenever you draw a card, put a foreshadow counter on
#: this enchantment. Remove eight foreshadow counters from this enchantment: Create an 8/8 blue
#: Kraken creature token."
#: BELLADONNA TOOK (2026-11-27), the one card: "Whenever a token you control enters, you gain 1 life
#: if this is the first time this ability has resolved this turn. If it's the second time, draw a
#: card. If it's the third time, put a +1/+1 counter on each creature you control."
#: A TOKEN ANTHEM (2026-11-27, Intangible Virtue; Phantom General, The Brewing Chef...): "Creature
#: tokens you control get +1/+1".
_TOKEN_ANTHEM_RE = re.compile(r"(?:^|\. )creature tokens you control get \+(\d+)/\+(\d+)", re.I)
#: DIVINE VISITATION (2026-11-27), the one card: "If one or more creature tokens would be created under
#: your control, that many 4/4 white Angel creature tokens with flying and vigilance are created
#: instead."
_TOKEN_REPLACE_RE = re.compile(
    r"if one or more creature tokens would be created under your control, that many (\d+)/(\d+) "
    r"(\w+) (\w+) creature tokens( with flying)?", re.I)
_TOKEN_ENTRY_LADDER_RE = re.compile(
    r"whenever a token you control enters, you gain 1 life if this is the first time this ability "
    r"has resolved this turn\. if it.s the second time, draw a card\. if it.s the third time, put a "
    r"\+1/\+1 counter on each creature you control", re.I)
_DRAW_COUNTER_TOKEN_RE = re.compile(
    r"whenever you draw a card, put an? (\w+) counter on this (?:enchantment|artifact)\. remove "
    r"(\w+) \1 counters from this (?:enchantment|artifact): create an? (\d+)/(\d+) (\w+) (\w+) "
    r"creature token", re.I)
_EXTRA_LAND_DROP_RE = re.compile(
    r"you may play (an|two) additional lands? on each of your turns", re.I)
_END_STEP_DISCOVER_RE = re.compile(r"at the beginning of your end step, discover (\d+)", re.I)
#: A PERMANENT'S DISCOVER (2026-12-08, gishath study 021). Corpus sweep that day: 27 permanents
#: say "discover"; four shapes are read here, the rest are named and dark.
#:   ENTRY, "When this <type> enters, [if you cast it,] discover N": Trumpeting Carnosaur (5),
#:     Geological Appraiser (3, cast only), Etali's Favor (3). The free cast and the put-onto
#:     (Gishath's reveal) both fire it, the cast-only clause only the cast.
#:   PANTLAZA, SUN-FAVORED, the one card: "Whenever Pantlaza or another Dinosaur you control
#:     enters, you may discover X, where X is that creature's toughness. Do this only once each
#:     turn." A Dinosaur TOKEN carries no toughness the entry path keeps: a floor.
#:   CURATOR OF SUN'S CREATION, the one card: "Whenever you discover, discover again for the same
#:     value. This ability triggers only once each turn."
#:   THE HIDDEN CAVES (Nursery, Volcano, Courtyard, Cataract, Necropolis): "{4}{C}, {T}, Sacrifice
#:     this land: Discover 4. Activate only as a sorcery." Spent after combat on mana the turn
#:     did not use, under the rock-and-land sacrifice rule (ROCK_SAC_MIN_MANA, AUTHORED).
#: DARK, named: a death's discover (Dinosaur Egg, Primordial Gnawer, Digsite Conservator — the
#: goldfish has no removal and no wipe), an attack's or a hit's (Caparocti, Scalesoul Gnome, Aloy),
#: an activation off the yard or counters (Ellie and Alan, Buried Treasure, Long-Range Sensor,
#: Swashbuckler's Whip), a cast trigger's (Monstrous Vortex), Franklin Richards, Quintorius Kand.
#: PREPARED (2026-12-09, meren study 039). "This creature enters prepared. (While it's prepared,
#: you may cast a copy of its spell. Doing so unprepares it.)" Corpus sweep that day: 75 cards
#: say "prepared"; ONE is read -- a creature that ENTERS prepared and whose spell face returns a
#: CREATURE card from the graveyard to hand: Cheerful Osteomancer // Raise Dead. Every entry
#: prepares it again, so a creature Meren returns recharges. DARK, named: the other 74 (their
#: spell faces -- Regrowth on Emeritus of Abundance returns ANY card, which the yard model does not
#: hold; Reanimate on Grave Researcher; Demonic Tutor; Seething Song...), and every "becomes
#: prepared" trigger.
_ENTERS_PREPARED_RE = re.compile(r"\benters prepared\b", re.I)
_PREPARED_REGROW_CREATURE_RE = re.compile(
    r"^\s*Return target creature card from your graveyard to your hand\.?\s*$", re.I)
#: MONSTROUS VORTEX (2026-12-15, the pilot: "fix the blind spots on Caparocti and Monstrous
#: Vortex"): "Whenever you cast a creature spell with power 5 or greater, discover X, where X is
#: that spell's mana value." Fired at every creature cast, paid or free and the commander's
#: (`goldfish_turn._cast_discover`); printed power. Corpus sweep: the one card.
#: DESCENDANTS' PATH (2026-12-15, the pilot's yes): "At the beginning of your upkeep, reveal the
#: top card of your library. If it's a creature card that shares a creature type with a creature
#: you control, you may cast it without paying its mana cost. If you don't cast it, put it on the
#: bottom of your library." Corpus sweep: the one card.
_UPKEEP_REVEAL_CAST_RE = re.compile(
    r"At the beginning of your upkeep, reveal the top card of your library\. If it's a creature "
    r"card that shares a creature type with a creature you control, you may cast it without "
    r"paying its mana cost", re.I)
_CAST_POWER_DISCOVER_RE = re.compile(
    r"Whenever you cast a creature spell with power (\d+) or greater, discover X, where X is "
    r"that spell's mana value", re.I)
_ETB_DISCOVER_RE = re.compile(r"When this \w+ enters, (if you cast it, )?discover (\d+)\.", re.I)
_DINO_ENTER_DISCOVER_RE = re.compile(
    r"Whenever [^.]{1,40} or another Dinosaur you control enters, you may discover X, where X is "
    r"that creature's toughness\. Do this only once each turn", re.I)
_DISCOVER_AGAIN_RE = re.compile(
    r"Whenever you discover, discover again for the same value\. This ability triggers only once "
    r"each turn", re.I)
_CAVE_DISCOVER_RE = re.compile(
    r"((?:\{[^}]+\})+), \{T\}, Sacrifice this land: Discover (\d+)\. Activate only as a sorcery",
    re.I)
_END_STEP_LIFE_TOKEN_RE = re.compile(
    r"at the beginning of your end step, if you gained life this turn, create (?:a|an|one) "
    r"(\d+)/(\d+) (\w+) (\w+) creature token", re.I)
_END_STEP_TOKEN_COPY_RE = re.compile(
    r"for each token you control that entered (?:the battlefield )?this turn, create a token "
    r"that.s a copy of it", re.I)
_LOYALTY_LOOT_RE = re.compile(r"\+\d+: Draw a card, then discard a card", re.I)
_ACTIVATION_DISCOUNT_RE = re.compile(
    r"abilities you activate that aren't mana abilities cost \{(\d+)\} less to activate", re.I)
#: Narset, Jeskai Waymaster: the wheel at the end of a turn that cast spells (2026-11-04).
_END_STEP_WHEEL_RE = re.compile(
    r"at the beginning of your end step, you may discard your hand\. if you do, draw cards equal to "
    r"the number of spells you've cast this turn", re.I)
_FREE_WITH_COMMANDER_RE = re.compile(
    r"if you control a commander, you may cast this spell without paying its mana cost", re.I)


#: PLAY FROM THE TOP (2026-12-17, Glarb): "You may play lands from the top of your library"
#: (Courser of Kruphix, Oracle of Mul Daya, Augur of Autumn), with what may also be CAST from
#: there: Glarb's "spells with mana value 4 or greater", a solved Case's "creature and
#: enchantment spells". Augur's coven half is a condition the model does not track: lands only.
_TOP_PLAY_RE = re.compile(r"you may play lands(?: and cast (?P<what>[^.]*?))? from the top of your library",
                          re.IGNORECASE)
_TOP_MV_RE = re.compile(r"spells with mana value (\d+) or greater", re.IGNORECASE)
_SOLVE_LANDS_RE = re.compile(r"to solve\s*[\u2014-]\s*you control (\w+) or more lands", re.IGNORECASE)


#: THE LANDS IN THE GRAVEYARD (2026-12-17, Glarb, `model_lands`): "You may play lands from your
#: graveyard" (Crucible of Worlds, Ramunap Excavator, Icetill Explorer, Ancient Greenwarden);
#: Life from the Loam's "Return up to three target land cards from your graveyard to your hand";
#: a bare "{T}: Surveil N" (Glarb). A condition the model does not track refuses the read.
_YARD_LANDS_RE = re.compile(r"you may play lands from your graveyard", re.IGNORECASE)
_LAND_REGROWTH_RE = re.compile(r"return up to (\w+) target land cards? from your graveyard to your hand",
                               re.IGNORECASE)
_TAP_SURVEIL_RE = re.compile(r"(?:^|\n|[.)]\s+)\{T\}: Surveil (\d+)\.", re.IGNORECASE)


def _conditioned(text, start):
    """Whether the sentence a permission sits in carries a condition the model does not track."""
    sentence = text[text.rfind(".", 0, start) + 1:start].lower()
    return "as long as" in sentence or "until end of turn" in sentence or "during" in sentence


def land_yard_profile(text):
    """`{"play", "regrowth", "tap_surveil"}`: lands may be played from the graveyard; how many
    land cards a spell returns to hand; the N of a bare "{T}: Surveil N"."""
    text = text or ""
    m = _YARD_LANDS_RE.search(text)
    play = bool(m) and not _conditioned(text, m.start())
    r = _LAND_REGROWTH_RE.search(text)
    regrowth = 0
    if r:
        w = r.group(1).lower()
        regrowth = _NUMBER_WORDS.get(w) or (int(w) if w.isdigit() else 0)
    t = _TAP_SURVEIL_RE.search(text)
    return {"play": play, "regrowth": regrowth, "tap_surveil": int(t.group(1)) if t else 0}


#: THE LANDFALL PAYOFFS (2026-12-17, Glarb, `model_lands`): what one event is worth, read from the
#: card. Four triggers: a land entering (landfall; Field of the Dead's "this land or another
#: land"), a land going to the graveyard from the battlefield (Titania: a cracked fetch), cards
#: leaving the graveyard (Teval: a land replayed from there), land cards reaching the graveyard
#: (The Gitrog Monster). Greenwarden doubles the first; Avenger's entry counts the lands.
_LF_TRIGGERS = (
    ("landfall", re.compile(r"whenever (?:a land|one or more lands|this land or another land) (?:you control )?"
                            r"enters?(?: the battlefield)?(?: under your control)?,(?P<body>[^.]*)\.", re.I)),
    ("crack", re.compile(r"whenever a land you control is put into a graveyard from the battlefield,"
                         r"(?P<body>[^.]*)\.", re.I)),
    ("yard_leave", re.compile(r"whenever one or more cards leave your graveyard,(?P<body>[^.]*)\.", re.I)),
    ("land_to_yard", re.compile(r"whenever one or more land cards are put into your graveyard from anywhere,"
                                r"(?P<body>[^.]*)\.", re.I)),
)
_LF_TOKEN_RE = re.compile(r"create (?P<n>a|an|one|two|three|\d+) (?P<p>\d+)/(?P<t>\d+) (?P<desc>[^.]*?) creature tokens?",
                          re.I)
_LF_DRAW_RE = re.compile(r"\bdraw (a|one|two|\d+) cards?", re.I)
_LF_DRAIN_RE = re.compile(r"(?:target player|each opponent|target opponent) loses? (\w+) life", re.I)
_LF_MANA_RE = re.compile(r"\badd (one|two|three|\d+) mana\b", re.I)
_LF_MILL_RE = re.compile(r"\bmill (a|one|two|three|\d+) cards?", re.I)
_LF_PUMP_RE = re.compile(r"put a \+1/\+1 counter on each (\w+) creature you control", re.I)
_LF_NAMES_RE = re.compile(r"if you control (\w+) or more lands with different names", re.I)
_LF_SELF_COUNTERS_RE = re.compile(r"^\s*if you do, put (\w+) \+1/\+1 counters? on ", re.I)
_LF_DOUBLER_RE = re.compile(r"if a land entering causes a triggered ability of a permanent you control to "
                            r"trigger, that ability triggers an additional time", re.I)
_LF_ETB_PER_LAND_RE = re.compile(r"when (?:this creature|[^,.]{1,40}) enters, create a (\d+)/(\d+) [^.]*?(\w+) "
                                 r"creature token for each land you control", re.I)


def _lf_n(word):
    w = (word or "").lower()
    return {"a": 1, "an": 1}.get(w) or _NUMBER_WORDS.get(w) or (int(w) if w.isdigit() else 0)


def landfall_profile(text):
    """The card's land-event payoffs, or None: `{"triggers": [{on, token, draw, drain, mana, mill,
    pump, names, self_counters}], "doubler", "etb_per_land"}`. A trigger whose effect reads none
    of these is kept with nothing in it, so coverage can still name the card as a payoff."""
    text = text or ""
    trigs = []
    for on, rx in _LF_TRIGGERS:
        for m in rx.finditer(text):
            b = m.group("body")
            tk = _LF_TOKEN_RE.search(b)
            nm = _LF_NAMES_RE.search(b)
            sc = _LF_SELF_COUNTERS_RE.search(text[m.end():m.end() + 80])
            trigs.append({
                "on": on,
                "token": ({"n": _lf_n(tk.group("n")), "power": int(tk.group("p")),
                           "toughness": int(tk.group("t")), "type": tk.group("desc").split()[-1]}
                          if tk else None),
                "draw": _lf_n(_LF_DRAW_RE.search(b).group(1)) if _LF_DRAW_RE.search(b) else 0,
                "drain": _lf_n(_LF_DRAIN_RE.search(b).group(1)) if _LF_DRAIN_RE.search(b) else 0,
                "mana": _lf_n(_LF_MANA_RE.search(b).group(1)) if _LF_MANA_RE.search(b) else 0,
                "mill": _lf_n(_LF_MILL_RE.search(b).group(1)) if _LF_MILL_RE.search(b) else 0,
                "pump": _LF_PUMP_RE.search(b).group(1) if _LF_PUMP_RE.search(b) else None,
                "names": _lf_n(nm.group(1)) if nm else None,
                "self_counters": _lf_n(sc.group(1)) if sc else 0,
            })
    ep = _LF_ETB_PER_LAND_RE.search(text)
    out = {"triggers": trigs, "doubler": bool(_LF_DOUBLER_RE.search(text)),
           "etb_per_land": ({"power": int(ep.group(1)), "toughness": int(ep.group(2)), "type": ep.group(3)}
                            if ep else None)}
    return out if (trigs or out["doubler"] or out["etb_per_land"]) else None


#: LANDS BACK FROM THE GRAVEYARD TO THE BATTLEFIELD (2026-12-17, Glarb's big turn, `model_lands`):
#: "return all land cards" (Splendid Reclamation, Lumra, Aftermath Analyst, World Shaper) or one
#: "target land card" (Titania, Quarry Beetle). Read on a cast, an entry (with the mill that comes
#: first: Lumra's four) or a sacrifice ability (Analyst). A death (World Shaper) is NOT read: nothing
#: here kills it, so a read it never pays would call the card seen. An attack, an upkeep, a saga
#: chapter or a discard is not read either.
_RET_RE = re.compile(r"return (?P<all>all land cards|(?:up to one )?target land card) from your graveyard to the "
                     r"battlefield", re.I)
_RET_MILL_RE = re.compile(r"\bmill (\w+) cards?", re.I)


def land_return_profile(text, type_line=""):
    """`{"when", "all", "mill_first", "sac_cost"}` or None."""
    text = text or ""
    m = _RET_RE.search(text)
    if not m:
        return None
    window = text[max(0, m.start() - 90):m.start()]
    low = window.lower()
    is_all = m.group("all").lower().startswith("all")
    mill = _RET_MILL_RE.search(window)
    mill_first = 0
    if mill:
        w = mill.group(1).lower()
        mill_first = _NUMBER_WORDS.get(w) or (int(w) if w.isdigit() else 0)
    sentence = text[text.rfind(".", 0, m.start()) + 1:m.start()]
    if re.search(r"\bwhen [^.]*\bdies\b", low):
        return None
    if re.search(r"sacrifice this creature:\s*$", sentence, re.I):
        cost = sentence[:sentence.lower().rfind("sacrifice")]
        return {"when": "sac", "all": is_all, "mill_first": 0,
                "sac_cost": _activation_cost(cost.strip().rstrip(","))}
    if re.search(r"\bwhen [^.,]{1,40} enters\b", low) and not re.search(r"\bwhenever\b|\battacks\b", low[-60:]):
        return {"when": "etb", "all": is_all, "mill_first": mill_first, "sac_cost": None}
    tl = (type_line or "").split("//")[0]
    if ("Instant" in tl or "Sorcery" in tl) and not re.search(r"\bwhen|\bwhenever|\bat the beginning", sentence, re.I):
        return {"when": "cast", "all": is_all, "mill_first": 0, "sac_cost": None}
    return None


def top_play_profile(text):
    """`{"cast", "solve_lands"}` for a card that lets lands be played off the top, else None.
    `cast` is None (lands only), `{"min_mv": N}` or `{"types": [...]}`; `solve_lands` is the
    land count a Case is solved at (its play-from-the-top half is the solved one), else None."""
    m = _TOP_PLAY_RE.search(text or "")
    if not m:
        return None
    # A CONDITION THE MODEL DOES NOT TRACK refuses the read (None, a floor): "As long as …"
    # (Verge Rangers, The Reality Chip), "Until end of turn" (The Belligerent's attack), a Case
    # solved by something other than a land count (Lost Witness), and a ban on the hand
    # (Experimental Frenzy).
    sentence = text[text.rfind(".", 0, m.start()) + 1:m.start()].lower()
    if "as long as" in sentence or "until end of turn" in sentence \
            or re.search(r"can't play lands or cast spells from your hand", text, re.IGNORECASE):
        return None
    if re.search(r"to solve", text[:m.start()], re.IGNORECASE) and not _SOLVE_LANDS_RE.search(text[:m.start()]):
        return None
    cast = None
    what = m.group("what") or ""
    mv = _TOP_MV_RE.search(what)
    if mv:
        cast = {"min_mv": int(mv.group(1))}
    elif what:
        types = [t for t in ("Creature", "Enchantment", "Artifact", "Instant", "Sorcery", "Planeswalker")
                 if t.lower() in what.lower()]
        cast = {"types": types} if types else None
    solve = _SOLVE_LANDS_RE.search(text[:m.start()])
    n = None
    if solve:
        w = solve.group(1).lower()
        n = _NUMBER_WORDS.get(w) or (int(w) if w.isdigit() else None)
    return {"cast": cast, "solve_lands": n}


def engine_profile(card):
    """What this card does on a cast, an equip, an upkeep or an activation. See above."""
    text = _REMINDER_RE.sub(" ", card.get("oracle_text", "") or "")
    tl = card.get("type_line") or ""
    is_spell = "Instant" in tl or "Sorcery" in tl
    out = {"cast_loot": None, "cast_team_pump": 0, "cast_token_x": None,
           "cast_double_strike_cost": None, "cast_double_strike_pips": [],
           "draw_pump": False, "equip_haste": None, "copy_entry": False, "copy_entry_any": False,
           "spirit_dragons_win": False,
           # Ocelot Pride: the end-step Cat on a life-gain turn, and the token copies with the
           # city's blessing (`ascend`).
           "end_step_life_token": None, "end_step_token_copy": None,
           # Chimil: discover N at each of our end steps; 0 when the card has none.
           "end_step_discover": 0,
           # Extra land drops each of our turns while this permanent is out (0 when none).
           "extra_land_drops": 0,
           # Ominous Seas: a counter per card drawn, cashed in at N for a token; None when none.
           "draw_counter_token": None,
           # Belladonna Took: the three-step payout on the turn's token entries.
           "token_entry_ladder": False,
           # Intangible Virtue's +N to creature tokens; Divine Visitation's replacement token.
           "token_anthem": 0, "token_replace": None, "etb_trigger_doubler": 0,
           "type_trigger_doubler": 0,
           "sneak_attack": False, "etb_discover_cap": 0, "etb_exile_cast_each": False,
           "rebuy_on_dragon": False,
           "etb_tutor_dragons": 0,
           "loyalty_loot": False, "activation_discount": 0, "free_with_commander": False,
           "cycling": None, "flashback": None, "warp": None, "end_step_wheel": False,
           # A permanent's discover (2026-12-08): on entry {"n", "cast_only"}; Pantlaza's
           # Dinosaur-entry discover; Curator's discover-again; a Cave's sacrifice.
           "etb_discover": None, "dino_enter_discover": False, "discover_again": False,
           "cave_discover": None,
           "cast_power_discover": None, "upkeep_reveal_cast": False,
           # Prepared (2026-12-09): the Raise Dead copy's cost, when the creature enters prepared
           # and its spell returns a creature card from the graveyard to hand; else None.
           "prepared_regrow": None,
           # Glarb, Courser, Oracle, Augur, a solved Case: lands (and some spells) off the top.
           "top_play": None, "land_yard": None, "landfall": None, "land_return": None}
    out["top_play"] = top_play_profile(text)
    out["land_yard"] = land_yard_profile(text)
    out["landfall"] = landfall_profile(text)
    out["land_return"] = land_return_profile(text, tl)
    if not is_spell:        # the regrowth step casts a spell; a creature's or a walker's is not read
        out["land_yard"]["regrowth"] = 0
    _wp = _WARP_RE.search(text)
    if _wp and "Creature" in tl:
        out["warp"] = {"cost": _activation_mana(_wp.group(1)), "pips": cast_pips(_wp.group(1))}
    _cy = _CYCLING_RE.search(text)
    if _cy:
        _dmg = _CYCLE_DAMAGE_RE.search(text)
        out["cycling"] = {"cost": _activation_mana(_cy.group(1)), "pips": cast_pips(_cy.group(1)),
                          "x": "{X}" in _cy.group(1).upper(),
                          "damage": int(_dmg.group(1)) if _dmg else 0,
                          "token_x": bool(re.search(r"when you cycle this card, create an X/X", text, re.I))}
    _fb = _FLASHBACK_RE.search(text)
    if _fb and is_spell:
        out["flashback"] = {"cost": _activation_mana(_fb.group(1)), "pips": cast_pips(_fb.group(1))}
    out["free_with_commander"] = bool(_FREE_WITH_COMMANDER_RE.search(text))
    # PREPARED is a creature's whose type line ends "// Sorcery", so `is_spell` reads it as a
    # spell: it is read before the spells leave.
    if " // " in text and "Creature" in tl:
        _front, _back = text.split(" // ", 1)
        _back_cost = (str(card.get("mana_cost") or "").split(" // ") + [""])[1]
        if _ENTERS_PREPARED_RE.search(_front) and _PREPARED_REGROW_CREATURE_RE.search(_back) \
                and _back_cost:
            out["prepared_regrow"] = {"cost": _activation_mana(_back_cost),
                                      "pips": cast_pips(_back_cost)}
    # A CAVE'S DISCOVER is a land's, so it is read before the lands leave.
    _cav = _CAVE_DISCOVER_RE.search(text)
    if _cav and "Land" in tl:
        out["cave_discover"] = {"cost": _activation_mana(_cav.group(1)),
                                "pips": cast_pips(_cav.group(1)), "n": int(_cav.group(2))}
    if is_spell or "Land" in tl:
        return out
    if _CAST_LOOT_DRAW_FIRST_RE.search(text):
        out["cast_loot"] = "draw"
    elif _CAST_LOOT_DISCARD_FIRST_RE.search(text):
        out["cast_loot"] = "discard"
    _p = _CAST_TEAM_PUMP_RE.search(text)
    out["cast_team_pump"] = int(_p.group(1)) if _p else 0
    _t = _CAST_TOKEN_X_RE.search(text)
    if _t:
        out["cast_token_x"] = "noncreature" if "noncreature" in _t.group(1).lower() else "spell"
    _ds = _CAST_DOUBLE_STRIKE_RE.search(text)
    if _ds:
        out["cast_double_strike_cost"] = _activation_mana(_ds.group(1))
        out["cast_double_strike_pips"] = cast_pips(_ds.group(1))
    out["draw_pump"] = bool(_DRAW_PUMP_RE.search(text))
    out["end_step_wheel"] = bool(_END_STEP_WHEEL_RE.search(text))
    if "Equipment" in tl and _EQUIP_HASTE_RE.search(text):
        _ec = _EQUIP_COST_RE.search(text)
        out["equip_haste"] = _activation_mana(_ec.group(1)) if _ec else None
    out["spirit_dragons_win"] = bool(_SPIRIT_DRAGONS_WIN_RE.search(text))
    out["token_entry_ladder"] = bool(_TOKEN_ENTRY_LADDER_RE.search(text))
    if _ETB_TRIGGER_DOUBLER_RE.search(text):
        out["etb_trigger_doubler"] = 1
    if _TYPE_TRIGGER_DOUBLER_RE.search(text):
        out["type_trigger_doubler"] = 1
    out["sneak_attack"] = bool(_SNEAK_ATTACK_RE.search(text))
    out["etb_exile_cast_each"] = bool(_ETB_EXILE_CAST_EACH_RE.search(text))
    _edc = _ETB_DISCOVER_ANY_RE.search(text)
    if _edc:
        out["etb_discover_cap"] = int(_edc.group(1))
    out["rebuy_on_dragon"] = bool(_REBUY_ON_DRAGON_RE.search(text))
    _etd = _ETB_TUTOR_DRAGONS_RE.search(text)
    if _etd:
        out["etb_tutor_dragons"] = _WORD_N.get(_etd.group(1).lower(), 0)
    _tan = _TOKEN_ANTHEM_RE.search(text)
    if _tan:
        out["token_anthem"] = int(_tan.group(1))
    _trp = _TOKEN_REPLACE_RE.search(text)
    if _trp:
        out["token_replace"] = {"power": int(_trp.group(1)), "toughness": int(_trp.group(2)),
                                "color": _trp.group(3).lower(), "type": _trp.group(4).capitalize(),
                                "flying": bool(_trp.group(5))}
    _dct = _DRAW_COUNTER_TOKEN_RE.search(text)
    if _dct:
        _per = _NUMBER_WORDS.get(_dct.group(2).lower()) or (int(_dct.group(2)) if _dct.group(2).isdigit() else 0)
        if _per:
            out["draw_counter_token"] = {"per": _per, "power": int(_dct.group(3)),
                                         "toughness": int(_dct.group(4)),
                                         "color": _dct.group(5).lower(),
                                         "type": _dct.group(6).capitalize()}
    _lvl_text = text[:_CLASS_LEVEL_RE.search(text).start()] if _CLASS_LEVEL_RE.search(text) else text
    _eld = _EXTRA_LAND_DROP_RE.search(_lvl_text)
    if _eld:
        out["extra_land_drops"] = 2 if _eld.group(1).lower() == "two" else 1
    _esd = _END_STEP_DISCOVER_RE.search(text)
    if _esd:
        out["end_step_discover"] = int(_esd.group(1))
    _etd_ = _ETB_DISCOVER_RE.search(text)
    if _etd_ and not is_spell:
        out["etb_discover"] = {"n": int(_etd_.group(2)), "cast_only": bool(_etd_.group(1))}
    out["dino_enter_discover"] = bool(_DINO_ENTER_DISCOVER_RE.search(text))
    out["discover_again"] = bool(_DISCOVER_AGAIN_RE.search(text))
    out["upkeep_reveal_cast"] = bool(_UPKEEP_REVEAL_CAST_RE.search(text))
    _cpd = _CAST_POWER_DISCOVER_RE.search(text)
    if _cpd:
        out["cast_power_discover"] = int(_cpd.group(1))
    _elt = _END_STEP_LIFE_TOKEN_RE.search(text)
    if _elt:
        out["end_step_life_token"] = {"power": int(_elt.group(1)), "toughness": int(_elt.group(2)),
                                      "type": _elt.group(4).capitalize()}
    if _END_STEP_TOKEN_COPY_RE.search(text):
        out["end_step_token_copy"] = {"ascend": bool(re.search(r"\bAscend\b", text))}
    _ce = _COPY_ENTRY_RE.search(text)
    out["copy_entry"] = bool(_ce)
    # CLEVER IMPERSONATOR (2026-11-27): "any nonland permanent", not only an artifact or enchantment.
    out["copy_entry_any"] = bool(_ce) and _ce.group(1).lower() == "nonland permanent"
    out["loyalty_loot"] = "Planeswalker" in tl and bool(_LOYALTY_LOOT_RE.search(text))
    _d = _ACTIVATION_DISCOUNT_RE.search(text)
    out["activation_discount"] = int(_d.group(1)) if _d else 0
    return out


def tutor_filter(card):
    """WHAT A TUTOR CAN REACH (2026-11-04). None for "a card"; otherwise a tuple of
    alternatives, each a tuple of words the type line must hold: Idyllic Tutor is
    `(("Enchantment",),)` and Enlightened Tutor `(("Artifact",), ("Enchantment",))`."""
    m = re.search(r"search your library for (?:a|an|up to \w+) ([\w' -]{0,40}?)cards?\b",
                  card.get("oracle_text") or "", re.I)
    if not m or not m.group(1).strip():
        return None
    words = m.group(1).strip()
    alts = [tuple(w.capitalize() for w in alt.split())
            for alt in re.split(r"\s+or\s+", words)]
    # A LIST OF ALTERNATIVES, EACH ITS OWN "card" (2026-11-26): Search for Glory's "a snow
    # permanent card, a legendary card, or a Saga card" read as the first item alone, so it never
    # reached Jaws. Every ", (or) a/an X card" that follows the first is another alternative.
    _rest = (card.get("oracle_text") or "")[m.end():]
    while True:
        _more = re.match(r",\s*(?:or\s+)?(?:a|an)\s+([\w' -]{0,40}?)cards?\b", _rest, re.I)
        if not _more:
            break
        alts.append(tuple(w.capitalize() for w in _more.group(1).split()))
        _rest = _rest[_more.end():]
    # "permanent" is not a word on any type line: a snow permanent card is a Snow card.
    return tuple(tuple(w for w in alt if w != "Permanent") or alt for alt in alts)


def tutor_reaches(filt, type_line):
    """Can a tutor with this filter fetch a card of this type line?"""
    if filt is None:
        return True
    tl = type_line or ""
    return any(all(w in tl for w in alt) for alt in filt)


#: MOBILIZE N (keyword, 2026-11-27): "Whenever this creature attacks, create N tapped and
#: attacking 1/1 red Warrior creature tokens. Sacrifice them at the beginning of the next end
#: step." Sixteen corpus cards; Mobilize X is not read.
_MOBILIZE_RE = re.compile(r"\bMobilize (\d+)\b")


def combat_profile(card):
    """What this card does once there is a combat step.

    Returns a dict the simulation reads directly. `unreadable` is set when the
    card clearly has a combat trigger whose EFFECT the parser cannot price —
    those are surfaced in the metrics rather than silently scoring zero.
    """
    text = card.get("oracle_text", "") or ""
    type_line = card.get("type_line", "") or ""
    is_creature = "Creature" in type_line

    profile = {
        "is_creature": is_creature,
        "power": _stat(card.get("power")) if is_creature else 0,
        # TOUGHNESS, which this model did without until a line needed to know
        # what DIES. Every damage source here pointed at an opponent, so
        # `spell_pump` reads power only and said so in its own comment. A
        # spell that damages YOUR OWN creature (Rile) is the first thing that
        # cannot be priced without it.
        "toughness": _stat(card.get("toughness")) if is_creature else 0,
        "haste": bool(_HASTE_RE.search(text) or _ENTRY_MODE_HASTE_RE.search(text)),
        # Read by the combat step: who may not attack, and on what condition.
        "attack_gate": attack_gate(card),
        # A static "... you control get +N/+N" — see `static_lord`.
        "static_lord": static_lord(card),
        # Read for the flying-gated grant (Dragon Tempest) only.
        "flying": is_creature and bool(_FLYING_KW_RE.search(text)),
        "type_line": type_line,
        # Who this card gives haste to; see _TEAM_HASTE_RE.
        "team_haste": team_haste_grant(text),
        "token_power": 0,
        "token_type": None,      # the token's creature type, "a 1/1 black Vampire" (2026-11-24)
        "token_bodies": 0,
        # A TOKEN PER ENCHANTMENT ENTERING, which in a Zur deck is a token per
        # attack. Read as a ONE-OFF before this, so Archon of Sun's Grace — the
        # best card on the constellation branch — was priced at a single 2/2
        # forever. Corpus sweep 2026-09-04: four cards in the whole corpus.
        "enchantment_token_power": 0,
        "enchantment_token_bodies": 0,
        # A standing +N/+N on every creature, and the type whose count sets N.
        "mass_animate_threshold": 0,
        "team_counters_etb": 0,
        "team_counters_scale_type": None,
        "team_counters_per_type": 0,
        "attack_mana": 0,
        "attack_treasure": 0,
        "attack_draw": 0,
        "attack_discover": 0,
        "attack_discover_tap": 0,
        # DRAW THAT MANY on any creature's combat hit (Starwinder, 2026-12-07): paid at the
        # damage settlement, the count being the combat damage dealt.
        "team_combat_draw": bool(_TEAM_COMBAT_DRAW_RE.search(text)),
        # 2026-11-06: Mask of Memory's discard after its draw; Sokka's "and at least one
        # other creature attack"; an Equipment's equip, paid once before its trigger counts.
        "attack_discard": 0,
        "attack_needs_company": 0,
        "equip_cost": None,
        # 2026-11-06: what an Equipment gives the creature it is attached to.
        "equip_power": 0,
        "equip_double_strike": False,
        "attach_on_enter": False,
        "attack_damage": 0,
        "attack_token_power": 0,
        "attack_token_bodies": 0,
        # MOBILIZE N (2026-11-27, Bone-Cairn Butcher): N tapped and attacking 1/1 red Warriors
        # on each attack, sacrificed at the next end step.
        "mobilize": 0,
        # The token's power is the best OTHER attacker's (Ghalta and Mavren).
        "attack_token_scales": False,
        "damage_scales_with_treasure": False,
        "extra_combat_free": False,
        "extra_combat_cost": None,
        # x2 per source, multiplied together across everything in play.
        "team_damage_multiplier": 1,
        # What it reaches: `permanent_damage_scale` has the list, 2026-11-04.
        "team_damage_scope": None,
        # A ONE-TURN PUMP FROM A SPELL. Power only; see `spell_pump`.
        # `single` is what a commander-copy ability multiplies across the
        # board; `team` already hits everything and must not be doubled.
        "spell_treasure": 0,
        "spell_counters": 0,
        # A TOKEN COPY OF ONE TARGET CREATURE, for one turn. See
        # `spell_token_copy` for the sweep and what it excludes.
        "spell_token_copy": 0,
        "spell_double_strike": False,
        "spell_team_double_strike": False,
        "spell_power_multiplier": 1,
        "spell_power_to_each_opponent": False,
        "spell_extra_combat": 0,
        "spell_untap": False,
        "spell_pump_single": 0,
        "spell_pump_team": 0,
        # OVERWHELMING STAMPEDE (2026-11-27): +X/+X to the team, X the greatest power among them.
        "spell_pump_team_greatest": False,
        "double_strike": False,
        # 2026-11-04. `power_scales`: "hand" (Psychosis Crawler) or "yard_spells" (Rielle),
        # read at the moment power is asked for. `prowess` and `vigilance` are the keywords:
        # +1/+0 a noncreature cast this turn, and a creature that attacks and can still tap.
        "power_scales": power_scales(card) if is_creature else None,
        "prowess": is_creature and bool(_PROWESS_RE.search(_REMINDER_RE.sub(" ", text))),
        "vigilance": is_creature and bool(_VIGILANCE_RE.search(_REMINDER_RE.sub(" ", text))),
        "trample": is_creature and bool(_TRAMPLE_RE.search(_REMINDER_RE.sub(" ", text))
                                        or ((_emh := _ENTRY_MODE_HASTE_RE.search(text))
                                            and _emh.group("trample"))),
        # QUARTZWOOD CRASHER (2026-12-15): an X/X trampler per combat, X the trample damage.
        "trample_damage_token": bool(_TRAMPLE_DAMAGE_TOKEN_RE.search(text)),
        # "Creatures you control have trample" (Garruk's Uprising): every attacker tramples.
        "team_trample": bool(_TEAM_TRAMPLE_RE.search(text)),
        # Trample for every creature this turn, from a cast or an entry (2026-12-17).
        "grants_team_trample": grants_team_trample(text, card.get("type_line") or ""),
        # POISON, see the regexes above. `infect` turns this creature's damage
        # into counters; `toxic` adds N counters per connect; the ping is a
        # per-attacker trigger on some OTHER permanent, credited to the attacker.
        "infect": False,
        "toxic": 0,
        "attack_ping_per_attacker": 0,
        "attack_drain_typed": None,       # Sanctum Seeker, 2026-11-24
        "attack_counters_typed": None,    # Edgar Markov, 2026-11-24
        "attack_discard_counter": 0,      # Inti, Seneschal of the Sun, 2026-11-25
        # Living Laser (2026-11-25): on attack, a hasty copy of it per card discarded this turn,
        # tapped and attacking, exiled at end step -- its power, and its name to find it by.
        "attack_copies_per_discard": 0,
        "attack_copies_name": None,
        # The enters-the-battlefield family. Read for every card, acted on only
        # under model_combat, so a deck that does not opt in is byte-identical.
        "etb_damage_self_power": False,
        "etb_damage_count": False,
        "etb_damage_fixed": 0,
        # Life loss on arrival, and on token creation. Same quantity as damage
        # against one opponent at 40; kept apart so a model that grows lifelink
        # or damage prevention can tell them apart. See _ETB_LIFE_LOSS_RE.
        "etb_life_loss_fixed": 0,
        "token_created_life_loss": 0,
        "etb_token_power": 0,
        "etb_token_bodies": 0,
        "etb_copy": False,
        # None, a creature type, or "chosen" (the deck's chosen type).
        "etb_type_gate": None,
        # A spell: the biggest body's power dealt to the opponent at cast.
        "spell_damage_greatest_power": False,
        # A permanent: N damage on casting a creature of at least this power.
        "cast_damage": 0,
        "cast_damage_power_min": 0,
        "etb_copy_cost": 0,
        "etb_copy_keeps_legendary": True,
        "etb_nontoken_only": False,
        "unreadable": None,
    }

    tok = _TOKEN_CREATED_TRIGGER_RE.search(text)
    if tok:
        made = _etb_clause(text, tok.start(), head=_TOKEN_CLAUSE_HEAD_RE)
        drained = _ETB_LIFE_LOSS_RE.search(made)
        if drained and not _ETB_THIS_TURN_RE.search(made):
            profile["token_created_life_loss"] = int(drained.group(1))

    if _ETB_CHOSEN_TYPE_COPY_RE.search(text):
        profile["etb_copy"] = True
        profile["etb_nontoken_only"] = True
        profile["etb_type_gate"] = "chosen"
    if ("Instant" in type_line or "Sorcery" in type_line) and _SPELL_DAMAGE_POWER_RE.search(text):
        profile["spell_damage_greatest_power"] = True
    cd = _CAST_DAMAGE_POWER_RE.search(text)
    if cd:
        profile["cast_damage_power_min"] = int(cd.group(1))
        profile["cast_damage"] = int(cd.group(2))
    etb = _ETB_TRIGGER_RE.search(text)
    if etb:
        win = text[etb.start():etb.start() + 220]
        subj = _ETB_SUBJECT_RE.search(text)
        if subj and subj.group(1) in (_corpus_creature_types() or ()):
            profile["etb_type_gate"] = subj.group(1)
        if _ETB_DMG_POWER_RE.search(win):
            profile["etb_damage_self_power"] = True
        if _ETB_DMG_COUNT_RE.search(win):
            profile["etb_damage_count"] = True
        fixed = _ETB_DMG_FIXED_RE.search(win)
        if fixed:
            profile["etb_damage_fixed"] = int(fixed.group(1))
        # READ FROM THE CLAUSE, NOT THE WINDOW — the sweep at _ETB_CLAUSE_END_RE
        # is the argument. A `deals N damage` payload two sentences downstream
        # still belongs to the trigger (Crossbones); a `loses N life` two
        # sentences downstream belongs to a DIFFERENT trigger (Elas il-Kor).
        drain = _ETB_LIFE_LOSS_RE.search(_etb_clause(text, etb.start()))
        if drain and not _ETB_THIS_TURN_RE.search(_etb_clause(text, etb.start())):
            profile["etb_life_loss_fixed"] = int(drain.group(1))
        profile["etb_nontoken_only"] = bool(_ETB_NONTOKEN_RE.search(win))
        if _ETB_COPY_RE.search(win):
            profile["etb_copy"] = True
            cost = _ETB_OPTIONAL_COST_RE.search(win)
            profile["etb_copy_cost"] = _mana_pips(cost.group(1)) if cost else 0
            profile["etb_copy_keeps_legendary"] = not _ETB_COPY_NONLEGENDARY_RE.search(win)
        else:
            for tok in _TOKEN_PT_RE.finditer(win):
                if any(k in (tok.group(4) or "").lower() for k in _NONCREATURE_TOKENS):
                    continue
                word = tok.group(1).lower()
                count = int(word) if word.isdigit() else _NUMBER_WORDS.get(word, 1)
                profile["etb_token_bodies"] += count
                profile["etb_token_power"] += count * _stat(tok.group(2))

    _times, _scope = permanent_damage_scale(text, type_line)
    if _times > 1:
        profile["team_damage_multiplier"] = _times
        profile["team_damage_scope"] = _scope
    elif is_creature and _SELF_DOUBLE_STRIKE_RE.search(text) \
            and not re.search(r"(?:true for|process for|choice of|instance of)[^.\n]*?double strike",
                              text, re.I):
        # Its OWN damage twice. `elif` because a card that grants the team
        # double strike and also has it would otherwise be counted twice for
        # its own body — the grant already covers it.
        profile["double_strike"] = True

    # Creature tokens this card makes, with their power.
    # AN ACTIVATION IS NOT A CAST TRIGGER. This loop read the whole text, so a
    # token behind "{T}:" (Bloodline Keeper), "{3}{R}:" (Den of the Bugbear) or
    # "{4}:" (Ingris's Cadet) was credited as a free body the turn the card was
    # cast — and cast again never, so the model paid once for a thing that
    # costs every time and the Forge AI mostly never buys. Measured 2026-09-10:
    # nine fleet cards across four decks. A token whose sentence sits inside an
    # activated ability's effect is skipped here; what an activation is worth
    # is a different model and it is not priced at zero by accident, it is
    # priced at zero and named.
    for match in _TOKEN_PT_RE.finditer(text):
        tail = (match.group(4) or "").lower()
        if any(k in tail for k in _NONCREATURE_TOKENS):
            continue
        if _inside_activation(text, match.start()) or _is_trigger_x_token(text, match.start()):
            continue
        word = match.group(1).lower()
        count = int(word) if word.isdigit() else _NUMBER_WORDS.get(word, 1)
        profile["token_bodies"] += count
        profile["token_power"] += count * _stat(match.group(2))
        # THE TOKEN'S CREATURE TYPE (2026-11-24): the last capitalised word before "creature"
        # in "a 2/2 black Vampire creature token with flying", so a typed count sees it.
        if profile["token_type"] is None:
            _tw = re.findall(r"\b([A-Z][a-z]+)\b", (match.group(4) or "").split("creature")[0])
            profile["token_type"] = _tw[-1] if _tw else None

    if is_creature:
        profile["infect"] = bool(_INFECT_KW_RE.search(text))
        _tox = _TOXIC_KW_RE.search(text)
        profile["toxic"] = int(_tox.group(1)) if _tox else 0
    _ping = _ATTACK_PING_EACH_RE.search(text)
    if _ping:
        profile["attack_ping_per_attacker"] = int(_ping.group(1))
    combat_trigger = _ATTACKS_RE.search(text) or _COMBAT_DMG_RE.search(text)
    if combat_trigger:
        window = text[combat_trigger.start():combat_trigger.start() + 220]
        # THE WINDOW STOPS AT THE NEXT ACTIVATED ABILITY. 220 characters from
        # the trigger ran into Ingris Stingerquill's "{4}: Create a 2/2 …
        # Cadet", which then read as a free token on every attack — an
        # activation the Forge AI prices at nothing, credited by this model
        # as a trigger. Only a cost that starts a new ability AFTER the
        # trigger cuts it, so Den of the Bugbear's trigger, which lives inside
        # its activation's granted text, is unaffected. `token_bodies` below
        # still reads the whole text and still credits nine fleet cards'
        # activation tokens on cast; that is a separate, measured change.
        window = re.split(r"(?:\n| )(?=\{[^}]+\}[^:\n]{0,60}:)", window, 1)[0]
        # `_TAP_ADD_RE` now captures the whole clause rather than a symbol run,
        # so route it through the one parser instead of counting pips here —
        # two readers of one pattern is the divergence this file has paid for.
        got = produced_mana(window, card.get("type_line"))
        if not got:
            plain = re.search(r"add ((?:\{[WUBRGC0-9]\})+)", window, re.IGNORECASE)
            got = _mana_pips(plain.group(1)) if plain else 0
        if got:
            profile["attack_mana"] = got
        if re.search(r"treasure token", window, re.IGNORECASE):
            n = _TREASURE_N_RE.search(window)
            word = (n.group(1).lower() if n else "a")
            # "for each" / "equal to" counts are board-dependent; one is the
            # conservative read, matching what `treasure_profile` does.
            profile["attack_treasure"] = int(word) if word.isdigit() else \
                _NUMBER_WORDS.get(word, 1) or 1
        drawn = re.search(r"draw (\w+) cards?", window, re.IGNORECASE)
        if drawn:
            word = drawn.group(1).lower()
            profile["attack_draw"] = int(word) if word.isdigit() else \
                _NUMBER_WORDS.get(word, 1)
            _ad = _ATTACK_DRAW_THEN_DISCARD_RE.search(window)
            if _ad:
                profile["attack_discard"] = _NUMBER_WORDS.get(_ad.group(1).lower(), 1) or 1
        # DISCOVER ON ITS OWN ATTACK (2026-12-15, Caparocti Sunborn: "Whenever Caparocti Sunborn
        # attacks, you may tap two untapped artifacts and/or creatures you control. If you do,
        # discover 3."). The tap is the cost, paid in combat by creatures that are not attacking.
        # Corpus sweep: "attacks, ... discover N" -- Caparocti alone in a fixed-N shape.
        _adisc = _ATTACK_DISCOVER_RE.search(window) if combat_trigger.re is _ATTACKS_RE else None
        if _adisc:
            profile["attack_discover"] = int(_adisc.group(2))
            _tap = (_adisc.group(1) or "").lower()
            profile["attack_discover_tap"] = (int(_tap) if _tap.isdigit()
                                              else _NUMBER_WORDS.get(_tap, 0) or 0)
        if combat_trigger.groupdict().get("company"):
            profile["attack_needs_company"] = _NUMBER_WORDS.get(
                combat_trigger.group("company").lower(), 1)

        if _DMG_EQUAL_TREASURE_RE.search(window):
            profile["damage_scales_with_treasure"] = True
        # Direct damage on attack (Drakuseth). Only the FIRST "deals N damage"
        # is counted: the follow-on clauses ("and 3 damage to each of up to two
        # other targets") usually point at creatures, and this model has none to
        # point at, so crediting them to the opponent's face would invent reach.
        # A PER-ATTACKER PING IS NOT A FLAT TRIGGER. `_ATTACKS_RE` matches
        # "whenever a creature you control attacks" under IGNORECASE, and this
        # line then read Ingris Stingerquill's "that creature deals 1 damage"
        # as one damage per combat — on top of the per-attacker credit below —
        # so her trigger was counted twice and the wrong half was life.
        fixed = re.search(r"deals (\d+) damage", window, re.IGNORECASE)
        if fixed and not _ATTACK_PING_EACH_RE.search(window):
            profile["attack_damage"] = int(fixed.group(1))
        # Creature tokens made on attack (Utvara Hellkite). Counted ONCE per
        # combat even where the trigger is per-attacker, for the same reason.
        for tok in _TOKEN_PT_RE.finditer(window):
            if any(k in (tok.group(4) or "").lower() for k in _NONCREATURE_TOKENS):
                continue
            word = tok.group(1).lower()
            count = int(word) if word.isdigit() else _NUMBER_WORDS.get(word, 1)
            profile["attack_token_bodies"] += count
            profile["attack_token_power"] += count * _stat(tok.group(2))
        # A DRAIN PER TYPED ATTACKER (2026-11-24, Sanctum Seeker): "Whenever a Vampire you
        # control attacks, each opponent loses 1 life and you gain 1 life."
        _ad_ = _ATTACK_DRAIN_TYPED_RE.search(window)
        if _ad_:
            profile["attack_drain_typed"] = {"type": _ad_.group(1), "drain": int(_ad_.group(2)),
                                             "gain": int(_ad_.group(3) or 0)}
        # COUNTERS ON A TYPE WHEN THIS ATTACKS (2026-11-24, Edgar Markov): "Whenever Edgar
        # Markov attacks, put a +1/+1 counter on each Vampire you control."
        _ac_ = _ATTACK_COUNTERS_TYPED_RE.search(window)
        if _ac_:
            profile["attack_counters_typed"] = {
                "type": _ac_.group(2), "n": _NUMBER_WORDS.get(_ac_.group(1).lower(), 1)
                if not _ac_.group(1).isdigit() else int(_ac_.group(1))}
        # A DISCARD ON EVERY SWING FOR A COUNTER (2026-11-25, Inti): read from the full text,
        # since "you attack" is the trigger, not this creature attacking.
        _adc = _ATTACK_DISCARD_COUNTER_RE.search(text)
        if _adc:
            _w = _adc.group(1).lower()
            profile["attack_discard_counter"] = int(_w) if _w.isdigit() else \
                _NUMBER_WORDS.get(_w, 1)
        if _ATTACK_COPIES_PER_DISCARD_RE.search(text):
            profile["attack_copies_per_discard"] = profile["power"]
            profile["attack_copies_name"] = card.get("name")
        _mob = _MOBILIZE_RE.search(text)
        if _mob:
            profile["mobilize"] = int(_mob.group(1))
        if _ATTACK_TOKEN_SCALES_RE.search(window):
            profile["attack_token_bodies"] += 1
            profile["attack_token_scales"] = True
        if not any((profile["attack_mana"], profile["attack_treasure"],
                    profile["attack_draw"], profile["damage_scales_with_treasure"],
                    profile["attack_damage"], profile["attack_token_bodies"],
                    profile["mobilize"],
                    # A multiplier IS priced now, so a card carrying one must
                    # not be reported as unreadable — that list is a promise
                    # about what the figures leave out.
                    profile["team_damage_multiplier"] > 1,
                    profile["double_strike"],
                    profile["attack_ping_per_attacker"],
                    profile.get("attack_drain_typed"),
                    profile.get("attack_counters_typed"),
                    profile.get("attack_discard_counter"),
                    profile["attack_copies_per_discard"],
                    profile["team_combat_draw"],
                    # Checked against the FULL text, not the window: Scourge of
                    # the Throne's reminder clause pushes "additional combat
                    # phase" past 220 characters, and flagging a card whose
                    # effect IS modelled makes the not-modelled list a liar.
                    _EXTRA_COMBAT_RE.search(text))):
            profile["unreadable"] = card.get("name")

    # AN EQUIPMENT'S STATS RIDE ON WHAT IT IS ATTACHED TO (2026-11-06): "+2/+2" from a Sword,
    # double strike from Embercleave. The turn loop attaches it to a commander -- the pilot's
    # plan on a voltron deck -- and adds both to every swing and to the commander's damage.
    if "Equipment" in type_line:
        _gets = _EQUIP_GETS_RE.search(text)
        profile["equip_power"] = int(_gets.group(1)) if _gets else 0
        profile["equip_double_strike"] = _standing_equip_double_strike(text)
        profile["attach_on_enter"] = bool(_ATTACH_ON_ENTER_RE.search(text))
        if (profile["equip_power"] or profile["equip_double_strike"]
                or (combat_trigger and _EQUIPPED_TRIGGER_RE.search(text))):
            _eq = _EQUIP_COST_RE.search(text)
            profile["equip_cost"] = _activation_mana(_eq.group(1)) if _eq else 0

    if _EXTRA_COMBAT_RE.search(text):
        activated = _ACTIVATED_COMBAT_RE.search(text)
        if activated:
            profile["extra_combat_cost"] = _mana_pips(activated.group(1))
        elif combat_trigger:
            profile["extra_combat_free"] = True
        else:
            # AN EXTRA COMBAT THIS MODEL CANNOT PLACE, AND IT WAS SILENT.
            # Neither activated (no mana cost binds) nor triggered on an attack:
            # a one-shot spell ("After this main phase, there is an additional
            # combat phase"), or a permanent keyed on being BLOCKED, on exert,
            # on landfall, or on a loyalty ability. The model has no channel for
            # any of those, which is a boundary rather than a bug — but it fell
            # through both branches and set nothing, so the card contributed
            # nothing to the clock AND appeared in no not-modelled list.
            #
            # Corpus-wide that is 32 cards; on this fleet it is ONE
            # (goblin-storm's Great Train Heist). Naming it is what keeps a low
            # kill figure legible, the same contract
            # `treasure_sources_not_modelled` keeps.
            profile["unreadable"] = card.get("name")

    # ONE TOKEN PER ENCHANTMENT, not one ever. Bounded to the sentence so a
    # later unrelated "create a token" clause cannot be captured.
    m = _CONSTELLATION_TOKEN_RE.search(text)
    if m:
        profile["enchantment_token_power"] = int(m.group(1))
        profile["enchantment_token_bodies"] = 1

    m = _MASS_ANIMATE_RE.search(text)
    if m:
        profile["mass_animate_threshold"] = _LIFE_WORDS.get(m.group(1).lower(), 5)
    elif _MASS_ANIMATE_ALWAYS_RE.search(text):
        profile["mass_animate_threshold"] = 1

    m = _TEAM_COUNTER_ETB_RE.search(text)
    if m:
        word = m.group(1).lower()
        profile["team_counters_etb"] = (
            -1 if word == "x" else {"a": 1, "one": 1, "two": 2, "three": 3}[word])
    m = _TEAM_COUNTER_ON_TYPE_RE.search(text)
    if m:
        profile["team_counters_scale_type"] = m.group(1)
        word = m.group(2).lower()
        profile["team_counters_per_type"] = {"a": 1, "one": 1, "two": 2}.get(word, 1)

    # THE ONE-TURN PUMP. Set here so `classify` carries it and the turn loop can
    # read it; `spell_pump` holds the patterns and the corpus sweep.
    profile["spell_pump_single"], profile["spell_pump_team"] = spell_pump(card)
    if ("Instant" in type_line or "Sorcery" in type_line) and _SPELL_PUMP_TEAM_GREATEST_RE.search(text):
        profile["spell_pump_team_greatest"] = True
    profile["spell_treasure"] = spell_treasure(card)
    profile["spell_counters"] = spell_counters(card)
    profile["spell_token_copy"] = spell_token_copy(card)
    _sce = spell_combat_effects(card)
    profile["spell_double_strike"] = _sce["double_strike"]
    profile["spell_team_double_strike"] = _sce["team_double_strike"]
    profile["spell_power_multiplier"] = _sce["power_multiplier"]
    profile["spell_power_to_each_opponent"] = _sce["power_to_each_opponent"]
    profile["spell_extra_combat"] = _sce["extra_combat"]
    profile["spell_untap"] = spell_untap(card)

    return profile


#: THE MODEL WAS COLOURLESS, AND `mana_analysis` HAS ALWAYS SAID IT MATTERED.
#: `spend()` took a scalar, so a five-colour Ur-Dragon and a mono-green Radagast
#: with the same land count had identical curves. Measured against the closed
#: form one module over, the BINDING colour is available on curve 56%-99% of the
#: time across the fleet (median 82%; ur-dragon's black is 56%) — and the
#: simulation was casting at 100%. That is the largest single accuracy gap in
#: the resource model, and it ran OPPOSITE to the rock blindness above, so the
#: two partly cancelled and the total stayed plausible while both halves were
#: wrong.
#: A PIP, FOR CASTING. `manabase.count_pips` answers a different question and
#: answers it correctly: it half-charges a hybrid to each side, which is right
#: for SIZING a base (a {W/U} spell really is castable off either, so charging
#: both a full pip over-builds). For CASTABILITY a hybrid is one pip payable two
#: ways, and half a pip is not a thing you can pay. Same split as `bodies` vs
#: `creature_bodies` two functions down — one concept, two questions, and
#: forcing them into one reader is how this file has been bitten before.
_CAST_PIP_RE = re.compile(r"\{([^}]+)\}")


#: A ROOM IS TWO CARDS UNDER ONE TYPE LINE, AND SCRYFALL'S `cmc` IS BOTH OF THEM.
#:
#: CR 202.3d takes a split card's mana value from the combined costs of its
#: halves, so `Bottomless Pool // Locker Room` reports `cmc` 6.0 — while the door
#: you actually cast costs `{U}`. `classify` spent straight from that field, so
#: the model charged SIX MANA FOR A ONE-MANA ENCHANTMENT and every Room in a
#: branch sat in hand. All 30 Rooms in the corpus share one exact type line, so
#: detection is unambiguous rather than a heuristic.
#:
#: THE CHEAPER DOOR IS CAST, NOT THE FRONT ONE, and the sweep is what settles it:
#: the front door is cheaper-or-equal on 24 of 30, but `Defiled Crypt // Cadaver
#: Lab` is `{3}{B} // {B}` — front 4, back 1 — so a front-door rule would be a
#: fourfold error on six cards. The PIPS come from the same door for the same
#: reason; `front_field` cannot be reused here because it always answers with the
#: left half, which is the wrong half exactly when the cost is.
_ROOM_TYPE_RE = re.compile(
    r"Enchantment\s+—\s+Room\s*//\s*Enchantment\s+—\s+Room", re.I)

#: EERIE IS NOT CONSTELLATION AND THE DIFFERENCE IS THE WHOLE POINT OF A ROOM.
#: "Constellation — whenever … an enchantment you control enters" fires once, when
#: the Room is cast. Eerie reads "whenever an enchantment you control enters AND
#: WHENEVER YOU FULLY UNLOCK A ROOM", so it fires a SECOND time for no card. 17
#: cards in the corpus carry the clause, four of them already in zur-enchantress,
#: where it has never once been able to trigger because the deck owns no Rooms.
#: Crediting an unlock to every per-enchantment payoff would over-pay the five
#: plain constellation cards, which is why this is a separate flag.
_EERIE_RE = re.compile(r"fully unlock a Room", re.I)

_GENERIC_PIP_RE = re.compile(r"\{(\d+)\}")


def mana_value(mana_cost):
    """Mana value of ONE cost string — generic plus every coloured symbol."""
    generic = sum(int(n) for n in _GENERIC_PIP_RE.findall(mana_cost or ""))
    return generic + len(cast_pips(mana_cost))


def room_profile(card):
    """Door costs for a Room, or None for every other card in the game.

    `entry` is the door the model casts and `unlock` the one it may open later
    as a special action (CR 709.5e: sorcery speed, own main phase, empty stack).
    `full_mv` is what the permanent's mana value becomes once BOTH doors are
    unlocked — CR 709.5 says a permanent does not have the mana cost of a locked
    half, so a half-open Room's mana value is just the open door, which is
    already what `cmc` carries. That is what `model_commander_animate` reads to
    set base power, so an 8-mana Room is an 8/8 only after it is fully open.
    """
    if not _ROOM_TYPE_RE.search(card.get("type_line") or ""):
        return None
    halves = (card.get("mana_cost") or "").split(" // ")
    if len(halves) != 2:
        return None
    costs = [mana_value(h) for h in halves]
    entry = 0 if costs[0] <= costs[1] else 1
    # SCRYFALL CONCATENATES BOTH HALVES INTO `oracle_text`, so every text-derived
    # profile read a LOCKED door's rules text. `Unholy Annex // Ritual Chamber`
    # was charged 3 for its {2}{B} front half AND handed the 6/6 Demon printed on
    # the {3}{B}{B} back half at the same instant. Splitting the text on the same
    # separator as the cost, in the same order, is what lets each door be paid
    # for and credited separately.
    faces = [t.strip() for t in
             (card.get("oracle_text") or "").split(" // ")]
    if len(faces) != 2:
        faces = ["", ""]
    return {
        "entry_cost": costs[entry],
        "entry_pips": cast_pips(halves[entry]),
        "entry_text": faces[entry],
        "unlock_cost": costs[1 - entry],
        "unlock_pips": cast_pips(halves[1 - entry]),
        "unlock_text": faces[1 - entry],
        "full_mv": costs[0] + costs[1],
    }


def cast_pips(mana_cost):
    """One entry per coloured pip: the set of colours that can pay it."""
    out = []
    for symbol in _CAST_PIP_RE.findall(mana_cost or ""):
        inner = symbol.upper()
        # {2/W} is payable with two generic OR one white; a goldfish that has
        # the mana always has the two, so it never constrains a colour.
        if any(ch.isdigit() for ch in inner):
            continue
        colours = frozenset(c for c in inner.split("/") if c in "WUBRG")
        if colours:
            out.append(colours)
    return out


#: A DORK WHOSE OUTPUT IS THE BOARD, NOT A FIXED LIST.
#:
#: `_TAP_ADD_RE` wants `{T}: Add <symbols>`. Bloom Tender and Faeburrow Elder
#: say `{T}: For each color among permanents you control, add one mana of that
#: color` — so the two best dorks a five-colour deck can run read as producing
#: NOTHING, while the conditional rocks they replace counted as five sources
#: each. That is the same silent-half-working shape as the 65% of mana rocks
#: this model could not see.
#:
#: The corpus sweep is why this is two lines rather than a family: of 34,084
#: cards, exactly FIVE have a `{T}` mana ability the old regex misses, and only
#: these two are this shape. The other three are correctly excluded — Charmed
#: Pendant pays with a mill, Idol of False Gods makes a token that sacrifices
#: itself (the Jeweled Lotus rule: a cost that consumes the source is not a
#: rate), and Rainbow Dash is an acorn card.
_SCALING_COLOR_MANA_RE = re.compile(
    r"\{T\}[^:\n]*: ?[^.\n]*for each colou?r among permanents you control,? "
    r"add one mana of that colou?r", re.IGNORECASE)


def can_pay(pips, sources, wildcards=0):
    """Can these coloured pips be paid from these sources?

    `pips` is a list of colour-sets (one per pip), `sources` one colour-set per
    untapped producer, `wildcards` the Treasures, which make any colour.
    AN EXACT MATCHING (2026-12-13): the most pips the sources can pay, one source a
    pip (augmenting paths), and the rest from Treasures. It replaced a greedy
    most-constrained-first pass whose answer could turn on the ORDER of pips that tie,
    and that order came from string-hashed sets: Ur-Dragon read two games in 10,000
    differently from one process to the next (known-issues 32). A maximum matching
    has one size whatever the order.
    """
    if not pips:
        return True
    if len(pips) > len(sources) + wildcards:
        return False
    owner = [-1] * len(sources)          # source -> the pip it pays

    def _augment(p, seen):
        for i, c in enumerate(sources):
            if i in seen or not (c & pips[p]):
                continue
            seen.add(i)
            if owner[i] < 0 or _augment(owner[i], seen):
                owner[i] = p
                return True
        return False

    unpaid = 0
    for p in range(len(pips)):
        if not _augment(p, set()):
            unpaid += 1
            if unpaid > wildcards:
                return False
    return True


#: A GRANTED ABILITY BELONGS TO WHOEVER RECEIVED IT, and until 2026-08-31 this
#: function counted every one of them as the card's own. 145 corpus cards, 8 of
#: them sleeved across five decks and five of those in kinnan.
#:
#: THE OBVIOUS FIX IS WRONG AND THE SWEEP IS WHAT SAYS SO. Stripping quoted text
#: zeroes five cards that are correct today: **Citanul Hierophants** grants
#: `{T}: Add {G}` to "creatures you control" and IS a creature, so it does tap
#: for green; likewise **Gemhide Sliver** ("All Slivers"), **Enduring Vitality**
#: and **Inga and Esika**. **Dryad Arbor**'s ability sits in reminder text about
#: itself — *"it's affected by summoning sickness, and it has "{T}: Add {G}.""*.
#:
#: So the question is not "is it quoted" but **is this card a member of the class
#: it grants to**. Sorted by what introduces the grant, over all 34,890 cards:
#:
#:     23  "creates a Powerstone token. (It's an artifact with …)"  the TOKEN taps
#:     13  "Enchanted land has …" / "Enchanted creature has …"      the HOST taps
#:     21  "<Noun> you control have …"                             self IFF a <Noun>
#:      4  "…and it has …"                                          the card itself
#:      6  "Target land gains …" / "lands you control gain …"       temporary, elsewhere
#:
#: DEFAULT TO NOT-SELF when the phrasing is unrecognised. Overcounting mana tells
#: the model it can cast things it cannot, which is the failure that produced
#: this bug; undercounting only makes a deck look slower than it is.
#: Checked against the NEAR window — the clause that introduces the grant. These
#: must NOT be looked for further back: Sachi, Daughter of Seshiro opens with
#: *"OTHER Snake creatures you control get +0/+1"* and then grants to "Shamans
#: you control", which she is.
_GRANTED_AWAY = re.compile(r"\bopponent|\bother\b|\btarget\b", re.IGNORECASE)
#: `…, and it has "{T}: Add {G}."` — the card talking about ITSELF, which only
#: Dryad Arbor and Jasconian Isle do, both in parenthetical reminder text.
#:
#: A bare `it has$` was too loose and four cards proved it. In **Jiang Yanggu**
#: (*"Each creature you control with a +1/+1 counter ON IT HAS …"*) the "it" is
#: the recipient; in **Llanowar Mentor** and **The Bus Runner** it is a TOKEN
#: created one sentence earlier; in **Nature's Embrace** it is the enchanted
#: permanent. Requiring `and` or the start of the clause rejects all four, and
#: they then fall through to the class test, which cannot match a two-letter
#: noun and so returns foreign.
#:
#: A SECOND, WIDER WINDOW LOOKING FOR `token|create|enchanted|equipped|emblem`
#: WAS WRITTEN FOR THOSE FOUR CARDS AND THEN DELETED: swept across all 34,890
#: cards it changed **zero** readings, because the fallthrough above already
#: covers them. A guard that cannot fail is not a guard, it is a claim that
#: something is being checked.
_GRANT_TO_SELF = re.compile(r"(?:^|\band)\s+it has\s*$", re.IGNORECASE)
#: `Creatures you control have "…"`, `All Slivers have "…"`, `Basic lands you
#: control have "…"`. The noun phrase is the class the ability is granted to.
#: `have vigilance and "…"` — Inga and Esika grants keywords ALONGSIDE the mana
#: ability, so the verb is not the last thing before the quote. The optional tail
#: absorbs those, and refuses to cross a sentence so it cannot reach back into an
#: unrelated clause.
_GRANT_CLASS = re.compile(
    r"(?:^|[.;]\s*|\bAll\s+)(?P<noun>[A-Za-z][A-Za-z' ]{2,40}?)"
    r"(?:\s+you control)?\s+(?:have|has|gain|gains)"
    r"(?:\s+[A-Za-z,' ]{1,60}?\s+and)?\s*$", re.IGNORECASE)
#: Plurals the naive rule gets wrong. `Elves` is the one that matters — Thranduil
#: is an Elf Noble — though `Other` already excludes that card on its own.
_IRREGULAR = {"elves": "elf", "dwarves": "dwarf", "thieves": "thief",
              "wolves": "wolf", "leaves": "leaf"}


def _singular(word):
    low = word.lower()
    if low in _IRREGULAR:
        return _IRREGULAR[low]
    for suffix, replacement in (("ies", "y"), ("es", ""), ("s", "")):
        if low.endswith(suffix) and len(low) > len(suffix) + 1:
            return low[: -len(suffix)] + replacement
    return low


def _grant_is_to_self(text, quote_start, type_line):
    """Does a quoted ability starting at `quote_start` belong to THIS card?"""
    # THE WINDOW STOPS AT THE CLAUSE THAT INTRODUCES THE GRANT. Reading a flat
    # 90 characters crossed sentences, and Sachi, Daughter of Seshiro paid for
    # it: her first line is *"OTHER Snake creatures you control get +0/+1"* and
    # her second grants `{T}: Add {G}{G}` to "Shamans you control" — which she
    # is. The stray "Other" from the line above marked her own ability foreign.
    #
    # NOT `.rstrip("and")` either — that strips any of those CHARACTERS, so a
    # window ending in "command" becomes "comm". `_GRANT_CLASS` matches the
    # trailing `and` as a word instead.
    window = text[max(0, quote_start - 90):quote_start]
    for boundary in ("\n", ". ", "; ", "• "):
        if boundary in window:
            window = window.rsplit(boundary, 1)[1]
    window = window.replace("\n", " ").rstrip()
    if _GRANT_TO_SELF.search(window):
        return True
    if _GRANTED_AWAY.search(window):
        return False
    match = _GRANT_CLASS.search(window)
    if not match:
        return False
    line = (type_line or "").lower()
    words = [w for w in match.group("noun").split() if w.lower() != "basic"]
    # "Creature tokens you control" is caught by _GRANTED_AWAY above; what is
    # left is a plain class name, and one word of it matching the type line is
    # enough — `Basic lands` -> land, `All Slivers` -> sliver.
    return any(_singular(w) in line for w in words)


def _strip_foreign_grants(oracle_text, type_line):
    """Remove quoted abilities this card granted to something else."""
    text = oracle_text or ""
    out, at = [], 0
    for match in re.finditer(r'"[^"]*"', text):
        if not _grant_is_to_self(text, match.start(), type_line):
            out.append(text[at:match.start()])
            at = match.end()
    out.append(text[at:])
    return "".join(out)


def produced_mana(oracle_text, type_line=""):
    """Mana a persistent '{T}: Add ...' producer yields per turn (0 if none).

    `type_line` decides whether a QUOTED ability is this card's own. It defaults
    to empty, which reads every granted ability as foreign — the conservative
    direction, and byte-identical to the old behaviour for the 34,745 cards that
    grant nothing.
    """
    oracle_text = _strip_foreign_grants(oracle_text, type_line)
    match = _TAP_ADD_RE.search(oracle_text or "")
    if not match:
        return 0
    # The activation cost is everything from `{T}` back to the clause start.
    cost = (oracle_text or "")[max(0, match.start() - 40):match.start()
                               + match.group(0).index(":")]
    if _CONSUMING_COST.search(cost):
        return 0
    body = match.group(1)
    # ALTERNATIVES ARE A CHOICE, NOT A SUM. `Add {R}, {G}, or {W}` is ONE mana
    # and counting the symbols gives three; `Add {U} or {C}{U}` is two, not
    # three. So take the LARGEST CONSECUTIVE RUN rather than the total — which
    # is also exactly what the old narrow pattern did by accident, since
    # `(?:\{..\})+` stopped at the first comma. Widening the match without
    # this reintroduced the bug as an overcount on every dual-choice rock.
    runs = [len(re.findall(r"\{[WUBRGC0-9]\}", r))
            for r in re.findall(r"(?:\{[WUBRGC0-9]\})+", body)]
    if runs:
        return max(runs)
    word = re.match(r"\s*(one|two|three|four|five|X)\b", body, re.IGNORECASE)
    return _MANA_WORDS[word.group(1).lower()] if word else 0


#: WHAT A ROCK IS WORTH A TURN, NET OF WHAT ITS OWN ABILITY COSTS (2026-11-04).
#: `produced_mana` counts what an ability ADDS, so "{1}, {T}: Add {W}{U}" read as two
#: mana a turn: every Signet was a Sol Ring, and sharknado's curve ran a mana ahead per
#: Signet. The turn loop wants the net, the rate the rest of the turn can spend.
#:
#: `produced_mana` STAYS GROSS AND UNTOUCHED ON PURPOSE. CardBERT's `mana_repeatable`
#: delegates to it (`training/card_fields.py`), so moving that number moves a
#: model-facing field and asks for a retrain over a question the embedding does not ask.
#:
#: THE COST IS THE ABILITY'S OWN CLAUSE, not the 40 characters before `{T}`. That window
#: crossed sentences, so an earlier "Sacrifice a creature: ..." read as this ability
#: consuming its source (`cards.csv` is flattened, so a boundary is ". ", a quote, a
#: closing bracket or the previous ability's colon, as well as a line break). The first
#: ability that does not eat its source is the rate: a later "{T}: Add {G}{G}. Spend this
#: mana only ..." or "Activate only if ..." is a condition, and the sweep says reading the
#: best of them over-credits twenty mana dorks.
_COST_CLAUSE_BOUNDARY = ("\n", ". ", '"', ")", ": ")


def _add_clause_mana(body):
    """Mana one "Add ..." clause yields (see `produced_mana` for the rules it keeps)."""
    runs = [len(re.findall(r"\{[WUBRGC0-9]\}", r))
            for r in re.findall(r"(?:\{[WUBRGC0-9]\})+", body)]
    if runs:
        return max(runs)
    word = re.match(r"\s*(one|two|three|four|five|X)\b", body, re.IGNORECASE)
    return _MANA_WORDS[word.group(1).lower()] if word else 0


def net_produced_mana(oracle_text, type_line=""):
    """`(net, gross)`: the mana a persistent producer adds to a turn's total, its own
    activation cost taken off, and what the same ability adds before that. The gross
    is the colour sources it stands for: a Signet is {W} AND {U} off one other land."""
    text = _strip_foreign_grants(oracle_text, type_line)
    for match in _TAP_ADD_RE.finditer(text or ""):
        head = text[:match.start()]
        start = max(head.rfind(b) + len(b) if b in head else 0 for b in _COST_CLAUSE_BOUNDARY)
        cost = text[start:match.start() + match.group(0).index(":")]
        if _CONSUMING_COST.search(cost):
            continue
        gross = _add_clause_mana(match.group(1))
        # A BOARD-DEPENDENT YIELD IS ALREADY THE CONSERVATIVE ONE (Selvala's X, Magus of
        # the Coffers' "for each Swamp"), so its cost is not taken off a guess of 1.
        if re.match(r"\s*X\b", match.group(1), re.I) or re.search(r"\bfor each\b", match.group(1), re.I):
            return gross, gross
        return max(0, gross - _activation_mana(cost)), gross
    return 0, 0


def body_count(card):
    """Bodies this card contributes when cast: itself (if creature) + tokens."""
    bodies = 1 if "Creature" in card.get("type_line", "") else 0
    text = card.get("oracle_text", "") or ""
    for match in _TOKEN_RE.finditer(text):
        if _is_trigger_x_token(text, match.start()):
            continue
        word = match.group(1)
        bodies += _NUMBER_WORDS.get(word.lower(), 1 if not word.isdigit() else int(word))
    return bodies


#: STATIC COST REDUCTION — `<Type> spells you cast cost {N} less to cast`.
#:
#: THE MODEL SAID "cost reducers are not modeled (conservative)" AND FOR THIS
#: FLEET THAT IS NOT CONSERVATIVE, IT IS WRONG ABOUT THE THESIS. The Ur-Dragon's
#: eminence takes {1} off every Dragon spell from the COMMAND ZONE — always on,
#: from turn one, unremovable — which is 22 of its 24 creatures and takes the
#: mean Dragon from 5.73 to 4.73. Four more reducers sit in the 99 and read as
#: vanilla bodies. A mv5 Dragon with eminence and one Dragonlord's Servant costs
#: 3 in paper and 5 in the model, so every figure about when a threat lands was
#: measured in a world where the commander's ability does not exist.
#:
#: Same class as the two already in the record: the model could not see 65% of
#: the fleet's mana rocks, and the mana model was colourless.
#:
#: The subtype capture is CASE-SENSITIVE and deliberate: `Dragon` is a creature
#: type and `dragon` in flavour prose is not.
_COST_REDUCTION_RE = re.compile(
    r"(?P<other>other )?(?P<what>[A-Z][a-z]+) spells"
    r"(?: you cast)?(?P<chosen> of the chosen type)? cost "
    r"\{(?P<amount>\d)\} less to cast")

#: What a reduction applies to when the card says "the chosen type". A real
#: player names the type they built around, so the model resolves it to the
#: deck's most common creature subtype — stated, because it is a choice the
#: model is making on the pilot's behalf.
CHOSEN_TYPE = "\x00chosen"


#: A REDUCTION THAT SCALES IS NOT A RATE, and the corpus sweep is what caught it.
#: `Creature spells you cast cost {1} less to cast FOR EACH …` — Hamza counts
#: +1/+1 counters, Animar counts counters on itself and starts at zero, and
#: Rakdos counts life the opponents lost this turn, which in a solitaire model
#: is zero forever. The regex stops at "to cast" and would have reported a flat
#: 1 for all three: a plausible number that is wrong, which is the Jeweled Lotus
#: failure exactly. Refused, and named as unmodelled rather than counted.
_SCALING_REDUCTION_RE = re.compile(r"\A for each\b")

#: WHAT A REDUCTION CAN APPLY TO, checked against the corpus's own creature
#: types rather than a word list. The sweep found the regex capturing
#: `Noncreature` (7 cards), `Artifact` (7), `Equipment` (5), `Enchantment` (4)
#: and six colour words (14) — none of them creature subtypes, all of them
#: silently matching nothing once tested against a card's subtypes. A silent
#: half-working matcher is the most expensive kind, so these are REFUSED here
#: instead of quietly reducing nothing. Artifact and noncreature reduction is
#: real and simply not modelled; saying so is the difference.
_ALL_CREATURES = ("Creature",)


#: REDUCERS THAT ARE NOT ABOUT A CREATURE (2026-11-23, Heliod b3-v1's Sapphire Medallion):
#: "<Colour> spells you cast cost {1} less" (the five Medallions), "Instant and sorcery spells
#: you cast cost {1} less" (Goblin Electromancer) and "Spells cost {1} less to cast" (Helm of
#: Awakening, symmetric -- ours is what is priced). The pattern above matched the Medallions'
#: "Blue spells" and refused them, because Blue is not a creature type.
_COLOUR_WORDS = {"White": "W", "Blue": "U", "Black": "B", "Red": "R", "Green": "G"}
_INSTANT_SORCERY_REDUCTION_RE = re.compile(
    r"\binstant and sorcery spells you cast cost \{(?P<amount>\d)\} less to cast", re.IGNORECASE)
_ALL_SPELLS_REDUCTION_RE = re.compile(r"(?:^|\n|\. )spells (?:you cast )?cost \{(?P<amount>\d)\} less to cast",
                                      re.IGNORECASE)


_CLASS_LEVEL_RE = re.compile(r"\{[^}]*\}(?:\{[^}]*\})*: Level \d")


#: A COLOURED REDUCTION (2026-11-27, Morophon, the Boundless): "Spells of the chosen type you
#: cast cost {W}{U}{B}{R}{G} less to cast. This effect reduces only the amount of colored mana
#: you pay." Also Ragemonger ({B}{R}, Minotaur) and Edgewalker ({W}{B}, Cleric). The strict
#: suffix keeps out the Defilers (a life payment), Goblin Influx Array (its generic fallback)
#: and Avatar Aang (which also cuts generic).
_PIP_REDUCTION_RE = re.compile(
    r"(?:spells of the (?P<chosen>chosen) type|(?P<what>[A-Z][a-z]+) spells) you cast cost "
    r"(?P<pips>(?:\{[WUBRG]\})+) less to cast\. This effect reduces only the amount of "
    r"colou?red mana you pay", re.I)


def pip_reduction(card, creature_types=None):
    """`(applies_to, "WUBRG"-style colours)` for a coloured-mana reducer, else None. `applies_to`
    is CHOSEN_TYPE or a creature subtype."""
    text = card.get("oracle_text") or ""
    _lvl = _CLASS_LEVEL_RE.search(text)
    if _lvl:
        text = text[:_lvl.start()]
    got = _PIP_REDUCTION_RE.search(text)
    if not got:
        return None
    colours = "".join(re.findall(r"[WUBRG]", got.group("pips").upper()))
    if got.group("chosen"):
        return (CHOSEN_TYPE, colours)
    what = got.group("what").capitalize()
    if creature_types is not None and what not in creature_types:
        return None
    return (what, colours)


def _pip_reduction_applies(card, applies, chosen):
    subs = card.get("subtypes") or ()
    return (chosen in subs) if applies is CHOSEN_TYPE else (applies in subs)


def reduced_pips(card, pip_reductions, chosen=None):
    """The coloured pips left to pay once every coloured reducer that applies has taken its
    colours off (one pip per colour symbol, an exact single-colour pip first)."""
    left = list(card["pips"])
    for applies, colours in pip_reductions or ():
        if not _pip_reduction_applies(card, applies, chosen):
            continue
        for col in colours:
            _i = next((i for i, p in enumerate(left) if p == frozenset(col)), None)
            if _i is None:
                _i = next((i for i, p in enumerate(left) if col in p), None)
            if _i is not None:
                left.pop(_i)
    return left


def cost_reduction(card, creature_types=None):
    """`(amount, applies_to, excludes_self)` for a static reducer, else None.

    `applies_to` is a creature subtype, `CHOSEN_TYPE`, or None for every
    creature spell. GENERIC ONLY — a reduction can never pay a coloured pip,
    which is why the caller floors the result at the pip count rather than at
    zero.
    """
    text = card.get("oracle_text") or ""
    # A CLASS'S LEVELS ARE PAID FOR (2026-11-25, Artist's Talent): "{2}{R}: Level 2 / Noncreature
    # spells you cast cost {1} less" is not a reduction the card has when it lands. Only the text
    # before the first level is the card's from the start.
    _lvl = _CLASS_LEVEL_RE.search(text)
    if _lvl:
        text = text[:_lvl.start()]
    _is = _INSTANT_SORCERY_REDUCTION_RE.search(text)
    if _is and not _SCALING_REDUCTION_RE.match(text[_is.end():]):
        return (int(_is.group("amount")), ("types", ("Instant", "Sorcery")), False)
    _all = _ALL_SPELLS_REDUCTION_RE.search(text)
    if _all and not _SCALING_REDUCTION_RE.match(text[_all.end():]):
        return (int(_all.group("amount")), ("any",), False)
    got = _COST_REDUCTION_RE.search(text)
    if not got:
        return None
    if _SCALING_REDUCTION_RE.match(text[got.end():]):
        return None
    what = got.group("what")
    # A CARD-TYPE REDUCTION (2026-11-25, Valeria Richards and Longshot, Rebel Bowman: "Noncreature
    # spells you cast cost {1} less"). The type check below refused the word as not a creature type,
    # so the discount was read as nothing while it cut every wheel, counter and Shark Typhoon.
    if what == "Noncreature" and not got.group("chosen"):
        return (int(got.group("amount")), ("noncreature",), bool(got.group("other")))
    if what in ("Artifact", "Enchantment") and not got.group("chosen"):
        return (int(got.group("amount")), ("types", (what,)), bool(got.group("other")))
    if what in _COLOUR_WORDS and not got.group("chosen"):
        return (int(got.group("amount")), ("color", _COLOUR_WORDS[what]), bool(got.group("other")))
    if got.group("chosen"):
        applies = CHOSEN_TYPE
    elif what in _ALL_CREATURES:
        applies = None
    elif creature_types is not None and what not in creature_types:
        return None
    elif creature_types is None and what in _NOT_A_CREATURE_TYPE:
        return None
    else:
        applies = what
    return (int(got.group("amount")), applies, bool(got.group("other")))


#: A SPELL THAT DISCOUNTS ITSELF OFF OUR BOARD (2026-11-29, Gishath chimil-v1): "This spell costs
#: {X} less to cast, where X is the greatest power among creatures you control" (The Great Henge,
#: Ghalta the Unstoppable, Molten Monstrosity, Mitotic Ultimus, The Skullspore Nexus), "the total
#: power of creatures you control" (Ghalta, Primal Hunger, Volcanic Salvo, The Lord of the Eagles)
#: and "the greatest toughness" (Ghalta the Immovable). The model priced every one at its printed
#: mana value -- Henge and Ghalta read as nine-drops behind a 7/6 commander that makes them two --
#: so net-change charged the branch for a cost it never pays. Corpus sweep, 2026-11-29: exactly
#: those nine match; "for each creature on the battlefield" (Blasphemous Act, Vanquish the Horde)
#: counts the opponents' boards too and is NOT read here. Printed power and toughness only (no
#: anthem, no lord): a FLOOR on the discount, never more than paper gives.
_SELF_DISCOUNT_RE = re.compile(
    r"\bthis spell costs \{X\} less to cast, where X is the (?P<agg>greatest|total) "
    r"(?P<stat>power|toughness) (?:among|of) creatures you control", re.IGNORECASE)

#: The marker `goldfish_turn` puts in `reductions`, beside the live battlefield list, so
#: `reduced_cost` can read the board without a new argument at every one of its call sites.
SELF_BOARD = ("self_board",)


def self_discount(card):
    """`(agg, stat)` -- ("greatest"|"total", "power"|"toughness") -- for a spell that costs {X}
    less off our own board, else None."""
    got = _SELF_DISCOUNT_RE.search(card.get("oracle_text") or "")
    return (got.group("agg").lower(), got.group("stat").lower()) if got else None


def _self_discount_amount(how, battlefield):
    """X for `self_discount`'s `(agg, stat)` over the battlefield tuples (power at [0],
    toughness at [6])."""
    agg, stat = how
    vals = [max(int(e[0] if stat == "power" else e[6]), 0) for e in battlefield]
    if not vals:
        return 0
    return max(vals) if agg == "greatest" else sum(vals)


def _corpus_creature_types():
    """The corpus's own creature types, memoised.

    `analysis.common.creature_types` is the one scan, shared with `assess` and
    `power_creep`, so the triage that WARNS a pilot and the model that PRICES
    their deck cannot drift on what a tribe is. Returns None when there is no
    corpus, and `cost_reduction` then falls back to its own refusal list — a
    unit test with no data behind it still rejects the right words.
    """
    global _CREATURE_TYPES_CACHE
    if _CREATURE_TYPES_CACHE is _UNSET:
        try:
            from manamap.analysis import common as _acommon
            from manamap.pilot import card_pool
            _CREATURE_TYPES_CACHE = _acommon.creature_types(card_pool.load_frame())
        except Exception:                      # pragma: no cover - defensive
            _CREATURE_TYPES_CACHE = None
    return _CREATURE_TYPES_CACHE or None


_UNSET = object()
_CREATURE_TYPES_CACHE = _UNSET


def reduced_cost(card, reductions, chosen=None, pip_reductions=()):
    """What this spell costs with these static reducers in play.

    GENERIC ONLY, floored at the coloured pip count. A cost reduction can never
    pay a coloured pip — `{4}{W}{U}{B}{R}{G}` with three reducers out is still
    five mana, not two — and flooring at zero instead would have made a
    five-colour commander look castable off two lands.
    """
    total = 0
    board = None
    for amount, applies, excludes_self in reductions:
        if applies == SELF_BOARD:
            # Not a reducer: the live battlefield, for a spell that discounts itself off it.
            board = amount
            continue
        # `is_commander` is NOT a key `classify` emits — the commander is never
        # in the library — so it stays a `.get`. Everything else is subscripted,
        # because `test_every_signal_the_model_sets_is_read_by_something` counts
        # a subscript as the proof a flag is acted on and a `.get` would let a
        # key look read while nothing used it.
        if excludes_self and card.get("is_commander"):
            continue
        if applies is None:
            if card["is_creature"]:
                total += amount
        elif isinstance(applies, tuple):
            # a colour ("Blue spells"), a pair of card types, or every spell (2026-11-23)
            if applies[0] == "any" \
                    or applies[0] == "noncreature" and not card["is_creature"] \
                    or applies[0] == "color" and any(applies[1] in p for p in card["pips"]) \
                    or applies[0] == "types" and any(t in (card.get("type_line") or "")
                                                    for t in applies[1]):
                # `.get`: the commander's record is built by hand and carries no type line
                total += amount
        elif applies is CHOSEN_TYPE:
            if chosen and chosen in card["subtypes"]:
                total += amount
        elif applies in card["subtypes"]:
            total += amount
    # A {2/C} symbol costs one coloured mana, not two (`twobrid_saving`, classify). Subscripted
    # behind a membership test, not `.get`: the commander's hand-built record carries none, and
    # `test_every_signal_the_model_sets_is_read_by_something` counts only a subscript as a read.
    _saving = card["twobrid_saving"] if "twobrid_saving" in card else 0
    # A COLOURED REDUCER (Morophon) takes pips off, and the mana value with them.
    _pips = reduced_pips(card, pip_reductions, chosen) if pip_reductions else card["pips"]
    _off = len(card["pips"]) - len(_pips)
    # A SPELL THAT DISCOUNTS ITSELF (`self_discount`): membership-tested and subscripted, like
    # `twobrid_saving`, because the commander's hand-built record carries no such key.
    _self = card["self_discount"] if "self_discount" in card else None
    if _self and board:
        total += _self_discount_amount(_self, board)
    return max(len(_pips), int(card["cmc"]) - _saving - _off - total)


#: The fallback when no corpus is loaded — the classes the sweep actually found,
#: so a unit test with no corpus behind it still refuses the right words.
_NOT_A_CREATURE_TYPE = frozenset({
    "Noncreature", "Artifact", "Equipment", "Enchantment", "Aura", "Vehicle",
    "Lair", "Lesson", "Arcane", "Historic", "Legendary", "Commander",
    "Planeswalker", "Multicolored", "Colorless",
    "White", "Blue", "Black", "Red", "Green",
})


#: "Changeling (This card is every creature type.)" — and it is every type in
#: EVERY ZONE, so a changeling SPELL on the stack is a Dragon spell and takes a
#: Dragon's discount. 61 of them are legal here and the type line says
#: `Shapeshifter`, so reading it literally makes every one of them invisible to
#: eminence, to Lathliss and Miirym's "another Dragon enters", and to a tribal
#: cost reducer. Universal Automaton is a {1} Dragon that this deck casts for
#: nothing; the model would have priced it at one.
_CHANGELING_RE = re.compile(r"\bchangeling\b|is every creature type", re.IGNORECASE)
#: THE CARD ITSELF IS A CHANGELING (2026-11-24). The phrase matched a TOKEN's changeling too:
#: Black Market Connections ("a 3/2 colorless Shapeshifter creature token with changeling. (It
#: is every creature type.)") read as every creature type, so it was a Vampire spell to Edgar's
#: eminence. Corpus: 12 non-creature cards matched; a creature or kindred card keeps the read.
_SELF_CHANGELING_TYPES = ("Creature", "Kindred", "Tribal")


def subtypes_of(type_line, oracle_text=None):
    """The subtypes after the em dash. `Legendary Creature — Dragon` -> {Dragon}.

    A CHANGELING IS EVERY CREATURE TYPE, which is a rules fact rather than a
    heuristic, so it answers the corpus's whole type list. Falls back to the
    literal type line when no corpus is loaded — a unit test with no data behind
    it still gets the printed types.
    """
    if oracle_text and _CHANGELING_RE.search(oracle_text) and any(
            t in (type_line or "") for t in _SELF_CHANGELING_TYPES):
        every = _corpus_creature_types()
        if every:
            return frozenset(every)
    if "\u2014" not in (type_line or ""):
        return frozenset()
    tail = type_line.split("\u2014", 1)[1].split("//")[0]
    return frozenset(w for w in tail.split() if w[:1].isupper())


def chosen_type_for(cards):
    """The creature subtype a player would name. Most common wins; ties by name.

    Deterministic, because everything in this model must be: a tie broken by
    dict order would make two identical decks measure differently.
    """
    counts = {}
    for c in cards:
        if "Creature" not in (c.get("type_line") or ""):
            continue
        # A CHANGELING IS EVERY TYPE, so it must not vote on which type the deck
        # is built around — it would add one to all 383 of them and the argmax
        # would become alphabetical noise.
        if _CHANGELING_RE.search(c.get("oracle_text") or ""):
            continue
        for t in subtypes_of(c.get("type_line")):
            counts[t] = counts.get(t, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


#: "As long as your devotion to white is less than five, Heliod isn't a creature."
#: The Theros gods, and the reason a board-power figure can be confidently wrong:
#: a God on the battlefield below its threshold is an ENCHANTMENT and nothing
#: else — it cannot attack, cannot block and has no power. Counting it as a body
#: on arrival overstates the board by its printed power for as long as the
#: threshold is unmet, which on Thassa in this list is essentially the whole game.
#:
#: Only 3 of the 23 enchantment creatures in bodies-v3 carry this clause; the
#: other 20 are creatures the moment they land. It is a narrow gate and a
#: load-bearing one.
_DEVOTION_GATE_RE = re.compile(
    r"as long as your devotion to ([\w\s]+?) is less than (\w+)", re.I)

_DEVOTION_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                   "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

_DEVOTION_COLOURS = {"white": "W", "blue": "U", "black": "B",
                     "red": "R", "green": "G"}


def devotion_gate(card):
    """`{"colors": frozenset, "threshold": int}` for a God, else None.

    DEVOTION COUNTS MANA SYMBOLS, not permanents: each `{W}` in the mana cost of
    a permanent you control is one devotion to white, and a hybrid `{W/U}` counts
    for BOTH. `classify` already stores `pips` as one frozenset per coloured
    symbol, which is exactly that — so nothing new has to be parsed.
    """
    m = _DEVOTION_GATE_RE.search(card.get("oracle_text") or "")
    if not m:
        return None
    words = m.group(1).lower().replace(" and ", " ").split()
    colours = frozenset(_DEVOTION_COLOURS[w] for w in words
                        if w in _DEVOTION_COLOURS)
    raw = m.group(2).lower()
    threshold = _DEVOTION_WORDS.get(raw, int(raw) if raw.isdigit() else 0)
    if not colours or not threshold:
        return None
    return {"colors": colours, "threshold": threshold}


def devotion_of(pips_lists, colours):
    """Devotion to `colours` from every permanent's pip list on the battlefield."""
    return sum(1 for pips in pips_lists for pip in pips if pip & colours)




# ── ANSWERS TO A SCRIPTED HIT (2026-12-13) ──────────────────────────────────────────
#: What a spell in hand can answer when a stress test is run ANSWERED: "wipe" (the whole
#: board), "target" (one permanent: the commander, a named permanent). An instant, or a
#: spell with flash, only: the hit lands on an opponent's turn.
#: BOARD: the team made indestructible, everything phased out, the spell countered.
_ANSWER_BOARD_RE = re.compile(
    r"(?<!target )\b(?:creatures|permanents|nonland permanents) you control (?:gain|have)\b[^.]*?\bindestructible\b"
    r"|\b(?:all|any number of (?:other )?target) (?:nonland |other )?(?:permanents|creatures) you control phase out\b"
    r"|\bcounter target (?:spell|noncreature spell|instant or sorcery spell|sorcery spell)\b"
    # A TEAM REGENERATION beats a destroy wipe as indestructible does (2026-12-17, Meren's
    # Q102: Golgari Charm was never cast against the wipe). Corpus: Golgari Charm, Wail of the
    # Nim, Wrap in Vigor; Loxodon Hierarch is a creature without flash, so not an answer here.
    r"|\bregenerate (?:each|all) creatures? you control\b", re.I)
#: ONE PERMANENT: hexproof, indestructible, shroud or protection on one target or the team,
#: a phase-out of one target, or the removal redirected.
_ANSWER_TARGET_RE = re.compile(
    r"\btarget (?:creature|permanent|nonland permanent|artifact or creature|legendary creature)s?"
    r"(?: you control)? gains?\b[^.]*?\b(?:hexproof|indestructible|shroud|protection from)\b"
    r"|\b(?:creatures|permanents) you control gain hexproof\b"
    r"|\btarget (?:creature|permanent|nonland permanent)(?: you control)?[^.]*\. (?:It|That creature) phases out\b"
    r"|\bchoose new targets for target spell\b", re.I)


def answer_profile(card):
    """The kinds of scripted hit this card answers when it is in hand: a frozenset of
    "wipe" and "target". A board answer also answers one target."""
    text = card.get("oracle_text") or ""
    tl = card.get("type_line") or ""
    if "Land" in tl.split("—")[0]:
        return frozenset()
    if "Instant" not in tl and not re.search(r"(?:^|\n)Flash\b", text):
        return frozenset()
    if _ANSWER_BOARD_RE.search(text):
        return frozenset({"wipe", "target"})
    if _ANSWER_TARGET_RE.search(text):
        return frozenset({"target"})
    return frozenset()


#: SELF-MILL (2026-12-13): a permanent that puts the top of our own library into our graveyard
#: on a trigger of its own -- Stitcher's Supplier, Satyr Wayfinder, Six, Nyx Weaver, Twilight
#: Diviner, Unshakable Tail, Underground Mortuary. Read only where a channel reads the
#: graveyard (`model_commander_recursion`); everywhere else the yard is dark.
#: The SUBJECT must be the card itself ("this creature", "this land", its own name): "whenever
#: another creature enters" is a different card. "Each player mills", "target player mills"
#: and an instant or sorcery's mill are not read; nor is an ability in quotes, which the card
#: GRANTS (Candlestick's equipped creature, Falcon's Redwing token).
_SELF_MILL_RE = re.compile(
    r"\b(?P<trig>when(?:ever)? (?P<subj>[^.,\n]{1,40}?) "
    r"(?P<ev>enters or dies|enters or attacks|enters and at the beginning of your upkeep"
    r"|enters|dies|attacks)"
    r"|at the beginning of your upkeep),\s*(?:you may )?"
    r"(?:(?P<eff>mill|surveil) (?P<n>a|one|two|three|four|five|six|seven|eight|nine|ten|\d+)(?: cards?)?"
    r"|reveal the top (?P<rn>two|three|four|five|six|\d+) cards of your library\.\s*"
    r"you may put an? (?P<rkeep>land|creature) card from among them into your hand\.\s*"
    r"put the rest into your graveyard)"
    r"(?P<keep>\.\s*you may put a land card from among them into your hand)?", re.I)
#: A TAP THAT MILLS (2026-12-14, Skull Prophet: "{T}: Mill two cards."): no other cost. Its
#: `when` is "tap"; the turn loop's policy decides when it is used (it is also a mana source).
_TAP_MILL_RE = re.compile(r"(?:^|\n)\{T\}: mill (a|one|two|three|four|\d+) cards?\.", re.I)
_MILL_WORDS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
               "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def mill_profile(card):
    """Each self-mill trigger on the card: a list of {"when", "n", "surveil", "keep"}.

    `when` is "etb", "dies", "upkeep" or "attack"; `surveil` marks a look the pilot sorts
    (POLICY, AUTHORED: a creature card goes to the yard, anything else stays on top); `keep`
    is the one card type a reveal or a mill may put in hand instead ("land", "creature")."""
    # the FRONT face only: Egon's Throne of Death mills, Egon does not
    text = re.split(r"\s//\s", card.get("oracle_text") or "")[0]
    text = re.sub(r'["\u201c][^"\u201d]*["\u201d]', " ", text)
    tl = (card.get("type_line") or "").split("//")[0]
    if not any(t in tl for t in ("Creature", "Artifact", "Enchantment", "Land", "Planeswalker")):
        return []
    name = (card.get("name") or "").split(" // ")[0]
    short = name.split(",")[0]
    out = []
    for m in _SELF_MILL_RE.finditer(text):
        subj = (m.group("subj") or "").strip()
        if m.group("trig").lower().startswith("when") and not (
                subj.lower().startswith("this ") or subj in (name, short)):
            continue
        ev = (m.group("ev") or "upkeep").lower()
        whens = {"enters or dies": ["etb", "dies"], "enters": ["etb"], "dies": ["dies"],
                 "attacks": ["attack"], "upkeep": ["upkeep"], "enters or attacks": ["etb", "attack"],
                 "enters and at the beginning of your upkeep": ["etb", "upkeep"]}[ev]
        word = (m.group("n") or m.group("rn")).lower()
        n = int(word) if word.isdigit() else _MILL_WORDS[word]
        keep = (m.group("rkeep") or ("land" if m.group("keep") else None))
        keep = keep.lower() if keep else None
        for w in whens:
            out.append({"when": w, "n": n,
                        "surveil": (m.group("eff") or "").lower() == "surveil", "keep": keep})
    tm = _TAP_MILL_RE.search(text)
    if tm and "Creature" in tl:
        w = tm.group(1).lower()
        out.append({"when": "tap", "n": int(w) if w.isdigit() else _MILL_WORDS[w],
                    "surveil": False, "keep": None})
    return out


#: PERSIST AND UNDYING (2026-12-14), the KEYWORD on its own line only: "creatures you control
#: have persist" (Cauldron Haze, Mikaeus) is a grant to other cards, not read here.
#: Anchored on the keyword's OWN reminder text ("Undying (When this creature dies, if it had no"),
#: or the keyword alone on a line: the corpus frame stores oracle text without line breaks, so a
#: line anchor alone read 7 of 48. A conditional grant ("has persist as long as") does not match.
_DIES_BACK_RE = re.compile(
    r"\b(persist|undying) \(when this creature dies, if it had no|^(persist|undying)$", re.I | re.M)


def dies_back_profile(card):
    """"persist" or "undying" when this creature returns once after it dies, else None."""
    if "Creature" not in (card.get("type_line") or "").split("//")[0]:
        return None
    m = _DIES_BACK_RE.search(re.split(r"\s//\s", card.get("oracle_text") or "")[0])
    return (m.group(1) or m.group(2)).lower() if m else None


#: A DEATH THAT PUTS CREATURES ONTO THE BATTLEFIELD (2026-12-13, Protean Hulk, the corpus's one
#: card): "When this creature dies, search your library for any number of creature cards with
#: total mana value 6 or less, put them onto the battlefield". The budget is read; which creatures
#: are fetched is the turn loop's stated policy (the biggest that still fit, Meren's own).
_DEATH_TUTOR_RE = re.compile(
    r"when (?:this creature|[A-Z][\w' ,-]{2,30}?) dies, (?:you may )?search your library for any "
    r"number of creature cards with total mana value (\d+) or less, put them onto the battlefield",
    re.I)


def death_tutor_profile(card):
    """`{"total_mv": N}` for a creature whose death puts creatures with total mana value N or less
    from the library onto the battlefield, else None."""
    m = _DEATH_TUTOR_RE.search(card.get("oracle_text", "") or "")
    return {"total_mv": int(m.group(1))} if m else None


#: REMOVAL OF ONE OPPOSING CREATURE (2026-12-13). The goldfish has no opponent, so this is read
#: in one place only: the blocker stress, where it clears that turn's chump. Three shapes:
#: "spell", an instant or sorcery that destroys or exiles a target creature (Deadly Rollick,
#: Swords to Plowshares, Assassin's Trophy); "enters", a creature whose entry does (Noxious
#: Gearhulk, Meteor Golem, Duplicant); "sweep", -N/-N to the opponents' creatures (Massacre
#: Wurm). Not a creature CARD (Corpse Appraiser exiles one from a graveyard), not an attacking
#: one (Pitfall Trap), not ours. Corpus sweep 2026-12-13: 421 spells, 76 creatures, 47 sweeps;
#: a condition on the target (nonblack, dealt damage this turn) is not read, a ceiling.
_RM_TARGET = (r"(?:another |up to one |any number of )?target (?:nontoken |nonland |non-?\w+ |"
              r"tapped |blocking )?(?:creature|permanent|nonland permanent|artifact or creature|"
              r"creature or planeswalker|creature or vehicle)s?(?! card)(?! you control)\b")
_RM_SPELL_RE = re.compile(r"(?:^|\n|\. )(?:Destroy|Exile) " + _RM_TARGET, re.I)
_RM_ENTERS_RE = re.compile(r"\bWhen (?:this creature|[A-Z][\w' ,-]{1,40}?) enters,? (?:you may )?"
                           r"(?:destroy|exile) " + _RM_TARGET)
_RM_SWEEP_RE = re.compile(r"\bcreatures your opponents control get -\d+/-\d+", re.I)


def removal_profile(card):
    """"spell", "enters" or "sweep" for a card that can remove one opposing creature, else None."""
    text = card.get("oracle_text", "") or ""
    tl = card.get("type_line") or ""
    if ("Instant" in tl or "Sorcery" in tl) and _RM_SPELL_RE.search(text):
        return "spell"
    if "Creature" in tl and _RM_ENTERS_RE.search(text):
        return "enters"
    if _RM_SWEEP_RE.search(text):
        return "sweep"
    return None
