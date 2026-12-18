"""ONE GAME. `simulate_once` — the goldfish's turn loop, moved out verbatim.

MOVED OUT OF `goldfish.py` ON 2026-09-13. It is 1,999 lines in one function
with 239 assigned locals and ten nested closures, and that is not tidied here:
this is a MOVE, proved by a byte-identical fleet re-measurement, and a move plus
a tidy is a change nobody can review. Decomposing the function itself is its own
task with its own proof.

WHAT IT IS. Deal seven, mulligan by `keepable`, then `max_turn` turns of: untap,
upkeep triggers, draw, land, cast by channel (rocks, tutors, bodies, payoffs),
combat, end step. Every figure the bench quotes about resource development comes
out of here, seeded, so two runs of the same list at the same seed are the same
games.

WHY IT IS THIS SHAPE. The channels are the model's whole epistemology: a card is
cast only if some casting loop SELECTS it, and a card matching no channel sits
in hand for ten turns while its profile says exactly what it would have done.
That failure was found five times in one session and only caught as a class on
the fourth — see `model_coverage.never_cast` and `docs/gotchas-bench.md`.

MAP OF `simulate_once` (in order; search for the quoted comment):
  setup              the opening seven, the mulligan, the per-game state — every
                     list that must stay index-aligned with `battlefield`
                     (`creature_types`, `creature_flying`), `team_anthem`,
                     `static_anthems` and `_lord_bonuses`
  each turn:
    untap/upkeep     "THE UNTAP STEP"; opponents' draws ("THE OPPONENT'S DRAWS",
                     three seats for what WE gain); upkeep and landfall triggers;
                     recurring draw engines
    closures         `draw_n`, `discard_n`, `creature_entered` (THE ONE DOOR onto
                     the battlefield — every payoff fires here), `spend`,
                     `_commander_arrives`, `_note_cast` (EVERY cast goes through
                     it, or storm undercounts), `_free_creature_enters`
    rituals          "RITUALS (2026-10-05)" — cast only when they are the difference
    commander        the commander, then the partner, then the declared attack tutor
    casting loops    reducers -> ETB payoffs -> rocks -> tutors -> Treasure -> the
                     activated wheel -> Blood -> draw spells -> storm -> combat
                     payoffs -> engine permanents (`_engine_permanent`, the
                     predicate a new channel must be taught) -> noncreature
                     anthems -> bodies ("Spend what's left on bodies") -> X spells
                     -> Blood and the draws you buy
    combat           "Combat step": `_may_attack` (the attack gate, field 10),
                     attackers with `team_anthem` + `_lord_bonuses` + pumps,
                     extra combats, commander damage, poison
    after combat     commander animate, Rooms, mass animation, deaths, the drain
                     pillar, the per-turn series
  return             the per-game result `goldfish.aggregate` reads

THE BATTLEFIELD ENTRY is an 11-tuple: power, arrived, haste, mult, is_token,
(infect, toxic), toughness, tapped, temporary, attack_gate, static lord. A
rewrite of an entry keeps `_e[8:]`, so a new field rides through every site.
"""

from fractions import Fraction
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
    GEYSER_TAPPED_SHARE,
    GOLDFISH_OPPONENTS,
    GOLDFISH_POISON_TO_LOSE,
    GOLDFISH_SEED,
    OPPONENT_HAND,
    OPPONENT_CASTS_PER_TURN,
    OPPONENT_NONCREATURE_SHARE,
    CUMULATIVE_UPKEEP_MAX_AGE,
    LIFE_CHAIN_LIBRARY_FLOOR,
    LIFE_PAID_FLOOR,
    LIFE_REFILL_HAND_MAX,
    ROCK_SAC_MIN_MANA,
    CAVE_SAC_MIN_MANA,
    DRAW_HAND_MIN,
    TITHE_PAY_RATE,
)
from manamap.pilot import manabase
from manamap.pilot.common import (
    deck_dir, deck_file, front_field, load_deck_cards)

from manamap.pilot.goldfish_profiles import (
    SPELL_CAST_GATE,
    FIRST_NONCREATURE_GATE,
    lord_applies,
    ETB_CHAIN_LIMIT,
    FREE_CAST_DEPTH_LIMIT,
    GOLDFISH_MAX_MULLIGANS,
    GOLDFISH_OPPONENT_LIFE,
    GOLDFISH_POISON_TO_LOSE,
    WHEEL_MIN_HAND,
    can_pay,
    devotion_of,
    has_event_payoff,
    is_death_engine,
    is_etb_engine,
    reduced_cost,
    SELF_BOARD,
    reduced_pips,
    apply_counter_mod,
    bonus_for,
    tutor_reaches,
)
from manamap.pilot.goldfish_library import (X_DRAW_MIN, _target_met, keep_rule_passes,
                                            keepable)


#: THE SCRIPTED HITS THIS MODEL CAN TAKE (2026-12-12). The COMMANDER can leave: what
#: it registers goes through one door (`_commander_arrives`) and is undone in the hit. A
#: WIPE can land: while one is declared every creature card's arrival is bracketed and what
#: it registered is kept as its ledger (`_led_open`), so the wipe removes the bodies AND
#: what they were doing. Removing the bodies alone would leave every engine working and
#: read as a deck that shrugs the hit off. ONE NAMED PERMANENT can leave the same way: its
#: arrivals are bracketed and its ledger undone, and a game that cast it at a site with no
#: bracket says so (`stress_unbracketed`), which the report reads as NOT RUNNABLE for that
#: card. A COUNTERSPELL lands on a named spell's first cast from the declared turn: the cast
#: counts (the mana is spent, cast triggers fire, the card goes to the graveyard) and nothing
#: resolves. Only a cast site that asks `_countered` can take one; a target cast anywhere
#: else is flagged (`stress_counter_missed`) and reported NOT RUNNABLE, never run as a miss.
def fetch_score(colors, have):
    """How well a land a ramp spell could fetch covers the colours the board is short of:
    one over (one plus the sources of it) for each of its colours (a stated policy).

    EXACT, in fractions (2026-12-13): a float sum over a colour SET rounds in the order
    the set iterates, which Python's string hashing changes per process, so a G/U and a
    B/R/G land that tie were picked differently run to run (known-issues 32). A tie now
    goes to the first in library order in every process.
    """
    return sum((Fraction(1, 1 + have[col]) for col in colors if col in have), Fraction(0))


STRESS_RUNNABLE = frozenset({"graveyard_exile", "commander_removal", "wipe",
                             "permanent_removal", "counterspell", "blockers"})

#: WARP IN HELIOD'S WINDOW, A STATED POLICY (2026-12-16, heliod study 013): under the Warped
#: Eclipse the window may warp a card for its warp cost less the discount (CR 601.2f, 118.9d),
#: and recast one from exile for its mana cost less the discount. Warped at an opponent's end
#: step, it is exiled at OUR next end step (CR 513.2), so it swings first. On; the tests strike it.
WINDOW_WARP = True
#: THE EARTHBEND LOOP, A STATED POLICY WITH BOUNDS (2026-12-16, R&D Q064; the pilot: "attacking
#: with a land, or sacrificing it after it's a creature, it re-enters and triggers another
#: landfall"). An earthbent land that dies returns to the battlefield tapped (Toph's reminder
#: text), so a sacrifice is a creature death (Meren's counter) AND a landfall (Toph's). After
#: combat, the turn the attack earthbent it:
#:   "never"   it is never sacrificed (the floor; the model before 2026-12-16)
#:   "outlet"  it is sacrificed every turn a free sacrifice outlet is in play (the default)
#:   "always"  it is sacrificed every turn, as if an outlet were always there (the ceiling)
#: Its counters go with it; the next attack earthbends a land again for the experience then.
#: Dying in combat is not modelled (nothing blocks).
EARTHBEND_SAC = "outlet"
#: LANDFALL FROM A LAND NOT PLAYED (2026-12-16, R&D Q064): a ramp spell's land, Elder's, an
#: earthbent land returning. On; the tests strike it (the model before 2026-12-16).
EFFECT_LANDFALL = True
#: A TURN'S DAMAGE IS REPORTED UP TO LETHAL (2026-12-15, the pilot's call): one opponent's 40
#: life and no further. The turn loop computes the raw figure; only the report caps it. On;
#: a test that proves a card adds damage turns it off, because by turn ten both of its arms
#: sit at the cap and a payoff cannot show (2026-12-16: 13 model tests saturated).
DAMAGE_CAP_AT_LETHAL = True


#: A LANDFALL TOKEN IS NOT A TOKEN ON CAST (2026-12-17, `model_lands`). The token reader took
#: Rampaging Baloths, Zendikar's Roil, Titania, Teval, Field of the Dead and Avenger's Plants as
#: ONE token when the card arrives. Under `model_lands` the payoff makes them per event instead,
#: so the arrival token is struck from a copy of the card (cached, one copy per card object, so
#: the copies of a card stay one object). Without the declaration the old reading stands.
_LANDS_FIXED = {}

#: THE BIG TURN'S TRIGGER, A STATED POLICY (AUTHORED, 2026-12-17): a mass land return (Splendid
#: Reclamation cast, Aftermath Analyst sacrificed) is fired once the graveyard holds this many land
#: cards, after the main phase's casts so every landfall payoff that could be out is out.
MASS_RETURN_MIN = 3


def _lands_fixed(card):
    hit = _LANDS_FIXED.get(id(card))
    if hit is not None and hit[0] is card:
        return hit[1]
    lf = card["engine"].get("landfall")
    fixed = card
    if lf and (lf["etb_per_land"] or any(t["token"] for t in lf["triggers"])):
        own = 1 if "Creature" in (card.get("type_line") or "") else 0
        fixed = dict(card, bodies=own, creature_bodies=own)
        if card.get("combat"):
            fixed["combat"] = dict(card["combat"], token_bodies=0, token_power=0)
    _LANDS_FIXED[id(card)] = (card, fixed)
    return fixed


def simulate_once(rng, library, commander_cmc, targets, max_turn,
                  model_treasures=False, model_combat=False, model_draw=False,
                  model_sacrifice=False, model_drain=False, model_deaths=None,
                  model_colors=False, commander_pips=None,
                  command_zone_reduction=(), chosen_type=None,
                  commander_subtypes=frozenset(), commander_combat=None,
                  commander_grants_lifelink_to=None,
                  commander_animate=None,
                  commander_cast_token=None, interaction_names=frozenset(),
                  attack_tutor=None, model_discard=False, partner=None,
                  commander_event=None, commander_reveal=None,
                  commander_damage=None, model_hand_limit=False,
                  commander_copy=False, hold_until=None, keep_rule=None,
                  tutor_first=(),
                  commander_recursion=None, combo_lines=None, model_approach=False,
                  track_dragon_colours=False, castable_watch=None,
                  commander_flash_discount=None, stress=(), commander_top_play=None,
                  model_lands=False, commander_tap_surveil=0):
    """One goldfish iteration. Returns a per-iteration result dict.

    `stress` is the scripted hits this game takes (`goldfish_targets.json`'s `stress`,
    2026-12-12), each a dict with a `kind`. A hit with a `turn` lands BEFORE that turn
    of ours begins, as if an opponent did it since our last one. Only the kinds in
    `STRESS_RUNNABLE` do anything; with none given the game is byte-for-byte the one
    it always was.

    `partner` is the second commander of a Partner pair as
    `{cmc, pips, combat, event, grants_lifelink_to}`; it is cast on its own
    curve after the first and arrives through the same door."""
    if model_lands:
        library = [_lands_fixed(c) for c in library]
    deck = library[:]
    rng.shuffle(deck)

    hand = deck[:7]
    deck = deck[7:]
    # Captured BEFORE the mulligan loop rebinds `hand`. The two populations
    # answer different questions and must not be conflated: the first seven is
    # what the keep rule is applied to, the kept hand is what you actually play.
    # Reporting the kept hand as "opening" made the distribution nearly
    # invariant to deck composition — every deck looks ~99% healthy at 2-5
    # lands, because that is the keep rule restating itself.
    first_seven_lands = sum(1 for c in hand if c["is_land"])

    attack_tutor_fired = 0
    # THE SPELL COUNT. There was none before this, which is why STORM —
    # a mechanic defined entirely by the count — was unreadable, and why
    # per-cast damage and magecraft had nothing to fire on.
    spells_cast_total = 0
    per_cast_engines = []      # Guttersnipe: damage on a CAST, never a copy
    magecraft_engines = []     # Storm-Kiln Artist: fires on cast OR COPY
    cast_damage_engines = []       # Sarkhan's Unsealing: damage on a big creature cast
    reveal_fired = 0               # the declared combat-damage reveal (Gishath)
    earthbend_loops = 0            # earthbent lands sacrificed and returned (`EARTHBEND_SAC`)
    reveal_bodies = 0
    land_mana_bonus = 0            # extra mana per land tapped (Mirari's Wake)
    # CREATURE-ONLY RAINBOW LANDS IN PLAY (2026-12-15): wildcards for a creature spell's pips.
    creature_wild_lands = {"any": 0, "chosen": 0}
    legendary_wild_sources = [0]
    # MONSTROUS VORTEX (2026-12-15): the power thresholds of the cast-a-big-creature discovers out.
    cast_power_discovers = []
    # DESCENDANTS' PATH (2026-12-15): the turn each upkeep reveal-and-cast permanent arrived.
    upkeep_reveal_casters = []
    upkeep_reveal_turn = [0]

    def _creature_wilds(card):
        """How many creature-only rainbow lands in play can pay this card's pips: every
        "a creature spell" land for any creature, and the "of the chosen type" ones only
        for a creature of that type (2026-12-15). And the legendary-only sources (Delighted
        Halfling, Plaza of Heroes) for a legendary spell; the commander stub carries no type
        line, and a commander is legendary."""
        if not card:
            return 0
        _leg = legendary_wild_sources[0] if (
            card.get("is_commander") or "Legendary" in (card.get("type_line") or "")) else 0
        if not (card.get("is_creature") or "Creature" in (card.get("type_line") or "")):
            return _leg
        _leg_typed = _leg
        _typed = creature_wild_lands["chosen"] if (
            chosen_type and chosen_type in (card.get("subtypes") or ())) else 0
        return creature_wild_lands["any"] + _typed + _leg_typed

    def _x_power_bonus():
        """What the X producers in play add beyond the 1 `produces` already credits: X, the
        greatest printed power among our creatures, less the {G} and that 1. From the turn
        after one arrives (it taps). Printed power only: a floor, like `self_discount`."""
        _x = [e for e in battlefield if len(e) > 12 and e[12]
              and ((e[12].get("card") or {}).get("x_power_mana")) and e[1] < turn]
        if not _x:
            return 0
        _top = max((max(int(e[0]), 0) for e in battlefield), default=0)
        return sum(max(0, _top - 2) for _ in _x)
    attack_tutor_debt = 0.0
    attack_enabler_out = False
    tutor_enabled_turns = 0
    tutor_eligible_turns = 0
    # DEVOTION, and the gods waiting on it. `battlefield_pips` is one pip list
    # per nonland permanent in play; `pending_gods` holds the gods that have
    # RESOLVED but are not creatures yet. A god below its threshold is an
    # enchantment: no power, no attack, no block. It still contributes its own
    # pips to devotion, which is what lets a second god switch a first one on.
    battlefield_pips = []
    pending_gods = []
    mulligans = 0
    while not keepable(hand) and mulligans < GOLDFISH_MAX_MULLIGANS:
        mulligans += 1
        deck = library[:]
        rng.shuffle(deck)
        hand = deck[:7]
        deck = deck[7:]
    # A MULLIGAN COSTS A CARD (CR 103.5, 2026-11-04), and this model redrew a free seven every
    # time. The first in a multiplayer game IS free (103.5c); each one after it bottoms a card.
    # What goes: lands past the fourth first, then the most expensive card.
    for _ in range(max(0, mulligans - 1)):
        _lands = [c for c in hand if c["is_land"]]
        _pick = (_lands[-1] if len(_lands) > 4 else
                 max((c for c in hand if not c["is_land"]), key=lambda c: c["cmc"],
                     default=hand[-1]))
        del hand[next(i for i, c in enumerate(hand) if c is _pick)]
        deck.append(_pick)

    kept_hand_lands = sum(1 for c in hand if c["is_land"])
    # A STRICTER KEEP TEST, REPORTED AND NEVER ENFORCED. `keepable` asks only
    # "2-5 lands", which is the rule this model mulligans by and changing it
    # would restate every figure on every deck. This asks the question the
    # pilot's log actually raises about a two-land keep going fifth: COULD THIS
    # HAND HAVE DONE SOMETHING BY TURN THREE — is there a nonland card whose
    # cost the lands in this hand can reach by then?
    #
    # Lands in hand are capped at 3 because you get three land drops by turn 3,
    # and no draws are assumed: it is a property of the SEVEN CARDS KEPT, not a
    # forecast. That makes it a floor, like every other figure here.
    _reach = min(kept_hand_lands, 3)
    keep_can_act_by_t3 = any(
        (not c["is_land"]) and c["cmc"] <= _reach for c in hand)
    # THE PILOT'S OWN KEEP RULE, the same contract: read on the hand the model
    # kept, never used to mulligan. None when the deck declares no rule, so the
    # figure is absent rather than a pass rate nobody wrote.
    keep_rule_pass = keep_rule_passes(hand, keep_rule) if keep_rule else None
    seen = {c["name"] for c in hand}
    # CARDS TO HAND, COUNTED (2026-11-25): `seen` is a set of NAMES, so a second Island or any copy
    # counts once -- the row "cards seen" counts the cards themselves: the kept hand, every draw,
    # an impulse card, a discovered card put into hand.
    cards_to_hand = len(hand)

    lands_in_play = 0
    # LANDFALL EVENTS, COUNTED (2026-12-17, Glarb's profile): every land entering under our
    # control, played or put there by an effect; a fetch is two (itself, then what it finds).
    # A count, never a payoff: what a landfall is WORTH is each payoff's own business.
    landfalls_total = [0]
    rock_production = 0
    # A ROCK GATED ON A CREATURE TYPE (2026-11-28, Mox Jasper): [type, mana, colours, on]. It
    # joins `rock_production` at the start of the first turn we control that type, and stays
    # on (the goldfish rarely loses a creature): a Dragon cast mid-turn turns it on next turn,
    # a floor.
    gated_rocks = []
    # EMINENCE IS ON FROM TURN ONE. It works from the command zone, so it is
    # live before the commander is ever cast and cannot be removed — which is
    # exactly why leaving it unmodelled mispriced the whole deck rather than
    # just its late game. Reducers cast from hand are appended as they land.
    reductions = list(command_zone_reduction)
    # COLOURED REDUCERS ON THE BATTLEFIELD (Morophon, 2026-11-27): (applies_to, colours).
    pip_reductions = []
    # OCELOT PRIDE (2026-11-27): its end-step engines, and the city's blessing (ascend) once won.
    ocelot_engines = []
    # CHIMIL (2026-11-27): the discover N each permanent on the battlefield gives at our end step.
    end_step_discovers = []
    # Extra land drops granted by permanents on the battlefield (a one-item list, so the door
    # that registers it can add to it without a nonlocal).
    extra_land_drops = [0]
    # BELLADONNA TOOK (2026-11-27): how many ladders are out, and how often one resolved this turn.
    token_ladders = [0]
    # INTANGIBLE VIRTUE / DIVINE VISITATION (2026-11-27): +N to creature tokens; the replacement.
    token_anthem = [0]
    etb_doublers = [0]            # Panharmonicon and kin: each entry trigger fires 1 + this
    # ROAMING THRONE (2026-12-16, R&D Q056): a trigger of a creature of the chosen type fires
    # 1 + this. The engines it reaches are marked by identity before the game starts: the
    # combat and draw profiles of every creature card of that type (never a Throne itself,
    # "another creature").
    type_doublers = [0]
    typed_engines = {id(_c[_k]) for _c in library
                     if chosen_type and "Creature" in (_c.get("type_line") or "")
                     and chosen_type in (_c.get("subtypes") or ())
                     and not _c["engine"]["type_trigger_doubler"]
                     for _k in ("combat", "draw") if _c.get(_k) is not None}

    def _type_reps(eng):
        return 1 + (type_doublers[0] if id(eng) in typed_engines else 0)
    sneak_attacks = [0]           # Sneak Attacks on the battlefield (2026-11-28)
    dragon_rebuys = []            # Breaching Dragonstorm: back to hand when a Dragon enters
    token_replace = [None]
    # WHO SET EACH SWITCH (2026-12-12). A flag, a best-of and a first-writer cannot be undone
    # when one source leaves, so each keeps its sources beside it: a count for a flag, the
    # values for a best-of. Nothing reads these but the scripted wipe, which recomputes the
    # switch from what is left.
    latch_src = {"free_sac": 0, "attack_enabler": 0, "hand_limit": 0, "discard_top": 0,
                 "costed_outlet": 0, "sac_mana": [], "mass_animate": [], "krang": [],
                 "token_replace": [], "lifelink_types": []}
    token_ladder_resolved = [0]
    # OMINOUS SEAS (2026-11-27): each engine's counter count, one dict per permanent out.
    draw_counter_engines = []
    city_blessing = False
    # WHAT A DOUBLER REACHES, kept apart since 2026-11-04 (`permanent_damage_scale`). A
    # double strike grant is not a multiplier at all: it is one more strike, it does not stack
    # with itself or a creature's own, and it is read where strikes are counted.
    mult_any = 1              # a source you control: all damage
    mult_creature = 1         # a creature you control: combat and its noncombat damage
    mult_combat = 1           # "combat damage"
    mult_noncombat = 1        # "noncombat damage" (Solphim)
    team_double_strike = False
    strike_sources = 0            # how many standing sources grant it, so one can leave
    team_power_mult = 1

    def _register_damage_scale(cb):
        """ONE DOOR FOR A STANDING DOUBLER, at every site a permanent arrives."""
        nonlocal mult_any, mult_creature, mult_combat, mult_noncombat
        nonlocal team_double_strike, team_power_mult, strike_sources
        times, scope = cb["team_damage_multiplier"], cb["team_damage_scope"]
        if times <= 1:
            return
        if scope == "strike":
            strike_sources += 1
            team_double_strike = True
        elif scope == "power":
            team_power_mult *= times
        elif scope == "any":
            mult_any *= times
        elif scope == "creature":
            mult_creature *= times
        elif scope == "combat":
            mult_combat *= times
        elif scope == "noncombat":
            mult_noncombat *= times

    def _combat_mult():
        return mult_any * mult_creature * mult_combat

    def _noncombat_mult(kind):
        """`kind` is what `_damage_kind` says: LIFE LOSS IS NOT DAMAGE and no doubler
        touches it (Psychosis Crawler), a spell is not a creature (Gratuitous Violence)."""
        if kind == "life":
            return 1
        return mult_any * mult_noncombat * (mult_creature if kind == "creature" else 1)

    def _damage_kind(source):
        """"creature", "other" or "life" for a damage source. An unregistered source is a
        commander declared without a colour read: a creature, and it deals damage."""
        if source is None:
            return "creature"
        if not source["deals"]:
            return "life"
        return "creature" if source["creature"] else "other"

    etb_engines = []              # payoffs in play that fire on a creature entering
    # DRAW. `draw_engines` holds permanents that keep drawing — an upkeep
    # trigger or an arrival trigger; `drawn_extra_by_turn` is the series the
    # whole model was built for, and it is CUMULATIVE EXTRA cards: the one-a-turn
    # draw step is not in it, because every deck gets that and a series that
    # includes it hides the difference it exists to show.
    # INTERACTION HELD UP. Two series, because they answer different halves of
    # the same failure and the pilot's own diagnosis turned on which half it was:
    # "Deflecting Swat and Teferi's Protection sat in my hand uncast for the
    # entire game ... my mana was spent casting vampires, so there was never
    # open mana to hold up."
    #   _in_hand    — you drew it. A draw problem if this is low.
    #   _castable   — you drew it AND the turn ended with enough mana unspent to
    #                 cast it. A MANA problem if this is low while the first is
    #                 high, which is the structural claim the log makes.
    #
    # MEASURED AT THE END OF THE MAIN PHASE, which is the moment the decision is
    # actually made: you commit your mana to the board or you keep it up, and
    # you choose before combat. Extra combat phases are paid for BELOW this
    # point and attack triggers add mana below it too, so neither is counted —
    # on a deck with Aggravated Assault the float measured here is larger than
    # what survives the turn. edgar-vampires has no extra-combat effect, so the
    # figure is exact for it.
    #
    # AND IT IS A FLOOR AGAINST THE SPENDING POLICY: the model casts everything
    # it can afford, cheapest-first, every turn. A real pilot holding up two
    # mana would score higher. So a LOW figure says "this deck cannot afford to
    # hold up interaction while developing at full speed", which is the question
    # asked, and a high one is unambiguous good news.
    interaction_in_hand_by_turn = []
    interaction_castable_by_turn = []
    # SACRIFICE. `death_engines` are the payoffs in play; `free_sac_outlet` is
    # whether anything can convert a token for nothing. Both are needed — a
    # drain with no outlet never fires and an outlet with no payoff is a worse
    # board.
    # TOKEN DOUBLERS, MULTIPLICATIVE. Two doublers is x4 and not x3 — each
    # replaces the other's output, exactly as `treasure_multiplier` documents
    # for the Treasure side. Three doublers is x8, which is what this deck's
    # engine brief means by "the doublers turn one mint into four".
    token_multiplier = 1
    # DEATH-TRIGGER DOUBLERS (2026-11-11): Teysa Karlov / Drivnod. Each one on the board
    # makes every death trigger of ours fire one more time, so two make three. A
    # "triggers only once each turn" payoff (Vraan) is NOT multiplied: a floor, named.
    death_trigger_mult = 1
    # LIFE-LOSS DOUBLERS ON OUR TURN (2026-11-11): Bloodletter of Aclazotz. Damage causes
    # life loss, so every opponent life change this simulation makes on our turn doubles,
    # per copy. The measured death rate's drain is counted as ours too: a ceiling, named.
    life_loss_mult = 1
    # COUNTER REPLACEMENTS (2026-10-11): Hardened Scales and Lae'zel ADD to
    # every counter event on a creature you control, Doubling Season DOUBLES
    # it. Kept as (plus, times) and applied per EVENT through
    # `apply_counter_mod` — adding before multiplying, the order a pilot picks
    # (CR 616.1). Two +1s are +2; two doublers are x4.
    counter_plus = 0
    counter_times = 1
    # THE PLAYER'S COUNTERS (2026-11-08, under `model_commander_recursion`): Winding
    # Constrictor's "if you would get one or more counters, you get that many plus one" and
    # Vorinclex's doubling act on every experience event, as `counter_plus`/`counter_times` do
    # on a creature's; Toph pays one per landfall, Evolution Sage proliferates per landfall,
    # an enters-the-battlefield proliferate fires once. Activated and cast proliferates stay
    # unread (Yawgmoth, a removal spell the loop never casts).
    player_plus = 0
    player_times = 1
    landfall_experience = 0
    landfall_proliferate = 0
    # EARTHBEND (Toph) and ACTIVATED PROLIFERATE (Yawgmoth's {B}{B}-and-discard, Karn's Bastion),
    # 2026-11-08, under the same declaration: one earthbend per bender each combat with an
    # attacker; the proliferates after combat, before Meren's end step reads the count.
    earthbenders = []
    prolif_activators = []
    # DAMAGE REPLACEMENTS THAT ADD (Torbran, 2026-10-11): `(amount, scope)` per
    # permanent in play, applied per damage INSTANCE through `bonus_for`.
    # `damage_sources` maps a registered payoff profile (by identity) to what
    # its card is as a source — red or not, damage or life loss — because the
    # payoff dicts are shared shapes that carry no colour of their own.
    damage_bonuses = []
    damage_sources = {}
    death_engines = []
    free_sac_outlet = False
    sacrifices = 0
    sac_life_paid = 0             # life paid to a life-cost outlet (Yawgmoth), a ceiling: no attacker
    draw_life_paid = 0            # life paid for an activated draw (Griselbrand), a ceiling
    sacrifices_by_turn = []
    # FODDER INTO VALUE (2026-11-24, Edgar: "the tokens are the fodder for the engine").
    # Cumulative per game, appended beside `sacrifices_by_turn`: the creature tokens that
    # entered, the tokens that died while a death payoff was out to pay on them (any cause:
    # our outlet, an edict, the measured death rate), and the mana a free outlet made off
    # what it ate (Ashnod's Altar: 2 a creature). The outlet's mana arrives after combat and
    # is NOT spent by this model -- a reported figure, a floor on what the turn could do.
    tokens_made = 0
    tokens_made_by_turn = []
    life_gained = 0               # cumulative, under `model_drain` (2026-11-24)
    life_gained_by_turn = []
    tokens_converted = 0
    tokens_converted_by_turn = []
    sac_mana_per = 0              # the best free outlet in play: mana per creature
    consolidators = []            # names of free outlets that grow by what they eat (Vish Kal)
    sac_mana = 0
    sac_mana_by_turn = []
    consolidated = 0              # +1/+1 counters a consolidator took off the fodder, cumulative
    consolidated_by_turn = []
    sac_cap_hits = 0
    draw_engines = []
    # BLACK MARKET CONNECTIONS (2026-11-24): its modes, fired at each first main phase.
    first_main_engines = []
    # COSTED SACRIFICES, ANJE'S BLOOD, MENTOR'S PAID DRAW (2026-11-24): registered at the
    # statics door; the step after combat spends what the turn left on them.
    costed_sac_engines = []
    power_sac_draws = []          # Tom, Bert, and William; Greater Good (2026-12-14)
    power_sac_drawn = 0           # cards they drew
    power_sac_drained = 0         # life Jarad drained
    blood_arrival_types = []
    paid_arrival_engines = []
    blood_arrival_used = [False]   # once each turn; a list so the door can set it
    small_arrivals = [0]           # small creatures that entered this turn, for Mentor
    # THE WHEELS THAT ARE ALREADY ON THE TABLE. Held apart from `draw_engines`
    # because this one needs the BODY as well as the profile: a cost that says
    # "Sacrifice this creature" takes the body with it, and a draw profile has
    # no way to point at the battlefield entry it belongs to. One dict per
    # permanent: {"draw", "power", "is_creature"}.
    wheel_engines = []
    artifact_sac_arrivals = []    # index-aligned with `artifact_sac_payoff_permanents`
    # A DRAW YOU BUY, and the stockpile of one-shot ones.
    #
    # `bought_draws` IS NOT `draw_engines` TWENTY LINES UP, and the first cut of
    # this channel named it that and silently shadowed it — `draw_engines` holds
    # permanents that draw on their own every upkeep, this holds permanents that
    # draw when you PAY. The collision emptied the recurring list at boot and
    # the model died on the first card that had one (`KeyError: recurring_draw`,
    # because the entries are shaped differently too). Worth the long name.
    #
    # `blood` is a count of Blood tokens, shaped like `treasures` above because
    # it is the same kind of thing — a resource that sits on the board until it
    # is spent, once.
    bought_draws = []
    # LEAGUE GUILDMAGE (2026-11-26): permanents with "{X}{R}, {T}: Copy target instant or sorcery
    # spell you control with mana value X". Each entry is the card's name and the pips.
    spell_copiers = []
    # PROFESSOR ZEI (2026-11-26): permanents that sacrifice themselves to return an instant or
    # sorcery from the graveyard to hand, with the generic cost.
    spell_regrowers = []
    blood = 0
    blood_by_turn = []
    # Permanents that pay when an artifact you control is sacrificed, and the
    # count of those sacrifices this turn. Reset per turn like `drawn_this_turn`,
    # because the payoff is per EVENT and the turn is the accounting period.
    artifact_sac_payoff_permanents = []
    artifact_sacs_this_turn = 0
    # CUMULATIVE, and returned: a channel whose events nobody can count is a
    # channel nobody can tell apart from a channel that never fires. This is
    # what showed the first placement of the Blood crack was inert.
    artifact_sacs = 0
    artifact_sacs_by_turn = []
    # EVERY DRAW AFTER THE DRAW STEP, TIMES THIS. Multiplicative across sources
    # the way the damage multiplier is, because the rules are: two Teferi's
    # Ageless Insights really do draw four.
    draw_multiplier = 1

    gated_lands = []              # `land_gate` lands in play and what they pay right now
    _lands_played = []

    def _pathway_face(colors):
        """WHICH FACE, as the land is played: the colour the hand most wants that the sources
        do not yet make, alphabetically on a tie. A choice, so no rng."""
        def want(c):
            need = sum(1 for k in hand if not k["is_land"] for p in k["pips"] if c in p)
            return (need - sum(1 for s in sources if c in s), c)
        return frozenset({max(sorted(colors), key=want)}) if colors else frozenset()

    def _refresh_gated_lands():
        """Swap each gated land's source for what the board now lets it pay. The sources are
        read by `can_pay` as a list, so the entry itself moves."""
        for rec in gated_lands:
            g = rec["gate"]
            others = [s for s in sources if s is not rec["now"]]
            live = ((g["artifact"] and any("Artifact" in (c.get("type_line") or "")
                                           for c in permanents_in_play))
                    or (g["types"] and any(w in (c.get("type_line") or "")
                                           for c in _lands_played for w in g["types"]))
                    or (g["colors"] and any(s & g["colors"] for s in others)))
            now = g["base"] | g["gated"] if live else g["base"]
            if now != rec["now"]:
                sources.remove(rec["now"])
                sources.append(now)
                rec["now"] = now

    permanents_in_play = []       # every classified permanent, for a copy to choose from
    # PLAY FROM THE TOP (2026-12-17, Glarb): a Case is solved at an end step with its lands out.
    solved_top = set()
    lands_from_top = [0]
    casts_from_top = [0]

    def _top_sources():
        """Every live "play lands [and cast ...] from the top of your library" here: the
        commander's while it is on the battlefield, each permanent's (a Case once solved)."""
        srcs = [commander_top_play] if commander_top_play and commander_turn is not None else []
        for _p in permanents_in_play:
            _tp = _p["engine"].get("top_play")
            if _tp and (not _tp["solve_lands"] or id(_p) in solved_top):
                srcs.append(_tp)
        return srcs

    # THE LANDS IN THE GRAVEYARD (2026-12-17, `model_lands`): what a fetch, a surveil or a mill
    # put there, for Crucible, Ramunap, Icetill and Greenwarden to play again and Life from the
    # Loam to return. Read only under the declaration; every other deck's yard holds no lands.
    yard_lands = []
    lands_from_yard = [0]
    lands_to_yard = [0]
    # LAND EVENTS WAITING FOR THEIR PAYOFFS (`model_lands`): counted where they happen, paid at the
    # top of the main phase and again after it (`_settle_landfalls`), so a token made off the land
    # drop is on the battlefield for the turn and a card drawn off it can be cast.
    lf_q = {"landfall": 0, "crack": 0, "yard_leave": 0, "land_to_yard": 0}
    pending_plants = []              # (lands then, the token) for an entry like Avenger's
    landfall_drain = [0]             # this turn's life loss off land events, into the "life" bucket
    lf_paid = {"tokens": 0, "draws": 0, "drain": 0, "mana": 0}

    def _yard_sources():
        return model_lands and any((_p["engine"].get("land_yard") or {}).get("play")
                                   for _p in permanents_in_play)

    returned_lands = [0]

    def _mill_lands(n):
        """A MILL ON A LANDS DECK (`model_lands`, off Meren's declaration): the top n go; the land
        cards among them are the ones anything here reads."""
        _top = deck[:n]
        del deck[:len(_top)]
        _l = [c for c in _top if c["is_land"]]
        if _l:
            yard_lands.extend(_l)
            lands_to_yard[0] += len(_l)
            lf_q["land_to_yard"] += 1

    def _return_lands(all_):
        """LANDS BACK FROM THE GRAVEYARD, TAPPED (`model_lands`): every land card, or one (a fetch
        first). Each is a landfall; a fetch among them cracks again at once -- a second landfall
        and back to the graveyard, for Titania and the next return."""
        nonlocal lands_in_play
        if not yard_lands:
            return 0
        if all_:
            back = list(yard_lands)
            yard_lands.clear()
        else:
            back = [yard_lands.pop(next((i for i, c in enumerate(yard_lands)
                                         if c["experience"]["fetch_landfall"]), 0))]
        cracked = 0
        for _c in back:
            lands_in_play += 1
            sources.append(_c["colors"])
            _lands_played.append(_c)
            if _c["experience"]["fetch_landfall"]:
                cracked += 1
                yard_lands.append(_c)
                lands_to_yard[0] += 1
        landfalls_total[0] += len(back) + cracked
        lf_q["landfall"] += len(back) + cracked
        lf_q["yard_leave"] += 1
        if cracked:
            lf_q["crack"] += cracked
            lf_q["land_to_yard"] += 1
        returned_lands[0] += len(back)
        return len(back)

    def _land_surveil(n):
        """A SURVEIL ON A LANDS DECK IS A STATED POLICY (AUTHORED, 2026-12-17): the top is kept for
        what can be played off it. A land goes to the graveyard when it can be played from there
        (the same land drop, and a fetch comes back to be cracked again); with a top source out, a
        card that cannot be played off the top goes, because it would block the lands behind it.
        Everything else stays, in order."""
        _top = deck[:n]
        _tops = _top_sources()
        _yard_ok = _yard_sources()
        _binned = 0
        for _c in _top:
            if (_c["is_land"] and _yard_ok) or (not _c["is_land"] and _tops and not _top_castable(_c)):
                deck.remove(_c)
                if _c["is_land"]:
                    yard_lands.append(_c)
                    lands_to_yard[0] += 1
                    _binned += 1
        if _binned:
            lf_q["land_to_yard"] += 1

    def _top_castable(card):
        """May the top card be CAST from there (Glarb: mana value 4 or greater; a solved Case:
        a creature or an enchantment)?"""
        if card["is_land"]:
            return False
        for _tp in _top_sources():
            _c = _tp["cast"]
            if not _c:
                continue
            if _c.get("min_mv") is not None and card["cmc"] >= _c["min_mv"]:
                return True
            if _c.get("types") and any(t in (card.get("type_line") or "").split("//")[0]
                                       for t in _c["types"]):
                return True
        return False
    cast_engines = []             # Typhoon, Shu Yun, Jeskai Ascendancy, Artist's Talent
    draw_pumps = []               # Knowledge Is Power: +X/+X, X = cards drawn this turn
    equip_haste_costs = []        # Lightning Greaves: haste for the creature that needs it
    loyalty_looters = []          # Teferi, Master of Time: +1 loots on every player's turn
    activation_discount = 0       # Zirda: {2} off a non-mana activation, never below one

    def _act_cost(n):
        """What an activated ability costs under Zirda: "can't reduce the mana in that cost
        to less than one mana", and a free ability stays free."""
        return max(1, n - activation_discount) if n > 0 else 0

    def _gain_experience(events):
        """`events` separate experience events, each through the player's counter
        replacements (Constrictor's +1 per event, Vorinclex's doubling)."""
        nonlocal experience
        if events > 0:
            experience += events * apply_counter_mod(1, player_plus, player_times)

    def _proliferate():
        """One proliferate: experience gets one more, through the same replacements, if
        there is any (CR 701.34a: only a kind of counter already there)."""
        nonlocal experience
        if experience > 0:
            experience += apply_counter_mod(1, player_plus, player_times)

    def _effect_landfall(n=1):
        """LANDFALL FROM A LAND THAT WAS NOT PLAYED (2026-12-16, R&D Q064): a ramp spell's land,
        Sakura-Tribe Elder's, an earthbent land returning. Each is a landfall event for the
        player's counters, as a played land is. Landfall treasure engines are not paid off it."""
        landfalls_total[0] += n
        lf_q["landfall"] += n
        if EFFECT_LANDFALL and commander_recursion and (landfall_experience
                                                         or landfall_proliferate):
            for _ in range(n):
                _gain_experience(landfall_experience)
                for _ in range(landfall_proliferate):
                    _proliferate()

    def _register_statics(card):
        """ONE DOOR FOR A STATIC REPLACEMENT ARRIVING: counter replacements
        (Lae'zel, Doubling Season) and damage replacements (Torbran). Called at
        every door a permanent enters by, the lesson `_register_wheel` records."""
        nonlocal counter_plus, counter_times, activation_discount, end_step_wheels
        nonlocal player_plus, player_times, landfall_experience, landfall_proliferate
        counter_plus += card["counter_mod"]["plus"]
        counter_times *= card["counter_mod"]["times"]
        # CHIMIL (2026-11-27): an end-step discover rides on the permanent, whatever door it took.
        if card["engine"]["end_step_discover"]:
            end_step_discovers.append(card["engine"]["end_step_discover"])
        if card["engine"]["upkeep_reveal_cast"]:
            upkeep_reveal_casters.append(turn)
        # AN EXTRA LAND DROP (2026-11-27, Wayward Swordtooth): on every one of our turns from now.
        extra_land_drops[0] += card["engine"]["extra_land_drops"]
        # A TOKEN FOR EACH LAND YOU CONTROL (Avenger of Zendikar, `model_lands`), paid with the rest.
        if model_lands and (card["engine"].get("landfall") or {}).get("etb_per_land"):
            pending_plants.append((lands_in_play, card["engine"]["landfall"]["etb_per_land"]))
        # AN ENTRY THAT MILLS, THEN RETURNS LANDS (Lumra, Titania, Aftermath Analyst's mill;
        # `model_lands`, off Meren's declaration, which mills by its own policy).
        if model_lands and not commander_recursion:
            _lr = card["engine"].get("land_return")
            if _lr and _lr["when"] == "etb":
                if _lr["mill_first"]:
                    _mill_lands(_lr["mill_first"])
                _return_lands(_lr["all"])
            else:
                for _m in card.get("mill") or ():
                    if _m["when"] == "etb" and not _m["surveil"]:
                        _mill_lands(_m["n"])
        if card["engine"]["token_entry_ladder"]:
            token_ladders[0] += 1
        etb_doublers[0] += card["engine"]["etb_trigger_doubler"]
        type_doublers[0] += card["engine"]["type_trigger_doubler"]
        if card["engine"]["sneak_attack"]:
            sneak_attacks[0] += 1
        if card["engine"]["rebuy_on_dragon"]:
            dragon_rebuys.append(card)
        if card["engine"]["token_anthem"]:
            _ta = card["engine"]["token_anthem"]
            token_anthem[0] += _ta
            # ...and the tokens already on the battlefield get it too.
            battlefield[:] = [((e[0] + _ta,) + tuple(e[1:])) if e[4] else e for e in battlefield]
        if card["engine"]["token_replace"]:
            token_replace[0] = card["engine"]["token_replace"]
            latch_src["token_replace"].append(card["engine"]["token_replace"])
        if card["engine"]["draw_counter_token"]:
            draw_counter_engines.append(dict(card["engine"]["draw_counter_token"], n=0))
        if commander_recursion:
            _xp = card["experience"]
            player_plus += _xp.get("player_plus") or 0
            player_times *= _xp.get("player_times") or 1
            landfall_experience += _xp.get("landfall_experience") or 0
            if _xp.get("proliferate") == "landfall":
                landfall_proliferate += 1
            elif _xp.get("proliferate") == "etb":
                _proliferate()
            elif _xp.get("proliferate") == "activated" and _xp.get("proliferate_cost"):
                prolif_activators.append(dict(_xp["proliferate_cost"]))
            if _xp.get("earthbend"):
                earthbenders.append(_xp["earthbend"])
        # THE ENGINES THAT WORK ON A CAST OR AN EQUIP, and the doubler that came in through a
        # door other than the body loop (2026-11-04). Mirrormade copies from this list.
        permanents_in_play.append(card)
        if card["first_main_modes"]:
            first_main_engines.append(card["first_main_modes"])
        if card["costed_sac"]:
            costed_sac_engines.append(card["costed_sac"])
        if card["power_sac_draw"]:
            power_sac_draws.append(dict(card["power_sac_draw"], name=card["name"]))
        if card["blood_arrival"]:
            blood_arrival_types.append(card["blood_arrival"])
        if card["paid_arrival_draw"]:
            paid_arrival_engines.append(card["paid_arrival_draw"])
        if "Artifact" in (card.get("type_line") or ""):
            _refresh_gated_lands()    # Spire of Industry
        _eng = card["engine"]
        if _eng["cast_loot"] or _eng["cast_team_pump"] or _eng["cast_token_x"] \
                or _eng["cast_double_strike_cost"] is not None:
            cast_engines.append(_eng)
        if _eng["draw_pump"]:
            draw_pumps.append(_eng)
        if _eng["equip_haste"] is not None:
            equip_haste_costs.append(_eng["equip_haste"])
        if _eng["loyalty_loot"]:
            loyalty_looters.append(_eng)
        activation_discount += _eng["activation_discount"]
        end_step_wheels += bool(_eng["end_step_wheel"])
        if card["damage_bonus"]["amount"]:
            damage_bonuses.append((card["damage_bonus"]["amount"],
                                   card["damage_bonus"]["scope"]))
        for _prof in (card["event"], card["spell_count"], card["combat"], card["artifact_sac"]):
            damage_sources[id(_prof)] = card["damage_source"]

    def _register_wheel(card):
        """ONE DOOR FOR A WHEEL ARRIVING ON THE BATTLEFIELD.

        Called from every loop that puts a permanent into play, for the same
        reason `_commander_arrives` exists: three separate registration sites
        for `draw_engines` is already one too many, and a fourth channel added
        at two of the three is how a card comes to work on some turns.
        """
        nonlocal blood, draw_multiplier
        # A BOUGHT DRAW NEEDS ONLY THE DRAW CHANNEL (2026-12-14): registered under the gate
        # below, so on a deck without discard Castle Locthwain and Griselbrand never drew.
        if model_draw and card["draw"]["activated_draw"]:
            bought_draws.append({
                "draw": card["draw"],
                "name": card["name"],
                "produces": card["produces"],
                "colors": card["colors"],
                "is_land": card["is_land"],
                "is_creature": card["combat"]["is_creature"]})
        if not (model_draw and model_discard):
            return
        # BLOOD IS MADE ON ARRIVAL, so it is credited here rather than in a
        # loop of its own — the docstring above says three registration sites
        # is already one too many, and a fourth channel added at two of them is
        # how a card comes to work on some turns and not others.
        #
        # `combat` and `unmodelled` triggers are deliberately NOT credited: a
        # Blood made by connecting is one a blocker can prevent and this model
        # has no blockers, which is the same reason the combat pillar is opt-in.
        # SUBSCRIPTED, NOT `.get`, and that is not style. `classify` emits
        # "blood" for every card, and `test_every_signal_the_model_sets_is_read_
        # by_something` is an AST sweep for SUBSCRIPTS — a `.get` is invisible
        # to it, so the channel would read as a flag the model sets and nothing
        # acts on, which is the exact failure that test exists to catch.
        _bn, _bt = card["blood"]
        if _bt in ("etb", "per_opponent", "spell"):
            blood += _bn
        if card["draw"]["draw_multiplier"] > 1:
            draw_multiplier *= card["draw"]["draw_multiplier"]
        if any(v for k, v in card["artifact_sac"].items() if k != "unmodelled"):
            artifact_sac_payoff_permanents.append(card["artifact_sac"])
            artifact_sac_arrivals.append({"turn": turn, "sacs": artifact_sacs_this_turn})
        if card["draw"]["sac_regrow_spell"] is not None:
            spell_regrowers.append({"name": card["name"], "cost": card["draw"]["sac_regrow_spell"]})
        if card["draw"]["spell_copy_x_pips"] is not None:
            spell_copiers.append({"name": card["name"], "pips": card["draw"]["spell_copy_x_pips"]})
        if not card["draw"]["activated_wheel"]:
            return
        wheel_engines.append({
            "draw": card["draw"],
            "name": card["name"],
            "is_creature": card["combat"]["is_creature"]})
    drawn_extra = 0
    drawn_extra_by_turn = []
    # THE DISCARD CHANNEL. `discarded` counts cards that left hand by a wheel
    # or a loot; `drawn_this_turn` counts EVERY draw this turn, the draw step
    # included, for the per-draw and second-draw payoffs. Under model_discard
    # only; a deck that does not opt in sees none of this.
    discarded = 0
    discarded_by_turn = []
    drawn_this_turn = 0
    # NARSET'S DRAWS (2026-11-04), made at the end step and paid at the next main phase's payoffs.
    carried_draws = 0
    # WARP (2026-12-07, Starwinder, sharknado study 059; CR 702.185a). `warped_this_turn` leaves
    # the battlefield at this turn's end step -- exiled, not a death -- into `warp_exile`, from
    # where it may be cast on a later turn for its MANA COST (warp is a cast from HAND only).
    warped_this_turn = []
    # A PERMANENT'S DISCOVER (2026-12-08): Curator of Sun's Creation doubles a discover once a
    # turn, Pantlaza discovers off a Dinosaur's entry once a turn, a Cave sacrifices for one.
    discover_doublers = 0
    dino_discover_engines = 0
    caves_out = []
    # PREPARED (2026-12-09, meren study 039): each entry of a creature that "enters prepared" with
    # a Raise Dead spell face leaves one copy of that spell waiting to be cast (a sorcery: a main
    # phase); `prepared_regrown` counts the creature cards it returned to hand.
    prepared_regrows = []
    prepared_regrown = 0
    warp_exile = []
    end_step_wheels = 0
    event_payoff_permanents = []
    # WHEN EACH OF THOSE ARRIVED, index-aligned (2026-11-04). The payoffs are read at the end
    # of the main phase, on the whole turn's events, so a Smothering Tithe cast after that
    # turn's wheel made 24 Treasure, a Glint-Horn cast after a wheel paid double and Shabraz
    # took a counter for the draw step before he landed. A payoff is paid for what happens
    # AFTER it arrives: `drawn`, `disc` and `opp` are the counters as they stood then.
    event_arrivals = []
    opponent_activated_draws = 0
    opponent_one_seat_draws = 0

    def _opp_extras():
        """Opponents' draws beyond this cycle's draw step. Their draw step comes after our
        turn, so an engine that lands in our main phase is paid for that one."""
        return opponent_draws_this_turn - 1

    def _payoff_arrives(ev):
        """ONE DOOR FOR A DISCARD OR DRAW PAYOFF ARRIVING."""
        event_payoff_permanents.append(ev)
        event_arrivals.append({"turn": turn, "drawn": drawn_this_turn, "disc": discarded,
                               "opp": _opp_extras(), "act": opponent_activated_draws,
                               "one": opponent_one_seat_draws,
                               "first_batch": bool(first_discard_batch), "counters": 0,
                               "haste": False, "age": 0})

    def _second_draw_seats(base_extras, base_act, base_one, same_turn):
        """HOW MANY SEATS DREW THEIR SECOND CARD ON THIS CYCLE, after an engine arrived. A
        wheel or a step's extra draw reaches every seat. One activation of Faerie Mastermind
        or Gleaming Splendor, used on an opponent's turn after their draw step, is ONE seat's
        second card; the rest of the table's are their first."""
        act = opponent_activated_draws - (base_act if same_turn else 0)
        one = opponent_one_seat_draws - (base_one if same_turn else 0)
        extras = _opp_extras() - (base_extras if same_turn else 0)
        if extras - act >= 1:
            return GOLDFISH_OPPONENTS
        return min(act + one, GOLDFISH_OPPONENTS)

    event_damage_by_turn = []
    counter_power = 0             # +1/+1 counters the payoffs put on their bodies
    # THE COMMANDERS' OWN SHARE OF THAT, tracked apart because it is the
    # question this deck is built to ask. Brallin takes a counter per DISCARD
    # and Shabraz one per DRAW, so a wheel pays them twice and the pair is a
    # clock the goldfish was computing and throwing away: `counter_power` was
    # folded into the swing at the attack step and never reported, so "how big
    # are they by turn six" had no answer. Identity, not equality — Chasm
    # Skulker's profile is byte-identical to Shabraz's and is not a commander.
    commander_counters = 0
    commander_counters_by_turn = []
    # 21 COMMANDER DAMAGE (CR 903.10a), against the one seat this model has: this deck's
    # main way to win, read as a clock nowhere until 2026-11-04. One commander's combat
    # damage, cumulative, on the swing that reaches it. No blockers, first combat only.
    commander_counter_of = {}
    commander_damage_of = {}
    commander_lethal_turn = None
    # THE CLEANUP STEP (CR 514.1), opt-in like every channel (`model_hand_limit`): a hand
    # over seven discards down at end of turn, unless something says no maximum hand size.
    hand_limit_off = False
    hand_limit_off_turn = None    # a one-turn lift (Live Long and Prosper): this turn's cleanup
    # WHAT OUR DRAW EFFECTS HAND THE TABLE (2026-11-25): cards each opponent drew beyond their own
    # draw step, cumulative -- a symmetric wheel's seven, an each-player draw, Faerie Mastermind's
    # activation. `opponent_draws_this_turn` is per seat and resets to that one draw each turn.
    opponent_cards_given = 0
    # CARDS SEEN (2026-11-25, the pilot: "cards drawn through turn X"): every distinct card that
    # reached the hand -- the opening seven, draws, impulse, discover -- by the end of each turn.
    seen_by_turn = []
    # KRANG (2026-11-25): the turn the draw-trigger doubler landed. Live from the turn AFTER -- a
    # floor, so a mid-turn Krang does not double the draws it was not there for.
    krang_turn = None

    def _kt():
        """How many times a draw-caused trigger of ours fires: 2 under Krang, else 1."""
        return 2 if krang_turn is not None and krang_turn < turn else 1
    opponent_cards_given_by_turn = []
    # LIBRARY OF LENG (2026-11-25): with it out, a discard may go to the top of the library.
    discard_to_top = False
    # INTI'S IMPULSE (2026-11-25): (card, last turn it may be played), exiled -- not in hand.
    impulse_cards = []
    first_discard_batch = 0
    # Well of Lost Dreams in play. Armed at the end of the turn both pieces are out.
    life_paid_draws = 0
    life_chain_armed = False
    commander_event_objs = []
    partner_turn = None

    # THE PILOT'S POLICY ON A WHEEL (sharknado log 002, 2026-10-20). The built-in
    # rule fires a wheel when the hand is thin OR any discard/draw payoff is out —
    # early tempo, which the pilot says is the wrong play: a wheel is a finisher
    # dropped onto a commander. `hold_until.wheel` is an AND-GATE LAYERED ON THAT
    # RULE, never a replacement: thresholds of zero are byte-identical to no
    # policy (the control), and `commanders_out >= 1` makes the thin-hand clause
    # unreachable by algebra. Both wheel doors (the spell in the draw loop, the
    # activated engine) ask this one closure, so the two can never disagree.
    _hold_wheel = (hold_until or {}).get("wheel") or {}
    _hold_partner = (hold_until or {}).get("partner") or {}

    def _cmd_out():
        return (commander_turn is not None) + (partner_turn is not None)

    def _answer(kind, mode):
        """The answer in hand to a hit of `kind` ("wipe", "target") the mana could cast: a
        free one first (Flawless Maneuver, Deflecting Swat with a commander out), then the
        cheapest. None when there is none."""
        if mode not in _answer_mana:
            return None
        left = _answer_mana[mode] + treasures
        best = None
        for c in hand:
            if kind not in (c.get("answers") or ()):
                continue
            free = c["engine"]["free_with_commander"] and _cmd_out() >= 1
            if not (free or c["cmc"] <= left
                    or (c["convoke"] and c["cmc"] <= left + len(battlefield))):
                continue
            key = (0 if free else 1, c["cmc"])
            if best is None or key < best[0]:
                best = (key, c)
        return best[1] if best else None

    def _spend_answer(c, mode):
        """Cast the answer on the opponent's turn: out of hand into the graveyard, any of its
        cost the untapped mana does not cover paid in Treasures."""
        nonlocal treasures, yard_spells, stress_answered_by
        hand.remove(c)
        if not (c["engine"]["free_with_commander"] and _cmd_out() >= 1):
            treasures -= min(treasures, max(0, int(c["cmc"]) - _answer_mana[mode]))
        tl = c.get("type_line") or ""
        if "Instant" in tl or "Sorcery" in tl:
            yard_spells += 1
            yard_spell_cards.append(c)
        stress_answered_by = c["name"]

    def _wheel_payoffs():
        """WHAT A WHEEL CASHES IN: a discard or draw payoff, or a tax on the table's draws. A
        Smothering Tithe is no `event` payoff, so with one out and no commander the wheel it
        exists for waited on the hand (2026-11-04, read off the audit's own diff)."""
        return len(event_payoff_permanents) + sum(
            1 for _r in treasure_engines
            if _r["trigger"] in ("opponent_draw_tax", "opponent_second_draw"))

    def _wheel_castable(nonlands_in_hand):
        if not (nonlands_in_hand <= WHEEL_MIN_HAND or _wheel_payoffs() or _digging()):
            return False          # the hand is worth more than seven fresh cards
        return (_wheel_payoffs() >= _hold_wheel.get("event_payoffs", 0)
                and _cmd_out() >= _hold_wheel.get("commanders_out", 0))

    def _digging():
        """THE ONE EXCEPTION TO THE PILOT'S HOLD (2026-11-04): a loot or a wheel fires early
        only to find mana that is not there. No land left in hand, and a commander still in
        the command zone or a land count that has not reached one."""
        if any(c["is_land"] for c in hand):
            return False
        return _cmd_out() < (2 if partner else 1) or lands_in_play < 4

    def _loot_ok():
        """A LOOT WAITS FOR A PAYOFF, LIKE A WHEEL (2026-11-04). Faithless Looting fired on
        turn one and Cathartic Reunion on turn two, before anything paid for them, because
        only wheels were held."""
        return bool(event_payoff_permanents) or _digging()

    # WHAT THE WHEELS DID, observed and never decided on. The model was firing
    # wheels and throwing the timing away; the pilot's thesis is ABOUT the timing.
    # A FINISHER is a wheel that resolved with a COMMANDER (not merely any payoff) on the
    # battlefield. 2026-11-04: it also asked for four nonlands left in hand, the complement of
    # the thin-hand gate, and once the turn deploys before it wheels (the pilot's plan, and the
    # model's now) that describes a hand the pilot failed to spend, not a finisher.
    wheels_cast = 0
    wheels_with_payoff = 0
    first_wheel_turn = None
    finisher_wheel_turn = None
    wheels_cast_by_turn = []
    dead_wheels_in_hand_by_turn = []
    # THE TIME TO THE RIGHT CARDS (2026-11-04): the turn the first wheel or engine piece
    # RESOLVED. `targets` says only that it was drawn.
    first_right_card_turn = None

    def _note_wheel():
        nonlocal wheels_cast, wheels_with_payoff, first_wheel_turn, finisher_wheel_turn
        nonlocal first_right_card_turn
        wheels_cast += 1
        first_right_card_turn = first_right_card_turn or turn
        if first_wheel_turn is None:
            first_wheel_turn = turn
        if event_payoff_permanents:
            wheels_with_payoff += 1
        if finisher_wheel_turn is None and _cmd_out() >= 1:
            finisher_wheel_turn = turn

    def _dead_wheels():
        """Wheel cards held with nothing on the battlefield to pay — the clog the
        pilot described as "one playable creature and a bunch of wheels"."""
        if event_payoff_permanents:
            return 0
        return sum(1 for c in hand if not c["is_land"]
                   and (c["draw"]["wheel_draws"] or c["draw"]["activated_wheel"]))
    arrival_draw_used = set()     # ids of `once each turn` engines, per turn
    # NONCOMBAT DAMAGE THIS TURN, by what a doubler may ask of it (2026-11-04): `_damage_kind`.
    etb_by = {"creature": 0, "other": 0, "life": 0}
    etb_chain_hits = 0            # times the chain guard stopped a cascade
    # THE FREE CAST (Discover's hit, Cascade's hit), 2026-10-11. Counted per
    # game, the depth reached and the times the guard stopped a chain reported
    # beside it, because a chain that terminates silently cannot be told from
    # one that never ran (the `etb_chain_hits` rule).
    free_casts = 0                # hits cast without paying
    free_cast_depth = 0           # how deep the current chain is (0 = none)
    free_cast_depth_max = 0       # the deepest it got this game
    free_cast_depth_hits = 0      # hits the depth guard refused
    discover_to_hand = 0          # discover hits this model cannot resolve now
    cascades = 0                  # cascade triggers resolved
    # CARDS GAINED (2026-12-13): cards our own library gave us that were not drawn -- a
    # discover or cascade hit cast free or put in hand, an Etali hit cast, a revealed
    # creature put onto the battlefield -- read beside `drawn_extra` as `cards_gained`.
    gained_free = 0
    cards_gained_by_turn = []
    bodies_cum_bump = [0]         # tokens spawned by an ETB payoff, counted once
    commander_card = {"is_commander": True, "is_creature": True,
                      "subtypes": commander_subtypes, "cmc": commander_cmc,
                      "pips": commander_pips or ()}
    # One colour-set per untapped producer, parallel to the two counts above.
    # Only maintained under `model_colors`; empty otherwise, so `can_pay` is
    # never reached and the colourless arithmetic is untouched.
    sources = []
    treasures = 0                 # a STOCKPILE: each one is spendable once
    tapped_treasures = 0          # Mary Read's enter tapped: spendable next turn
    # WHAT THE GRAVEYARD HOLDS THAT ANYTHING READS (2026-11-04): instants and sorceries for
    # Rielle's power, and the flashback cards that can be cast again.
    yard_spells = 0
    # THE INSTANT AND SORCERY CARDS THEMSELVES (2026-11-25), beside the count Rielle reads: a
    # flashback grant (Will of the Jeskai) needs to know WHICH spells are there to cast again.
    yard_spell_cards = []
    granted_flashback = []        # (granted copy, the card in the yard), expire at end of turn
    flashback_yard = []
    noncreature_casts_this_turn = 0
    # RAIN OF RICHES (2026-11-25): grants in play, Treasures ever spent, the count at the last
    # cast, and whether this turn's Treasure-paid cascade has been used.
    treasure_cascade_grants = 0
    treasures_spent = 0
    treasure_mark = 0
    treasure_cascade_used = False
    first_noncreature_turn = None
    treasure_engines = []         # one record per modelled source in play

    def _treasure_engine_arrives(per_event, trigger):
        """ONE DOOR. `seen` and `seats` are what this engine has been paid for this cycle:
        a Tithe cast after the turn's wheel is not paid for the wheel (2026-11-04)."""
        nonlocal first_right_card_turn
        if trigger in ("opponent_draw_tax", "opponent_second_draw"):
            first_right_card_turn = first_right_card_turn or turn
        treasure_engines.append({"n": per_event, "trigger": trigger,
                                 "seen": _opp_extras(), "act": opponent_activated_draws,
                                 "one": opponent_one_seat_draws, "turn": turn,
                                 "one_seen": opponent_one_seat_draws, "seats": 0})

    def _tax_opponent_draws(natural=False):
        """TREASURE OFF THEIR DRAWS (Smothering Tithe, Gleaming Splendor), from every opponent
        at the table. Each tax is decided per draw on this game's own stream against
        TITHE_PAY_RATE, an AUTHORED assumption and said so in MODEL_ASSUMPTIONS.

        CALLED ON THE EVENT since 2026-11-04, so a draw loop can spend what it makes:
        `natural` adds this cycle's draw step, once, at the end of the main phase."""
        nonlocal treasures
        if not model_treasures:
            return
        for rec in treasure_engines:
            if rec["trigger"] == "opponent_draw_tax":
                new = (_opp_extras() - rec["seen"]) * GOLDFISH_OPPONENTS \
                    + (opponent_one_seat_draws - rec["one_seen"]) \
                    + (GOLDFISH_OPPONENTS if natural else 0)
                rec["seen"] = _opp_extras()
                rec["one_seen"] = opponent_one_seat_draws
                # Each doubled trigger is its own tax, paid or not (Krang).
                made = sum(1 for _ in range(new * _kt()) if rng.random() >= TITHE_PAY_RATE)
            elif rec["trigger"] == "opponent_second_draw":
                seats = _second_draw_seats(rec["seen"] if rec["turn"] == turn else 0,
                                           rec["act"], rec["one"], rec["turn"] == turn)
                made = max(0, seats - rec["seats"]) * _kt()
                rec["seats"] = max(rec["seats"], seats)
            else:
                continue
            treasures += made * (rec["n"] + treasure_bonus) * treasure_multiplier

    treasure_bonus = 0            # Xorn-style +N per creation event
    # Procession-style xN. Multiplicative and applied AFTER the additive bonus,
    # which is the order a player would choose: replacement effects on one event
    # are ordered by the affected player, and (n + 1) x 2 beats n x 2 + 1. A
    # goldfish assumes the pilot takes the better line.
    treasure_multiplier = 1
    treasures_by_turn = []
    treasure_online_by_turn = []
    commander_turn = None
    land_hits = []
    # STALL: a turn on which NOTHING IN HAND COULD BE CAST AT ALL.
    #
    # THE OBVIOUS DEFINITION IS WRONG HERE AND WRONG BY A LOT. "A turn on which
    # nothing was cast" measures the MODEL, not the deck: this is a resource
    # simulation, so it casts rocks, tutors, extra-combat permanents and bodies
    # and never casts a wipe, a counterspell or a targeted removal spell. Scored
    # that way ur-dragon shows 6.4 dead turns in 10 while its hand grows to
    # eleven cards — which is a description of what the model declines to
    # represent, not of the deck stalling.
    #
    # So the question asked is CASTABILITY: with the mana this turn produced,
    # was there any nonland card in hand you could legally have cast? That needs
    # only mana value and available mana, so it is true of cards the model would
    # never pick up, and it is the honest reading of the PRD's "no legal play".
    #
    # A LAND DROP IS NOT A PLAY. A turn spent playing a land and casting nothing
    # is exactly the turn this measures.
    stall_by_turn = []          # True on a turn with nothing castable
    hand_size_by_turn = []      # a stall with cards left is a mana problem;
                                # a stall with an empty hand is a draw problem
    mana_by_turn = []
    bodies_cum = 0
    bodies_by_turn = []
    lands_by_turn = []          # lands on the battlefield at the end of each turn
    landfalls_by_turn = []      # landfall events so far, cumulative
    landfall_peak_by_turn = []  # the most landfalls in any ONE turn so far (the big turn)
    # Combat state. `battlefield` holds one entry per creature that can attack:
    # (power, turn_it_arrived, has_haste, own_damage_multiplier) — the fourth is
    # 2 for a double-striker and 1 otherwise, and is SEPARATE from the board-wide
    # `team_damage_multiplier` because the two have different scopes and stack.
    # Kept only under model_combat so the resource-only path allocates nothing.
    battlefield = []
    # THE LIVE BOARD RIDES IN `reductions` for a spell that discounts itself off it (Henge,
    # the Ghaltas: `self_discount`). The same list object, so every later cast reads it as it is.
    reductions.append((battlefield, SELF_BOARD, False))
    combat_engines = []           # per-attack triggers of creatures in play
    # ids of the Equipment engines whose equip has been paid (2026-11-06). Per game: the profile
    # dicts are shared across games, so the state lives here, never on them.
    equipped_engines = set()
    tenth_counter_fires = []      # payoffs whose tenth counter landed this settlement
    # Equipment with stats cast and on the battlefield, and what each is attached to: the id of
    # a commander's combat profile, or None for "any attacker" (a trigger-only Equipment with no
    # commander out). Per game, like `equipped_engines`.
    equipment_out = []
    equip_on = {}
    # MEREN (2026-11-06, `model_commander_recursion`): the creature cards in the graveyard, her
    # experience, and what her end step returned. Absent unless declared.
    yard_creatures = []
    # CREATURES THAT COME BACK BY THEMSELVES (2026-12-13), on a deck that does not read the
    # graveyard: a wiped Bloodghast, Reassembling Skeleton or Oathsworn Vampire waits here, and
    # comes back on a later turn when its own condition is met. Meren's declaration reads them
    # from `yard_creatures` instead.
    returners = []
    returned_from_yard = 0
    death_tutored = []            # what Protean Hulk's death put onto the battlefield (2026-12-13)
    gained_this_turn = 0
    stress_exiled = 0             # cards a scripted graveyard exile took
    # A SCRIPTED REMOVAL OF THE COMMANDER (2026-12-12): the turn it landed, the turn the
    # commander came back, the tax a recast pays, and the first turn it was ever cast (what
    # the result reports, so a removal cannot make the commander look late).
    stress_removed_turn = None
    stress_recast_turn = None
    commander_tax = 0
    commander_first_turn = None
    commander_slot = None         # its entry among the nonland permanents' pips
    # A SCRIPTED WIPE: the creature cards and the tokens it took, the drain its deaths paid
    # (carried into the turn it lands before), and the partner's own tax and first cast.
    stress_wipe_cards = None
    stress_wipe_tokens = None
    stress_carry = None
    # ONE NAMED PERMANENT REMOVED, and A COUNTERSPELL on one named spell: the turn the
    # permanent first arrived, the turn it left, whether any cast of it went through a site
    # that keeps no ledger; the turn the counter landed, the cast it is waiting to stop, and
    # whether a site resolved the spell without asking.
    perm_targets = frozenset(_s.get("target") for _s in stress
                             if _s.get("kind") == "permanent_removal")
    counter_hit = next((_s for _s in stress if _s.get("kind") == "counterspell"), None)
    stress_perm_out_turn = None
    stress_perm_removed_turn = None
    stress_perm_rowed = False     # it has had a body on the battlefield
    stress_unbracketed = False
    stress_countered_turn = None
    stress_counter_missed = False
    counter_live = None
    # AN ANSWERED HIT (2026-12-13): a hit declared `"answered": "left"` or `"held"` is
    # stopped when an answer is in hand (`answer_profile`: an instant or flash spell that
    # protects the board, protects one target, or counters the spell) and affordable:
    # "left" from what our last turn left untapped, "held" from all the deck's mana, an
    # upper bound that does not charge the turn's mana a pilot holds back for it. The
    # answer is spent; the hit, once answered, is not dealt again.
    stress_answered_turn = None
    stress_answered_by = None
    # A BLOCKER (2026-12-13): from the declared turn, on each of our turns one blocker takes
    # our biggest attacker in the first combat. A chump: it attacked, so its attack triggers
    # fire, and it deals no damage to the player, commander damage included. One a turn, as
    # if one creature a turn were left back on the table; never how often a table blocks.
    blocker_from = next((_s.get("turn", 1) for _s in stress if _s.get("kind") == "blockers"), None)
    stress_blocks = 0
    stress_blocked_damage = 0
    # REMOVAL CLEARS A CHUMP (2026-12-13): each removal of ours prevents one block. A creature
    # whose entry removes one banks a clear for the next combat (Meren's end-step return clears
    # the next turn's); a removal spell in hand is cast at combat on the chump when it is free
    # (Deadly Rollick with a commander out) or the mana the main phase left pays for it.
    blockers_banked = 0
    stress_blockers_removed = 0
    stress_removed_blocker_by = []
    #: the toughness of the chump (authored): a trampler's damage over it gets through
    BLOCKER_TOUGHNESS = 1
    _answer_mana = {"left": 0, "held": 0}
    partner_tax = 0
    partner_first_turn = None
    experience = 0
    experience_by_turn = []
    yard_creatures_by_turn = []   # creature cards in our graveyard at each end of turn (Meren)
    recursion_to_battlefield = 0
    # (mana value, turn) of EVERY creature Meren's end step put onto the battlefield, a
    # body cast or reanimated earlier included (2026-11-23): `big_arrivals` keeps only each
    # big body's first arrival, so a fatty cast, sacrificed and returned read as 'cast'.
    meren_returns = []
    meren_return_log = []        # every end-step return, with what its entry did (2026-12-14)
    dies_back_used = set()       # persist / undying spent on this object (2026-12-14)
    dies_back_returns = []       # every persist / undying return, by name
    recursion_to_hand = 0
    # DEATHS A CARD CAUSES AMONG OUR OWN CREATURES (2026-11-07, `own_death_profile`): a costed
    # outlet in play (Birthing Pod, Fiend Artisan), enter-the-battlefield edicts waiting to
    # resolve (Plaguecrafter), and clamps in play (Skullclamp). One dict, so no closure needs
    # a `nonlocal` for it.
    own_deaths = {"costed_outlet": False, "pending_edicts": 0, "clamps": [],
                  # CARDS THAT FEED MEREN ON THEIR OWN (2026-11-23, study 010): the bodies that
                  # die as they enter (Phyrexian Dreadnought, Hangarback Walker at X=0), and the
                  # exploits waiting to resolve, each its payoff's card draw
                  "dying": [], "exploits": [],
                  # the bodies that come back every turn (`recurring_body_profile`), read under
                  # Meren's declaration: token makers in play, and the turn a land last entered
                  "makers": [], "landfall_turn": None,
                  # THE REANIMATOR HALF (2026-11-07): how a free entry got here (`route`), the
                  # first arrival of each big body (mana value 5+) as (mana value, turn, route),
                  # the reanimated bodies that die at the next end step, and the creatures that
                  # return one every upkeep (Sheoldred, Whispering One), by the turn they arrived.
                  "route": "free", "arrivals": {}, "temp": [], "upkeep_reanimators": [],
                  # discard-a-creature tutors in play (Survival, Fauna Shaman)
                  "discard_tutors": [], "tap_loaders": [],
                  # SELF-MILL (2026-12-13): (card, trigger, arrived) for the upkeep and attack
                  # triggers, and the land drops' ETB mills waiting for the main phase
                  "upkeep_mills": [], "attack_mills": [], "land_mills": [], "milled": 0,
                  # a tap that mills (Skull Prophet): [card, trigger, arrived, switched]
                  "tap_mills": [],
                  # Mazireks in play, and the sacrifices made this turn (2026-11-07)
                  "sac_counters": 0, "sacs": 0}
    attach_used = set()           # Embercleave's free attach, spent once
    _eq_pow, _eq_ds = {}, set()   # what each commander carries; rebuilt before every combat
    extra_combat_free = 0         # Scourge-style, one additional phase
    extra_combat_costs = []       # Aggravated Assault-style, buy each time
    opponent_life = GOLDFISH_OPPONENT_LIFE
    kill_turn = None
    # POISON is a second, independent clock on the same seat: ten counters and
    # the game ends whatever the life total says. `kill_by` records which clock
    # fired so a deck whose kills are poison is legible as one.
    opponent_poison = 0
    poison_by_turn = []
    kill_by = None
    combo_win = None              # the Spellbook line that ended the game (`model_combos`)
    combo_assembled_turn = None   # the first turn any line had every piece out (2026-11-24)
    # CALL THE SPIRIT DRAGONS (2026-11-27): the first upkeep its win was on the table, whether or
    # not the game was already won another way. Reported only for a list that runs one.
    spirit_deck = any(c["engine"]["spirit_dragons_win"] for c in library)
    spirit_ready_turn = None
    castable_turn = None          # the watched card's first payable turn (`castable_watch`)
    # `model_dragon_colours`: the best colour cover by Dragons so far, one entry per turn.
    dragon_colours_by_turn = []
    call_counters = 0                 # +1/+1 counters Call the Spirit Dragons has placed
    call_counters_by_turn = []        # cumulative, at each upkeep
    call_out_by_turn = []             # Call on the battlefield as that turn's upkeep began
    _dragon_colours_best = 0
    # APPROACH OF THE SECOND SUN (`model_approach`, 2026-11-23): the turn of the first cast
    # (it went seventh from the top) and of the second (from hand: the game is won).
    approach_first_turn = None
    approach_win_turn = None
    # HELIOD, THE WARPED ECLIPSE (`commander_flash_discount`, 2026-11-23): the turn he flipped,
    # the mana held back for the opponents' turns, and the wins that came in that window.
    heliod_flip_turn = None
    held_pool = held_treasures = 0
    window_wins = 0
    # THE DISCOUNT ON THEIR STEP, per turn after the flip (absent before it): the active
    # opponent's own draws, what our cards could force with the window's mana, and what the
    # window actually reached (2026-11-23, the pilot: "knowing the relative size of the
    # discount on their step is a nice measurement").
    # THE GROUP-HUG ENGINE'S OUTPUT, per turn after the flip (2026-11-23, the pilot: "it
    # overlaps with a group hug/discount flash engine too, that can force big draws that
    # convert into big spells, and we need measurement on that too"): what the window cast,
    # what Heliod's discount saved, what we drew on their turns, the biggest X, the damage.
    window_engine = {"spells": [None] * max_turn, "mv": [None] * max_turn,
                     "saved": [None] * max_turn, "drawn": [None] * max_turn,
                     "max_x": 0, "damage": [None] * max_turn}
    window_base_by_turn = [None] * max_turn
    window_reach_by_turn = [None] * max_turn
    window_disc_by_turn = [None] * max_turn
    # THE DRAIN PILLAR. `drain_permanents` is every profile on the battlefield
    # that gains life, drains, or pays off on gaining; `lifelink_power` is the
    # power of lifelink CREATURES, accumulated and never removed because nothing
    # dies here. Arrival counters are reset each turn.
    # Types some card in THIS deck counts ("X is the number of Shrines you
    # control"). A permanent of such a type is worth casting for the count
    # alone.
    scaled_types = {c["drain"]["scales_with"] for c in library
                    if c["drain"]["scales_with"]}
    scaled_types |= {c["combat"]["team_counters_scale_type"] for c in library
                     if c["combat"]["team_counters_scale_type"]}
    # A STANDING +N/+N ON EVERY CREATURE. Counters do not wear off, so this is a
    # bonus applied to the whole board and to everything that joins it later —
    # not a pump. `team_anthem_on_type` is the second half of Southern Air
    # Temple: one more counter on everything each time another Shrine lands.
    team_anthem = 0
    team_anthem_on_type = []
    # A STATIC LORD OR ANTHEM (2026-10-05) — `goldfish_profiles.static_lord`.
    # Unlike `team_anthem` it is NOT a counter: it lasts exactly as long as its
    # source does. A creature lord rides in its own battlefield entry (field 11),
    # so a lord that dies takes its pump with it; a noncreature anthem (Glorious
    # Anthem, Crucible of Fire) sits here, because nothing here removes one.
    static_anthems = []

    def _read_power(entry, transient):
        """POWER THE ENTRY READS RATHER THAN CARRIES (field 13, 2026-11-04): the hand for
        Psychosis Crawler, the graveyard's spells for Rielle, and, while a turn's pump is in
        force, prowess. `transient` is False for the end-of-turn board: prowess has worn off."""
        info = entry[12]
        if not info:
            return 0
        n = len(hand) if info["scales"] == "hand" else (
            yard_spells if info["scales"] == "yard_spells" else
            len(yard_creatures) if info["scales"] == "yard_creatures" else 0)
        if transient and info["prowess"]:
            n += noncreature_casts_this_turn
        return n

    def _lord_bonuses(transient=True):
        """Each creature's power from static lords and what it reads, INDEX-ALIGNED with
        `battlefield`. "Other" spares the lord itself; a typed lord pumps only
        what `lord_applies` matches. Zero-cost when no lord is in play."""
        lords = [(j, e[10]) for j, e in enumerate(battlefield)
                 if len(e) > 10 and e[10]]
        if not lords and not static_anthems:
            return [_read_power(e, transient) for e in battlefield]
        out = []
        for i, tl_ in enumerate(creature_types):
            b = sum(L["n"] for L in static_anthems if lord_applies(L, tl_))
            b += sum(L["n"] for j, L in lords
                     if not (L["other"] and j == i) and lord_applies(L, tl_))
            out.append(b + _read_power(battlefield[i], transient))
        return out
    # Who has been granted haste by permanents in play: "all", "nontoken",
    # "flying" or a creature type. Read at the attack step only.
    haste_grants = []
    drain_permanents = []
    # QALA (2026-11-25): (name, drain profile) of each attacker that pumps the OTHER attackers by
    # its own counters, and the counters each has gained -- her own, not the pooled ones.
    own_counter_pumps = []
    own_counters = {}
    # Permanents that pay when another of a named type lands ("whenever another
    # Shrine you control enters"). A one-shot ETB and a per-type trigger are
    # DIFFERENT from a per-turn one, and reading all three as recurring is what
    # inflated the drain figure before 2026-09-05.
    per_type_watchers = []
    # Cards that mint a creature token every time an enchantment enters.
    enchantment_token_engines = []
    # CAST-TOKEN ENGINES FROM THE 99, not just the commander. `cast_token_profile`
    # was computed for the commander alone, so Sigil of the Empty Throne parsed
    # correctly and was never asked for.
    cast_token_engines = []
    # DEATHS. `death_engines` already exists for the sacrifice channel; these
    # accumulate FRACTIONAL deaths so a measured rate like 0.187 per turn fires
    # a trigger every fifth or sixth turn rather than never.
    own_death_debt = 0.0
    opponent_death_debt = 0.0
    death_drains = []          # profiles that fire when OUR creature dies
    opponent_death_gains = []  # profiles that gain when THEIRS does
    # KALITAS (2026-11-24): an opponent's creature is exiled instead of dying, and we get the
    # token. Under `model_deaths` only; the measured opponent death rate is what feeds it.
    opponent_death_replacers = []
    lifelink_power = 0
    drain_by_turn = []
    # Type lines of nonland permanents on the battlefield, so a card whose X is
    # "the number of Shrines you control" can be given the real count.
    battlefield_types = []
    # Mana value of each nonland permanent, index-aligned with battlefield_types.
    # `model_commander_animate` turns a non-Aura enchantment into a body whose
    # power IS its mana value, so the two have to travel together.
    battlefield_mv = []
    # Index-aligned with `battlefield_mv`: the Room profile for a half-open Room,
    # None for everything else. A Room's mana value CHANGES on the battlefield
    # when its second door opens, which no other permanent in the game does.
    battlefield_rooms = []
    # Types a static grant gives lifelink to ("Enchantment creatures you control
    # have … lifelink"). A creature already counted for its own lifelink is not
    # counted twice.
    lifelink_granted_types = set()
    animated_idx = set()
    # Type line of each battlefield creature, index-aligned with `battlefield`.
    creature_types = []
    creature_flying = []          # index-aligned with `battlefield`, like the types
    mass_animate_threshold = 0
    damage_by_turn = []
    combat_only_by_turn = []      # the attack alone, index-aligned with `damage_by_turn`
    total_damage_by_turn = []
    board_power_by_turn = []
    standing_by_turn = []          # creatures on the battlefield at the end of each turn
    target_turns = [None] * len(targets)
    target_turns_unassisted = [None] * len(targets)
    tutor_ready_turns = []
    library_types = {c["name"]: c.get("type_line") for c in library} if targets else {}
    # HOW LONG FROM A COMMANDER'S ARRIVAL TO ITS FIRST +1/+1 COUNTER (2026-11-04), a speed the
    # pilot named: turns after it landed, by the commander's event profile.
    commander_first_counter = {}

    def _controls_type(t):
        """Do we control a permanent of creature type `t` (board creatures, the commander)?"""
        for _i, _e in enumerate(battlefield):
            _card = (_e[12] or {}).get("card") if len(_e) > 12 and _e[12] else None
            if (_card is not None and t in _card["subtypes"]) or t in (creature_types[_i] or ""):
                return True
        for _ct, _t0 in ((commander_card, commander_turn), (partner, partner_turn)):
            if _ct and _t0 is not None and (t in (_ct.get("subtypes") or ())
                                            or t in (_ct.get("type_line") or "")):
                return True
        return False

    def _spirit_dragons_match(extra=(), who=None):
        """How many of the five colours can each go to a DIFFERENT Dragon we control (a
        bipartite matching). Board Dragons by their own types or a changeling's subtypes;
        the commander and partner by their type lines, coloured by their pips. A token with
        no recorded colour fills nothing: a floor. `extra` adds colour sets (a tutor asking
        what a Dragon in hand, or one more from the library, would fill). `who`, a list,
        is filled with the battlefield row of each matched Dragon (None for one that has no
        row: a commander, an `extra`), which is who Call's counters go on."""
        slots = list(extra)
        rows_of = [None] * len(slots)
        for _i, _e in enumerate(battlefield):
            _card = (_e[12] or {}).get("card") if len(_e) > 12 and _e[12] else None
            _dr = (_card is not None and "Dragon" in _card["subtypes"]) \
                or "Dragon" in (creature_types[_i] or "")
            if _dr:
                slots.append(frozenset(_e[11]) & frozenset("WUBRG"))
                rows_of.append(_i)
        for _ct, _t0, _pp in ((commander_card, commander_turn, commander_pips),
                              (partner, partner_turn, (partner or {}).get("pips"))):
            if _ct and _t0 is not None and ("Dragon" in (_ct.get("subtypes") or ())
                                            or "Dragon" in (_ct.get("type_line") or "")):
                slots.append(frozenset().union(*(_pp or [frozenset()])) & frozenset("WUBRG"))
                rows_of.append(None)
        owner = {}

        def _try(col, seen_):
            for _k, _s in enumerate(slots):
                if col in _s and _k not in seen_:
                    seen_.add(_k)
                    if _k not in owner or _try(owner[_k], seen_):
                        owner[_k] = col
                        return True
            return False
        _n = sum(1 for col in "WUBRG" if _try(col, set()))
        if who is not None:
            who.extend(rows_of[_k] for _k in owner)
        return _n

    # WHAT EACH CREATURE REGISTERED, so a wipe can take it back (2026-12-12). Nothing a card
    # registers was ever unregistered; a wipe that removed the bodies alone would leave every
    # engine working. So while a wipe is declared, each creature card's arrival is bracketed:
    # the registries are measured before and after, and the difference is that card's ledger.
    # A card resolved inside another's arrival (a discover, a cascade) suspends the outer
    # ledger, so a noncreature permanent is never charged to the creature that found it.
    # Off unless a wipe is declared: a clean game does none of this.
    LED_LISTS = {"dragon_rebuys": dragon_rebuys, "draw_counter_engines": draw_counter_engines, "prolif_activators": prolif_activators, "earthbenders": earthbenders, "permanents_in_play": permanents_in_play, "first_main_engines": first_main_engines, "costed_sac_engines": costed_sac_engines, "power_sac_draws": power_sac_draws, "blood_arrival_types": blood_arrival_types, "paid_arrival_engines": paid_arrival_engines, "cast_engines": cast_engines, "draw_pumps": draw_pumps, "equip_haste_costs": equip_haste_costs, "loyalty_looters": loyalty_looters, "damage_bonuses": damage_bonuses, "end_step_discovers": end_step_discovers, "bought_draws": bought_draws, "spell_regrowers": spell_regrowers, "spell_copiers": spell_copiers, "wheel_engines": wheel_engines, "reductions": reductions, "pip_reductions": pip_reductions, "ocelot_engines": ocelot_engines, "cast_token_engines": cast_token_engines, "drain_permanents": drain_permanents, "own_counter_pumps": own_counter_pumps, "enchantment_token_engines": enchantment_token_engines, "etb_engines": etb_engines, "pending_gods": pending_gods, "extra_combat_costs": extra_combat_costs, "combat_engines": combat_engines, "equipment_out": equipment_out, "draw_engines": draw_engines, "death_engines": death_engines, "consolidators": consolidators, "death_drains": death_drains, "opponent_death_gains": opponent_death_gains, "opponent_death_replacers": opponent_death_replacers, "per_type_watchers": per_type_watchers, "per_cast_engines": per_cast_engines, "magecraft_engines": magecraft_engines, "haste_grants": haste_grants, "team_anthem_on_type": team_anthem_on_type, "treasure_engines": treasure_engines, "prepared_regrows": prepared_regrows, "gated_rocks": gated_rocks, "cast_damage_engines": cast_damage_engines, "static_anthems": static_anthems, "commander_event_objs": commander_event_objs, "battlefield_pips": battlefield_pips, "event_payoff_permanents": event_payoff_permanents, "artifact_sac_payoff_permanents": artifact_sac_payoff_permanents,
                 "sac_mana": latch_src["sac_mana"], "mass_animate": latch_src["mass_animate"],
                 "krang": latch_src["krang"], "token_replace": latch_src["token_replace"],
                 "lifelink_types": latch_src["lifelink_types"],
                 "clamps": own_deaths["clamps"], "tap_loaders": own_deaths["tap_loaders"],
                 "upkeep_reanimators": own_deaths["upkeep_reanimators"],
                 "upkeep_mills": own_deaths["upkeep_mills"],
                 "attack_mills": own_deaths["attack_mills"], "tap_mills": own_deaths["tap_mills"],
                 "discard_tutors": own_deaths["discard_tutors"], "makers": own_deaths["makers"]}
    LED_NAMES = tuple(LED_LISTS)
    LATCH_INTS = ("free_sac", "attack_enabler", "hand_limit", "discard_top", "costed_outlet")
    wipe_on = any(_s.get("kind") == "wipe" for _s in stress)
    led_on = wipe_on or bool(perm_targets)
    led_stack = []                # [card, snapshot or None while suspended, depth, kept?, wipe takes it?]
    creature_ledgers = []

    def _led_snap():
        return ([len(LED_LISTS[_n]) for _n in LED_NAMES],
                (counter_plus, extra_land_drops[0], token_ladders[0], etb_doublers[0], sneak_attacks[0], token_anthem[0], player_plus, landfall_experience, landfall_proliferate, activation_discount, end_step_wheels, lifelink_power, extra_combat_free, death_trigger_mult, team_anthem, treasure_bonus, discover_doublers, dino_discover_engines, treasure_cascade_grants, rock_production, land_mana_bonus, strike_sources, own_deaths["sac_counters"], type_doublers[0]),
                (counter_times, player_times, draw_multiplier, mult_any, mult_creature, mult_combat, mult_noncombat, team_power_mult, token_multiplier, life_loss_mult, treasure_multiplier),
                [latch_src[_k] for _k in LATCH_INTS],
                [id(_x) for _x in sources])

    def _led_store(a, card=None, wiped=True):
        b = _led_snap()
        lists = [(_n, LED_LISTS[_n][_la:]) for _n, _la in zip(LED_NAMES, a[0])
                 if len(LED_LISTS[_n]) > _la]
        adds = tuple(_y - _x for _x, _y in zip(a[1], b[1]))
        muls = tuple((_y // _x) if _x else 1 for _x, _y in zip(a[2], b[2]))
        latch = [_y - _x for _x, _y in zip(a[3], b[3])]
        srcs = []
        if len(b[4]) > len(a[4]):      # mana it added; a gated land's entry moves, never counts
            _gated = {id(_r["now"]) for _r in gated_lands}
            _was = {}
            for _i in a[4]:
                _was[_i] = _was.get(_i, 0) + 1
            _now = {}
            for _x in sources:
                _now.setdefault(id(_x), [_x, 0])[1] += 1
            srcs = [(_o, _c - _was.get(_i, 0)) for _i, (_o, _c) in _now.items()
                    if _i not in _gated and _c > _was.get(_i, 0)]
        if lists or srcs or any(adds) or any(latch) or any(_m != 1 for _m in muls):
            creature_ledgers.append((lists, adds, muls, latch, srcs, card, wiped))

    def _led_open(card, force=False, arrive=True):
        nonlocal stress_perm_out_turn
        if not led_on:
            return
        wiped = wipe_on and (force or (card is not None
                                       and "Creature" in (card.get("type_line") or "")))
        named = card is not None and card.get("name") in perm_targets
        if named and arrive and stress_perm_out_turn is None:
            stress_perm_out_turn = turn
        creature = wiped or named
        top = led_stack[-1] if led_stack else None
        if top is not None and creature and not force and top[3] and top[0] is card:
            top[2] += 1               # the same card, one door inside another: one ledger
            return
        if top is not None and top[3] and top[1] is not None:
            _led_store(top[1], top[0], top[4])
            top[1] = None
        led_stack.append([card, _led_snap() if creature else None, 0, creature, wiped])

    def _led_iter(card, key):
        """One pass of an inline cast loop: whatever this card registers before the loop
        moves on is its ledger. Opening it is not an arrival; the cast is (`_note_cast`)."""
        if not led_on:
            return
        if led_stack and led_stack[-1][0] is card and len(led_stack[-1]) > 5 \
                and led_stack[-1][5] == key:
            return                    # the same card again (a list that names it twice)
        _led_iter_end(key)
        _n = len(led_stack)
        _led_open(card, arrive=False)
        if len(led_stack) > _n:
            led_stack[-1].append(key)

    def _led_iter_end(key):
        if led_on and led_stack and len(led_stack[-1]) > 5 and led_stack[-1][5] == key:
            led_stack[-1][2] = 0
            _led_close()

    def _led_close():
        if not led_on:
            return
        top = led_stack[-1]
        if top[2]:
            top[2] -= 1
            return
        led_stack.pop()
        if top[3]:
            _led_store(top[1], top[0], top[4])
        if led_stack and led_stack[-1][3]:
            led_stack[-1][1] = _led_snap()

    for turn in range(1, max_turn + 1):
        # A SCRIPTED HIT (2026-12-12), landed since our last turn. GRAVEYARD EXILE: every card
        # the model holds in our graveyard is gone -- the creature cards (kept only under a
        # commander-recursion declaration), the instants and sorceries, and with them every
        # flashback. Nothing on the battlefield moves.
        for _st in stress:
            if _st.get("kind") == "graveyard_exile" and _st.get("turn") == turn:
                stress_exiled += len(yard_creatures) + yard_spells + len(yard_lands)
                yard_lands.clear()
                yard_creatures.clear()
                yard_spell_cards.clear()
                flashback_yard.clear()
                granted_flashback.clear()
                yard_spells = 0
            # REMOVAL OF THE COMMANDER, from that turn on: it lands on the first turn of ours
            # that finds the commander out since an earlier turn (a table holds its removal
            # for it), once a game. The commander goes to the command zone: no death trigger
            # (an exile, the common case), two more mana on the next cast, and everything it
            # registered through `_commander_arrives` is undone here, so the recast registers
            # it once. The first commander only; a partner stays. Commander damage already
            # dealt stays dealt (CR 903.10a); experience stays.
            # A WIPE takes the commander with the board it cleared at the end of last turn.
            elif (_st.get("kind") == "commander_removal" and _st.get("answered")
                  and turn >= _st.get("turn", 1) and stress_removed_turn is None
                  and stress_answered_turn is None
                  and commander_turn is not None and commander_turn < turn
                  and _answer("target", _st["answered"]) is not None):
                _spend_answer(_answer("target", _st["answered"]), _st["answered"])
                stress_answered_turn = turn
            elif (((_st.get("kind") == "commander_removal" and turn >= _st.get("turn", 1)
                    and stress_removed_turn is None and stress_answered_turn is None)
                   or (_st.get("kind") == "wipe" and turn == _st.get("turn")
                       and stress_answered_turn != turn))
                  and commander_turn is not None and commander_turn < turn):
                stress_removed_turn = turn
                commander_turn = None
                commander_tax += 2
                heliod_flip_turn = None
                _hc_si = next((i for i, _hc_p in enumerate(battlefield_pips)
                            if _hc_p is commander_slot), None)
                if _hc_si is not None:
                    for _hc_l in (battlefield_pips, battlefield_types, battlefield_mv,
                               battlefield_rooms):
                        del _hc_l[_hc_si]
                    _hc_ai = {j - (j > _hc_si) for j in animated_idx if j != _hc_si}
                    animated_idx.clear()
                    animated_idx.update(_hc_ai)
                if commander_grants_lifelink_to in latch_src["lifelink_types"]:
                    latch_src["lifelink_types"].remove(commander_grants_lifelink_to)
                    if commander_grants_lifelink_to not in latch_src["lifelink_types"]:
                        lifelink_granted_types.discard(commander_grants_lifelink_to)
                _hc_cp, _hc_cv, _hc_cd = commander_combat, commander_event, commander_damage
                if _hc_cd and _hc_cd["bonus"]["amount"]:
                    _hc_bt = (_hc_cd["bonus"]["amount"], _hc_cd["bonus"]["scope"])
                    if _hc_bt in damage_bonuses:
                        damage_bonuses.remove(_hc_bt)
                if model_combat and _hc_cp and _hc_cp["team_haste"] and _hc_cp["team_haste"] in haste_grants:
                    haste_grants.remove(_hc_cp["team_haste"])
                if model_combat and _hc_cp and _hc_cp["is_creature"]:
                    _hc_ri = next((i for i, _hc_e in enumerate(battlefield)
                                if len(_hc_e) > 12 and _hc_e[12]
                                and _hc_e[12].get("commander") == id(_hc_cp)), None)
                    if _hc_ri is not None:        # its row, and the counters and pumps baked into it
                        del battlefield[_hc_ri]
                        del creature_types[_hc_ri]
                        del creature_flying[_hc_ri]
                    _hc_times, _hc_scope = _hc_cp["team_damage_multiplier"], _hc_cp["team_damage_scope"]
                    if _hc_times > 1:             # the mirror of `_register_damage_scale`
                        if _hc_scope == "strike":
                            strike_sources -= 1
                            team_double_strike = strike_sources > 0
                        elif _hc_scope == "power":
                            team_power_mult //= _hc_times
                        elif _hc_scope == "any":
                            mult_any //= _hc_times
                        elif _hc_scope == "creature":
                            mult_creature //= _hc_times
                        elif _hc_scope == "combat":
                            mult_combat //= _hc_times
                        elif _hc_scope == "noncombat":
                            mult_noncombat //= _hc_times
                    for _hc_ci, _hc_ce0 in enumerate(combat_engines):
                        if _hc_ce0 is _hc_cp:
                            del combat_engines[_hc_ci]
                            break
                    if _hc_cp["extra_combat_free"]:
                        extra_combat_free -= 1
                    if _hc_cp["extra_combat_cost"] is not None \
                            and _hc_cp["extra_combat_cost"] in extra_combat_costs:
                        extra_combat_costs.remove(_hc_cp["extra_combat_cost"])
                    # Equipment on it falls off, to be equipped again at its cost.
                    for _hc_ek in [k for k, v in equip_on.items() if v == id(_hc_cp)]:
                        del equip_on[_hc_ek]
                        equipped_engines.discard(_hc_ek)
                if model_discard and has_event_payoff(_hc_cv):
                    _hc_pi = next((i for i, _hc_e in enumerate(event_payoff_permanents)
                                if _hc_e is _hc_cv), None)
                    if _hc_pi is not None:        # its payoff, and the counters that rode on it
                        counter_power -= event_arrivals[_hc_pi]["counters"]
                        del event_payoff_permanents[_hc_pi]
                        del event_arrivals[_hc_pi]
                    commander_event_objs[:] = [c for c in commander_event_objs if c is not _hc_cv]
                    commander_counters -= commander_counter_of.pop(id(_hc_cv), 0)
        # A PUMP LASTS ONE TURN. `team_anthem` is permanent and a pump must
        # never join it: a one-turn grant read as a permanent one is this
        # file's documented trap (a saga back face read as a damage doubler,
        # and cutting it measured as a LOSS). Both reset here, every turn.
        # THE UNTAP STEP, which this model did without because nothing ever
        # tapped. It is the first thing that happens on your turn (CR 502.1).
        for _i in range(len(battlefield)):
            _e = battlefield[_i]
            if _e[7]:
                battlefield[_i] = _e[:7] + (False,) + _e[8:]
        spells_cast_this_turn = 0   # STORM reads this: copies = the count BEFORE it
        ritual_sources = []         # this turn's ritual mana, removed at end of turn
        turn_pump = 0        # applies to EVERY attacker this turn
        turn_trample = False  # every attacker tramples this turn (a cast or entry granted it)
        turn_double_strike = False   # a spell granted it; ONE turn
        turn_power_mult = 1          # a spell doubled power; ONE turn
        spell_each_opponent = 0      # Chandra's Ignition, resolved at the swing
        flat_pump = 0        # a single-target pump with no copy ability
        # DRAGONCLAW STRIKE (2026-11-27): an uncopied "double the power of target creature" this
        # turn, landed on the commander when one attacks (else on the biggest body, via flat_pump).
        single_double_on_commander = False
        enchantments_entered = 0
        # Rooms whose SECOND door opened this turn. Separate from
        # `enchantments_entered` because only Eerie reads it — see _EERIE_RE.
        rooms_unlocked = 0
        creatures_entered_this_turn = 0
        pantlaza_used = False     # "Do this only once each turn"
        curator_used = False      # "This ability triggers only once each turn"
        deaths_drained = 0      # LIFE LOSS from OUR creatures dying, this turn
        deaths_damaged = 0      # DAMAGE from OUR creatures dying, this turn
        deaths_gained = 0       # life from THEIRS dying, this turn
        if stress_carry:        # what a wipe's deaths paid, between our turns
            deaths_drained += stress_carry[0]
            deaths_damaged += stress_carry[1]
            stress_carry = None
        etb_drained = 0         # one-shot and per-type drain, this turn
        etb_gained = 0
        # LIFE GAINED ON OUR DRAWS AND DISCARDS (Shabraz: one a card drawn),
        # as EVENTS and as a total, for the drain pillar (2026-10-11).
        event_gain_events = 0
        event_gain_total = 0
        drawn_this_turn = 0
        first_discard_batch = 0
        # THE OPPONENT'S DRAWS, so the tax on them has an event to fire on.
        # ONE SEAT, the same convention the damage pillar already uses: Brallin
        # says "1 damage to EACH opponent" and this model counts it once
        # against a single 40-life opponent. So one draw step a turn, and a
        # wheel refills that one seat. A real table has three, which makes
        # every figure downstream of this a FLOOR and is stated as one.
        opponent_draws_this_turn = 1
        opponent_activated_draws = 0
        opponent_one_seat_draws = 0
        for _rec in treasure_engines:
            _rec["seen"] = _rec["seats"] = _rec["one_seen"] = 0
        artifact_sacs_this_turn = 0
        token_ladder_resolved[0] = 0
        noncreature_casts_this_turn = 0
        treasure_cascade_used = False
        treasures += tapped_treasures      # Mary Read's, tapped since last turn
        tapped_treasures = 0
        # WHAT THE TURN STARTED WITH, so the end step knows which tokens are new (Ocelot Pride).
        _tr_start, _tr_spent_start, _blood_start = treasures, treasures_spent, blood
        # TRISKAIDEKAPHILE, at the beginning of our upkeep -- before the draw (2026-11-23).
        if kill_turn is None and len(hand) == 13 and any(
                len(e) > 12 and e[12] and ((e[12].get("card") or {}).get("window") or {}).get("trisk")
                for e in battlefield):
            kill_turn, kill_by = turn, "trisk"
        # CALL THE SPIRIT DRAGONS, at the beginning of our upkeep (2026-11-27): five DIFFERENT
        # Dragons we control, one per colour, wins the game. A multicolour Dragon fills one colour,
        # so it is a matching of colours to Dragons. Unopposed, like every kill here; the
        # indestructible half has nothing to protect against in a goldfish.
        if track_dragon_colours:
            _dragon_colours_best = max(_dragon_colours_best, _spirit_dragons_match())
            dragon_colours_by_turn.append(_dragon_colours_best)
        if spirit_deck:
            # ITS OTHER HALF (2026-12-12, the pilot: "how many +1/+1 counters are placed at
            # upkeep"): "for each color, put a +1/+1 counter on a Dragon you control of that
            # color". One counter a colour matched, on the Dragon the matching gave it; a
            # matched Dragon with no row here (the commander) is counted and not grown.
            _call_out = any(c["engine"]["spirit_dragons_win"] for c in permanents_in_play)
            if _call_out:
                _who = []
                _placed = _spirit_dragons_match(who=_who)
                call_counters += _placed
                for _row in _who:
                    if _row is not None:
                        _e = battlefield[_row]
                        battlefield[_row] = (_e[0] + 1,) + tuple(_e[1:6]) + (_e[6] + 1,) + tuple(_e[7:])
                if _placed >= 5:
                    if spirit_ready_turn is None:
                        spirit_ready_turn = turn
                    if kill_turn is None:
                        kill_turn, kill_by = turn, "spirit_dragons"
            call_out_by_turn.append(_call_out)
            call_counters_by_turn.append(call_counters)
        # THE COMMANDER'S SURVEIL (`model_lands`, Glarb's "{T}: Surveil 2"): tapped at the end of
        # the last opponent's turn, so it settles before our draw, from the turn after he landed.
        if model_lands and commander_tap_surveil and commander_turn is not None and commander_turn < turn:
            _land_surveil(commander_tap_surveil)
        if deck:
            drawn = deck.pop(0)
            hand.append(drawn)
            seen.add(drawn["name"])
            cards_to_hand += 1
            drawn_this_turn = 1
            for _dce in draw_counter_engines:      # the draw step is a draw too (Ominous Seas)
                _dce["n"] += 1

        # ONE LAND A TURN, PLUS ONE PER EXTRA LAND DROP (Wayward Swordtooth, 2026-11-27).
        _played_a_land = False
        for _drop in range(1 + extra_land_drops[0]):
            # A LAND OFF THE TOP FIRST (2026-12-17, Glarb, Courser, Oracle, Augur): it is a card
            # the library gave, and the lands in hand wait for the next drop.
            if deck and deck[0]["is_land"] and _top_sources():
                played = deck.pop(0)
                lands_from_top[0] += 1
                gained_free += 1
            elif yard_lands and _yard_sources():
                # FROM THE GRAVEYARD NEXT, a fetch first: it is two landfalls and goes back there.
                _yi = next((i for i, c in enumerate(yard_lands) if c["experience"]["fetch_landfall"]), 0)
                played = yard_lands.pop(_yi)
                lands_from_yard[0] += 1
                lf_q["yard_leave"] += 1
                gained_free += 1
            else:
                land_index = next((i for i, c in enumerate(hand) if c["is_land"]), None)
                if land_index is None:
                    break
                played = hand.pop(land_index)
            _played_a_land = True
            lands_in_play += 1
            landfalls_total[0] += 2 if played["experience"]["fetch_landfall"] else 1
            lf_q["landfall"] += 2 if played["experience"]["fetch_landfall"] else 1
            if model_lands:
                # A CRACKED FETCH IS IN THE GRAVEYARD (what it found stays, counted as this land).
                if played["experience"]["fetch_landfall"]:
                    yard_lands.append(played)
                    lands_to_yard[0] += 1
                    lf_q["crack"] += 1
                    lf_q["land_to_yard"] += 1
                # A LAND'S OWN SURVEIL (Hedge Maze, Undercity Sewers), on the lands policy; under
                # Meren's declaration the recursion policy settles it instead.
                if not commander_recursion:
                    for _m in played.get("mill") or ():
                        if _m["when"] == "etb" and _m["surveil"]:
                            _land_surveil(_m["n"])
            if played.get("creature_wild"):
                creature_wild_lands[played["creature_wild"]] += 1
            if played.get("legendary_wild"):
                legendary_wild_sources[0] += 1
            own_deaths["landfall_turn"] = turn       # Bloodghast (2026-11-07)
            if commander_recursion:
                own_deaths["land_mills"].extend(m for m in played.get("mill") or ()
                                                if m["when"] == "etb")
            if played.get("no_max_hand"):
                hand_limit_off = True
                latch_src["hand_limit"] += 1
            # TRACKED UNCONDITIONALLY. `sources` was maintained only under
            # `model_colors`, and a colour-scaling producer READS it to size its
            # own output — so the flag was not a constraint at all. See the note
            # at the `scales_with_colors` branch below.
            # A LAND PAYS WHAT THE BOARD ALLOWS (`land_gate`, 2026-11-04).
            _lands_played.append(played)
            if played["engine"]["cave_discover"]:
                caves_out.append(played)
            _lg = played["land_gate"]
            if _lg is None:
                sources.append(played["colors"])
            elif _lg["one_of"]:
                sources.append(_pathway_face(played["colors"]))
            else:
                _rec = {"gate": _lg, "now": _lg["base"]}
                sources.append(_rec["now"])
                gated_lands.append(_rec)
            _refresh_gated_lands()
            # LANDFALL FOR THE PLAYER'S COUNTERS: a fetch is two events, itself and what it
            # finds (its shuffle is not modelled). Ramp spells that put lands in are not
            # counted — a floor. Toph's counter lands before Sage proliferates it.
            # A LAND THAT PROLIFERATES FOR A COST (Karn's Bastion) taps itself for it, so the
            # activation also costs the mana it would have made.
            if commander_recursion and played["experience"]["proliferate"] == "activated" \
                    and played["experience"]["proliferate_cost"]:
                _pc = dict(played["experience"]["proliferate_cost"])
                _pc["generic"] += 1 if _pc["tap"] else 0
                prolif_activators.append(_pc)
            if commander_recursion and (landfall_experience or landfall_proliferate):
                for _ in range(2 if played["experience"]["fetch_landfall"] else 1):
                    _gain_experience(landfall_experience)
                    for _ in range(landfall_proliferate):
                        _proliferate()
            # A LAND THAT SACRIFICES ITSELF FOR A CARD (Fiery Islet, 2026-11-04) was flagged
            # and never used: this door did not call the door every other permanent uses.
            _register_wheel(played)
        land_hits.append(_played_a_land)

        # Recurring Treasure engines already in play fire before you spend.
        # `landfall` only pays out on a turn a land actually entered, which is
        # what makes Tireless Provisioner worth less than an upkeep trigger.
        for _rec in treasure_engines:
            if _rec["trigger"] == "landfall" and not land_hits[-1]:
                continue
            if _rec["trigger"] in ("upkeep", "landfall"):
                treasures += (_rec["n"] + treasure_bonus) * treasure_multiplier

        etb_by.update(creature=0, other=0, life=0)
        blood_arrival_used[0] = False
        small_arrivals[0] = 0
        bodies_cum_bump[0] = 0
        arrival_draw_used = set()
        # "THIS ABILITY TRIGGERS ONLY ONCE EACH TURN" (Morbid Opportunist, Vraan):
        # the engines that have fired this turn, by identity, across all three
        # death paths — the sacrifice sweep, the one-turn copies leaving, and
        # the measured death rate (2026-10-19).
        death_once_used = set()

        def _deaths_after_combat(n_died, is_token):
            """Death payoffs for creatures leaving AFTER the sacrifice step —
            the one-turn copies at the end step and the measured death rate.

            ONE RULE FOR EVERY DEATH (2026-10-19). Until now only the sacrifice
            sweep fired `death_draw` and `death_treasure`; the other two paths
            fired drain and damage alone and ignored the `nontoken` scope, so
            a Liliana drew off a sacrificed token and nothing else, and a
            Midnight Reaper never saw the real creature the death rate took.
            Drain and damage land post-combat here (`deaths_drained`), as they
            did; draw and Treasure are the sweep's; the once-a-turn cap and the
            nontoken scope are honoured; a card registered under both flags
            fires once.
            """
            nonlocal deaths_drained, deaths_damaged, treasures, experience, tokens_converted
            # MEREN'S EXPERIENCE IS PAID HERE, for every death (2026-11-07): "whenever another
            # creature you control dies". It was counted only where the model's own outlets
            # sacrificed, so every other death -- an edict, a self-sacrifice, a clamp, the
            # measured death rate -- left her counter where it was.
            if commander_recursion and commander_turn is not None:
                _gain_experience(n_died)
            fired = set()
            paid = False
            for eng in list(death_engines) + list(death_drains):
                if id(eng) in fired:
                    continue
                fired.add(id(eng))
                if is_token and eng.get("nontoken_only"):
                    continue
                if eng.get("death_once"):
                    if id(eng) in death_once_used:
                        continue
                    death_once_used.add(id(eng))
                    reps = 1
                else:
                    reps = n_died * death_trigger_mult
                paid = True
                deaths_drained += eng["death_drain"] * reps
                deaths_damaged += eng["death_damage"] * reps
                if eng["death_draw"] * reps:
                    draw_n(eng["death_draw"] * reps)
                if model_treasures:
                    treasures += eng["death_treasure"] * reps
            if is_token and paid:
                tokens_converted += n_died
            _grow_on_death(n_died)

        def _grow_on_death(n_died):
            """ELENDA GROWS ON EVERY DEATH (2026-11-24): a +1/+1 counter each, through the
            counter replacements, on every creature of ours whose text says so."""
            if n_died <= 0:
                return
            for _gi, _ge in enumerate(battlefield):
                _gc = _ge[12].get("card") if len(_ge) > 12 and _ge[12] else None
                if _gc and _gc["grows_on_death"]:
                    _k = sum(apply_counter_mod(1, counter_plus, counter_times) for _ in range(n_died))
                    battlefield[_gi] = (_ge[0] + _k,) + _ge[1:6] + (_ge[6] + _k,) + _ge[7:]

        def _body_died(entry):
            """A CREATURE THAT LEAVES TOKENS WHEN IT DIES (2026-11-24): Elenda's X, her power as
            she died; Carrier Thrall's Scion. Typed, so a count of the type sees them; Elenda's
            tokens' lifelink is not read (a floor)."""
            nonlocal deaths_drained, etb_gained
            _info = entry[12] if len(entry) > 12 and entry[12] else None
            _bk = _info.get("card") if _info else None
            # ITS BOUGHT DRAW DIES WITH IT (2026-12-14): Griselbrand's "Pay 7 life" stayed in
            # `bought_draws` after the body was sacrificed. One entry per body.
            if _bk is not None and _bk.get("draw", {}).get("activated_draw"):
                _bd = next((b for b in bought_draws if b["name"] == _bk["name"]), None)
                if _bd is not None:
                    bought_draws.remove(_bd)
            # PERSIST AND UNDYING (2026-12-14): the creature comes back once, and a second death
            # is final. Meren (or anything) returning it from the yard is a new object with no
            # counter, so it can come back again. The +1/+1 or -1/-1 counter's power is not read.
            if _bk is not None and _bk.get("dies_back"):
                if id(_bk) in dies_back_used:
                    dies_back_used.discard(id(_bk))
                else:
                    dies_back_used.add(id(_bk))
                    for _i, _y in enumerate(yard_creatures):
                        if _y is _bk:
                            del yard_creatures[_i]
                            break
                    dies_back_returns.append(_bk["name"])
                    _free_creature_enters(_bk)
                    return
            # JUMBLEBONES LEAVES (2026-12-13): the card it names comes back from the graveyard
            # to hand, where a graveyard is read (Meren's declaration).
            _back = _info.get("returns") if _info else None
            if _back is not None and any(c is _back for c in yard_creatures):
                yard_creatures.remove(_back)
                hand.append(_back)
                seen.add(_back["name"])
            _bc = _info.get("card") if _info else None
            # PROTEAN HULK (2026-12-13): its death puts creatures from the library onto the
            # battlefield, total mana value at most the budget. Stated policy: the biggest that
            # still fit, first (Meren's own return policy). They enter without being cast.
            _dt = _bc.get("death_tutor") if _bc else None
            if _dt:
                _budget = _dt["total_mv"]
                for _c in sorted((c for c in deck if "Creature" in (c.get("type_line") or "")),
                                 key=lambda c: -c["cmc"]):
                    # a fetched creature's own entry can take cards from the library
                    # (an ETB tutor), so each pick is checked against the library as it is now
                    if _c["cmc"] <= _budget and any(d is _c for d in deck):
                        deck[:] = [d for d in deck if d is not _c]
                        _budget -= _c["cmc"]
                        death_tutored.append(_c["name"])
                        _free_creature_enters(_c)
            # ITS OWN DEATH DRAINS (2026-12-14): Kokusho, Junji's drain mode. Life loss from our
            # creatures dying lands with the rest of `deaths_drained`.
            _sdd = _bc.get("self_death_drain") if _bc else None
            if _sdd and model_drain:
                deaths_drained += _sdd["drain"] * death_trigger_mult
                etb_gained += _sdd["gain"] * death_trigger_mult
            _sd = _bc["self_death_tokens"] if _bc else None
            if not _sd:
                return
            _n = max(0, entry[0]) if _sd["n"] == "X" else _sd["n"]
            for _ in range(_n * token_multiplier):
                creature_entered(_sd["power"], turn, False, 1, is_token=True,
                                 toughness=_sd["toughness"],
                                 is_legendary=bool(_sd.get("named")),
                                 type_line="Token Creature — " + _sd["type"],
                                 info=({"name": _sd["named"], "scales": None, "prowess": 0,
                                        "vigilance": False, "returns": _bc}
                                       if _sd.get("returns_self") else None))

        def draw_n(n):
            """Take n off the top. The deck running out is a real outcome and
            is not an error: a goldfish that decks itself has answered the
            question about steam more loudly than any rate could.

            THE DRAW DOUBLER IS APPLIED HERE AND NOWHERE ELSE, which is what
            makes "except the first one you draw in each of your draw steps"
            exact: the draw step takes its card straight off the deck a hundred
            lines up and never calls this, so the one draw the card does not
            double is the one draw that cannot reach this multiplication.
            """
            nonlocal drawn_extra, drawn_this_turn, cards_to_hand
            for _ in range(int(n) * draw_multiplier):
                if not deck:
                    return
                got = deck.pop(0)
                hand.append(got)
                cards_to_hand += 1
                seen.add(got["name"])
                drawn_extra += 1
                drawn_this_turn += 1
                for _dce in draw_counter_engines:
                    _dce["n"] += 1

        def _discover(n):
            """DISCOVER N (CR 701.57a): exile from the top until a nonland card
            with mana value N or less; CAST IT WITHOUT PAYING when the free-cast
            dispatcher can resolve it (`_free_cast_route`), otherwise put it
            into your HAND; the rest to the bottom in a random order.

            THE FREE CAST SINCE 2026-10-11; C1 took the hand half only, a
            floor. The rest go to the bottom BEFORE the hit resolves, as the
            rule orders it — the cast puts the spell on the stack and the
            discover finishes first.

            NOT `draw_n`: a discovered card is not drawn, so a draw doubler
            does not touch it and it is not `drawn_extra`. It IS in `seen`,
            because assembly is "reached by", and it was. The bottom shuffle
            follows the declared reveal's, and is the only place this reading
            touches the rng: a deck without Discover never gets here.
            """
            nonlocal discover_to_hand, cards_to_hand, curator_used, gained_free
            skipped = []
            hit = None
            while deck:
                c = deck.pop(0)
                if not c["is_land"] and c["cmc"] <= n:
                    hit = c
                    break
                skipped.append(c)
            route = _free_cast_route(hit) if hit is not None else None
            if hit is not None:
                gained_free += 1
            if hit is not None and route is None:
                hand.append(hit)
                seen.add(hit["name"])
                discover_to_hand += 1
                cards_to_hand += 1
            rng.shuffle(skipped)
            deck.extend(skipped)
            if route is not None:
                _free_cast(hit, route)
            # CURATOR OF SUN'S CREATION (2026-12-08): "Whenever you discover, discover again for
            # the same value. This ability triggers only once each turn." After the first
            # discover finishes, its hit cast; the second is a discover too, and the once-a-turn
            # clause is what ends it.
            if discover_doublers and not curator_used:
                curator_used = True
                _discover(n)
            return hit

        def _cast_discover(power, mv):
            """MONSTROUS VORTEX (2026-12-15): "Whenever you cast a creature spell with power 5 or
            greater, discover X, where X is that spell's mana value." One discover per Vortex
            out, on every creature CAST -- paid, free (a discover's hit chains) or the commander
            from the command zone; never a creature put onto the battlefield (Gishath's reveal).
            Printed power."""
            for _thr in list(cast_power_discovers):
                if (power or 0) >= _thr and mv:
                    _discover(int(mv))

        def _entry_discovers(card, cast):
            """A PERMANENT'S DISCOVER ON ENTRY (2026-12-08), and since 2026-12-09 a creature that
            ENTERS PREPARED: every entry prepares it again, so its spell copy is queued here and
            cast in a main phase (`_cast_prepared`). Called from the cast door
            (`_resolve_body`) and the put-onto door (`_free_creature_enters`, Gishath's reveal):
            the card registers Curator's and Pantlaza's engines first, so Pantlaza's own entry
            is "Pantlaza or another Dinosaur"; then its own entry discover (a cast-only one only
            on a cast); then Pantlaza's, once a turn, X = the entering Dinosaur's toughness."""
            nonlocal discover_doublers, dino_discover_engines, pantlaza_used
            eng = card["engine"]
            if eng["prepared_regrow"]:
                prepared_regrows.append(eng["prepared_regrow"])
            if eng["discover_again"]:
                discover_doublers += 1
            if eng["dino_enter_discover"]:
                dino_discover_engines += 1
            ed = eng["etb_discover"]
            if ed and (cast or not ed["cast_only"]):
                for _rep in range(_type_reps(card["combat"])):    # Roaming Throne
                    _discover(ed["n"])
            if dino_discover_engines and not pantlaza_used \
                    and "Dinosaur" in (card.get("type_line") or ""):
                _x = card["combat"]["toughness"] or 0
                if _x > 0:
                    pantlaza_used = True
                    _discover(_x)

        def _cast_prepared():
            """RAISE DEAD, THE PREPARED COPY (2026-12-09): "Return target creature card from your
            graveyard to your hand." A sorcery, so only in a main phase; paid from what the turn
            has; the target is the best creature card in the graveyard -- highest mana value,
            Meren's own stated policy. The yard of creature cards is kept under
            `commander_recursion` only: off that channel it is dark, a floor."""
            nonlocal prepared_regrown, cards_to_hand
            for _pr in list(prepared_regrows):
                if not (commander_recursion and yard_creatures):
                    return
                if not spend(_act_cost(_pr["cost"]), _pr["pips"]):
                    continue
                prepared_regrows.remove(_pr)
                _pick = max(yard_creatures, key=lambda c: c["cmc"])
                yard_creatures.remove(_pick)
                hand.append(_pick)
                seen.add(_pick["name"])
                cards_to_hand += 1
                prepared_regrown += 1

        def _to_yard(cards, discarded=True):
            """WHAT A DISCARD LEAVES BEHIND (2026-11-04): spells for Rielle, flashback cards to
            cast again, and the tapped Treasure Mary Read and Anne Bonny make for an Island,
            Pirate or Vehicle card. The tokens arrive through the doublers like any other.
            A MILL (`discarded=False`) files the same cards and pays no discard payoff."""
            nonlocal yard_spells, tapped_treasures
            for c in cards:
                tl = c.get("type_line") or ""
                if model_lands and c["is_land"]:
                    yard_lands.append(c)
                    lands_to_yard[0] += 1
                    lf_q["land_to_yard"] += 1
                if commander_recursion and "Creature" in tl:
                    yard_creatures.append(c)
                if "Instant" in tl or "Sorcery" in tl:
                    yard_spells += 1
                    yard_spell_cards.append(c)
                    if c["engine"]["flashback"]:
                        flashback_yard.append(c)
                if model_treasures and discarded:
                    for _e in event_payoff_permanents:
                        if any(w in tl for w in _e["per_discard_typed_treasure"]):
                            tapped_treasures += (1 + treasure_bonus) * treasure_multiplier

        def _self_mill(m):
            """SELF-MILL (2026-12-13, `mill_profile`), read only under `model_commander_recursion`,
            the one channel that reads the graveyard. A mill takes the top n; a reveal or a mill
            that may keep one (Satyr Wayfinder, Six) puts the first card of that type in hand --
            a card gained, not drawn. A SURVEIL IS A STATED POLICY (AUTHORED): of the top n, the
            creature cards go to the graveyard for Meren and the rest stay on top in order."""
            nonlocal cards_to_hand, gained_free
            if not commander_recursion:
                return
            top = deck[:m["n"]]
            if m["surveil"]:
                gone = [c for c in top if "Creature" in (c.get("type_line") or "")]
            else:
                gone = list(top)
                if m["keep"]:
                    _k = next((c for c in gone if (m["keep"] == "land" and c["is_land"])
                               or m["keep"].title() in (c.get("type_line") or "")), None)
                    if _k is not None:
                        gone.remove(_k)
                        deck.remove(_k)
                        hand.append(_k)
                        seen.add(_k["name"])
                        cards_to_hand += 1
                        gained_free += 1
            for c in gone:
                deck.remove(c)
            own_deaths["milled"] += len(gone)
            _to_yard(gone, discarded=False)

        def _died_to_yard(c):
            """A creature card of ours died: it is in the graveyard, and a "when this dies,
            mill" (Stitcher's Supplier) fires."""
            if c.get("dies_back") and _on_board(c):
                return          # persist / undying brought it straight back
            yard_creatures.append(c)
            for m in c.get("mill") or ():
                if m["when"] == "dies":
                    _self_mill(m)

        def _on_board(c):
            """Whether this card is still on the battlefield: a creature by its row; any other
            permanent is assumed to stay (nothing in a goldfish removes it)."""
            if "Creature" not in (c.get("type_line") or ""):
                return True
            return any(len(e) > 12 and e[12] and e[12].get("card") is c for e in battlefield)

        def discard_n(n, everything=False, shuffled=False, which=None):
            """Put n cards from hand into the yard. AUTHORED POLICY, stated in
            MODEL_ASSUMPTIONS: a wheel discards the whole hand, lands included;
            a loot pitches lands beyond the next drop first, then the most
            expensive nonland. A discarded card stays in `seen` -- assembly is
            "drawn by", and it was. `which` names the card when the cost does:
            cycling discards the card that cycles."""
            nonlocal discarded, first_discard_batch
            # AN IMPULSE CARD IS IN EXILE, NOT IN HAND (2026-11-25): set aside so no wheel, loot
            # or cleanup discards it, and returned after.
            _ids = {id(c) for c, _t in impulse_cards}
            _exiled = [c for c in hand if id(c) in _ids]
            hand[:] = [c for c in hand if id(c) not in _ids]
            _before = discarded
            if everything:
                if not shuffled:
                    discarded += len(hand)
                    first_discard_batch = first_discard_batch or len(hand)
                    if discard_to_top and hand:
                        # LIBRARY OF LENG (2026-11-25): every card is still discarded -- Brallin
                        # is paid -- and each MAY go to the top instead, so the wheel's draw takes
                        # those back first. AUTHORED: the spells go on top; a land (what is left
                        # after the turn's deploy is mostly spare lands, worse than a fresh card)
                        # and a flashback card (Echo of Eons, worth more in the graveyard) go to
                        # the graveyard. Putting the whole hand back measured FEWER bodies than
                        # no Leng at all -- the pilot would never do it.
                        _keep = [c for c in hand
                                 if not c["is_land"] and not c["engine"]["flashback"]]
                        _to_yard([c for c in hand if not any(c is k for k in _keep)])
                        deck[0:0] = _keep
                    else:
                        _to_yard(hand)
                hand.clear()
                hand.extend(_exiled)
                if discarded > _before:
                    _impulse()
                return
            _had = len(hand)
            for _ in range(int(n)):
                if not hand:
                    break
                lands = [c for c in hand if c["is_land"]]
                if which is None and len(lands) > 1:
                    _to_yard([lands[-1]])
                    hand.remove(lands[-1])
                else:
                    pick = which if which is not None else max(
                        (c for c in hand if not c["is_land"]),
                        key=lambda c: c["cmc"], default=hand[0])
                    _to_yard([pick])
                    hand.remove(pick)
                discarded += 1
            first_discard_batch = first_discard_batch or (_had - len(hand))
            hand.extend(_exiled)
            if discarded > _before:
                _impulse()

        def _held():
            """THE CARDS ACTUALLY IN HAND (2026-11-25): `hand` minus Inti's exiled impulse cards,
            which may be played but not discarded, cycled or pitched -- a cost paid from the hand
            picks from here. Cycling an exiled card crashed net-change on jaws-v1."""
            _ids = {id(c) for c, _t in impulse_cards}
            return [c for c in hand if id(c) not in _ids]

        def _impulse():
            """INTI'S SECOND HALF (2026-11-25): "Whenever you discard one or more cards, exile the
            top card of your library. You may play that card until your next end step." Once per
            discard batch, per such permanent. NOT a draw: no doubler, no per-draw payoff, not
            `drawn_extra`. It waits in hand, marked, and leaves at the end step after next."""
            nonlocal cards_to_hand
            for _ in range(sum(_e.get("per_discard_impulse", 0)
                               for _e in event_payoff_permanents)):
                if not deck:
                    return
                # ITS OWN OBJECT: library copies share one dict (two Islands are one object), and
                # the exiled card must be told apart from a copy in hand by identity.
                _c = dict(deck.pop(0))
                hand.append(_c)
                seen.add(_c["name"])
                cards_to_hand += 1
                impulse_cards.append((_c, turn + 1))

        def _put_back(n):
            """BRAINSTORM'S SECOND HALF (2026-11-06): n cards from the hand to the top of the
            library. The same AUTHORED pick as a loot's discard -- a spare land first, then the
            most expensive nonland -- and they are drawn again next, so nothing is lost but
            tempo. A fetch's shuffle is not modelled: a floor."""
            for _ in range(int(n)):
                if not hand:
                    break
                lands = [c for c in hand if c["is_land"]]
                pick = lands[-1] if len(lands) > 1 else max(
                    (c for c in hand if not c["is_land"]), key=lambda c: c["cmc"], default=hand[0])
                deck.insert(0, hand.pop(next(i for i, c in enumerate(hand) if c is pick)))

        # Recurring draw engines already in play fire in the upkeep, BEFORE the
        # mana is spent, so a card drawn this way is castable this turn.
        if model_draw:
            for eng in draw_engines:
                if eng["recurring_draw"]:
                    draw_n(eng["recurring_draw"])
                # A SYMMETRIC ENGINE DRAWS FOR THEM TOO (Fevered Visions, Kami of
                # the Crescent Moon): the one seat's extra draw, so the taxes on
                # their draws below have the event (2026-10-18).
                if eng["recurring_each_player_draw"]:
                    opponent_draws_this_turn += eng["recurring_each_player_draw"]

        for _g in gated_rocks:
            if not _g[3] and _controls_type(_g[0]):
                _g[3] = True
                rock_production += _g[1]
                sources.extend([_g[2]] * _g[1])
        pool = lands_in_play * (1 + land_mana_bonus) + rock_production + _x_power_bonus()
        # THE WATCHED CARD (2026-11-28): would this turn's mana pay it, after the land drop and
        # before anything is cast? Reduced by every reducer out and the eminence; colours checked
        # against the sources in play, Treasures as wildcards. Held or not.
        if castable_watch is not None and castable_turn is None:
            _cwc = reduced_cost(castable_watch, reductions, chosen_type, pip_reductions)
            _cwp = reduced_pips(castable_watch, pip_reductions, chosen_type)
            if pool + treasures >= _cwc and (not model_colors or not _cwp
                                             or can_pay(_cwp, sources, treasures
                                                        + _creature_wilds(castable_watch))):
                castable_turn = turn
        # Reported WITHOUT the stockpile, so this series keeps meaning exactly
        # what it has always meant: repeatable mana per turn. Treasures are a
        # one-shot reserve and get their own series.
        mana_by_turn.append(pool)
        treasure_online_by_turn.append(bool(treasure_engines))
        # THE FIRST MAIN PHASE'S MODES (2026-11-24, Black Market Connections): every mode, a
        # stated policy -- the Treasure, the card, the 3/2 changeling (summoning-sick). Its
        # life cost is not tracked. Snapshotted: one cast this turn waits for the next.
        for _fm in list(first_main_engines):
            if model_draw and _fm["draw"]:
                draw_n(_fm["draw"])
            if model_treasures and _fm["treasure"]:
                treasures += _fm["treasure"]
            if _fm["token_power"]:
                for _ in range(token_multiplier):
                    creature_entered(_fm["token_power"], turn, False, 1, is_token=True,
                                     toughness=_fm["token_toughness"],
                                     type_line="Token Creature — Shapeshifter")
        # CUMULATIVE UPKEEP (Mystic Remora, 2026-11-04): an age counter and that many times its
        # cost, out of this turn's mana, while the age is one a pilot keeps paying
        # (`CUMULATIVE_UPKEEP_MAX_AGE`, AUTHORED). Then it is sacrificed.
        for _i in reversed(range(len(event_arrivals))):
            _cu = event_payoff_permanents[_i]["cumulative_upkeep"]
            if not _cu:
                continue
            event_arrivals[_i]["age"] += 1
            _owed = _cu * event_arrivals[_i]["age"]
            if event_arrivals[_i]["age"] <= CUMULATIVE_UPKEEP_MAX_AGE and pool >= _owed:
                pool -= _owed
            else:
                del event_payoff_permanents[_i], event_arrivals[_i]

        def creature_entered(power, arrived, haste=False, mult=1, depth=0,
                             toughness=1,
                             is_token=False, is_legendary=False, type_line="",
                             infect=False, toxic=0, flying=False,
                             temporary=False, attack_gate=None, lord=None, colors=(),
                             mv=None, info=None):
            """ONE DOOR ONTO THE BATTLEFIELD, so every payoff fires every time.

            Casting a creature, a token being made and a copy being made are the
            same event to Terror of the Peaks — the model used to have three
            separate `battlefield.append` sites and no payoff at any of them.

            IT RECURSES ON PURPOSE. Miirym's copy is a Dragon entering, which
            fires Scourge and Tempest again and raises X for the next one; that
            compounding IS the deck. `ETB_CHAIN_LIMIT` stops it and the depth is
            reported, because a loop that terminates silently cannot be told
            from one that never ran.
            """
            nonlocal etb_chain_hits, tokens_made, blood, etb_gained
            # DIVINE VISITATION replaces the token itself (a 4/4 flying Angel, not what the card
            # said), then INTANGIBLE VIRTUE's +N rides on every creature token (2026-11-27).
            if is_token and token_replace[0]:
                _tr = token_replace[0]
                power, toughness = _tr["power"], _tr["toughness"]
                type_line = "Creature — " + _tr["type"]
                flying = flying or _tr["flying"]
                colors = ({"white": "W", "blue": "U", "black": "B", "red": "R",
                           "green": "G"}.get(_tr["color"], ""),)
            if is_token and token_anthem[0]:
                power += token_anthem[0]
                toughness += token_anthem[0]
            if is_token:
                tokens_made += 1
                # BELLADONNA TOOK (2026-11-27): the turn's first creature token is a life, the
                # second a card, the third a +1/+1 counter on each creature we control. A FLOOR:
                # Treasure and Blood are tokens too and enter through many doors, not counted here.
                for _ in range(token_ladders[0]):
                    token_ladder_resolved[0] += 1
                    _rung = token_ladder_resolved[0]
                    if _rung == 1:
                        etb_gained += 1
                    elif _rung == 2 and model_draw:
                        draw_n(1)
                    elif _rung == 3:
                        battlefield[:] = [(e[0] + 1,) + tuple(e[1:]) for e in battlefield]
            # ANJE'S BLOOD: once a turn when one of her type enters (2026-11-24).
            if (blood_arrival_types and not blood_arrival_used[0]
                    and any(t in (type_line or "") for t in blood_arrival_types)):
                blood_arrival_used[0] = True
                blood += 1
            if paid_arrival_engines and power <= max(e["power_max"] for e in paid_arrival_engines):
                small_arrivals[0] += 1
            # The sixth field is the poison pair (infect, toxic). It rides IN
            # the entry rather than in a parallel list, because the sacrifice
            # site below rebuilds `battlefield` and a parallel list would not
            # follow it — `creature_types` already does not.
            # THE SEVENTH FIELD IS TOUGHNESS, and it rides IN the entry for the
            # same reason the poison pair does: the sacrifice site rebuilds
            # `battlefield`, and a parallel list would not follow it —
            # `creature_types` already does not and that drift is a known
            # defect. Every unpack below takes `*_` so the eighth field, when
            # it comes, breaks nothing.
            # THE EIGHTH FIELD IS TAPPED, and until it existed every combat
            # phase swung the FULL board — so an extra combat was free damage
            # and `Seize the Day` looked like eight attacks when it is one.
            # THE NINTH FIELD IS TEMPORARY — a token that exists for one turn.
            # Molten Duplication says "sacrifice it at the beginning of the next
            # end step" and Heat Shimmer "exile this token", so the copy attacks
            # once and is gone.
            #
            # IT RIDES IN THE TUPLE, NOT IN A PARALLEL LIST, and the count is why.
            # A parallel list must be maintained at EIGHT sites — three rebuilds,
            # four pops and a second append that bypasses this door — and missing
            # any one is the silent drift this file already documents for
            # `creature_types`. The tuple travels with the entry, so a pop cannot
            # desynchronise it. The cost is the six sites that rewrite an entry
            # as `_e[:7] + (tapped,)`: each now re-appends `_e[8:]`, or it would
            # truncate this field instead.
            # THE TENTH FIELD IS THE ATTACK GATE (`goldfish_profiles.attack_gate`):
            # Defender, "can't attack", or a condition. Read by `_may_attack`.
            # THE ELEVENTH FIELD IS A STATIC LORD (`static_lord`) or None, in the
            # tuple for the reason the tenth is: a pop cannot desynchronise it.
            # THE TWELFTH IS ITS COLOURS (2026-10-11), for a damage replacement
            # that asks what colour the attacker is (Torbran: red sources +2).
            # THE THIRTEENTH IS WHAT THE ENTRY READS AND WHO IT IS (`_entry_info`, 2026-11-04):
            # the name a tap ability or a sacrifice finds its own row by, never its power.
            battlefield.append((power, arrived, haste, mult, is_token,
                                (infect, toxic), toughness, False, temporary,
                                attack_gate, lord, frozenset(colors), info))
            # INDEX-ALIGNED WITH `battlefield`, appended at the same one door, so
            # the two can never drift the way the zip that preceded this did.
            creature_types.append(type_line)
            creature_flying.append(flying)
            # BODIES INTO CARDS, on the same door the damage payoffs use.
            # The power condition is honoured in both directions: Welcoming
            # Vampire ("power 2 or less") draws off a 1/1 token, Garruk's
            # Uprising ("power 4 or greater") must not.
            if model_draw:
                for i, eng in enumerate(draw_engines):
                    n = eng["arrival_draw"]
                    if not n:
                        continue
                    lo, hi = eng["arrival_power_min"], eng["arrival_power_max"]
                    if lo is not None and power < lo:
                        # TRIBUTE TO THE WORLD TREE (2026-12-15): "Otherwise, put two +1/+1
                        # counters on it": the small creature grows instead of drawing.
                        _else_n = eng.get("arrival_else_counters") or 0
                        if _else_n and battlefield and battlefield[-1][12] is info:
                            _row = battlefield[-1]
                            power += _else_n
                            battlefield[-1] = (_row[0] + _else_n,) + _row[1:]
                        continue
                    if hi is not None and power > hi:
                        continue
                    # "WITH MANA VALUE 3 OR LESS" (Tocasia's Welcome): a token's
                    # mana value is 0; a cast body passes its cost; an entry
                    # whose mana value the caller does not know is NOT counted —
                    # conservative, and named in the channel table.
                    mv_max = eng.get("arrival_mv_max")
                    if mv_max is not None:
                        _mv = 0 if is_token else mv
                        if _mv is None or _mv > mv_max:
                            continue
                    if eng["arrival_draw_once"]:
                        if i in arrival_draw_used:
                            continue
                        arrival_draw_used.add(i)
                    else:
                        n *= _type_reps(eng)        # Roaming Throne: a typed creature's draw
                    draw_n(n)
            # THE DRAGONSTORM'S REBUY (2026-11-28): a nontoken Dragon entering returns it to hand.
            if dragon_rebuys and not is_token and "Dragon" in (type_line or ""):
                hand.extend(dragon_rebuys)
                dragon_rebuys.clear()
            if not model_combat or depth >= ETB_CHAIN_LIMIT:
                if depth >= ETB_CHAIN_LIMIT:
                    etb_chain_hits += 1
                return
            spawned = []
            # PANHARMONICON (2026-11-28): every entry trigger below fires once more per doubler.
            for eng in [e for e in etb_engines
                        for _rep in range(1 + etb_doublers[0] + _type_reps(e) - 1)]:
                # "another NONTOKEN Dragon you control enters" — a token copy
                # does not re-trigger the thing that made it. This is the brake
                # the rules already had, and without it the board compounds
                # without bound.
                if is_token and eng["etb_nontoken_only"]:
                    continue
                # A TYPED TRIGGER FIRES ON ITS TYPE. Tokens carry no type line
                # here and pass, so Lathliss's Dragons still fire Tempest.
                gate = eng["etb_type_gate"]
                if gate and not is_token:
                    want = chosen_type if gate == "chosen" else gate
                    if not want or want not in type_line:
                        continue
                _ek = "creature" if eng["is_creature"] else "other"
                if eng["etb_damage_self_power"]:
                    # "That creature deals damage equal to its power", whoever's trigger.
                    etb_by["creature"] += power
                if eng["etb_damage_fixed"]:
                    etb_by[_ek] += eng["etb_damage_fixed"]
                if eng["etb_life_loss_fixed"]:
                    # Corpse Knight. Same event, same cadence and same number as
                    # Impact Tremors above; it read as zero until the payload
                    # regex learned the second way of wording it.
                    etb_by["life"] += eng["etb_life_loss_fixed"]
                if is_token and eng["token_created_life_loss"]:
                    # Mirkwood Bats, and only on CREATURE tokens, because those
                    # are the only tokens this model makes. Bats also fires on a
                    # Blood token and on a sacrifice, and neither exists here.
                    etb_by["life"] += eng["token_created_life_loss"]
                if eng["etb_damage_count"]:
                    # X is "the number of Dragons you control". The board is
                    # counted whole rather than by subtype — exact in a deck
                    # whose creatures are Dragons, generous otherwise, and
                    # stated in model_assumptions.
                    etb_by[_ek] += len(battlefield)
                if eng["etb_copy"]:
                    # A COPY IS LEGENDARY UNLESS THE CARD STRIPS IT. Miirym says
                    # "except the token isn't legendary" and is played for
                    # exactly that; Flameshadow Conjuring does not, so a copy of
                    # a legendary creature dies to the legend rule before it
                    # does anything — and 12 of this deck's creatures are
                    # legendary.
                    if is_legendary and eng["etb_copy_keeps_legendary"]:
                        continue
                    # And it usually charges. "You may pay {R}" is a cost, not a
                    # formality: firing it free reported 130.91 damage at turn
                    # ten against a 56.43 baseline.
                    if eng["etb_copy_cost"] and not spend(eng["etb_copy_cost"]):
                        continue
                    spawned.append((power, haste, mult))
                elif eng["etb_token_bodies"]:
                    each = eng["etb_token_power"] // max(eng["etb_token_bodies"], 1)
                    # DOUBLED HERE TOO. A payoff that makes a token on arrival
                    # is a token-creation event like any other, and a doubler
                    # that missed this site would double the printed token
                    # makers and not the engine's own.
                    for _ in range(eng["etb_token_bodies"] * token_multiplier):
                        spawned.append((each, False, 1))
            for pw, hs, mt in spawned:
                bodies_cum_bump[0] += 1
                creature_entered(pw, arrived, hs, mt, depth + 1, is_token=True)

        def _entry_info(name, combat):
            return {"name": name, "scales": combat["power_scales"],
                    "prowess": combat["prowess"], "vigilance": combat["vigilance"]}

        def spend(cost, pips=None, creature_wilds=0):
            """Pay from lands and rocks first, then break Treasures.

            Under `model_colors` the colour requirement is checked too, against
            the sources actually in play, with Treasures as wildcards. Refusing
            here is the whole point: it is the turn the deck has the mana and
            not the colour, which every figure in this model used to ignore.
            """
            nonlocal pool, treasures, treasures_spent
            if pool + treasures < cost:
                return False
            # A CREATURE-ONLY RAINBOW LAND PAYS ANY PIP OF A CREATURE SPELL (2026-12-15, Gishath:
            # Ancient Ziggurat, Cavern of Souls, Secluded Courtyard, Unclaimed Territory read
            # as colourless). `manabase.land_colors` keeps them colourless for every other
            # spell; here, and only for a creature, each one in play is a wildcard.
            _wild = treasures + creature_wilds
            if model_colors and pips and not can_pay(pips, sources, _wild):
                return False
            # RAIN OF RICHES: with a grant unused this turn, a pilot pays ONE of the cost with a
            # Treasure on purpose, so the spell cascades. The lands' mana stays in the pool.
            if (treasure_cascade_grants and not treasure_cascade_used and treasures and cost
                    and cost - 1 <= pool):
                treasures -= 1
                treasures_spent += 1
                pool -= cost - 1
                return True
            if cost <= pool:
                pool -= cost
            else:
                treasures -= cost - pool
                treasures_spent += cost - pool
                pool = 0
            return True

        def _equip_pass(any_attacker):
            """EQUIP, from the mana on hand (2026-11-06). Sorcery speed, cheapest first; nothing
            here removes a creature, so an Equipment stays attached. THE PILOT'S PLAN ON A
            VOLTRON DECK: every Equipment goes on the first commander out (Shabraz before
            Brallin), and one with stats waits until a commander is. A trigger-only Equipment
            with no commander out takes any attacker. Embercleave attaches itself when it enters,
            once, free. Called at the START of the main phase, so the commander is equipped
            before the turn's spells take the mana -- and again before combat, for what the main
            phase cast."""
            _cmdrs = [cp_ for cp_, t_ in ((commander_combat, commander_turn),
                                          ((partner or {}).get("combat"), partner_turn))
                      if cp_ and cp_["is_creature"] and t_ is not None]
            _pend = {id(e): e for e in list(equipment_out) + [
                e for e in combat_engines if e.get("equip_cost") is not None]}
            for _eng in sorted((e for k, e in _pend.items() if k not in equipped_engines),
                               key=lambda e: e["equip_cost"]):
                _target = id(_cmdrs[0]) if _cmdrs else None
                if _target is None and (_eng["equip_power"] or _eng["equip_double_strike"]
                                        or not any_attacker):
                    continue
                if not ((_eng["attach_on_enter"] and _target is not None
                         and id(_eng) not in attach_used)
                        or spend(_act_cost(_eng["equip_cost"]))):
                    continue
                attach_used.add(id(_eng))
                equipped_engines.add(id(_eng))
                equip_on[id(_eng)] = _target

        def _cast_partner():
            _led_open(None, force=True)
            try:
                return _cast_partner_in()
            finally:
                _led_close()

        def _cast_partner_in():
            """THE PARTNER, through the commanders' door, if the mana is there. One home for
            both slots: on its own curve after the first commander, or last in the main phase
            when the pilot's policy holds it (`hold_until.partner`)."""
            nonlocal partner_turn, partner_first_turn
            if not partner or partner_turn is not None or not spend(
                    reduced_cost({"is_commander": True, "is_creature": True,
                                  "subtypes": partner.get("subtypes", frozenset()),
                                  "cmc": partner["cmc"], "pips": partner["pips"]},
                                 reductions, chosen_type) + partner_tax,
                    partner["pips"], creature_wilds=_creature_wilds(partner)):
                return False
            partner_turn = turn
            if partner_first_turn is None:
                partner_first_turn = turn
            battlefield_pips.append(partner["pips"] or [])
            battlefield_types.append(partner.get("type_line") or "")
            battlefield_mv.append(partner["cmc"])
            battlefield_rooms.append(None)
            if partner.get("grants_lifelink_to"):
                lifelink_granted_types.add(partner["grants_lifelink_to"])
                latch_src["lifelink_types"].append(partner["grants_lifelink_to"])
            _commander_arrives(partner["combat"], partner.get("event"), partner.get("damage"))
            return True

        def _commander_arrives(cprof, cevent, cdamage=None):
            """ONE DOOR FOR A COMMANDER'S ARRIVAL, used by both of a pair.
            `cdamage` is `{"bonus", "source"}`: a Torbran in the command zone,
            and what this commander is as a damage source (Brallin is red)."""
            nonlocal extra_combat_free
            if cdamage:
                if cdamage["bonus"]["amount"]:
                    damage_bonuses.append((cdamage["bonus"]["amount"],
                                           cdamage["bonus"]["scope"]))
                if cevent is not None:
                    damage_sources[id(cevent)] = cdamage["source"]
            if model_combat and cprof and cprof["team_haste"]:
                haste_grants.append(cprof["team_haste"])
            if model_combat and cprof and cprof["is_creature"]:
                creature_entered(cprof["power"], turn, cprof["haste"],
                                 2 if cprof["double_strike"] else 1,
                                 is_legendary=True, type_line=cprof["type_line"],
                                 flying=cprof["flying"],
                                 infect=cprof["infect"], toxic=cprof["toxic"],
                                 toughness=cprof["toughness"],
                                 attack_gate=cprof.get("attack_gate"),
                                 lord=cprof.get("static_lord"),
                                 colors=(cdamage["source"]["colors"] if cdamage else ()),
                                 info={"name": None, "scales": cprof.get("power_scales"),
                                       "prowess": cprof.get("prowess"),
                                       "vigilance": cprof.get("vigilance"),
                                       # WHICH COMMANDER this entry is, for the Equipment
                                       # attached to it (2026-11-06). `name` stays None so
                                       # no by-name lookup starts finding commanders.
                                       "commander": id(cprof)})
                _register_damage_scale(cprof)
                if any((cprof["attack_mana"], cprof["attack_damage"],
                        cprof["attack_treasure"], cprof["attack_draw"], cprof["attack_discover"],
                        cprof["attack_token_bodies"], cprof["mobilize"],
                        cprof["attack_ping_per_attacker"],
                        cprof["attack_drain_typed"], cprof["attack_counters_typed"],
                        cprof.get("attack_discard_counter"),
                        cprof.get("attack_copies_per_discard"))):
                    combat_engines.append(cprof)
                if cprof["extra_combat_free"]:
                    extra_combat_free += 1
                if cprof["extra_combat_cost"] is not None:
                    extra_combat_costs.append(cprof["extra_combat_cost"])
            if model_discard and has_event_payoff(cevent):
                _payoff_arrives(cevent)
                commander_event_objs.append(cevent)

        def _cast_triggers(cmc, tl, power, is_creature):
            """What fires on the CAST itself, whatever door the card goes
            through: the mana-value and paid cast-draws (Up the Beanstalk,
            Lifecrafter's Bestiary) and power-gated cast damage (Sarkhan's
            Unsealing). Engines already in play only."""
            nonlocal pool
            if model_draw:
                for _eng in draw_engines:
                    if not _eng["cast_draw"]:
                        continue
                    hit = ((_eng["cast_draw_gate_mv"] and cmc >= _eng["cast_draw_gate_mv"])
                           or (_eng["cast_draw_cost"] and _eng["cast_draw_gate"]
                               and _eng["cast_draw_gate"] in tl))
                    if not hit:
                        continue
                    if _eng["cast_draw_cost"]:
                        if pool < _eng["cast_draw_cost"]:
                            continue
                        pool -= _eng["cast_draw_cost"]
                    draw_n(_eng["cast_draw"])
            if model_combat and is_creature:
                for _eng in cast_damage_engines:
                    if power >= _eng["cast_damage_power_min"]:
                        etb_by["creature" if _eng["is_creature"] else "other"] += (
                            _eng["cast_damage"] + bonus_for(damage_sources.get(id(_eng)),
                                                            damage_bonuses))

        def _magecraft(events):
            """Fire magecraft `events` times. CAST OR COPY — that wording is the
            whole reason this is separate from `per_cast_engines`: with Zada out
            and six other bodies, one {R} cantrip is SEVEN magecraft triggers,
            and Storm-Kiln Artist turns each into a Treasure."""
            nonlocal treasures
            if events <= 0:
                return
            for _eng in magecraft_engines:
                if model_treasures:
                    treasures += _eng["magecraft_treasure"] * events
                # ARCHMAGE EMERITUS (2026-11-06): a card per cast OR copy.
                if model_draw and _eng.get("magecraft_draw"):
                    draw_n(_eng["magecraft_draw"] * events)

        def _fire_cast_engines(card, is_spell):
            """"WHENEVER YOU CAST A NONCREATURE SPELL" (2026-11-04). Engines already in play
            only: the spell that IS the engine reaches `_register_statics` after this."""
            nonlocal turn_pump, bodies_cum
            for _eng in cast_engines:
                turn_pump += _eng["cast_team_pump"]
                _gate = _eng["cast_token_x"]
                # A token of the spell's MANA VALUE (Shark Typhoon). X read as 0 on an X
                # spell, a floor, and a 0/0 Shark is not a body.
                if _gate and card["cmc"] > 0 and (_gate == "noncreature" or is_spell) \
                        and (model_combat or model_draw):
                    for _ in range(token_multiplier):
                        creature_entered(card["cmc"], turn, False, 1, is_token=True, flying=True,
                                         toughness=card["cmc"], type_line="Creature — Shark")
                    bodies_cum += token_multiplier
                # "You may": taken when it pays, which is the rule every loot here keeps.
                if _eng["cast_loot"] and model_draw and model_discard and _loot_ok():
                    if _eng["cast_loot"] == "draw":
                        draw_n(1)
                        discard_n(1)
                    elif hand:
                        discard_n(1)
                        draw_n(1)

        def _free_yard_cast(types):
            """TORRENTIAL GEARHULK (2026-11-27): on entry, cast an instant (Scholar of the Lost
            Trove: or a sorcery) from the graveyard free; it is exiled after. POLICY, AUTHORED: a
            tutor that reaches the deck's Approach while it is not in hand first, then the draw
            spell that draws the most. A counterspell, removal or an X spell (X is zero when cast
            free) is not cast: this model has no stack and no targets, so the read is a floor."""
            nonlocal free_casts
            pool_ = [c for c in yard_spell_cards
                     if any(t in (c.get("type_line") or "") for t in types if t != "Artifact")]
            if not pool_:
                return
            pick = None
            if model_approach and kill_turn is None and not any(c.get("approach") for c in hand):
                pick = next((c for c in pool_ if c["tutor"]
                             and any(d.get("approach") and tutor_reaches(c["tutor_filter"],
                                                                         d.get("type_line"))
                                     for d in deck)), None)
            if pick is None and model_draw:
                _dr = [c for c in pool_ if not c["tutor"] and c["draw"]["spell_draw"]
                       and not c["draw"]["wheel_draws"]]
                pick = max(_dr, key=lambda c: c["draw"]["spell_draw"], default=None)
            if pick is None:
                return
            yard_spell_cards[:] = [y for y in yard_spell_cards if y is not pick]
            flashback_yard[:] = [f for f in flashback_yard if f is not pick]
            free_casts += 1
            hand.append(pick)
            _note_cast(pick, from_yard=True)
            if pick["tutor"]:
                tutor_ready_turns.append((turn + pick["tutor_delay"], pick["tutor_filter"]))
                _got = _tutor_fetch(pick["tutor_filter"])
                if _got is not None:
                    deck.remove(_got)
                    if pick["tutor_delay"]:
                        deck.insert(0, _got)
                    else:
                        hand.append(_got)
            else:
                _resolve_draw(pick)

        def _hand_redraw(card):
            """WHIRLPOOL WARRIOR (2026-11-26): "When this creature enters, shuffle the cards from your
            hand into your library, then draw that many cards." Our hand alone, shuffled (so no
            discard trigger), and redrawn: as many cards as it held, every one a draw."""
            if not card["draw"]["etb_hand_redraw"]:
                return
            held = len(hand)
            if not held:
                return
            discard_n(0, everything=True, shuffled=True)
            draw_n(held)

        def _note_cast(card, from_yard=False):
            nonlocal stress_unbracketed, stress_countered_turn, stress_counter_missed
            nonlocal counter_live
            if counter_live is not None:      # the last site resolved a countered spell
                stress_counter_missed = True
                counter_live = None
            # A NAMED PERMANENT THAT IS NOT A CREATURE registers inline at its cast site: if
            # that site opened no ledger for it, what it registers there cannot be undone.
            if perm_targets and card.get("name") in perm_targets \
                    and "Creature" not in (card.get("type_line") or "") \
                    and not (led_stack and led_stack[-1][0] is card):
                stress_unbracketed = True
            _led_open(card)
            try:
                return _note_cast_in(card, from_yard)
            finally:
                _led_close()
                if counter_hit is not None and stress_countered_turn is None \
                        and card.get("name") == counter_hit.get("target") \
                        and turn >= counter_hit.get("turn", 1):
                    stress_countered_turn = turn
                    counter_live = card

        def _countered(card):
            """Whether the cast just noted was countered: the site skips everything the
            spell would have done on resolving. Asked once, straight after `_note_cast`."""
            nonlocal counter_live
            if counter_live is card:
                counter_live = None
                return True
            return False

        def _note_cast_in(card, from_yard=False):
            """EVERY cast goes through here: the card leaves hand, the spell
            count moves, and the cast-triggered payoffs fire.

            There are twelve cast sites in this function and storm's whole value
            is the count, so a site that removes a card from hand without coming
            through here silently undercounts it. A structural test greps this
            source for `hand.remove` and fails if the call is not this helper —
            that is the only thing that keeps it correct as the file grows.
            """
            nonlocal spells_cast_this_turn, spells_cast_total, hand_limit_off, turn_trample
            nonlocal noncreature_casts_this_turn, yard_spells, discard_to_top, krang_turn
            nonlocal treasure_cascade_grants, treasure_mark, treasure_cascade_used
            hand.remove(card)
            if model_combat and (card.get("combat") or {}).get("grants_team_trample"):
                turn_trample = True
            if card.get("no_max_hand"):
                hand_limit_off = True
                latch_src["hand_limit"] += 1
            if card["discard_to_top"] and model_discard:
                discard_to_top = True
                latch_src["discard_top"] += 1
            if card["draw_trigger_doubler"]:
                latch_src["krang"].append(turn)
            if card["draw_trigger_doubler"] and krang_turn is None:
                krang_turn = turn
            spells_cast_this_turn += 1
            spells_cast_total += 1
            tl = card.get("type_line") or ""
            is_spell = "Instant" in tl or "Sorcery" in tl
            is_creature = "Creature" in tl
            # PER-CAST DAMAGE FIRES ON A CAST AND NEVER ON A COPY. "Whenever you
            # cast" is not "cast or copy": Guttersnipe, Firebrand Archer and
            # Kessig Flamebreather all say cast, so Zada's copies do not feed
            # them. That is a rules fact, not a modelling shortcut.
            if model_combat:
                for _eng in per_cast_engines:
                    gate = _eng["per_cast_damage_gate"]
                    if gate == "an instant or sorcery" and not is_spell:
                        continue
                    if gate == "a noncreature" and is_creature:
                        continue
                    _src = damage_sources.get(id(_eng))
                    # THOR (2026-11-25): "damage equal to that spell's mana value".
                    _amt = int(card["cmc"]) if _eng["per_cast_damage_mv"] \
                        else _eng["per_cast_damage"]
                    if _amt:
                        etb_by[_damage_kind(_src)] += _amt + bonus_for(_src, damage_bonuses)
            if is_spell:
                # ARCHMAGE OF RUNES (2026-11-06): "Whenever you cast an instant or sorcery
                # spell, draw a card." A cast, never a copy, which is why it lives here.
                if model_draw:
                    for _eng in draw_engines:
                        if _eng["cast_draw"] and _eng["cast_draw_gate"] == SPELL_CAST_GATE:
                            draw_n(_eng["cast_draw"])
                _magecraft(1)
                # IT RESOLVES INTO THE GRAVEYARD, which is what Rielle counts and what
                # flashback reads. A card cast from there is exiled instead.
                if not from_yard:
                    yard_spells += 1
                    yard_spell_cards.append(card)
                    if card["engine"]["flashback"]:
                        flashback_yard.append(card)
            if not is_creature:
                # VALERIA RICHARDS (2026-11-25): the FIRST noncreature cast each turn draws -- read
                # before the counter moves, so it fires once a turn and on this cast only.
                if model_draw and noncreature_casts_this_turn == 0:
                    for _eng in draw_engines:
                        if _eng["cast_draw"] and _eng["cast_draw_gate"] == FIRST_NONCREATURE_GATE:
                            draw_n(_eng["cast_draw"])
                noncreature_casts_this_turn += 1
                _fire_cast_engines(card, is_spell)
            # CASCADE TRIGGERS ON THE CAST, so it lives here and nowhere else:
            # every cast — paid, free, or a cascade hit with cascade of its
            # own — comes through this helper, and a COPY never does (Zada's
            # copies are resolved by the sites, not cast), which is the rule:
            # copies don't cascade (CR 702.85, a cast trigger). One walk per
            # instance; mana value strictly falls, so a chain ends.
            for _ in range(card["cascade"]):
                _cascade(card["cmc"])
            if is_creature and cast_power_discovers:
                _cast_discover((card.get("combat") or {}).get("power"), card["cmc"])
            # RAIN OF RICHES (2026-11-25): the turn's FIRST spell paid with a Treasure has cascade,
            # once per grant. Every paid cast comes through `spend` just before this hook, so a
            # Treasure spent since the last cast is this spell's. AUTHORED: Treasures are spent
            # only when the pool runs short -- a pilot would spend one on purpose for the cascade
            # -- so this is a floor. The grant is registered AFTER the check: Rain does not
            # cascade itself.
            _paid_tr = treasures_spent > treasure_mark
            treasure_mark = treasures_spent
            if treasure_cascade_grants and _paid_tr and not treasure_cascade_used:
                treasure_cascade_used = True
                for _ in range(treasure_cascade_grants):
                    _cascade(card["cmc"])
            if card["treasure_cascade"]:
                treasure_cascade_grants += 1

        def _is_fodder(card):
            """WHAT A MEREN PILOT FEEDS THE OUTLET (2026-11-06): a creature card that is not
            itself a payoff, an engine or an outlet. Sacrificing one of those would leave its
            registrations behind -- this model has no removal, so a registered engine never
            leaves -- and a pilot keeps them anyway. What remains is the body whose value is
            dying and coming back: Reassembling Skeleton, an ETB creature, a vanilla blocker."""
            if not card or card.get("is_commander"):
                return False
            c = card["combat"]
            if not c["is_creature"] or card["sac_outlet"]:
                return False
            if is_death_engine(card["death"]) or has_event_payoff(card.get("event")):
                return False
            if any(card["draw"][k] for k in ("recurring_draw", "arrival_draw", "cast_draw")):
                return False
            if card["reduces"] or card["token_doubler"] or is_etb_engine(c):
                return False
            # the experience economy is an engine too (2026-11-08): Toph, Constrictor, Sage,
            # Yawgmoth's proliferate. NOT Cankerbloom, whose proliferate IS its sacrifice ("other"),
            # nor an ETB proliferate, which has already fired.
            _xpf = card["experience"]
            if (_xpf["landfall_experience"] or _xpf["player_plus"] or _xpf["player_times"] > 1
                    or _xpf["proliferate"] in ("landfall", "activated") or _xpf["earthbend"]):
                return False
            if c["static_lord"] or c["team_haste"] or c["attack_ping_per_attacker"] \
                    or c["team_damage_multiplier"] > 1 or c["extra_combat_free"]:
                return False
            if any(card["drain"].get(k) for k in (
                    "payoff_equal", "payoff_fixed", "gain_recurring", "gain_per_enchantment",
                    "gain_per_creature", "drain_recurring", "drain_per_enchantment",
                    "gain_team_counters", "gain_self_counter", "per_type")):
                return False
            return card["treasure_trigger"] not in ("upkeep", "landfall", "opponent_draw_tax",
                                                    "opponent_second_draw")

        def _record_arrival(card, route):
            """The first time each big body (mana value 5+) enters, and how (2026-11-07)."""
            if card.get("cmc", 0) >= 5 and card["name"] not in own_deaths["arrivals"] \
                    and "Creature" in (card.get("type_line") or ""):
                own_deaths["arrivals"][card["name"]] = (int(card["cmc"]), turn, route)

        def _entomb(n, nonlegendary=False):
            """INTO THE GRAVEYARD, a stated policy: the n biggest creature cards in the library,
            the reanimation targets (Entomb, Buried Alive, Vile Entomber); Unmarked Grave may
            take no legendary one."""
            for _c in sorted((c for c in deck if "Creature" in (c.get("type_line") or "")
                              and not (nonlegendary and "Legendary" in (c.get("type_line") or ""))),
                             key=lambda c: -c["cmc"])[:n]:
                deck.remove(_c)
                yard_creatures.append(_c)

        def _token_type_line(combat):
            """A token's type line from its maker's text (2026-11-24): typed counts see it."""
            return ("Token Creature — " + combat["token_type"]) if combat.get("token_type") else ""

        def _token_info(card):
            """A token that sacrifices itself (an Eldrazi Spawn or Scion) is its own outlet
            (2026-11-23): marked so Meren's sweep takes it with no altar out. None otherwise,
            which is what every token carried before."""
            if commander_recursion and (card.get("own_death") or {}).get("self_sac_tokens"):
                return {"name": f'{card["name"]} token', "scales": None, "prowess": 0,
                        "vigilance": False, "self_sac": True}
            return None

        def _enter_by(card, route):
            own_deaths["route"] = route
            try:
                _free_creature_enters(card)
            finally:
                own_deaths["route"] = "free"

        def _pump_x(kind):
            """X for an X team pump on the board as it is now (2026-11-07)."""
            if kind == "creatures":
                return len(battlefield)
            return max((e[0] for e in battlefield), default=0)

        def _register_own_death(card, enters):
            """What this permanent will kill among our own creatures (2026-11-07). An edict is
            mandatory and fires its death payoffs wherever deaths are read; a costed outlet and
            a clamp are the Meren pilot's choices, read under her declaration."""
            nonlocal turn_pump, blockers_banked
            if (enters and card.get("removal") in ("enters", "sweep") and blocker_from is not None
                    and turn >= blocker_from):
                blockers_banked += 1
                stress_removed_blocker_by.append(card["name"])
            od = card.get("own_death") or {}
            # CRATERHOOF: entering pumps every creature for the turn (2026-11-07 under Meren's
            # declaration; under `model_combat` on any deck since 2026-12-17, Glarb's Q093).
            # Through Meren's end step it lands after combat, and the pump buys nothing.
            if enters and (commander_recursion or model_combat) \
                    and (od.get("team_pump_x") or {}).get("when") == "enters":
                turn_pump += _pump_x(od["team_pump_x"]["x"])
            if model_sacrifice and card["sac_outlet"] == "costed":
                own_deaths["costed_outlet"] = True
                latch_src["costed_outlet"] += 1
            if enters and od.get("self_edict") and (model_sacrifice or model_deaths
                                                    or commander_recursion):
                own_deaths["pending_edicts"] += 1
            # THE CLAMP UNDER model_sacrifice TOO (2026-11-11): Edgar's threat-v1 runs Skullclamp
            # on 1/1 eminence tokens; it was read under Meren's declaration alone.
            if (commander_recursion or model_sacrifice) and od.get("clamp"):
                own_deaths["clamps"].append(od["clamp"])
            if enters and commander_recursion:
                _record_arrival(card, own_deaths["route"])
                for _m in card.get("mill") or ():
                    if _m["when"] == "etb":
                        _self_mill(_m)
                    elif _m["when"] in ("upkeep", "attack"):
                        own_deaths[_m["when"] + "_mills"].append((card, _m, turn))
                    elif _m["when"] == "tap":
                        own_deaths["tap_mills"].append([card, _m, turn, False])
                _yd = card.get("yard") or {}
                # Vile Entomber's ETB: the card goes to the graveyard, not to hand. A tap loader
                # (Oriq Loremage) loads every turn from the next one instead.
                if _yd.get("to_yard") and "Creature" in (card.get("type_line") or ""):
                    if _yd.get("to_yard_tap"):
                        own_deaths["tap_loaders"].append(turn)
                    else:
                        _entomb(_yd["to_yard"], _yd.get("to_yard_nonlegendary"))
                # Sheoldred, Whispering One: a creature that returns one every upkeep.
                if _yd.get("reanimate") and "Creature" in (card.get("type_line") or "") \
                        and "at the beginning of your upkeep" in (card.get("oracle_text") or "").lower():
                    own_deaths["upkeep_reanimators"].append(turn)
            if enters and od.get("sac_team_counter"):
                own_deaths["sac_counters"] += 1
            # Under Meren's declaration only: the "unless" is never paid and the 0/0 is cast at
            # X=0, so the body dies for her counter; an exploit is always taken, for its payoff.
            if enters and commander_recursion and od.get("dies_on_entry"):
                own_deaths["dying"].append(card)
            if enters and commander_recursion and od.get("exploit") is not None:
                own_deaths["exploits"].append(od["exploit"]["draw"])
            if commander_recursion and (card.get("yard") or {}).get("discard_tutor"):
                own_deaths["discard_tutors"].append(card["yard"]["discard_tutor"])
            rec = card.get("recurring") or {}
            if commander_recursion:
                for _kind in ("upkeep", "end_step"):
                    if rec.get(_kind):
                        own_deaths["makers"].append(dict(rec[_kind], kind=_kind, src=card["name"],
                                                         arrived=turn))

        def _maker_reads_its_tokens(card):
            """A RECURRING MAKER'S TOKENS COME AT ITS TRIGGER, NOT ON ARRIVAL (2026-12-14). Under
            Meren's declaration an upkeep or end-step maker (Bitterblossom, Bitterbloom Bearer,
            Jadar, Ophiomancer) makes its token through `own_deaths["makers"]`; the generic
            token read gave it one more the moment it entered, so every arrival was a free body
            and "3 bodies by T5" read early. Off the declaration the arrival token stays: it is
            the only read those decks have."""
            rec = card.get("recurring") or {}
            return bool(commander_recursion and (rec.get("upkeep") or rec.get("end_step")))

        def _free_creature_enters(card):
            _led_open(card)
            try:
                return _free_creature_enters_in(card)
            finally:
                _led_close()

        def _free_creature_enters_in(card):
            """A CREATURE PUT ONTO THE BATTLEFIELD WITHOUT BEING CAST (the
            declared reveal). The same door and the same registrations as a
            cast body, minus what a cast is: no cast-triggered tokens, no
            cast-draw, no spend. Devotion-gated gods are held like any other."""
            nonlocal bodies_cum, extra_combat_free, etb_drained, etb_gained
            nonlocal lifelink_power, token_multiplier, treasures, death_trigger_mult, life_loss_mult
            combat = card["combat"]
            seen.add(card["name"])
            _register_own_death(card, enters=True)
            # AN ENTRY DRAIN PAYS ON A FREE ENTRY TOO (2026-12-14): the cast door paid "when
            # this enters, each opponent loses N" and this door did not, so a drain body that
            # came back from the yard (Meren's end step, Reanimate, Animate Dead) drained
            # nothing. Archon of Cruelty, the deck's one 7+ target, was the case that showed it.
            if model_drain and (card["drain"]["drain_etb"] or card["drain"]["gain_etb"]) \
                    and not card["drain"]["scales_with"]:
                _x = (max(1, devotion_of(battlefield_pips + [card["pips"]], card["drain"]["devotion"]))
                      if card["drain"].get("devotion") else 1)
                etb_drained += card["drain"]["drain_etb"] * _x
                etb_gained += card["drain"]["gain_etb"] * _x
            bodies_cum += card["creature_bodies"] if model_combat else card["bodies"]
            if card["reduces"]:
                reductions.append(card["reduces"])
            if card["reduces_pips"]:
                pip_reductions.append(card["reduces_pips"])
            if card["engine"]["end_step_life_token"] or card["engine"]["end_step_token_copy"]:
                ocelot_engines.append(card["engine"])
            tl = card.get("type_line") or ""
            battlefield_pips.append(card["pips"])
            battlefield_types.append(tl)
            battlefield_mv.append(card["cmc"])
            battlefield_rooms.append(None)
            if card["engine"]["etb_exile_cast_each"]:
                _exile_cast_ours()
            _entry_discovers(card, cast=False)
            if model_draw:
                draw_n(card["draw"]["etb_draw"])
                _hand_redraw(card)
                if card["draw"]["etb_draw_per_type"]:
                    draw_n(sum(1 for tl_ in battlefield_types[:-1]
                               if card["draw"]["etb_draw_per_type"] in tl_))
            if card["drain"]["lifelink"] and combat["is_creature"]:
                lifelink_power += combat["power"]
            if card["drain"]["grants_lifelink_to"]:
                lifelink_granted_types.add(card["drain"]["grants_lifelink_to"])
                latch_src["lifelink_types"].append(card["drain"]["grants_lifelink_to"])
            if model_combat and is_etb_engine(combat):
                etb_engines.append(combat)
            if combat["is_creature"]:
                if card["devotion_gate"]:
                    pending_gods.append((card, combat))
                else:
                    creature_entered(combat["power"], turn, combat["haste"],
                                     2 if combat["double_strike"] else 1,
                                     is_legendary="Legendary" in tl, type_line=tl,
                                     infect=combat["infect"], toxic=combat["toxic"],
                                     flying=combat["flying"],
                                     toughness=combat["toughness"],
                                     attack_gate=combat.get("attack_gate"),
                                     lord=combat.get("static_lord"),
                                     info=dict(_entry_info(card["name"], combat), card=card))
            if combat["token_bodies"] and not card["first_main_modes"] \
                    and not _maker_reads_its_tokens(card):
                each = combat["token_power"] // max(combat["token_bodies"], 1)
                for _ in range(combat["token_bodies"] * token_multiplier):
                    creature_entered(each, turn, False, 1, is_token=True,
                                     type_line=_token_type_line(combat),
                                     info=_token_info(card))
            if model_combat:
                if combat["team_haste"]:
                    haste_grants.append(combat["team_haste"])
                _register_damage_scale(combat)
                if combat["extra_combat_free"]:
                    extra_combat_free += 1
                if combat["extra_combat_cost"] is not None:
                    extra_combat_costs.append(combat["extra_combat_cost"])
                if any((combat["attack_mana"], combat["attack_treasure"],
                        combat["attack_draw"], combat["attack_discover"],
                        combat["damage_scales_with_treasure"],
                        combat["attack_damage"], combat["attack_token_bodies"], combat["mobilize"],
                        combat["attack_ping_per_attacker"],
                        combat["attack_drain_typed"], combat["attack_counters_typed"],
                        combat.get("attack_discard_counter"),
                        combat.get("attack_copies_per_discard"))):
                    combat_engines.append(combat)
                # AN EQUIPMENT CREATURE (Lizard Blades, reconfigure) is Equipment too
                # (2026-11-06). Its body stays on the battlefield after it attaches -- a
                # small over-credit, named here.
                if combat["equip_cost"] is not None and (combat["equip_power"]
                                                         or combat["equip_double_strike"]):
                    equipment_out.append(combat)
            if model_draw and any(card["draw"][k] for k in
                                  ("recurring_draw", "arrival_draw", "cast_draw",
                                   "end_step_opp_two_draws")):
                draw_engines.append(card["draw"])
            _register_wheel(card)
            _register_statics(card)
            if card["token_doubler"]:
                token_multiplier *= 2
            if card["death_trigger_doubler"]:
                death_trigger_mult += 1
            if card["life_loss_doubler"]:
                life_loss_mult *= 2
            if model_treasures:
                if card["treasure_trigger"] in ("upkeep", "landfall", "opponent_draw_tax",
                                                "opponent_second_draw"):
                    _treasure_engine_arrives(card["treasure_n"], card["treasure_trigger"])
                elif card["treasure_trigger"] == "etb":
                    treasures += (card["treasure_n"] + treasure_bonus) * treasure_multiplier

        def _face_spell(card, hand_size, as_mode=False):
            """A spell's damage to the opponent's face, through Torbran-class
            bonuses, into this turn's noncombat damage (folded at the combat
            step, under the team multiplier)."""
            fd = card["face_damage"]
            if not model_combat or not fd["kind"] or (as_mode and fd["choose_one"]):
                return
            # A SECOND MODE ON AN ESCALATE CARD IS PAID FOR (2026-11-04): {1} more for the
            # 3 on Collective Defiance, or the wheel resolves alone.
            if as_mode and fd["escalate"] and not spend(fd["escalate"]):
                return
            amount = (fd["amount"] if fd["kind"] == "fixed"
                      else hand_size if fd["kind"] == "hand" else _opp_hand_now())
            if amount > 0:
                etb_by["other"] += amount + bonus_for(card["damage_source"], damage_bonuses)

        def _opp_hand_now():
            """THEIR HAND, the authored OPPONENT_HAND, seven on a turn a wheel refilled them
            (the rule Jeska's Will and Fevered Visions read)."""
            return 7 if opponent_draws_this_turn >= 7 else OPPONENT_HAND

        def _self_draw(card):
            """OUR half of a table-draw spell in the window (2026-12-14): Vision Skeins' two, Wheel
            and Deal's one beside the opponents' seven, Cut a Deal's one per seat."""
            w = card["window"]
            return w.get("spell_self_draw", w["spell_each_draw"]) \
                + w.get("spell_self_per_opp", 0) * GOLDFISH_OPPONENTS

        def _wheel_counts(held, drawn_word, greatest):
            """`(ours, theirs)` per seat, read off who holds what (2026-11-04). "The greatest
            number a player discarded" (Windfall, Jace's Archivist) gives both the bigger of
            the two hands, at least their OPPONENT_HAND: read on ours alone, a Windfall off an
            empty hand drew nothing. "Draws that many" gives each player their own count back.
            A fixed wheel is what it says."""
            if drawn_word >= 0:
                return drawn_word, drawn_word
            theirs = _opp_hand_now()
            if greatest:
                return max(held, theirs), max(held, theirs)
            return held, theirs

        def _resolve_draw(card):
            """THE DRAW LOOP'S RESOLUTION, after the cast. One body for the
            loop and the free cast, so a discovered or cascaded cantrip resolves
            exactly as a paid one does — Zada's copies included."""
            nonlocal life_paid_draws, treasures, event_gain_events, event_gain_total
            nonlocal opponent_draws_this_turn, hand_limit_off_turn
            # THE FACE HALF OF A MODAL DRAW SPELL, dealt at resolution and
            # before its own discard (Fateful Showdown counts the hand it is
            # about to throw away). A choose-ONE card resolved here chose its
            # draw mode, so its face mode is not also dealt.
            _face_spell(card, len(hand), as_mode=True)
            if card["draw"]["spell_each_player_draws"]:
                opponent_draws_this_turn += card["draw"]["spell_each_player_draws"]
            if card["draw"]["wheel_draws"]:
                held = len(hand)
                _note_wheel()
                discard_n(0, everything=True, shuffled=card["draw"]["wheel_shuffles"])
                _n, _theirs = _wheel_counts(held, card["draw"]["wheel_draws"],
                                            card["draw"]["wheel_greatest"])
                draw_n(_n + card["draw"]["wheel_plus"])
                # A WHEEL IS SYMMETRICAL AND THIS IS THE HALF THE MODEL
                # NEVER SAW. "Each player draws seven" refills the opponent
                # too, which is the cost of every wheel in this deck and
                # the reason the tax cards exist.
                # ONLY "EACH PLAYER" (2026-10-11): a wheel of OUR hand alone
                # refills nobody else.
                if card["draw"]["wheel_symmetric"]:
                    opponent_draws_this_turn += _theirs
                    _tax_opponent_draws()
                # WILL OF THE JESKAI'S OTHER MODE (2026-11-25): with a commander out, both modes --
                # every instant and sorcery in the graveyard gains flashback until end of turn, at
                # its own mana cost. Only a wheel or a draw spell is cast from there (`_fire_wheels`'s
                # flashback pass, below); the wheels this one just discarded are the line.
                _gf = card["draw"]["grant_flashback"]
                if _gf and (_gf == "always" or _cmd_out()):
                    for _y in list(yard_spell_cards):
                        if _y is card or _y["engine"]["flashback"] \
                                or not (_y["draw"]["wheel_draws"] or _y["draw"]["spell_draw"]):
                            continue
                        # A SECOND RESOLUTION GRANTS NOTHING NEW (a copied Will of the Jeskai):
                        # a card that already has the grant this turn is not granted it twice.
                        if any(y is _y for _g0, y in granted_flashback):
                            continue
                        _g = dict(_y)
                        _g["engine"] = dict(_y["engine"], flashback={"cost": int(_y["cmc"]),
                                                                     "pips": _y["pips"]})
                        flashback_yard.append(_g)
                        granted_flashback.append((_g, _y))
                # Heartwarming Redemption's life, on the hand it just drew: one gain event.
                if card["draw"]["spell_gain_hand"] and hand:
                    event_gain_events += 1
                    event_gain_total += len(hand)
                return
            # AN ADDITIONAL COST IS PAID AT CAST, BEFORE THE DRAW (2026-11-04): Cathartic
            # Reunion discarded the two best of the three cards it had just drawn.
            if model_discard and card["draw"]["spell_discard_is_cost"]:
                discard_n(card["draw"]["spell_discard"])
            # LIVE LONG AND PROSPER (2026-11-27): "Draw cards equal to the number of cards in
            # your hand" -- counted at resolution, the spell itself already gone from it.
            _dh = card["draw"]["spell_draw_hand"]
            draw_n(card["draw"]["spell_draw"] + card["draw"]["etb_draw"]
                   + ((len(hand) + _dh) if _dh is not None else 0))
            if card["draw"]["spell_no_max_hand_one_turn"]:
                hand_limit_off_turn = turn
            if card["draw"]["spell_put_back"]:
                _put_back(card["draw"]["spell_put_back"])
            # THE COMMANDER COPIES IT FOR EACH OTHER CREATURE YOU CONTROL.
            # Zada, Hedron Grinder's whole deck: a {R} cantrip targeting
            # only her draws ONE card, and with six other bodies out it
            # draws SEVEN. `battlefield` includes the commander herself, so
            # the copy count is len(battlefield) - 1 and a lone commander
            # multiplies by nothing, which is correct.
            #
            # WHAT THIS DOES NOT MODEL, named rather than left implied:
            # the model has no removal, so once cast she stays, and the real
            # card is a 3-mana 3/3 that dies to everything. Every figure
            # this channel moves is therefore a CEILING on the games where
            # she survives, not a forecast. `model_combat` carries the pump
            # and evasion halves of the same copies; this arm is the draw.
            if (commander_copy and commander_turn is not None
                    and card["copy_fodder"]
                    and card["draw"]["spell_draw"]):
                others = max(len(battlefield) - 1, 0)
                if others:
                    draw_n(card["draw"]["spell_draw"] * others)
                    # Each copy is a magecraft event (cast OR copy) — fired
                    # here since 2026-10-11, as the storm and discover sites
                    # already did. Storm-Kiln Artist makes a Treasure per copy.
                    _magecraft(others)
            if card["draw"]["spell_draw_greatest_power"]:
                # Resolved against the board at cast; the anthem rides on
                # every body the way it does at the attack step.
                draw_n(max((p + team_anthem + lb_ for (p, *_), lb_
                            in zip(battlefield, _lord_bonuses())), default=0))
            if card["draw"]["spell_draw_greatest_mv"]:
                draw_n(max(battlefield_mv, default=0))
            if card["draw"]["life_gain_paid_draw"]:
                life_paid_draws += 1
            if model_discard and card["draw"]["spell_discard"] \
                    and not card["draw"]["spell_discard_is_cost"]:
                discard_n(card["draw"]["spell_discard"])
            # The Treasure half of a spell cast for its draw (Prismari Command's other mode).
            if model_treasures and card["combat"]["spell_treasure"]:
                treasures += ((card["combat"]["spell_treasure"] + treasure_bonus)
                              * treasure_multiplier)
            if (card["draw"]["recurring_draw"] or card["draw"]["arrival_draw"]
                    or card["draw"]["cast_draw"] or card["draw"]["recurring_each_player_draw"]
                    or card["draw"]["end_step_opp_two_draws"]):
                draw_engines.append(card["draw"])
            _register_wheel(card)
            _register_statics(card)

        def _resolve_discover(card):
            """THE DISCOVER LOOP'S RESOLUTION: one walk, plus one per Zada copy."""
            _resolutions = 1
            if (commander_copy and commander_turn is not None
                    and card["copy_fodder"] and len(battlefield) > 1):
                _copies = len(battlefield) - 1
                _resolutions += _copies
                _magecraft(_copies)
            for _ in range(_resolutions):
                _discover(card["discover_n"])

        def _resolve_storm(card, copies):
            """THE STORM LOOP'S RESOLUTION. `copies` is the spell count taken
            BEFORE the cast, which the caller must read before `_note_cast`."""
            nonlocal bodies_cum
            sc = card["spell_count"]
            total = 1 + copies
            if model_combat and sc["storm_damage"]:
                # Each copy is its own damage instance, so a +N replacement
                # (Torbran on a red Grapeshot) applies per copy.
                etb_by["other"] += (sc["storm_damage"]
                                    + bonus_for(card["damage_source"], damage_bonuses)) * total
            if sc["storm_token_bodies"]:
                each = sc["storm_token_power"] // max(sc["storm_token_bodies"], 1)
                for _ in range(sc["storm_token_bodies"] * total * token_multiplier):
                    # TEN FIELDS, like the one door above — this append
                    # bypasses `creature_entered` and would otherwise build a
                    # short entry that every `e[8]` read would raise on. The
                    # tenth, the attack gate, is None: a Goblin token attacks.
                    battlefield.append((each, turn, False, 1, True, (0, 0), 1,
                                        False, False, None, None, frozenset("R"), None))
                    creature_types.append("Creature — Goblin")
                    creature_flying.append(False)
                    bodies_cum += 1
            _magecraft(copies)                  # the cast itself fired already

        def _is_burn(c):
            """THE BURN LOOP'S PREDICATE: face damage and nothing another loop
            already casts it for (a draw, a wheel, a pump, storm, a ritual,
            Treasure, a tutor, a free cast) — so no card is cast twice and no
            card's other mode is traded away for its face mode."""
            d = c["draw"]
            return bool(c["face_damage"]["kind"] and not c["is_land"]
                        and not (d["spell_draw"] or d["wheel_draws"]
                                 or d["x_draw_multiplier"] or d["spell_draw_greatest_power"]
                                 or d["spell_draw_greatest_mv"])
                        and not _pump_castable(c)
                        and not c["spell_count"]["storm"]
                        and not c["combat"]["spell_treasure"]
                        and not c.get("ritual") and not c["tutor"]
                        and not c.get("discover_n") and not c.get("cascade"))

        #: A non-commander body worth doubling (AUTHORED, 2026-11-27): measured on ur-dragon, a lone
        #: doubling on anything smaller cost the turn more than it added (the mana casts a Dragon).
        BIG_BODY_DOUBLE_MIN = 6

        def _biggest_attacker_power():
            """THE BIGGEST POWER THAT CAN SWING THIS TURN, non-commander bodies only: untapped and
            not summoning sick (or hasty). 0 when none."""
            return max((e[0] + team_anthem for e in battlefield
                        if not e[7] and (e[1] < turn or e[2])), default=0)

        def _commander_swing_power():
            """The biggest commander that can attack this turn, as its hit reads it; 0 if none."""
            best = 0
            for _cp_, _ce_, _t0_ in ((commander_combat, commander_event, commander_turn),
                                     ((partner or {}).get("combat"), (partner or {}).get("event"),
                                      partner_turn)):
                if _cp_ and _cp_["is_creature"] and _t0_ is not None \
                        and (turn > _t0_ or _cp_["haste"]):
                    best = max(best, _cp_["power"] + team_anthem
                               + commander_counter_of.get(id(_ce_), 0))
            return best

        def _cmd_can_attack():
            """A commander creature on the battlefield that can attack this turn."""
            return any(_cp_ and _cp_["is_creature"] and _t0_ is not None
                       and (turn > _t0_ or _cp_["haste"])
                       for _cp_, _t0_ in ((commander_combat, commander_turn),
                                          ((partner or {}).get("combat"), partner_turn)))

        def _pump_castable(c):
            """THE PUMP LOOP'S PREDICATE (the board-and-flag gate is the
            caller's: `model_combat and battlefield`)."""
            # A LONE DOUBLING WAITS FOR A SWING (2026-11-27, Dragonclaw Strike): uncopied, its only
            # read effect is one creature's power, so it needs something that can attack this turn.
            # POLICY, AUTHORED, and an UPPER BOUND by the pilot's word ("you can apply it to any
            # dragon when it makes sense.. we want a guage on the upper bound"): it lands on the
            # biggest attacker, commander or not.
            _cb = c["combat"]
            if (_cb["spell_power_multiplier"] > 1 and not _cb["spell_pump_single"]
                    and not _cb["spell_pump_team"] and not _cb["spell_double_strike"]
                    and not (commander_copy and c["copy_fodder"])
                    and not (_cmd_can_attack() or _biggest_attacker_power() >= BIG_BODY_DOUBLE_MIN)):
                return False
            return (not c["is_land"]
                    and (c["combat"]["spell_pump_single"]
                         or c["combat"]["spell_pump_team"]
                         or c["combat"]["spell_pump_team_greatest"]
                         or c["combat"]["spell_counters"]
                         or c["combat"]["spell_double_strike"]
                         or c["combat"]["spell_power_multiplier"] > 1
                         or c["combat"]["spell_power_to_each_opponent"]
                         or c["combat"]["spell_extra_combat"]
                         # THE CASTING PREDICATE SHIPS IN THE SAME
                         # COMMIT AS THE CHANNEL, which is the rule
                         # the pump loop's comment states and the reason
                         # six cards were read perfectly and never
                         # played. A token-copy spell belongs in
                         # exactly this loop: it wants attackers
                         # already out and it wants to be cast
                         # before the swing, because the copies have
                         # haste and attack the turn they arrive.
                         or c["combat"]["spell_token_copy"]
                         # OVERWHELMING STAMPEDE (2026-11-07, Meren's declaration; any
                         # deck under `model_combat` since 2026-12-17)
                         or ((commander_recursion or model_combat)
                             and ((c.get("own_death") or {}).get(
                                 "team_pump_x") or {}).get("when") == "spell"))
                    # AN UNTAPPER IS HELD, NOT CAST ON CURVE. Cast in
                    # the precombat main it untaps creatures that are
                    # already untapped and does nothing — which is the
                    # same mistake a bad pilot makes with Seize the
                    # Day. `_try_untap` spends it BETWEEN combats,
                    # which is the only window where it buys an
                    # attack. A card that only untaps is therefore
                    # never cast in the main phase at all.
                    and not (c["combat"]["spell_untap"]
                             and not c["combat"]["spell_extra_combat"]))

        def _resolve_pump(card):
            """THE PUMP LOOP'S RESOLUTION, after the cast."""
            nonlocal bodies_cum, extra_combat_free, flat_pump, spell_each_opponent
            nonlocal treasures, turn_double_strike, turn_power_mult, turn_pump
            nonlocal single_double_on_commander
            # MAGECRAFT ON THE COPIES. `_magecraft` reads "cast OR copy", and
            # until 2026-10-11 only the storm and discover sites fired it for a
            # copy: a Zada-copied pump made N Treasures off its own text and
            # none off Storm-Kiln Artist. ONE event per copy, counted once per
            # spell — the Treasure, token-copy, counters and pump arms below
            # are the same N copies resolving, not N copies each. Counted on
            # the board as the spell is cast, which is when Zada triggers.
            if (commander_copy and commander_turn is not None
                    and card["copy_fodder"] and len(battlefield) > 1):
                _magecraft(len(battlefield) - 1)
            team = card["combat"]["spell_pump_team"]
            # OVERWHELMING STAMPEDE (2026-11-27): X is the greatest power among our creatures,
            # read as it resolves (the commander included). Trample has no blocker to beat here.
            if card["combat"]["spell_pump_team_greatest"]:
                _cmd_pw = (commander_combat["power"] if commander_combat
                           and commander_combat["is_creature"] and commander_turn is not None else 0)
                team += max([_cmd_pw] + [e[0] + team_anthem for e in battlefield])
            single = card["combat"]["spell_pump_single"]
            _tpx = (card.get("own_death") or {}).get("team_pump_x")
            # ONE READ OF ONE PUMP (2026-12-17): Overwhelming Stampede is read twice, as
            # `spell_pump_team_greatest` above and as an X team pump here; it pays once.
            if (commander_recursion or model_combat) and _tpx and _tpx["when"] == "spell" \
                    and not card["combat"]["spell_pump_team_greatest"]:
                turn_pump += _pump_x(_tpx["x"])
            # THE TREASURES THE SPELL MAKES, credited on exactly the same
            # multiplication as the pump. Reckless Ransacking is {1}{R} for
            # +3/+2 AND a Treasure; copied across eight creatures that is
            # eight Treasures, which is what pays for the follow-up. Gated on
            # `model_treasures` like every other token of its kind.
            if model_treasures and card["combat"]["spell_treasure"]:
                _tre = card["combat"]["spell_treasure"]
                _mult = 1
                if (commander_copy and commander_turn is not None
                        and card["copy_fodder"] and len(battlefield) > 1):
                    _mult = len(battlefield)      # the original plus one per other
                treasures += _tre * _mult
            # A TOKEN COPY OF A TARGET CREATURE — the highest-ceiling card
            # a Zada-style commander can be handed, and the reason this
            # channel exists. Uncopied it is one extra body for one turn;
            # copied, each copy targets a DIFFERENT creature, so a board of
            # N gets N token copies of ITSELF, every one with haste, and
            # every arrival payoff in the deck fires once per token.
            #
            # IT GOES THROUGH `creature_entered`, THE ONE DOOR, so Impact
            # Tremors, Terror of the Peaks and the arrival-draw engines all
            # fire without this site knowing they exist. That is the whole
            # value of the door: goblin-storm runs Impact Tremors, and eight
            # tokens entering is eight damage nobody had to wire up here.
            #
            # THE COPIES ARE TEMPORARY. Both real cards end with "sacrifice
            # it at the beginning of the next end step" or "exile this
            # token", so they are marked and removed after combat — see the
            # cleanup below `damage_by_turn`. Leaving them would double the
            # board permanently every cast, which is not the card.
            #
            # WHAT THIS DELIBERATELY DOES NOT CLAIM, so the figure is a
            # FLOOR rather than a forecast: the tokens die at end of turn,
            # and goblin-storm runs Boggart Shenanigans and Pashalik Mons,
            # which turn each of those deaths into damage. That is a real
            # second half of the line and it is NOT credited here — wiring
            # deaths through this site needs the death channel and its own
            # sweep. Stated, not silently omitted.
            # THE PILOT'S POLICY, CONSULTED. Stack 011 proved with CR
            # citations that Zada copies NOTHING with no other creature out,
            # and that no single card fixes it — the trigger resolves before
            # the spell that caused it (603.3/603.3b) — so a token-copy spell
            # into a thin board is two mana for one token. A deck may declare
            # a threshold to hold it; with no policy this is `0` and the
            # behaviour is exactly what it was before the module existed.
            _hold_copy = ((hold_until or {}).get("spell_token_copy") or {}
                          ).get("other_creatures", 0)
            if (card["combat"]["spell_token_copy"] and battlefield
                    and len(battlefield) - 1 >= _hold_copy):
                _n_tok = card["combat"]["spell_token_copy"]
                # Copied: one token per creature in play (the original
                # targets the commander, each copy a different other
                # creature). Uncopied: one token, of the biggest body.
                if (commander_copy and commander_turn is not None
                        and card["copy_fodder"] and len(battlefield) > 1):
                    _sources = list(range(len(battlefield)))
                else:
                    _sources = [max(range(len(battlefield)),
                                    key=lambda i: battlefield[i][0])]
                # SNAPSHOT FIRST. `creature_entered` appends, and copying a
                # token that this same spell just made would compound a
                # board doubling into a loop — the bug the Miirym brake in
                # this file exists to stop.
                _snap = [(battlefield[i], creature_types[i],
                          creature_flying[i]) for i in _sources]
                for _ in range(_n_tok):
                    for _e, _ty, _fl in _snap:
                        creature_entered(
                            _e[0], turn, True, _e[3],
                            toughness=_e[6], is_token=True,
                            type_line=_ty,
                            infect=_e[5][0], toxic=_e[5][1], flying=_fl,
                            temporary=True)
                        bodies_cum += 1
            # PERMANENT +1/+1 COUNTERS, applied to the board itself rather
            # than to `turn_pump`, because they do not expire. Copied by a
            # Zada-style ability every creature gets its own counter — which
            # is why the smaller permanent number beats the bigger temporary
            # one over ten turns.
            if card["combat"]["spell_counters"]:
                _n = apply_counter_mod(card["combat"]["spell_counters"],
                                       counter_plus, counter_times)
                if (commander_copy and commander_turn is not None
                        and card["copy_fodder"] and len(battlefield) > 1):
                    for _i, _c in enumerate(battlefield):
                        battlefield[_i] = (_c[0] + _n,) + _c[1:]
                elif battlefield:
                    battlefield[0] = (battlefield[0][0] + _n,) + battlefield[0][1:]
            # THE FOUR THAT ACTUALLY KILL. Each is ONE TURN and each is
            # multiplied by the copy ability — which for double strike and
            # power doubling means the whole BOARD, not one creature.
            _cbt = card["combat"]
            _copied = (commander_copy and commander_turn is not None
                       and card["copy_fodder"] and len(battlefield) > 1)
            if _cbt["spell_double_strike"] and (_copied or battlefield):
                # Board-wide only when copied; on one creature it is already
                # inside that creature's own `mult`, which this model applies
                # per-attacker — so the uncopied case is deliberately not
                # credited rather than credited to everybody.
                if _copied:
                    turn_double_strike = True
            if _cbt["spell_power_multiplier"] > 1 and _copied:
                turn_power_mult = max(turn_power_mult,
                                      _cbt["spell_power_multiplier"])
            elif _cbt["spell_power_multiplier"] > 1 and battlefield:
                # UNCOPIED IT DOUBLES ONE CREATURE (2026-11-27). POLICY, AUTHORED, an upper bound
                # by the pilot's word: the BIGGEST creature that can attack this turn -- the
                # commander when it is the biggest, else that body. Its fight half is removal of
                # one blocker, not read: a floor.
                _cmd_p, _body_p = _commander_swing_power(), _biggest_attacker_power()
                if _cmd_p > 0 and _cmd_p >= _body_p and not single_double_on_commander:
                    single_double_on_commander = True
                elif _body_p > 0:
                    flat_pump += _body_p
            if _cbt["spell_power_to_each_opponent"]:
                # Every creature deals its own power to each opponent. This
                # model tracks ONE seat, so one seat's worth is the sum of the
                # board's power — once if uncopied, once per creature if not.
                _lbs = _lord_bonuses()
                _base = sum(_c[0] + team_anthem + lb_ for _c, lb_ in zip(battlefield, _lbs))
                spell_each_opponent += _base if _copied else (
                    battlefield[0][0] + team_anthem + _lbs[0] if battlefield else 0)
            # THE UNTAP, and copied it is an UNTAP-ALL — which is the whole
            # reason an additional combat phase is worth casting. Seize the
            # Day queues the phases; this spends them.
            if _cbt["spell_untap"]:
                if _copied:
                    for _i in range(len(battlefield)):
                        _e = battlefield[_i]
                        if _e[7]:
                            battlefield[_i] = _e[:7] + (False,) + _e[8:]
                elif battlefield and battlefield[0][7]:
                    battlefield[0] = battlefield[0][:7] + (False,) + battlefield[0][8:]
            if _cbt["spell_extra_combat"]:
                # NOT MULTIPLIED BY THE COPY COUNT, and the first version was.
                # This model has NO TAPPED STATE: attackers are chosen by
                # `haste or arrived < turn`, so every combat phase swings the
                # FULL board. Seize the Day untaps ONE creature per copy, so
                # eight copies are eight extra combats of one attacker each —
                # crediting eight full-board swings read 74.01 damage @10
                # against a baseline of 21.36, a 3.5x that is the model's
                # missing untap rule and not the card. One extra combat is the
                # same generous-but-bounded convention `extra_combat_free`
                # already uses for Aggravated Assault.
                extra_combat_free += _cbt["spell_extra_combat"]
            if team:
                turn_pump += team
            elif single:
                # COPIED, IT IS A TEAM PUMP FOR THE TURN. Zada targets only
                # herself, the copies target every other creature, so every
                # body gets +N — which is how a go-wide cantrip deck kills.
                # Uncopied it pumps exactly one creature, and that is a flat
                # addition to the swing rather than a board-wide bonus.
                if (commander_copy and commander_turn is not None
                        and card["copy_fodder"] and len(battlefield) > 1):
                    turn_pump += single
                else:
                    flat_pump += single

        def _resolve_body(card):
            _led_open(card)
            try:
                return _resolve_body_in(card)
            finally:
                _led_close()

        def _resolve_body_in(card):
            """THE BODIES LOOP'S RESOLUTION, after the cast: every registration
            a cast permanent makes. The free cast enters through here rather than
            `_free_creature_enters`, because a CAST fires what a put-onto does
            not (eminence, cast-token engines) and registers the spell-count
            engines — Storm-Kiln Artist discovered is a Storm-Kiln Artist."""
            nonlocal attack_enabler_out, bodies_cum, creatures_entered_this_turn
            nonlocal enchantments_entered, etb_drained, etb_gained, extra_combat_free
            nonlocal free_sac_outlet, lifelink_power, mass_animate_threshold, team_anthem, sac_mana_per
            nonlocal token_multiplier, treasure_bonus, first_right_card_turn, death_trigger_mult
            nonlocal life_loss_mult
            nonlocal treasure_multiplier, treasures
            # A CREATURE THAT ENTERS AS A COPY (Clever Impersonator, 2026-11-27) copies the best
            # permanent it can see, as Mirrormade does from the engine loop. It still registers as
            # its own printed 0/0 below: the copy's body and its entry triggers are not read, a
            # floor named in the channel table.
            if card["engine"]["copy_entry"]:
                _ct = _copy_target(card["engine"]["copy_entry_any"])
                if _ct is not None:
                    _enter_as_copy(_ct)
            # ETALI, PRIMAL CONQUEROR (2026-11-29): our library's free cast on entry.
            if card["engine"]["etb_exile_cast_each"]:
                _exile_cast_ours()
            # A PERMANENT'S DISCOVER ON ENTRY (2026-12-08): Carnosaur's, Pantlaza's.
            _entry_discovers(card, cast=True)
            # TIAMAT (2026-11-28): cast, it fetches up to N Dragons with different names to hand,
            # each the tutor policy's pick (the missing colour for Call first).
            for _k in range(card["engine"]["etb_tutor_dragons"]):
                _got = _tutor_fetch((("Dragon",),))
                if _got is None or _got["name"] == card["name"]:
                    break
                deck.remove(_got)
                hand.append(_got)
            # AN INSTANT OR SORCERY THAT MAKES TOKENS reaches this loop because
            # its tokens count as bodies — and until 2026-10-11 its own spell
            # text went unresolved here: Big Score made no Treasure and drew no
            # cards, and its discard paid nobody. The spell half resolves first.
            _tl0 = card.get("type_line") or ""
            if "Instant" in _tl0 or "Sorcery" in _tl0:
                _cost_first = model_discard and card["draw"]["spell_discard_is_cost"]
                if _cost_first:
                    discard_n(card["draw"]["spell_discard"])
                if model_draw and card["draw"]["spell_draw"]:
                    draw_n(card["draw"]["spell_draw"])
                    if card["draw"]["spell_put_back"]:
                        _put_back(card["draw"]["spell_put_back"])
                if model_discard and card["draw"]["spell_discard"] and not _cost_first:
                    discard_n(card["draw"]["spell_discard"])
                if model_treasures and card["combat"]["spell_treasure"]:
                    treasures += card["combat"]["spell_treasure"]
            # A BODY THAT ALSO DRAWS is the shape the pilot's Edgar refactor
            # is built on: "a vampire that draws is better than a sorcery
            # that draws — same effect, plus a body, plus an eminence
            # trigger".
            #
            # THE ENGINE IS REGISTERED AFTER ITS OWN ARRIVAL, and the first
            # cut of this registered it before. Welcoming Vampire is a 2/3
            # that draws "whenever one or more OTHER creatures you control
            # with power 2 or less enter" — its own power is 2, so it passed
            # its own gate and drew a card it does not draw. Deferred, and
            # appended below once `creature_entered` has fired.
            #
            # It is deferred for EVERY card and not only the ones worded
            # "other", which understates Tocasia's Welcome and its two
            # relatives by one draw apiece on the turn they land. That is
            # the direction every other choice in this file takes.
            pending_draw_engine = None
            if model_draw:
                draw_n(card["draw"]["etb_draw"])
                _hand_redraw(card)
                if card["draw"]["etb_draw_per_type"]:
                    # "for each OTHER Dinosaur": counted on the board it joins. TOKENS COUNT
                    # (2026-11-24): the larger of the cast permanents and every creature, as
                    # Malakir's count does; Champion of Dusk ("X is the number of Vampires you
                    # control") counts itself too.
                    _ty = card["draw"]["etb_draw_per_type"]
                    draw_n(max(sum(1 for tl_ in battlefield_types if _ty in tl_),
                               sum(1 for tl_ in creature_types if _ty in (tl_ or "")))
                           + (1 if card["draw"]["etb_draw_per_type_self"]
                              and _ty in (card.get("type_line") or "") else 0))
                if (card["draw"]["recurring_draw"]
                        or card["draw"]["arrival_draw"]
                        or card["draw"]["cast_draw"]
                        or card["draw"]["recurring_each_player_draw"]
                        or card["draw"]["end_step_opp_two_draws"]):
                    pending_draw_engine = card["draw"]
            # Dragonlord's Servant and Dragonspeaker Shaman are bodies that
            # also reduce; from here on they pay for every Dragon behind them.
            if card["reduces"]:
                reductions.append(card["reduces"])
            if card["reduces_pips"]:
                pip_reductions.append(card["reduces_pips"])
            if card["engine"]["end_step_life_token"] or card["engine"]["end_step_token_copy"]:
                ocelot_engines.append(card["engine"])
            combat = card["combat"]
            # THE DOOR OPENS FOR EITHER MODEL, and it used to open only for
            # combat. `creature_entered` is where the arrival-draw channel
            # lives (Welcoming Vampire, Caretaker's Talent, Tocasia's
            # Welcome), and every call to it sat inside `if model_combat:` —
            # so a deck opting into `model_draw` ALONE lost three quarters
            # of its arrival draws and reported the smaller number without
            # saying anything. Measured on edgar-vampires: 1.264 extra cards
            # by turn ten with both flags, 0.323 with draw alone.
            #
            # A deck with `model_combat` on is byte-identical either way —
            # the disjunction is already true — and a deck with neither flag
            # never reaches here at all.
            arrivals_matter = model_combat or model_draw
            if not card["is_land"]:
                battlefield_pips.append(card["pips"])
                battlefield_types.append(card.get("type_line") or "")
                battlefield_mv.append(card["cmc"])
                battlefield_rooms.append(dict(card["room"], open=False)
                                         if card["room"] else None)
                if "Enchantment" in (card.get("type_line") or ""):
                    enchantments_entered += 1
                # CAST-TRIGGERED BODIES, same door and the same rule: engines
                # already in play only. `gate_kind` decides what is matched —
                # a CARD TYPE against the type line (Sigil: any enchantment) or
                # a creature SUBTYPE against the card's subtypes (eminence:
                # Vampire). Matching a card type against subtypes is what made
                # this channel invisible.
                if arrivals_matter:
                    _tl2 = card.get("type_line") or ""
                    for _eng in cast_token_engines:
                        if (_eng["subtype"] in _tl2 if _eng["gate_kind"] == "type"
                                else _eng["subtype"] in card["subtypes"]):
                            _n = _eng["bodies"] * token_multiplier
                            for _ in range(_n):
                                creature_entered(_eng["power"], turn, False, 1,
                                                 is_token=True)
                            bodies_cum += _n
                if card["cast_token"]:
                    cast_token_engines.append(card["cast_token"])
                # CAST-TRIGGERED DRAW fires here because in this model a
                # permanent spell is CAST and ENTERS in the same step, so
                # this door is every cast of one. Engines already in play
                # only — a card does not trigger itself, and the registration
                # below happens after this loop for exactly that reason.
                if model_draw:
                    _tl = card.get("type_line") or ""
                    for _eng in draw_engines:
                        # gate first: a mana-value gate has no type gate
                        if (_eng["cast_draw_gate"] and not _eng["cast_draw_cost"]
                                and _eng["cast_draw"] and _eng["cast_draw_gate"] in _tl):
                            draw_n(_eng["cast_draw"])
                _cast_triggers(card["cmc"], card.get("type_line") or "",
                               combat["power"] if combat["is_creature"] else 0,
                               combat["is_creature"])
                if any(card["drain"][k] for k in
                       ("payoff_equal", "payoff_fixed", "gain_recurring",
                        "gain_per_enchantment", "gain_per_creature",
                        "drain_recurring", "drain_per_enchantment",
                        "gain_team_counters", "gain_self_counter")):
                    drain_permanents.append(card["drain"])
                    if card["drain"]["attack_pump_own_counters"] and model_combat:
                        own_counter_pumps.append((card["name"], card["drain"]))
                if model_discard and has_event_payoff(card.get("event")):
                    _payoff_arrives(card["event"])
                    first_right_card_turn = first_right_card_turn or turn
                if card["drain"]["lifelink"] and combat["is_creature"]:
                    lifelink_power += combat["power"]
                if card["drain"]["grants_lifelink_to"]:
                    lifelink_granted_types.add(
                        card["drain"]["grants_lifelink_to"])
                    latch_src["lifelink_types"].append(card["drain"]["grants_lifelink_to"])
            if model_combat and combat["enchantment_token_bodies"]:
                enchantment_token_engines.append(combat)
            if model_combat:
                # REGISTERED BEFORE IT ENTERS, and that is correct for the
                # printed wording: Scourge of Valkas says "whenever THIS
                # CREATURE or another Dragon you control enters", so it does
                # see itself. Terror of the Peaks says "another", and its
                # own entry deals nothing because the damage is the
                # ENTERING creature's power and it is not another creature.
                if is_etb_engine(combat):
                    etb_engines.append(combat)
            if arrivals_matter and combat["is_creature"]:
                # A GOD RESOLVES AS AN ENCHANTMENT. It is held here and
                # joins the battlefield on the turn its devotion is met,
                # which may be this turn (its own pips count) or never.
                if card["devotion_gate"]:
                    pending_gods.append((card, combat))
                else:
                    creature_entered(
                        combat["power"], turn, combat["haste"],
                        2 if combat["double_strike"] else 1,
                        is_legendary="Legendary" in (card.get("type_line") or ""),
                        type_line=card.get("type_line") or "",
                        infect=combat["infect"], toxic=combat["toxic"],
                        flying=combat["flying"],
                        attack_gate=combat.get("attack_gate"),
                        lord=combat.get("static_lord"),
                        colors=card["damage_source"]["colors"],
                        mv=card["cmc"], toughness=combat["toughness"],
                        info=dict(_entry_info(card["name"], combat), card=card))
                    creatures_entered_this_turn += 1
            # EMINENCE MINTS ITS TOKEN ON THE CAST, from the command zone,
            # whether or not the commander has ever been cast. "Another"
            # is why the commander's own arrival does not trigger it — it
            # is not in this loop.
            if (arrivals_matter and commander_cast_token
                    and commander_cast_token["subtype"] in card["subtypes"]):
                minted = commander_cast_token["bodies"] * token_multiplier
                for _ in range(minted):
                    # TYPED (2026-11-24): Edgar's are Vampires, which Bloodwitch, Sanctum
                    # Seeker and his own attack counters count.
                    creature_entered(commander_cast_token["power"], turn,
                                     False, 1, is_token=True,
                                     type_line=("Token Creature — " + commander_cast_token["token_type"]
                                                if commander_cast_token.get("token_type") else ""))
                bodies_cum += minted
            # Creature tokens arrive with summoning sickness too, and they
            # arrive on the turn their maker resolved.
            if arrivals_matter and combat["token_bodies"] and not card["first_main_modes"] \
                    and not _maker_reads_its_tokens(card):
                each = combat["token_power"] // max(combat["token_bodies"], 1)
                for _ in range(combat["token_bodies"] * token_multiplier):
                    creature_entered(each, turn, False, 1, is_token=True,
                                     type_line=_token_type_line(combat),
                                     info=_token_info(card))
            if model_combat:
                _register_damage_scale(combat)
                if combat["extra_combat_free"]:
                    extra_combat_free += 1
                if combat["extra_combat_cost"] is not None:
                    extra_combat_costs.append(combat["extra_combat_cost"])
                if any((combat["attack_mana"], combat["attack_treasure"],
                        combat["attack_draw"], combat["attack_discover"],
                        combat["damage_scales_with_treasure"],
                        combat["attack_damage"], combat["attack_token_bodies"], combat["mobilize"],
                        combat["attack_ping_per_attacker"],
                        combat["attack_drain_typed"], combat["attack_counters_typed"],
                        combat.get("attack_discard_counter"),
                        combat.get("attack_copies_per_discard"))):
                    combat_engines.append(combat)
                # AN EQUIPMENT CREATURE (Lizard Blades, reconfigure) is Equipment too
                # (2026-11-06). Its body stays on the battlefield after it attaches -- a
                # small over-credit, named here.
                if combat["equip_cost"] is not None and (combat["equip_power"]
                                                         or combat["equip_double_strike"]):
                    equipment_out.append(combat)
            if pending_draw_engine is not None:
                draw_engines.append(pending_draw_engine)
            _register_wheel(card)
            _register_statics(card)
            if card["token_doubler"]:
                token_multiplier *= 2
            if card["death_trigger_doubler"]:
                death_trigger_mult += 1
            if card["life_loss_doubler"]:
                life_loss_mult *= 2
            if model_sacrifice:
                if is_death_engine(card["death"]):
                    death_engines.append(card["death"])
                if card["sac_outlet"] == "free":
                    free_sac_outlet = True
                    sac_mana_per = max(sac_mana_per, card["sac_mana"])
                    latch_src["free_sac"] += 1
                    latch_src["sac_mana"].append(card["sac_mana"])
                    if card["sac_consolidate"]:
                        consolidators.append(card["name"])
            own_deaths["route"] = "cast"
            _register_own_death(card, enters=True)
            own_deaths["route"] = "free"
            if model_deaths:
                # EVERY DEATH PAYOFF BELONGS HERE (2026-10-19): drain, damage,
                # draw and Treasure all fire on the measured death rate now,
                # not drain and damage alone, through `_deaths_after_combat`.
                if is_death_engine(card["death"]):
                    death_drains.append(card["death"])
                if card["death"]["gain_on_opponent_death"]:
                    opponent_death_gains.append(card["death"])
                if card["death"]["opp_death_token"]:
                    opponent_death_replacers.append(card["death"]["opp_death_token"])
            if card["attack_enabler"]:
                attack_enabler_out = True
                latch_src["attack_enabler"] += 1
            if card["combat"]["mass_animate_threshold"]:
                # THE EASIEST THRESHOLD WINS, not the last one drawn. Two
                # cards in the corpus mass-animate and they do it
                # independently: Opalescence at 1 (unconditional) and
                # Starfield of Nyx at 5. Either one being satisfied stands
                # the board up, so holding both must not be WORSE than
                # holding the unconditional one alone — which is exactly
                # what a plain assignment did, silently, whenever Starfield
                # happened to resolve second.
                _mat = card["combat"]["mass_animate_threshold"]
                latch_src["mass_animate"].append(_mat)
                mass_animate_threshold = (
                    _mat if not mass_animate_threshold
                    else min(mass_animate_threshold, _mat))
            if model_drain:
                d_ = card["drain"]
                # PAYS ONCE, ON ENTRY — scaled by its own named type if it
                # names one, counted on the board it is joining.
                if d_["drain_etb"] or d_["gain_etb"]:
                    x_ = 1
                    if d_.get("devotion"):
                        # GRAY MERCHANT (2026-12-14): its devotion, itself included (its pips are on
                        # the battlefield list by now).
                        x_ = max(1, devotion_of(battlefield_pips, d_["devotion"]))
                    if d_["scales_with"]:
                        # TOKENS COUNT (2026-11-11): Malakir Bloodwitch counts every Vampire,
                        # Edgar's eminence tokens included, and `battlefield_types` holds the
                        # cast permanents only; `creature_types` holds every creature. The
                        # larger of the two, so neither list is counted twice.
                        x_ = max(1, sum(1 for tl_ in battlefield_types
                                        if d_["scales_with"] in tl_),
                                 sum(1 for tl_ in creature_types
                                     if d_["scales_with"] in (tl_ or "")))
                    etb_drained += d_["drain_etb"] * x_
                    etb_gained += d_["gain_etb"] * x_
                # And every permanent of a named type that lands afterwards
                # pays the ones already out.
                for prof_ in per_type_watchers:
                    if prof_["per_type"] in (card.get("type_line") or ""):
                        etb_drained += prof_["drain_per_type"]
                        etb_gained += prof_["gain_per_type"]
                if d_["per_type"]:
                    per_type_watchers.append(d_)
            # THE SPELL-COUNT ENGINES, registered where every other engine is.
            # A card read perfectly and never registered is this file's
            # documented failure; both registries are populated here.
            sc_ = card["spell_count"]
            if sc_["per_cast_damage"] or sc_["per_cast_damage_mv"]:
                per_cast_engines.append(sc_)
            # THOR'S ENTRY (2026-11-25): an instant or sorcery from the yard to play until the end
            # of next turn. AUTHORED pick: a wheel first, then the highest mana value. It waits in
            # hand like an impulse card and leaves after next turn if unplayed.
            if sc_["etb_yard_spell"] and yard_spell_cards:
                _best = max(yard_spell_cards,
                            key=lambda c: (bool(c["draw"]["wheel_draws"]), c["cmc"]))
                yard_spell_cards.remove(_best)
                if _best in flashback_yard:
                    flashback_yard.remove(_best)
                _bc = dict(_best)
                hand.append(_bc)
                impulse_cards.append((_bc, turn + 1))
            if sc_["etb_free_yard_cast"]:
                _free_yard_cast(sc_["etb_free_yard_cast"])
            if sc_["magecraft_treasure"] or sc_.get("magecraft_draw"):
                magecraft_engines.append(sc_)
            cb_ = card["combat"]
            if model_combat and cb_["team_haste"]:
                haste_grants.append(cb_["team_haste"])
            if cb_["team_counters_etb"]:
                n_ = cb_["team_counters_etb"]
                if n_ < 0:            # X = the count of its own named type
                    ty_ = cb_["team_counters_scale_type"] or ""
                    n_ = sum(1 for tl_ in battlefield_types if ty_ and ty_ in tl_)
                team_anthem += apply_counter_mod(n_, counter_plus, counter_times)
            if cb_["team_counters_scale_type"]:
                team_anthem_on_type.append(
                    (cb_["team_counters_scale_type"], cb_["team_counters_per_type"]))
            for ty_, per_ in team_anthem_on_type:
                if ty_ in (card.get("type_line") or "") and cb_ is not card["combat"]:
                    team_anthem += apply_counter_mod(per_, counter_plus, counter_times)
            # Casting it turns its Treasure engine on for later turns, and
            # an ETB or cast trigger pays out immediately.
            if not model_treasures:
                pass
            elif card["treasure_bonus"]:
                treasure_bonus += 1
            if model_treasures and card["treasure_doubler"]:
                # Two doublers is x4, not x3 — each replaces the other's
                # output, which is why this compounds rather than sums.
                treasure_multiplier *= 2
            if not model_treasures:
                pass
            elif card["treasure_trigger"] in ("upkeep", "landfall", "opponent_draw_tax",
                                              "opponent_second_draw"):
                _treasure_engine_arrives(card["treasure_n"], card["treasure_trigger"])
            elif card["treasure_trigger"] in ("etb", "cast"):
                treasures += ((card["treasure_n"] + treasure_bonus)
                              * treasure_multiplier)

        # ── THE FREE CAST (2026-10-11) ──────────────────────────────────────
        # "Cast it without paying its mana cost" — Discover's hit (CR 701.57a)
        # and Cascade's (702.85a). The hit is ROUTED BY ITS PROFILE through the
        # resolution a paid cast of it would get, after `_note_cast`, so storm,
        # magecraft, per-cast damage and cascade all see it as the cast it is:
        #
        #   ritual    its yield joins the pool (free, so the whole yield is net)
        #   draw      `_resolve_draw` — an instant or sorcery that draws, under
        #             model_draw, wheels excluded; Zada's copies draw too
        #   discover  `_resolve_discover` — and the chain is why the guard exists
        #   storm     `_resolve_storm`, with the count read before the cast
        #   pump      `_resolve_pump`, under model_combat with a board; a token
        #             copy rides this route, an untap-only card does not
        #   body      `_resolve_body` — every registration a cast permanent
        #             makes, which `_free_creature_enters` (a put-onto, not a
        #             cast) does not: eminence, cast-token engines, Storm-Kiln
        #             Artist's own magecraft
        #
        # ANYTHING ELSE IS NOT CAST: a rock, a reducer, an engine permanent, an
        # interaction spell, a wheel — the model has a loop for some of them
        # but not a free door, and the safe direction is not to invent one.
        # Discover then puts the hit into HAND (its other option); Cascade puts
        # it on the bottom with the rest, which is what the rule does with a
        # hit you decline. Both are floors, and named as such in simulation.md.
        #
        # THE DEPTH GUARD. A free-cast discover spell discovers again, a Zada
        # copy of it does too, and a cascade hit with cascade cascades. Cascade
        # terminates on its own (mana value strictly falls); a discover chain
        # need not, so `FREE_CAST_DEPTH_LIMIT` stops it deterministically — the
        # hit it refuses takes the not-cast path above — and both the depth
        # reached and the refusals are reported.
        def _free_cast_route(card):
            """Which resolution a free cast of `card` would take, or None."""
            nonlocal free_cast_depth_hits
            tl = card.get("type_line") or ""
            is_spell = "Instant" in tl or "Sorcery" in tl
            route = None
            if is_spell and card.get("ritual") and _ritual_yield(card["ritual"]) > 0:
                route = "ritual"
            elif (model_draw and is_spell and card["bodies"] == 0
                  and card["produces"] == 0 and not card["tutor"]
                  and card["draw"]["spell_draw"] and not card["draw"]["wheel_draws"]
                  and not (model_discard and card["draw"]["spell_discard_is_cost"]
                           and len(hand) < card["draw"]["spell_discard"])):
                route = "draw"
            elif card["discover_n"]:
                route = "discover"
            elif (card["spell_count"]["storm"]
                  and (card["spell_count"]["storm_damage"]
                       or card["spell_count"]["storm_token_bodies"])):
                route = "storm"
            elif model_combat and battlefield and _pump_castable(card):
                route = "pump"
            elif card["bodies"] > 0:
                route = "body"
            if route is not None and free_cast_depth >= FREE_CAST_DEPTH_LIMIT:
                free_cast_depth_hits += 1
                return None
            return route

        def _free_cast(card, route):
            _led_open(card)
            try:
                return _free_cast_in(card, route)
            finally:
                _led_close()

        def _free_cast_in(card, route):
            """Cast `card` without paying, through `route`. The card is put in
            hand first so `_note_cast` — the ONE place a card leaves hand on a
            cast — removes it, counts it and fires what a cast fires."""
            nonlocal free_casts, free_cast_depth, free_cast_depth_max
            nonlocal bodies_cum, pool
            free_casts += 1
            free_cast_depth += 1
            free_cast_depth_max = max(free_cast_depth_max, free_cast_depth)
            seen.add(card["name"])
            if route == "body":
                bodies_cum += card["creature_bodies"] if model_combat else card["bodies"]
            hand.append(card)
            copies = spells_cast_this_turn      # storm's count, BEFORE the cast
            _note_cast(card)
            if route == "ritual":
                _y = _ritual_yield(card["ritual"])
                pool += _y
                if card["ritual"]["colors"]:
                    _add = [frozenset(card["ritual"]["colors"])] * _y
                    sources.extend(_add)
                    ritual_sources.extend(_add)
                if card["ritual"]["impulse"] and commander_turn is not None:
                    draw_n(card["ritual"]["impulse"])
            elif route == "draw":
                _resolve_draw(card)
            elif route == "discover":
                _resolve_discover(card)
            elif route == "storm":
                _resolve_storm(card, copies)
            elif route == "pump":
                _resolve_pump(card)
            else:
                _resolve_body(card)
            free_cast_depth -= 1

        def _cascade(mv):
            """CASCADE (CR 702.85a): exile from the top until a nonland card
            with mana value STRICTLY LESS than `mv`; cast it free if this model
            can resolve it; every exiled card not cast goes to the bottom in a
            random order. The shuffle is the only rng use, and only a card
            with cascade gets here."""
            nonlocal cascades, gained_free
            cascades += 1
            skipped = []
            hit = None
            while deck:
                c = deck.pop(0)
                if not c["is_land"] and c["cmc"] < mv:
                    hit = c
                    break
                skipped.append(c)
            route = _free_cast_route(hit) if hit is not None else None
            if hit is not None and route is None:
                skipped.append(hit)
            if route is not None:
                gained_free += 1
            rng.shuffle(skipped)
            deck.extend(skipped)
            if route is not None:
                _free_cast(hit, route)

        def _exile_cast_ours():
            """ETALI'S OUR-LIBRARY HALF (`etb_exile_cast_each`): exile from the top until a nonland
            card and cast it free when the dispatcher can resolve it. Nothing goes back: the lands
            passed and an unresolvable hit stay exiled, as the card says."""
            nonlocal gained_free
            hit = None
            while deck:
                c = deck.pop(0)
                if not c["is_land"]:
                    hit = c
                    break
            if hit is None:
                return
            seen.add(hit["name"])
            route = _free_cast_route(hit)
            if route is not None:
                gained_free += 1
                _free_cast(hit, route)

        # ── RITUALS (2026-10-05) ────────────────────────────────────────────
        # A ritual is cast only when it is the difference: its NET mana (what it
        # adds minus what it costs) must make a card in hand — or the commander —
        # castable this turn when it otherwise is not. It goes through `spend`
        # and `_note_cast`, so its colour is checked and storm counts it; its mana
        # joins the pool and its colours the turn's sources, and those sources
        # leave again at the end of the turn (`ritual_sources`). The two rituals
        # that read the OPPONENTS rest on authored rates (config.py).
        def _ritual_yield(r):
            k = r["kind"]
            if k == "fixed":
                return r["n"]
            if k == "creatures":
                return len(battlefield)
            if k == "typed":
                return sum(1 for tl_ in creature_types if r["type"] in (tl_ or ""))
            if k == "hand":
                return max(len(hand) - 1, 0)
            if k == "opp_hand":
                return 7 if opponent_draws_this_turn >= 7 else OPPONENT_HAND
            if k == "opp_tapped_lands":
                return int(round(GEYSER_TAPPED_SHARE * min(turn, GOLDFISH_MAX_TURN)
                                 * GOLDFISH_OPPONENTS))
            return 0
        while True:
            _rits = [c for c in hand if c.get("ritual")]
            if not _rits:
                break
            _best = max(_rits, key=lambda c: _ritual_yield(c["ritual"]) - c["cmc"])
            _y = _ritual_yield(_best["ritual"])
            _net = _y - _best["cmc"]
            if _net <= 0:
                break
            _avail = pool + treasures
            # WHAT THE RITUAL WOULD BUY, AND ONLY WHAT THE TURN WILL CAST
            # (2026-10-26). The bridge read a want as a mana TOTAL, so a ritual
            # was spent on two kinds of card the turn then refused:
            #   a wheel the policy holds (`hold_until.wheel`) — the same gate as
            #   the spell site, so a Windfall it will not fire is not a want;
            #   a card whose COLOURS the turn cannot pay — `spend` checks pips
            #   against the sources in play, so the bridge asks the same
            #   question, with the ritual's own colours counted as sources.
            _nonlands = sum(1 for c in hand if not c["is_land"])
            _wants = [(reduced_cost(c, reductions, chosen_type), c["pips"]) for c in hand
                      if not c["is_land"] and not c.get("ritual")
                      and not (c["draw"]["wheel_draws"]
                               and not _wheel_castable(_nonlands - 1))]
            if commander_turn is None:
                _wants.append((reduced_cost(commander_card, reductions, chosen_type)
                               + commander_tax, commander_pips))
            _rit_src = ([frozenset(_best["ritual"]["colors"])] * _y
                        if _best["ritual"]["colors"] else [])
            if not any(_avail < w_ <= _avail + _net
                       and (not model_colors or not p_
                            or can_pay(p_, sources + _rit_src, treasures))
                       for w_, p_ in _wants):
                break
            if not spend(_best["cmc"], _best["pips"]):
                break
            pool += _y
            if _best["ritual"]["colors"]:
                _add = [frozenset(_best["ritual"]["colors"])] * _y
                sources.extend(_add)
                ritual_sources.extend(_add)
            _note_cast(_best)
            if _best["ritual"]["impulse"] and commander_turn is not None:
                draw_n(_best["ritual"]["impulse"])

        # A REDUCER ON THE BATTLEFIELD DOES CUT THE COMMANDER'S COST. Eminence
        # says "OTHER Dragon spells", so it never pays for itself — but
        # Dragonlord's Servant takes {1} off The Ur-Dragon like any other Dragon
        # spell, and a nine-drop commander is exactly where that matters.
        # DESCENDANTS' PATH (2026-12-15), the upkeep trigger, settled at the top of the main
        # phase once a turn: for each Path here since before this turn, the top card is revealed;
        # a creature sharing a creature type with one of ours is cast free, anything else goes to
        # the bottom (the card says so either way).
        if upkeep_reveal_casters and upkeep_reveal_turn[0] != turn:
            upkeep_reveal_turn[0] = turn
            for _arr in list(upkeep_reveal_casters):
                if _arr >= turn or not deck:
                    continue
                _top = deck.pop(0)
                _ours = set()
                for _tl in battlefield_types:
                    for _face in (_tl or "").split("//"):
                        if "Creature" in _face and "—" in _face:
                            _ours |= set(_face.split("—", 1)[1].split())
                _route = (_free_cast_route(_top)
                          if "Creature" in (_top.get("type_line") or "")
                          and set(_top.get("subtypes") or ()) & _ours else None)
                if _route is not None:
                    gained_free += 1
                    _free_cast(_top, _route)
                else:
                    deck.append(_top)
        if commander_turn is None and spend(
                reduced_cost(commander_card, reductions, chosen_type) + commander_tax,
                commander_pips, creature_wilds=_creature_wilds(commander_card)):
            commander_turn = turn
            if commander_first_turn is None:
                commander_first_turn = turn
            elif stress_removed_turn is not None and stress_recast_turn is None:
                stress_recast_turn = turn
            # The commander is a nonland permanent and its own pips count
            # toward devotion — Zur is {1}{W}{U}{B}, one each of three colours.
            # MONSTROUS VORTEX sees the commander's cast too (2026-12-15): Gishath is power 7.
            if cast_power_discovers and commander_combat and commander_combat["is_creature"]:
                _cast_discover(commander_combat["power"], commander_cmc)
            commander_slot = list(commander_pips or [])
            battlefield_pips.append(commander_slot)
            battlefield_types.append(commander_card.get("type_line") or "")
            battlefield_mv.append(commander_cmc)
            battlefield_rooms.append(None)
            # THE COMMANDER IS A STUB HERE, not a classified card — it carries
            # pips, cmc and subtypes and nothing else — so a static grant it
            # makes has to be threaded in explicitly, the same way its combat
            # profile already is.
            if commander_grants_lifelink_to:
                lifelink_granted_types.add(commander_grants_lifelink_to)
                latch_src["lifelink_types"].append(commander_grants_lifelink_to)
            _cast_triggers(commander_cmc, commander_card.get("type_line") or "",
                           commander_combat["power"] if commander_combat else 0,
                           bool(commander_combat and commander_combat["is_creature"]))
            # THE COMMANDER USED TO BE CAST AND THEN DROPPED. It set this flag,
            # spent the mana, and never joined the battlefield — so a 10/10
            # flier contributed no power, never attacked, and fired none of its
            # own triggers. On The Ur-Dragon that is an entire stated win
            # condition (commander damage) measured as zero, and it is also why
            # Hellkite Courser, whose whole text is "put a commander onto the
            # battlefield", read as a vanilla body.
            #
            # Commander tax, death and recasting stay out of scope and stay
            # named: it is cast once, it stays, which is the same generous
            # direction the rest of this model takes.
            _commander_arrives(commander_combat, commander_event, commander_damage)

        def _reachable_forced(mana, base):
            """WHAT OUR CARDS COULD MAKE THE TABLE DRAW in the window with `mana`, a dry run
            that spends and draws nothing: each-player draws (x the seats) and target-player
            draws, each cheaper as the discount grows; Folio's activation is not a spell and
            takes no discount. A measurement of the discount on their step, not a play."""
            _d, _m = base, mana

            def _cost(c, x=0):
                _p = len(c["pips"] or [])
                return max(0, reduced_cost(c, reductions, chosen_type) - _p + x - _d) + _p
            for c in sorted((c for c in hand if c["window"]["spell_each_draw"]
                             or isinstance(c["window"]["target_draw"], int)
                             and c["window"]["target_draw"]), key=lambda c: c["cmc"]):
                _k = _cost(c)
                if _k <= _m:
                    _m -= _k
                    _d += (c["window"]["spell_each_draw"] * GOLDFISH_OPPONENTS
                           or c["window"]["target_draw"])
            for c in [c for c in hand if c["draw"]["x_draw_each_player"]]:
                _p = len(c["pips"] or [])
                _x = max(0, _m - _p + _d - (int(c["cmc"]) - _p))   # every spare mana into X
                if _x:
                    _m -= _cost(c, _x)
                    _d += _x * GOLDFISH_OPPONENTS
            for c in [c for c in permanents_in_play if c["window"]["folio"]]:
                _x = _m // 2
                _m -= 2 * _x
                _d += _x * GOLDFISH_OPPONENTS
            for c in [c for c in hand if c["window"]["target_draw"] in ("x", "pow2")]:
                _p = len(c["pips"] or [])
                _spare = max(0, _m - _p + _d - (int(c["cmc"]) - _p))
                if c["window"]["target_draw"] == "x":
                    _x = _spare
                    _d, _m = _d + _x, _m - _cost(c, _x)
                else:
                    # AN OPPONENT CANNOT DRAW MORE THAN THEIR LIBRARY: 2^X is capped at what a
                    # 99-card library holds by this turn (7 in the opener, one a turn since).
                    _x = min(_spare // 2, 7)
                    _d, _m = _d + min(2 ** _x if _x else 0, 99 - 7 - turn), _m - _cost(c, 2 * _x)
            return _d - base

        def _window_reaches_approach():
            """Approach is in hand, or this cycle's window can reach it: a tutor that finds it,
            or -- once it has been cast and sits seventh from the top -- Dig Through Time,
            Scroll Rack or Sensei's Top."""
            if any(c["approach"] for c in hand):
                return True
            if not any(c["approach"] for c in deck):
                return False
            if any(c["tutor"] and tutor_reaches(c["tutor_filter"], "Sorcery") for c in hand):
                return True
            return approach_first_turn is not None and (
                any(c["window"]["dig"] for c in hand)
                or any(c["window"]["scroll_rack"] or c["window"]["top"] for c in permanents_in_play))

        # HELIOD TRANSFORMS (2026-11-23): "{3}{U/P}: Transform Heliod. Activate only as a sorcery",
        # the moment he is out and the mana is there -- {U} when it can be paid, else 2 life
        # (life is not tracked). From then on every spell has flash and costs {1} less for each
        # card the opponents drew this turn.
        if commander_flash_discount and commander_turn is not None and heliod_flip_turn is None:
            _fd = commander_flash_discount
            if spend(_fd["flip_generic"] + 1, [frozenset({_fd["flip_pip"]})]) \
                    or spend(_fd["flip_generic"]):
                heliod_flip_turn = turn
        if commander_flash_discount:
            # THE WINDOW'S PERMANENTS, cast when the mana pays (the casting predicate ships with
            # the reading): Howling Mine, Forced Fruition, Folio of Fancies, Scroll Rack.
            for card in [c for c in hand if (c["window"]["static_extra"] or c["window"]["fruition"]
                                            or c["window"]["folio"] or c["window"]["scroll_rack"])
                         and not c["is_land"]]:
                _led_iter(card, 1)
                if spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    _note_cast(card)
                    battlefield_pips.append(card["pips"])
                    battlefield_types.append(card.get("type_line") or "")
                    battlefield_mv.append(card["cmc"])
                    battlefield_rooms.append(None)
                    _register_statics(card)
            _led_iter_end(1)
            # HOLD FOR THE WINDOW (the pilot's call, 2026-11-23): once Heliod is flipped and
            # Approach is in hand or a line can reach it this cycle, the main phase casts nothing
            # that costs mana; it waits for the last opponent's end step.
            if heliod_flip_turn is not None and model_approach and kill_turn is None \
                    and _window_reaches_approach():
                held_pool, held_treasures = pool, treasures
                pool = treasures = 0

        # THE PARTNER, cast on its own curve after the first commander and
        # arriving through the same door. Brallin, Skyshark Rider was never
        # cast, never on the battlefield and not in the library before this:
        # `commanders[0]` was the only commander the model knew, so half of a
        # Partner pair -- the discard half of sharknado -- scored zero however
        # well its trigger parsed.
        # A PARTNER THE POLICY HOLDS (2026-11-06) is not cast here: it waits for the late
        # slot before combat, below, and for the commanders the rule counts.
        if not _hold_partner:
            _cast_partner()
        # THE COMMANDER IS EQUIPPED FIRST (2026-11-06): before the turn's spells spend the mana.
        # Measured on sharknado@shabraz-v1: with the equip only before combat, a double-strike
        # Equipment sat unequipped beside Shabraz on most turns, its {2} spent on cards first.
        if model_combat and (equipment_out or combat_engines):
            _equip_pass(any_attacker=False)

        # THE COMMANDER'S OWN ATTACK TUTOR — an APPROXIMATION, declared per deck.
        #
        # Zur reads "whenever Zur attacks, search your library for an enchantment
        # card with mana value 3 or less, put it ONTO THE BATTLEFIELD". That is
        # the deck's entire engine and this model could not see it: every figure
        # for that deck counted only cards it DREW, so the axis the win condition
        # rides was measured as nothing. Leaving it unmodelled is not neutral —
        # it is a systematic understatement of exactly one deck's plan.
        #
        # WHAT IS MODELLED, AND HOW GENEROUSLY. From the turn AFTER the commander
        # lands (it must survive to attack), the best matching card is pulled
        # from the library and enough mana is added to the pool to pay for it, so
        # the normal casting loop resolves it through the ordinary path and every
        # arrival, ETB and body channel fires exactly as it would for a cast card.
        #
        # THIS IS OPTIMISTIC AND THE DIRECTION IS KNOWN. A goldfish has no
        # blockers, so the commander always attacks; at a real table it attacks
        # when the pilot judges it safe, and Forge's AI would not attack at all
        # (measured: Zur attacked in 17-47% of games where a human attacks every
        # turn, because the trigger fires on ATTACK and not on connect). So this
        # is a CEILING on the engine, not an estimate of it — and the ceiling is
        # the useful bound, because before this the floor was zero and nothing
        # else was available.
        #
        # "Best" is the highest mana value that fits the filter, which is the
        # crude part: a real pilot fetches for the board, not for the curve. It
        # is stated rather than hidden, and it is the same rule for every list
        # being compared.
        # THE COMMANDER DOES NOT ATTACK EVERY TURN, and modelling it as though
        # it does was worth a factor of nearly five.
        #
        # This fired once per turn from the turn after the commander landed.
        # Forge, 60 games on the standard pod with piloting confirmed
        # COMPARABLE, resolved Zur's search 73 times — 1.22 per game against
        # the 5.70 this model was reporting. The attack window is about 5.25 own
        # turns (games run ~10.3 own turns, first attack ~5.05), so the measured
        # rate is 0.232 fires per turn in that window.
        #
        # The reason is not a Forge quirk. Attacking with a 1/4 into a developed
        # board is a real decision with a real cost, and neither the AI nor a
        # person makes it every turn. Reconnaissance is the card that would
        # change the answer and it was discarded in all three games it appeared.
        #
        # SOURCED LIKE `model_deaths`: a rate driving a figure must name where it
        # was measured, or it is the deleted engine lift wearing a new hat.
        if attack_tutor and commander_turn is not None and turn > commander_turn:
            tutor_eligible_turns += 1
            if attack_enabler_out:
                tutor_enabled_turns += 1
            attack_tutor_debt += (attack_tutor["fires_per_turn_when_enabled"]
                                  if attack_enabler_out
                                  else attack_tutor["fires_per_turn"])
        while (attack_tutor and attack_tutor_debt >= 1.0
               and commander_turn is not None and turn > commander_turn):
            attack_tutor_debt -= 1.0
            # THE FIRST FETCH IS THE ENABLER, and modelling it as "take the
            # biggest thing" was wrong about the only decision this engine makes.
            #
            # A pilot whose commander has just attacked into an open board does
            # not go and get a four-power body. They get the one-mana Aura that
            # makes every FUTURE attack free, because the trigger is worth more
            # than anything it can fetch. Aqueous Form costs {U} and turns a
            # once-a-game trigger into a once-a-turn one.
            #
            # So: while no enabler is out, prefer one — cheapest, because it has
            # to be cast this turn to matter. After that, revert to the biggest
            # legal card, which is the right greed once attacking is free.
            match = None
            want_enabler = not attack_enabler_out
            for i, cand in enumerate(deck):
                if cand["cmc"] > attack_tutor["max_mv"]:
                    continue
                tl = cand["type_line"] or ""
                if attack_tutor["type"] not in tl:
                    continue
                if want_enabler:
                    if not cand["attack_enabler"]:
                        continue
                    if match is None or cand["cmc"] < deck[match]["cmc"]:
                        match = i
                elif match is None or cand["cmc"] > deck[match]["cmc"]:
                    match = i
            if match is None and want_enabler:
                for i, cand in enumerate(deck):
                    if cand["cmc"] > attack_tutor["max_mv"]:
                        continue
                    if attack_tutor["type"] not in (cand["type_line"] or ""):
                        continue
                    if match is None or cand["cmc"] > deck[match]["cmc"]:
                        match = i
            if match is not None:
                fetched = deck.pop(match)
                hand.append(fetched)
                pool += reduced_cost(fetched, reductions, chosen_type)
                attack_tutor_fired += 1

        # ── CRACK A BLOOD ─────────────────────────────────────────────────
        #
        # BEFORE THE CASTING LOOPS, WHICH IS WHERE THE DECISION ACTUALLY SITS.
        # The first cut put this last, on whatever mana nothing else wanted, by
        # analogy with the X spells — and that made the channel INERT: a
        # goldfish spends its whole pool casting, so `spend(1)` failed almost
        # every turn and the tokens sat on the board uncracked. Measured at the
        # time: 49 of 300 games had Blood standing at end of turn and virtually
        # none was ever spent. A resource the model can never spend is a
        # resource the model cannot price.
        #
        # ONE PER TURN, AND THAT IS AN AUTHORED NUMBER. A pilot cracks a Blood
        # to smooth a draw, not to empty the board; cracking every token the
        # pool could afford would spend a turn-eight deck's whole mana on
        # rummaging. One is the conservative reading — it understates a pilot
        # holding three with mana to spare, which is the direction every other
        # choice in this file takes — and it is stated in MODEL_ASSUMPTIONS
        # rather than buried here.
        #
        # A BLOOD CANNOT BE CRACKED WITH AN EMPTY HAND: discarding is part of
        # the cost, and a cost you cannot pay is an ability you cannot activate.
        # Without the guard the model draws a free card off every token whenever
        # it is hellbent — which is exactly when a wheel deck usually is.
        if model_draw and model_discard and blood > 0 and hand and spend(1, []):
            blood -= 1
            artifact_sacs_this_turn += 1        # the token IS an artifact
            artifact_sacs += 1
            discard_n(1)
            draw_n(1)

        # THE WHEEL THAT IS ALREADY ON THE TABLE, AND WHEELS AGAIN NEXT TURN.
        #
        # Jace's Archivist reads `{U}, {T}: Each player discards their hand,
        # then draws cards equal to the greatest number a player discarded` —
        # every turn, forever, for one blue mana. The model saw a 2/2 Vedalken
        # Wizard with no text, because `wheel_draws` is credited on an Instant
        # or a Sorcery only and a permanent's copy of that sentence is an
        # ACTIVATED ability. Three of sharknado's twelve wheel-shaped cards were
        # invisible this way on a deck whose whole plan is wheeling.
        #
        # THE AUTHORED GATE IS THE SPELL'S, minus its off-by-one. `WHEEL_MIN_HAND`
        # counts the nonlands that would be thrown away; the spell subtracts
        # itself from that count because it is in the hand being emptied, and
        # this one is on the battlefield. Without the gate the Archivist wheels
        # away a good hand every turn from turn four, forever, and reports it
        # as card advantage. `_fire_engine_wheels` below is the loop.

        def _combo_finishes(ln, landing=False):
            """Whether an assembled line ends the game: it mills, damages or drains by itself;
            it makes infinite deaths with a death-drain payoff out (The Meathook Massacre); or
            it makes infinite mana with an X team pump in hand to cast (Craterhoof).
            `landing` is the kill site asking: a scripted counterspell waiting on Approach
            lands on the line's first cast of it, and that route does not finish."""
            nonlocal stress_countered_turn, approach_first_turn, yard_spells
            _p = " | ".join(ln["produces"]).lower()
            if any(f in _p for f in ("infinite mill", "infinite damage", "infinite lifeloss",
                                     "infinite life loss")):
                return True
            if "infinite death triggers" in _p and death_drains:
                return True
            # THE TITHE INFINITES' FINISHERS (2026-11-23, Heliod b3-v1): infinite mana with a
            # counter-to-damage sink in hand or out (Walking Ballista pings every opponent), or
            # infinite card draw and mana with Approach in the list (draw it, cast it, draw it
            # again from seventh down, cast it again).
            if "infinite" in _p and "mana" in _p and (
                    any(c["window"]["x_pinger"] for c in hand)
                    or any(len(e) > 12 and e[12] and (e[12].get("card") or {}).get("window", {})
                           .get("x_pinger") for e in battlefield)):
                return True
            if model_approach and "infinite card draw" in _p and "mana" in _p \
                    and any(c["approach"] for c in hand + deck):
                _ap_c = next(c for c in hand + deck if c["approach"])
                if not (landing and counter_hit is not None and stress_countered_turn is None
                        and _ap_c.get("name") == counter_hit.get("target")
                        and turn >= counter_hit.get("turn", 1)):
                    return True
                stress_countered_turn = turn
                for _ap_l in (hand, deck):
                    _ap_i = next((i for i, c in enumerate(_ap_l) if c is _ap_c), None)
                    if _ap_i is not None:
                        del _ap_l[_ap_i]
                yard_spells += 1
                yard_spell_cards.append(_ap_c)
                if approach_first_turn is None:
                    approach_first_turn = turn
            return "infinite" in _p and "mana" in _p and any(
                (c.get("own_death") or {}).get("team_pump_x") for c in hand)

        def _combo_wanted():
            """THE PILOT'S TUTOR TARGET WHEN A LINE IS ONE CARD AWAY (2026-11-09, `model_combos`):
            the missing piece of any line whose other pieces are in hand, on the battlefield or (a
            creature, for Hogaak and the reanimation spells) in the graveyard; once a line is
            whole and cannot finish, a death-drain payoff or an X team pump."""
            if not combo_lines:
                return set()
            _have = {c["name"] for c in hand} | {c["name"] for c in yard_creatures}
            _have |= {e[12].get("name") for e in battlefield if len(e) > 12 and e[12]}
            _have |= {c["name"] for c in permanents_in_play
                      if "Creature" not in (c.get("type_line") or "")}
            want = set()
            for _ln in combo_lines:
                _miss = _ln["cards"] - _have
                if len(_miss) == 1:
                    want |= _miss
                elif not _miss and not _combo_finishes(_ln):
                    want |= {c["name"] for c in deck
                             if is_death_engine(c["death"]) and c["death"].get("death_drain")
                             or (c.get("own_death") or {}).get("team_pump_x")}
            return want

        def _tutor_fetch(filt):
            """WHAT A TUTOR TAKES, a stated policy: a nonland card it can reach, the biggest that
            next turn's mana can pay, else the cheapest. It stays out of `seen`, as the attack
            tutor's does: `seen` is what was drawn, and a tutor's reach is counted apart.
            A combo piece one card from an infinite comes first (`_combo_wanted`)."""
            _next = lands_in_play * (1 + land_mana_bonus) + rock_production + treasures + 1
            hits = [c for c in deck if not c["is_land"] and tutor_reaches(filt, c.get("type_line"))]
            # APPROACH FIRST (2026-11-23): it is the deck's kill, so a tutor that can reach it
            # takes it whenever it is not already in hand -- to find it for the first cast, and
            # once cast, to bring it back from seventh down for the second, which wins.
            if model_approach and kill_turn is None and not any(c.get("approach") for c in hand):
                _ap = [c for c in hits if c.get("approach")]
                if _ap:
                    return _ap[0]
            # THE PILOT'S OWN TARGETS (`pilot_policy` verb `tutor_first`, 2026-11-26): the first
            # card he names that this tutor reaches and the library still holds.
            for _n in tutor_first:
                _tf = next((c for c in hits if c["name"] == _n), None)
                if _tf is not None:
                    return _tf
            _cw = _combo_wanted()
            _pieces = [c for c in hits if c["name"] in _cw]
            if _pieces:
                return min(_pieces, key=lambda c: c["cmc"])
            # THE MISSING COLOUR FOR CALL THE SPIRIT DRAGONS (2026-11-28, the pilot: "if we have
            # 3 colors on the board and call of the spirit dragon, we need to tutor for and find
            # the other 2 colors"). With Call in hand or out, a tutor takes the cheapest Dragon
            # that raises the five-colour matching over the board AND the Dragons in hand; with
            # Dragons already covering four, and no Call in hand or out, it takes Call.
            if spirit_deck and kill_turn is None:
                _wubrg = frozenset("WUBRG")
                _slot = lambda c: frozenset().union(*(c["pips"] or [frozenset()])) & _wubrg
                _held = [_slot(c) for c in hand if "Dragon" in c["subtypes"]]
                _have = _spirit_dragons_match(_held)
                _call_out = any(c["engine"]["spirit_dragons_win"] for c in hand) or any(
                    c["engine"]["spirit_dragons_win"] for c in permanents_in_play)
                if _call_out and _have < 5:
                    _fill = [c for c in hits if "Dragon" in c["subtypes"]
                             and _spirit_dragons_match(_held + [_slot(c)]) > _have]
                    if _fill:
                        return min(_fill, key=lambda c: c["cmc"])
                elif not _call_out and _have >= 4:
                    _call = [c for c in hits if c["engine"]["spirit_dragons_win"]]
                    if _call:
                        return _call[0]
            payable = [c for c in hits if c["cmc"] <= _next]
            if payable:
                return max(payable, key=lambda c: c["cmc"])
            return min(hits, key=lambda c: c["cmc"], default=None)

        def _copy_worth(c):
            """How much a copy of this permanent is worth, for Mirrormade's choice: a Tithe, then
            a payoff, then a doubler, then mana. A legendary copy dies to the legend rule."""
            if "Legendary" in (c.get("type_line") or ""):
                return -1
            return ((100 if c["treasure_trigger"] == "opponent_draw_tax" else 0)
                    + (50 if has_event_payoff(c["event"]) else 0)
                    + (40 if c["combat"]["team_damage_multiplier"] > 1 else 0)
                    + c["produces"] * 10 + c["cmc"])

        def _copy_target(any_permanent=False):
            """The best artifact or enchantment on the battlefield, or None. With `any_permanent`
            (Clever Impersonator, 2026-11-27) any nonland permanent the model keeps a record of --
            ours only: this goldfish has no opponents' permanents, a floor."""
            cand = [c for c in permanents_in_play
                    if (any_permanent and not c["is_land"]
                        or "Artifact" in (c.get("type_line") or "")
                        or "Enchantment" in (c.get("type_line") or ""))
                    and not c["engine"]["copy_entry"] and _copy_worth(c) >= 0]
            return max(cand, key=_copy_worth, default=None)

        def _enter_as_copy(c):
            """MIRRORMADE ENTERS AS IT (2026-11-04): every standing thing the original registered.
            Its enters-the-battlefield triggers fire too by the rules; those are not read here,
            a floor, and named in the channel table."""
            nonlocal rock_production, token_multiplier, treasure_multiplier, treasure_bonus
            nonlocal death_trigger_mult, life_loss_mult
            nonlocal first_right_card_turn
            if c["produces"] > 0 and c["mana_gate"]:
                gated_rocks.append([c["mana_gate"], c["produces"], c["colors"] or frozenset(), False])
            elif c["produces"] > 0:
                rock_production += c["produces"]
                sources.extend([c["colors"] or frozenset()] * max(c["produces"], c["produces_gross"]))
            if model_discard and has_event_payoff(c["event"]):
                _payoff_arrives(c["event"])
                first_right_card_turn = first_right_card_turn or turn
            if model_treasures and c["treasure_trigger"] in (
                    "upkeep", "landfall", "opponent_draw_tax", "opponent_second_draw"):
                _treasure_engine_arrives(c["treasure_n"], c["treasure_trigger"])
            if model_treasures and c["treasure_doubler"]:
                treasure_multiplier *= 2
            if c["token_doubler"]:
                token_multiplier *= 2
            if c["death_trigger_doubler"]:
                death_trigger_mult += 1
            if c["life_loss_doubler"]:
                life_loss_mult *= 2
            if model_combat:
                _register_damage_scale(c["combat"])
            _register_wheel(c)
            _register_statics(c)

        # ── THE MAIN PHASE, IN THE PILOT'S ORDER (2026-11-04) ────────────────
        #
        # THE COMMANDER ON CURVE, THE PAYOFFS DOWN, THEN THE WHEEL (sharknado log 002, and the
        # audit that read this file against it). Wheels used to fire inside the draw loop,
        # before the rocks, bodies and engines: on a turn four with six mana and Razorkin
        # Needlehead (2) beside Wheel of Fortune (3), the wheel threw Needlehead away and the
        # mana it could have paid sat unspent. Tithe was seen by turn ten in 54% of games and
        # online in 12.8%. Now `_deploy` runs first, `_fire_wheels` spends what is left, and
        # `_deploy` runs again on what the wheel found.
        #
        # THE EXCEPTION IS DIGGING (`_digging`): no land in hand and a commander still in the
        # zone. Then the wheel or the loot goes first, because it is what finds the mana.
        #
        # `hold_until.wheel` still ANDs onto the gate, untouched, inside `_wheel_castable`.
        def _ramp_fetch(kind):
            """The land a ramp spell takes: one its search reaches, the one that best covers the
            colour the board has the fewest sources of (a stated policy)."""
            _fit = [c for c in deck if c["is_land"] and (
                "Basic" in (c.get("type_line") or "") if kind == "basic" else
                True if kind == "land" else
                any(t in (c.get("type_line") or "") for t in kind))]
            if not _fit:
                return None
            _have = {col: sum(1 for s_ in sources if col in s_) for col in "WUBRG"}
            _pick = max(_fit, key=lambda c: (fetch_score(c["colors"] or (), _have),
                                             len(c["colors"] or ())))
            deck.remove(_pick)
            return _pick

        def _deploy():
            nonlocal lands_in_play
            nonlocal attack_enabler_out, bodies_cum, enchantments_entered
            nonlocal kill_turn, kill_by, approach_first_turn, approach_win_turn
            nonlocal etb_drained, etb_gained, extra_combat_free
            nonlocal first_right_card_turn, free_sac_outlet, land_mana_bonus, sac_mana_per
            nonlocal lifelink_power, mass_animate_threshold, rock_production
            nonlocal team_anthem, treasure_bonus, treasure_multiplier
            nonlocal sacrifices, tokens_converted, treasures

            # OMINOUS SEAS (2026-11-27): a Kraken for every eight counters banked, cashed in as the
            # main phase opens (the ability can be activated any time; it waits for a full eight).
            for _dce in draw_counter_engines:
                while _dce["n"] >= _dce["per"]:
                    _dce["n"] -= _dce["per"]
                    creature_entered(_dce["power"], turn, False, 1, toughness=_dce["toughness"],
                                     is_token=True, type_line="Creature — " + _dce["type"],
                                     colors=({"blue": "U", "white": "W", "black": "B", "red": "R",
                                              "green": "G"}.get(_dce["color"], ""),))
                    bodies_cum += 1

            # A COST REDUCER IS NEITHER A ROCK, A TUTOR NOR A BODY — the third card
            # to fall through this hole, after Aggravated Assault and Primal Vigor.
            # Urza's Incubator and Herald's Horn are artifacts with `produces` 0 and
            # `bodies` 0, so every existing loop skips them and they would sit in
            # hand for ten turns while being the deck's stated curve fixer. Cast
            # BEFORE anything else affordable, because a reducer's whole value is
            # what it makes the rest of the turn cost.
            for card in sorted((c for c in hand if c["reduces"] and c["bodies"] == 0
                                and c["produces"] == 0),
                               key=lambda c: c["cmc"]):
                _led_iter(card, 2)
                if card not in hand:      # a free cast's discard took it
                    continue
                if spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    reductions.append(card["reduces"])
                    _note_cast(card)
            _led_iter_end(2)

            # AN ETB PAYOFF THAT IS NOT A BODY falls through every other loop —
            # Dragon Tempest is an enchantment with `bodies` 0 and `produces` 0, so
            # it sat in hand for ten turns while being half of the deck's stated win
            # condition. Fourth card to find this hole, after Aggravated Assault,
            # Primal Vigor and the cost reducers. Cast early: its whole value is
            # what the creatures behind it are worth.
            if model_combat:
                for card in sorted((c for c in hand
                                    if c["bodies"] == 0 and c["produces"] == 0
                                    and not c["is_land"] and not c["tutor"]
                                    and any((c["combat"]["etb_damage_self_power"],
                                             c["combat"]["etb_damage_count"],
                                             c["combat"]["etb_damage_fixed"],
                                             c["combat"]["etb_token_bodies"],
                                             c["combat"]["etb_copy"],
                                             # A DAMAGE DOUBLER THAT IS NOT A BODY
                                             # fell through here too — Gratuitous
                                             # Violence and Dictate of the Twin Gods
                                             # are enchantments, read correctly and
                                             # never cast.
                                             c["combat"]["team_damage_multiplier"] > 1,
                                             # A HASTE ENABLER IS AN ENGINE PERMANENT:
                                             # Fervor has no body, and without this
                                             # line it is read and never cast.
                                             c["combat"]["team_haste"],
                                             c["combat"]["cast_damage"],
                                             # Chandra's Ignition needs a body to aim.
                                             c["combat"]["spell_damage_greatest_power"] and battlefield))),
                                   key=lambda c: c["cmc"]):
                    _led_iter(card, 3)
                    if card not in hand:      # a free cast's discard took it
                        continue
                    if spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                        if is_etb_engine(card["combat"]):
                            etb_engines.append(card["combat"])
                        if card["combat"]["team_haste"]:
                            haste_grants.append(card["combat"]["team_haste"])
                        if card["combat"]["cast_damage"]:
                            cast_damage_engines.append(card["combat"])
                        if card["combat"]["spell_damage_greatest_power"]:
                            # THE BIGGEST BODY'S POWER, once, to the one opponent;
                            # the wipe half has nothing to hit here.
                            etb_by["creature"] += max((p + team_anthem + lb_ for (p, *_), lb_
                                                       in zip(battlefield, _lord_bonuses())), default=0)
                        _register_damage_scale(card["combat"])
                        _note_cast(card)
                        _register_wheel(card)
                        _register_statics(card)
                _led_iter_end(3)

            # LAND-RAMP SPELLS (2026-11-28), cheapest first, beside the rocks: each land it finds
            # enters (tapped, so it pays from next turn) or goes to hand.
            for card in sorted((c for c in hand if c["land_ramp"]), key=lambda c: c["cmc"]):
                _led_iter(card, 4)
                if card not in hand:
                    continue
                _from_hand = card["land_ramp"].get("from_hand", 0)
                if _from_hand:
                    # A LAND FROM HAND (2026-12-18, Growth Spiral, Explore): cast for its land
                    # only when one is already in hand; with none it waits for the draw step's
                    # cast sites, a cantrip, as before.
                    if not any(c["is_land"] for c in hand if c is not card):
                        continue
                elif not any(c["is_land"] for c in deck):
                    break
                if spend(reduced_cost(card, reductions, chosen_type, pip_reductions),
                         reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    _lr = card["land_ramp"]
                    # A LAND SACRIFICED AS THE COST (Harrow): the narrowest-coloured source in
                    # play goes, a stated policy. It was tapped for the spell first.
                    if _lr.get("sac_land") and lands_in_play:
                        lands_in_play -= 1
                        # Never the entry a gated land owns: `_refresh_gated_lands` moves it
                        # by value, so as many copies of each gated value must stay.
                        _gheld = {}
                        for _g in gated_lands:
                            _gheld[_g["now"]] = _gheld.get(_g["now"], 0) + 1
                        _narrow = [i for i, s_ in enumerate(sources) if s_ and (
                            sources.count(s_) > _gheld.get(s_, 0))]
                        if _narrow:
                            del sources[min(_narrow, key=lambda i: len(sources[i]))]
                    for _k in range(_lr["bf"]):
                        _got = _ramp_fetch(_lr["kind"])
                        if _got is None:
                            break
                        lands_in_play += 1
                        sources.append(_got["colors"])
                        _effect_landfall()
                    for _k in range(_lr["hand"]):
                        _got = _ramp_fetch(_lr["kind"])
                        if _got is None:
                            break
                        hand.append(_got)
                    _note_cast(card)
                    # ITS DRAW FIRST, in the card's own order, as the draw-spell site resolves
                    # it: cast here it skipped that site, and Urban Evolution drew nothing.
                    if _from_hand and model_draw and card["draw"]["spell_draw"]:
                        _resolve_draw(card)
                    for _k in range(_from_hand):
                        _li = next((i for i, c in enumerate(hand) if c["is_land"]), None)
                        if _li is None:
                            break
                        _got = hand.pop(_li)
                        lands_in_play += 1
                        sources.append(_got["colors"])
                        _effect_landfall()
            _led_iter_end(4)
            # Cast rocks cheapest-first; they produce starting next turn.
            for card in sorted((c for c in hand if c["produces"] > 0 or c["land_mana_bonus"]),
                               key=lambda c: c["cmc"]):
                _led_iter(card, 5)
                if card not in hand:      # a free cast's discard took it
                    continue
                if spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    _led_open(card)     # a mana creature has no row; its mana still leaves
                    if card["reduces"]:
                        reductions.append(card["reduces"])
                    # A LAND-MANA BONUS IS A ROCK THAT PAYS PER LAND, from next turn.
                    land_mana_bonus += card["land_mana_bonus"]
                    made, colors = card["produces"], card["colors"] or frozenset()
                    if card["scales_with_colors"]:
                        # SNAPSHOT AT CAST, and deliberately the conservative end of
                        # the range: it counts the colours on the board the turn it
                        # resolves and never grows, so a Faeburrow Elder cast on two
                        # colours and living to see five is UNDERSTATED. Understating
                        # is recoverable; overstating is how a mana base comes out
                        # looking fine and cannot cast its spells.
                        #
                        # AND IT READS `sources`, WHICH IS WHY THEY ARE NOW TRACKED
                        # UNCONDITIONALLY (#35, 2026-09-13). `sources` used to be
                        # appended to only under `model_colors`, so with the flag OFF
                        # this branch found an EMPTY list and every colour-scaling
                        # producer fell to `max(1, 0)` = one mana. Bloom Tender and
                        # Faeburrow Elder made 1 blind and up to 5 under the flag.
                        #
                        # So `model_colors` added a castability PENALTY and unlocked
                        # a production BONUS at the same time, and on a five-colour
                        # deck the bonus won: turning on a CONSTRAINT made ur-dragon
                        # read BETTER — `[0.219, 0.319]`, a move of +0.100 against an
                        # SE of 0.022. `test_a_mono_colour_deck_is_barely_affected_
                        # and_a_five_colour_one_is` caught it because a
                        # constraint-only flag cannot raise a cast rate.
                        colors = frozenset().union(*sources) if sources else frozenset()
                        made = max(1, min(len(colors), 5))
                    if card["mana_gate"]:
                        gated_rocks.append([card["mana_gate"], made, colors, False])
                        made = 0
                    rock_production += made
                    # A rock adds as many sources as it makes mana — tracked always,
                    # for the same reason the land above is. A SIGNET'S GROSS, not its
                    # net (2026-11-04): {1}, {T}: Add {W}{U} adds one mana to the turn
                    # and still pays both of its colours.
                    if made:
                        sources.extend([colors] * max(made, card["produces_gross"]))
                        if card.get("legendary_wild"):
                            legendary_wild_sources[0] += 1
                    _note_cast(card)
                    # A ROCK THAT IS ALSO A DRAW ENGINE (2026-11-29, The Great Henge: {T}: Add
                    # {G}{G}, and a card on every nontoken creature that enters). This door
                    # registered the mana and never the engine, so Henge drew nothing.
                    if model_draw and any(card["draw"][k] for k in
                                          ("recurring_draw", "arrival_draw", "cast_draw",
                                           "end_step_opp_two_draws")):
                        draw_engines.append(card["draw"])
                    # THE FLAG THE ROCK SET IS ACTED ON (2026-11-04): Mind Stone's draw was read
                    # and this door never told anyone. Spent at the end of the main phase.
                    _register_wheel(card)
                    _register_statics(card)
                    _led_close()
            _led_iter_end(5)

            # Cast tutors before bodies: a tutor is a setup spell, and it competes
            # for the same mana. Previously tutors had bodies=0 and produces=0, so
            # they were never cast at all and their mana silently went to creatures.
            def _loader_spell(c):
                return bool(commander_recursion and (c.get("yard") or {}).get("to_yard")
                            and "Creature" not in (c.get("type_line") or ""))
            for card in sorted((c for c in hand if c["tutor"] or _loader_spell(c)),
                               key=lambda c: c.get("tutor_cmc") or c["cmc"]):
                _led_iter(card, 6)
                if card not in hand:      # a free cast's discard took it
                    continue
                # ENTOMB AND BURIED ALIVE PUT THE CARD IN THE GRAVEYARD (2026-11-07), under
                # Meren's declaration, where a graveyard is tracked. They read as tutors to hand.
                # Jarad's Orders and Final Parting put the other one in hand: a reanimation
                # spell if the library holds one, else the next biggest creature.
                if _loader_spell(card):
                    if not spend(card.get("tutor_cmc") or card["cmc"], card["pips"], creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    _yd = card["yard"]
                    _entomb(_yd["to_yard"], _yd.get("to_yard_nonlegendary"))
                    if _yd.get("to_yard_also_hand"):
                        _spells = [] if _yd["to_yard_creatures_only"] else [
                            c for c in deck if (c.get("yard") or {}).get("reanimate")
                            and "Creature" not in (c.get("type_line") or "")]
                        _bodies = [c for c in deck if "Creature" in (c.get("type_line") or "")]
                        _got = (min(_spells, key=lambda c: c["cmc"]) if _spells
                                else max(_bodies, key=lambda c: c["cmc"]) if _bodies else None)
                        if _got is not None:
                            deck.remove(_got)
                            hand.append(_got)
                    continue
                if card["tutor_needs_body"] and bodies_cum < 1:
                    continue
                if card["tutor_to_battlefield"] is not None and (model_combat or model_draw):
                    # SAVAGE ORDER: sacrifice a 4-power body, the best creature of
                    # the named type enters from the library. Held until a
                    # nontoken body of power 4+ is on the board, and until the
                    # library holds one to fetch.
                    _fodder = [i for i, (p, _a, _h, _m, _tok, *_) in enumerate(battlefield)
                               if not _tok and p >= 4]
                    if card["tutor_needs_body"] and not _fodder:
                        continue
                    _want = card["tutor_to_battlefield"]
                    _pick = max((c for c in deck if "Creature" in (c.get("type_line") or "")
                                 and (not _want or _want in (c.get("type_line") or ""))),
                                key=lambda c: c["combat"]["power"], default=None)
                    if _pick is None:
                        continue
                    if not spend(card["tutor_cmc"], card["pips"], creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    if card["tutor_needs_body"]:
                        _i = min(_fodder, key=lambda i: battlefield[i][0])
                        _e = battlefield.pop(_i); creature_types.pop(_i); creature_flying.pop(_i)
                        _body_died(_e)
                        # THE BODY IT COSTS DIES (2026-11-07): a death like any other, paid
                        # through the one helper (Natural Order, Savage Order, Eldritch Evolution).
                        if commander_recursion and len(_e) > 12 and _e[12] and _e[12].get("card") \
                                and not _e[4]:
                            _died_to_yard(_e[12]["card"])
                        _deaths_after_combat(1, bool(_e[4]))
                    deck.remove(_pick)
                    _enter_by(_pick, "tutor")
                    tutor_ready_turns.append((turn, None))
                    continue
                if not spend(card["tutor_cmc"], card["pips"], creature_wilds=_creature_wilds(card)):
                    continue
                _note_cast(card)
                tutor_ready_turns.append((turn + card["tutor_delay"], card["tutor_filter"]))
                # IT FETCHES THE CARD (2026-11-04). This loop spent the mana and moved nothing:
                # Idyllic Tutor cost three and put no enchantment in hand. What it takes is the
                # stated policy `_tutor_fetch` reads; a top-of-library tutor leaves it on top.
                _got = _tutor_fetch(card["tutor_filter"])
                if _got is not None:
                    deck.remove(_got)
                    if card["tutor_delay"]:
                        deck.insert(0, _got)
                    else:
                        hand.append(_got)
            _led_iter_end(6)

            # SURVIVAL OF THE FITTEST AND FAUNA SHAMAN (2026-11-07): a stated policy -- discard the
            # biggest creature card in hand (into the graveyard, for the reanimation below and
            # Meren) and fetch the biggest one left in the library. Survival as often as there
            # is mana (three times at most), a Shaman once, it taps.
            if commander_recursion:
                # SELF-MILL THAT WAITS (2026-12-13): a land's ETB mill, and the upkeep mills of
                # permanents here since before this turn, settled once in the main phase.
                for _m in own_deaths["land_mills"]:
                    _self_mill(_m)
                own_deaths["land_mills"].clear()
                if own_deaths.get("_upkeep_milled") != turn:
                    own_deaths["_upkeep_milled"] = turn
                    for _c, _m, _arr in own_deaths["upkeep_mills"]:
                        if _arr < turn and _on_board(_c):
                            _self_mill(_m)
                # A TAP THAT MILLS (2026-12-14), a stated policy: Skull Prophet taps for mana
                # until Meren is out; from the turn after she lands it mills instead, and its
                # mana leaves the pool (one tap, one use).
                for _tm in own_deaths["tap_mills"]:
                    if (commander_turn is not None and turn > commander_turn and _tm[2] < turn
                            and _on_board(_tm[0])):
                        if not _tm[3] and _tm[0]["produces"] > 0 and not _tm[0]["mana_gate"]:
                            _tm[3] = True
                            rock_production -= _tm[0]["produces"]
                            _col = _tm[0]["colors"] or frozenset()
                            if _col in sources:
                                sources.remove(_col)
                        _self_mill(_tm[1])
                # ORIQ LOREMAGE: a creature card into the graveyard every turn after it arrived.
                for _arr in own_deaths["tap_loaders"]:
                    if _arr < turn:
                        _entomb(1)
                # THE PITCH IS A CARD YOU CANNOT CAST SOON (2026-11-09). Discarding the biggest
                # creature card whatever it was threw away the cheap bodies the deck dies with, and
                # the per-card scan read Survival as a card that LOST games (+2.6 pts kill by T10
                # with a Swamp in its slot). A pilot pitches a fatty above next turn's mana, and
                # fetches a free sacrifice outlet first when none is out or in hand, else the
                # biggest creature left (a target for Meren and the reanimation spells).
                for _dt in own_deaths["discard_tutors"]:
                    for _ in range(1 if _dt["taps"] else 3):
                        _cap = lands_in_play + 1
                        _pitch = [c for c in _held() if "Creature" in (c.get("type_line") or "")
                                  and c["cmc"] > _cap]
                        _lib = [c for c in deck if "Creature" in (c.get("type_line") or "")]
                        if not _pitch or not _lib:
                            break
                        _want = None
                        _cw = _combo_wanted()
                        _pc = [c for c in _lib if c["name"] in _cw]
                        if _pc:
                            _want = min(_pc, key=lambda c: c["cmc"])
                        if _want is None and not free_sac_outlet \
                                and not any(c["sac_outlet"] == "free" for c in hand):
                            _outs = [c for c in _lib if c["sac_outlet"] == "free" and c["cmc"] <= _cap]
                            if _outs:
                                _want = min(_outs, key=lambda c: c["cmc"])
                        if _want is None:
                            _want = max(_lib, key=lambda c: c["cmc"])
                        if not spend(_dt["cost"]):
                            break
                        discard_n(1, which=max(_pitch, key=lambda c: c["cmc"]))
                        deck.remove(_want)
                        hand.append(_want)

            # REANIMATION SPELLS (2026-11-07, under Meren's declaration): Animate Dead, Reanimate,
            # Dread Return, Footsteps of the Goryo. A stated policy: the biggest creature card in
            # the graveyard, cast only when it is worth two more mana than the spell.
            if commander_recursion:
                for card in sorted((c for c in hand if (c.get("yard") or {}).get("reanimate")
                                    and "Creature" not in (c.get("type_line") or "")),
                                   key=lambda c: c["cmc"]):
                    _led_iter(card, 7)
                    _yd = card["yard"]
                    _fits = [c for c in yard_creatures
                             if (_yd.get("reanimate_max_mv") is None
                                 or c["cmc"] <= _yd["reanimate_max_mv"])
                             and not (_yd.get("reanimate_nonlegendary")
                                      and "Legendary" in (c.get("type_line") or ""))]
                    if card not in hand or not _fits:
                        continue
                    _tgts = sorted(_fits, key=lambda c: -c["cmc"])[:_yd.get("reanimate_n", 1)]
                    # VICTIMIZE: a creature of ours is sacrificed first -- a token, else a spare
                    # body that makes no mana; no such body, no cast. Worth it on the total.
                    _victim = None
                    if _yd.get("reanimate_sac"):
                        _cands = [i for i, e in enumerate(battlefield)
                                  if e[4] or (len(e) > 12 and e[12] and e[12].get("card")
                                              and _is_fodder(e[12]["card"])
                                              and not e[12]["card"].get("produces"))]
                        if not _cands:
                            continue
                        _victim = min(_cands, key=lambda i: battlefield[i][0])
                    if sum(c["cmc"] for c in _tgts) < card["cmc"] + 2 \
                            or not spend(card["cmc"], card["pips"], creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    if _victim is not None:
                        _ve = battlefield.pop(_victim)
                        creature_types.pop(_victim)
                        creature_flying.pop(_victim)
                        own_deaths["sacs"] += 1
                        if not _ve[4] and len(_ve) > 12 and _ve[12] and _ve[12].get("card"):
                            _died_to_yard(_ve[12]["card"])
                        _deaths_after_combat(1, bool(_ve[4]))
                    for _tgt in _tgts:
                        yard_creatures.remove(_tgt)
                        _enter_by(_tgt, "reanimate")
                        if card["yard"]["temporary"]:
                            own_deaths["temp"].append(_tgt)
                _led_iter_end(7)

            # A permanent that grants an ADDITIONAL COMBAT PHASE is neither a rock,
            # a tutor nor a body, so the resource-only loop never cast it at all --
            # Aggravated Assault sat in hand for ten turns while being the deck's
            # only verified win line. Bought before creatures, because it is the
            # thing the creatures are for.
            if model_combat:
                for card in sorted((c for c in hand
                                    if not c["is_land"] and c["bodies"] == 0
                                    and (c["combat"]["extra_combat_cost"] is not None
                                         or c["combat"]["extra_combat_free"])),
                                   key=lambda c: c["cmc"]):
                    _led_iter(card, 8)
                    if card not in hand:      # a free cast's discard took it
                        continue
                    if spend(card["cmc"], card["pips"], creature_wilds=_creature_wilds(card)):
                        _note_cast(card)
                        _register_wheel(card)
                        _register_statics(card)
                        if card["combat"]["extra_combat_cost"] is not None:
                            extra_combat_costs.append(card["combat"]["extra_combat_cost"])
                        else:
                            extra_combat_free += 1
                _led_iter_end(8)

            # A TREASURE MULTIPLIER IS NEITHER A ROCK, A TUTOR NOR A BODY — the
            # same hole Aggravated Assault fell through two loops up. `bodies` is
            # the model's proxy for "is this worth casting", and it happens to be 1
            # for Anointed Procession, Parallel Lives and Doubling Season (their
            # text reads as token creation) and 0 for Primal Vigor, which is the
            # identical card. So Primal Vigor sat in hand for ten turns while
            # carrying the flag that says it changes what the deck produces, and a
            # candidate sweep read it as byte-identical to a card that does nothing.
            # A flag the model set is a claim the model must act on.
            if model_treasures:
                for card in sorted((c for c in hand if not c["is_land"]
                                    and c["bodies"] == 0 and c["produces"] == 0
                                    and not c["tutor"]
                                    and (c["treasure_doubler"] or c["treasure_bonus"])),
                                   key=lambda c: c["cmc"]):
                    _led_iter(card, 9)
                    if card not in hand:      # a free cast's discard took it
                        continue
                    if not spend(card["cmc"], card["pips"], creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    _register_wheel(card)
                    _register_statics(card)
                    if card["treasure_doubler"]:
                        treasure_multiplier *= 2
                    if card["treasure_bonus"]:
                        treasure_bonus += 1
                _led_iter_end(9)

            # A DRAW SPELL IS NEITHER A ROCK, A TUTOR, A BODY NOR AN ETB PAYOFF —
            # the fifth card to fall through every loop here, after Aggravated
            # Assault, Primal Vigor, the cost reducers and Dragon Tempest. Night's
            # Whisper is a sorcery with `bodies` 0 and `produces` 0, so it sat in
            # hand for ten turns while being the only unconditional card advantage
            # in edgar-vampires. Cast BEFORE bodies, cheapest first: a cantrip you
            # cast first can find the body, and one you cast last cannot.
            if model_draw:
                for card in sorted((c for c in hand if not c["is_land"]
                                    and c["bodies"] == 0 and c["produces"] == 0
                                    and not c["tutor"]
                                    # cast_draw IS IN THE PREDICATE, in the same
                                    # commit as the channel. A card the model reads
                                    # and never casts is the failure this file has
                                    # documented six times: Mesa Enchantress has no
                                    # body, makes no mana and tutors nothing, so
                                    # without this line she sits in hand for ten
                                    # turns while her profile says what she'd draw.
                                    and any((c["draw"]["spell_draw"],
                                             # Live Long and Prosper: the hand's size.
                                             c["draw"]["spell_draw_hand"] is not None,
                                             c["draw"]["etb_draw"],
                                             c["draw"]["recurring_draw"],
                                             c["draw"]["arrival_draw"],
                                             c["draw"]["cast_draw"],
                                             c["draw"]["spell_draw_greatest_power"],
                                             c["draw"]["spell_draw_greatest_mv"],
                                             c["draw"]["life_gain_paid_draw"],
                                             c["draw"]["end_step_opp_two_draws"],
                                             # League Guildmage: cast, or it copies nothing.
                                             c["draw"]["spell_copy_x_pips"] is not None,
                                             c["draw"]["sac_regrow_spell"] is not None,
                                             # Cast, or the limit it lifts is never lifted.
                                             model_hand_limit and c["no_max_hand"],
                                             # Library of Leng's other half (2026-11-25).
                                             model_discard and c["discard_to_top"],
                                             # A WHEEL IS A DRAW SPELL, cast under model_discard
                                             # only, since a wheel that draws seven and discards
                                             # nothing is the over-credit the flag exists to
                                             # prevent. SINCE 2026-11-04 `_fire_wheels` casts it,
                                             # after the turn has deployed; this loop never does.
                                             # AND THE WHEEL THAT IS A PERMANENT.
                                             # Every card in that family so far is
                                             # a creature and is cast by the bodies
                                             # loop below, so this line is doing
                                             # nothing today -- it is here because
                                             # the next Memory Jar will have no
                                             # body, and the rule is that the
                                             # casting predicate ships in the same
                                             # commit as the channel rather than in
                                             # the session that notices.
                                             model_discard and c["draw"]["activated_wheel"],
                                             # AND THE TWO CHANNELS ADDED WITH THIS
                                             # SENTENCE. A rock that cashes itself
                                             # in for a card, and anything that
                                             # makes Blood. Both need only to reach
                                             # the battlefield: `_register_wheel`
                                             # picks them up from there, and
                                             # `never_cast` was taught the same
                                             # pair in the same commit. Unlike the
                                             # line above, these are NOT all
                                             # creatures -- Blood Fountain, Sanguine
                                             # Statuette and Mind Stone have no body
                                             # at all, so without this they are
                                             # read perfectly and never played.
                                             # A DRAW YOU BUY AND A DRAW DOUBLER ARE
                                             # DRAW CARDS, gated on `model_draw`
                                             # ALONE. Requiring `model_discard` too
                                             # was wrong and the fleet guard said so
                                             # within the hour: heliod runs
                                             # Alhammarret's Archive and Teferi's
                                             # Ageless Insight with model_draw ON and
                                             # model_discard OFF, so the model read
                                             # both doublers, priced both, and no
                                             # casting loop would ever put either on
                                             # the table.
                                             model_draw
                                             and (c["draw"]["activated_draw"]
                                                  or c["draw"]["draw_multiplier"] > 1),
                                             # BLOOD NEEDS BOTH HALVES and keeps the
                                             # pair: cracking one is a discard AND a
                                             # draw, and a deck that has not opted
                                             # into discard cannot be paid for it.
                                             model_discard and model_draw
                                             and (c["blood"][1]
                                                  in ("etb", "per_opponent", "spell")
                                                  or any(v for k, v in c["artifact_sac"].items()
                                                         if k != "unmodelled"))))),
                                   key=lambda c: reduced_cost(c, reductions, chosen_type)):
                    # THE LOOP WALKS A SNAPSHOT OF THE HAND, and a wheel cast two
                    # iterations ago emptied it: a card that has since been
                    # discarded is not here to cast.
                    _led_iter(card, 10)
                    if card not in hand:
                        continue
                    # A LOOT WAITS FOR A PAYOFF, unless it is digging (2026-11-04). A spell whose
                    # discard is an ADDITIONAL COST needs that many OTHER cards to be castable at
                    # all: Cathartic Reunion fired off one.
                    if model_discard and card["draw"]["spell_discard"] and not _loot_ok():
                        continue
                    if model_discard and card["draw"]["spell_discard_is_cost"] \
                            and len(hand) - 1 < card["draw"]["spell_discard"]:
                        continue
                    if card["draw"]["wheel_draws"]:
                        continue          # `_fire_wheels`, after the turn has deployed
                    # A DRAW THE SIZE OF THE HAND WAITS FOR A HAND (2026-11-27, Live Long and
                    # Prosper). POLICY, AUTHORED: at least DRAW_HAND_MIN other cards held.
                    if card["draw"]["spell_draw_hand"] is not None \
                            and len(hand) - 1 < DRAW_HAND_MIN:
                        continue
                    if card["draw"]["spell_draw_greatest_power"] and not battlefield:
                        continue          # draws nothing with no creature; held
                    if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    _resolve_draw(card)
                _led_iter_end(10)

            # A SPELL THAT COSTS A BODY (2026-11-24, Deadly Dispute, Village Rites). A STATED
            # POLICY: cast only with a creature token to pay, a summoning-sick one first (it could
            # not attack this turn anyway); it dies through the one death door, so every payoff
            # out sees it.
            if model_sacrifice:
                for card in sorted((c for c in hand if c["sac_cost_spell"] and not c["is_land"]),
                                   key=lambda c: reduced_cost(c, reductions, chosen_type)):
                    _led_iter(card, 11)
                    _toks = [i for i, e in enumerate(battlefield) if e[4]]
                    if card not in hand or not _toks:
                        continue
                    if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    _ti = min(_toks, key=lambda i: (battlefield[i][1] != turn, battlefield[i][0]))
                    battlefield.pop(_ti)
                    creature_types.pop(_ti)
                    creature_flying.pop(_ti)
                    sacrifices += 1
                    own_deaths["sacs"] += 1
                    _before = tokens_converted
                    _deaths_after_combat(1, True)
                    if tokens_converted == _before:
                        tokens_converted += 1
                    if model_draw:
                        draw_n(card["sac_cost_spell"]["draw"])
                    if model_treasures:
                        treasures += card["sac_cost_spell"]["treasure"]
                _led_iter_end(11)

            # DISCOVER, THE FLOOR. A discover spell is not a body, a draw, a pump or
            # a storm card, so until this loop it fell through every loop above and
            # sat in hand: Daring Discovery read as a dead card on the deck it was
            # printed for. THE CASTING PREDICATE SHIPS WITH THE CHANNEL.
            #
            # Cast BEFORE the storm loop, through `spend` -> `_note_cast`, so it is a
            # spell for storm, per-cast damage and magecraft like any other. Each
            # resolution puts one card into hand (`_discover`); a Zada-style copy
            # resolves once more per other creature, under the same predicate every
            # other copy site uses, and each copy is a magecraft event (cast OR
            # copy). The hit is NOT cast free — it waits in hand for the loops to
            # pick it up at full cost, on a later pass or a later turn — so this is
            # a floor, and labelled one in docs/simulation.md.
            for card in sorted((c for c in hand if c["discover_n"]),
                               key=lambda c: -reduced_cost(c, reductions, chosen_type)):
                _led_iter(card, 12)
                if card not in hand:
                    continue
                if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    continue
                _note_cast(card)
                _resolve_discover(card)
            _led_iter_end(12)

            # STORM. A copy for each spell cast BEFORE it this turn — so the spell
            # count IS the card, and until this commit there was no count to read.
            # Cast LAST in the main phase, because every earlier cast raises the
            # copy count and a storm spell cast first copies nothing.
            #
            # THE PAYOFF SHAPES a red deck actually has: a copy that deals damage
            # (Grapeshot) and a copy that makes bodies (Empty the Warrens). A storm
            # spell whose effect is neither still COUNTS as a cast and its copies do
            # nothing — understating, the documented safe direction.
            #
            # MAGECRAFT FIRES ON EVERY COPY, which is why the count matters twice:
            # Storm-Kiln Artist turns a five-copy Grapeshot into five more Treasures.
            for card in sorted((c for c in hand if c["spell_count"]["storm"]),
                               key=lambda c: -reduced_cost(c, reductions, chosen_type)):
                _led_iter(card, 13)
                if card not in hand:
                    continue
                sc = card["spell_count"]
                if not (sc["storm_damage"] or sc["storm_token_bodies"]):
                    continue          # nothing this model can price; left in hand
                if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    continue
                copies = spells_cast_this_turn      # the count BEFORE this cast
                _note_cast(card)                    # ...which this then increments
                _resolve_storm(card, copies)
            _led_iter_end(13)

            # A PUMP SPELL IS NOT A BODY, A DRAW, A TUTOR OR A ROCK — so it fell
            # through every loop above, which is why Haze of Rage and every other
            # pump in the corpus contributed nothing to any damage figure. THE
            # CASTING PREDICATE SHIPS IN THE SAME COMMIT AS THE CHANNEL; this file
            # has documented six cards read perfectly and never played.
            #
            # Cast LAST in the main phase and only with attackers already out: a
            # pump on an empty board does nothing, and a pilot holds it until the
            # swing. Most expensive first, because the biggest pump is the one you
            # want when the mana is there.
            if model_combat and battlefield:
                for card in sorted((c for c in hand if _pump_castable(c)),
                                   key=lambda c: -reduced_cost(c, reductions, chosen_type)):
                    _led_iter(card, 14)
                    if card not in hand:
                        continue
                    if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    _resolve_pump(card)
                _led_iter_end(14)

            # A PERMANENT THAT ONLY DRAINS WAS NEVER CAST AT ALL.
            #
            # Every casting loop above this one selects on a channel: cards that
            # draw, cards that ramp, cards that make Treasure, and below, cards with
            # bodies. A card with none of those — Sanctum of Stone Fangs, Northern
            # Air Temple: not creatures, no draw, no mana — matched no loop and sat
            # in hand for ten turns.
            #
            # That is why zur-enchantress's two Shrines measured as EXACTLY nothing
            # when they were added: not because two Shrines are weak, but because
            # the model never put them on the battlefield. A synthetic library of
            # twenty of them drained 0.
            #
            # Cheapest-first, like every other loop here, and each arm guarded by
            # its own flag so a deck that has not opted in is byte-identical.
            #
            # THE FLEET AUDIT THAT FOUND THE REST. Sweeping every deck for cards
            # that feed an ACTIVE channel and match no casting predicate returned
            # four, on two decks, and both classes are here:
            #
            #   edgar-vampires  Ashnod's Altar, Altar of Dementia — free sacrifice
            #       outlets with no body. `free_sac_outlet` is set inside the BODIES
            #       loop, so an outlet that is not a creature could never register:
            #       the deck's engine ran on 2 of its 4 outlets and its redundancy
            #       read as half what it is.
            #
            #   zur-enchantress  Steel of the Godhead, Sheltered by Ghosts — Auras
            #       that GRANT lifelink. They feed the drain channel and matched
            #       nothing.
            def _engine_permanent(c):
                # A TAX ON THEIR DRAWS IS A PAYOFF, not a body (2026-11-04). `bodies` counts its
                # Treasure token, so Smothering Tithe waited in the last loop behind every cheap
                # creature: seen by turn ten in 54% of games and online in 12.8%.
                if model_treasures and c["creature_bodies"] == 0 and not c["is_land"] \
                        and c["treasure_trigger"] in ("opponent_draw_tax", "opponent_second_draw"):
                    return True
                if c["is_land"] or c["bodies"] > 0:
                    return False
                # CALL THE SPIRIT DRAGONS IS A KILL ON THE TABLE (2026-11-27): cast it.
                if c["engine"]["spirit_dragons_win"]:
                    return True
                # AN EXTRA LAND DROP WITH NO BODY (2026-12-17, Glarb): Exploration, Case of the
                # Locked Hothouse, Prismatic Undercurrents. Read on arrival since 2026-11-27, and
                # only a creature (Swordtooth, Azusa) was ever cast. Mirrored in `never_cast`.
                if c["engine"]["extra_land_drops"]:
                    return True
                # LANDS PLAYED FROM THE GRAVEYARD (2026-12-17, `model_lands`): Crucible of Worlds has
                # no body. Mirrored in `never_cast`.
                if model_lands and (c["engine"].get("land_yard") or {}).get("play"):
                    return True
                # A LANDFALL PAYOFF WITH NO BODY (Zendikar's Roil, `model_lands`): its arrival token
                # is struck under the declaration, so nothing else would cast it.
                if model_lands and c["engine"].get("landfall"):
                    return True
                # CHIMIL'S END-STEP DISCOVER (2026-11-27) is the card: cast it.
                if c["engine"]["end_step_discover"]:
                    return True
                # OMINOUS SEAS (2026-11-27): a counter per draw is the card: cast it.
                if c["engine"]["draw_counter_token"]:
                    return True
                # A TOKEN ANTHEM OR A TOKEN REPLACEMENT (Intangible Virtue, Divine Visitation) is
                # worth casting once the deck makes tokens, which every deck running one does.
                if c["engine"]["token_anthem"] or c["engine"]["token_replace"]:
                    return True
                # AN ENTRY-TRIGGER DOUBLER (Panharmonicon) once an entry payoff is out.
                if c["engine"]["etb_trigger_doubler"] and etb_engines:
                    return True
                # SNEAK ATTACK and a DRAGONSTORM are worth casting whenever they can be.
                if c["engine"]["sneak_attack"]:
                    return not sneak_attacks[0]     # one is enough: the {R} is the limit
                if c["engine"]["etb_discover_cap"]:
                    return True
                # MONSTROUS VORTEX (2026-12-15) is the card: cast it. Mirrored in `never_cast`.
                if c["engine"]["cast_power_discover"]:
                    return True
                # DESCENDANTS' PATH and ETALI'S FAVOR (2026-12-15): the upkeep cast and the entry
                # discover are the card. Etali's Favor's discover was read and the aura never
                # cast. Mirrored in `never_cast`.
                if c["engine"]["upkeep_reveal_cast"] or c["engine"]["etb_discover"]:
                    return True
                if model_drain and (any(c["drain"][k] for k in (
                        "payoff_equal", "payoff_fixed", "gain_recurring",
                        "gain_per_enchantment", "gain_per_creature",
                        "drain_recurring", "drain_per_enchantment",
                            "gain_team_counters", "gain_self_counter"))
                        or c["drain"]["lifelink"]):
                    return True
                # A DEATH ENGINE IS A PERMANENT TOO, and this is the third time
                # this exact gap has bitten: a card gains a modelled ability and the
                # CASTING predicate is not taught about it, so the model reads it
                # perfectly and never puts it on the table. The Meathook Massacre
                # went straight back into the never-cast bucket the moment its death
                # triggers started working.
                # ...AND `death_damage` MADE IT THE FOURTH TIME, on 2026-09-28, in
                # this very branch. The channel was added so Pashalik Mons and
                # Boggart Shenanigans would stop reading as blanks, and Boggart
                # Shenanigans — an enchantment with no body and no drain clause —
                # then matched no casting loop: the model priced its damage and never
                # put it on the table. `test_no_deck_computes_an_effect_it_never_gets
                # _to_apply` named it within the hour. Use `is_death_engine`, which is
                # the one predicate that knows every death payoff, instead of listing
                # the fields here and forgetting the next one.
                # ...AND UNDER model_sacrifice TOO (2026-11-06): the sweep registers a death
                # engine under either flag, so either must cast it. Meren declares sacrifice
                # without deaths, and The Meathook Massacre was read and never cast.
                if (model_deaths or model_sacrifice) and is_death_engine(c["death"]):
                    return True
                # A CLAMP IS A PERMANENT TOO (2026-11-07), in the same commit as the deaths it
                # causes: Skullclamp has no body, no mana and no channel of its own. Mirrored
                # in `model_coverage.never_cast`.
                if (commander_recursion or model_sacrifice) and (c.get("own_death") or {}).get("clamp"):
                    return True
                # A DISCARD TUTOR IS A PERMANENT TOO (Survival of the Fittest, 2026-11-07), in the
                # same commit as its activation; mirrored in `model_coverage.never_cast`.
                if commander_recursion and (c.get("yard") or {}).get("discard_tutor"):
                    return True
                # AN ATTACK ENABLER IS A PERMANENT TOO — the FOURTH time this gap
                # has bitten, and the worst of them, because it was a DEADLOCK. Four
                # of zur-enchantress's six enablers matched no casting loop,
                # including both one-mana ones, so the only route to an enabler was
                # the tutor — which needs an attack, which needs an enabler. The
                # model had made the deck unable to start its own engine.
                if attack_tutor and c["attack_enabler"]:
                    return True
                # MASS ANIMATION IS A BODY ENGINE, and a card that stands the whole
                # board up must be castable or it does nothing at all — the sixth
                # time this class has bitten.
                if model_combat and c["combat"]["mass_animate_threshold"]:
                    return True
                # A COMBAT-TRIGGER PERMANENT WITH NO BODY (2026-11-06): Sword of Fire and Ice,
                # Mask of Memory, Coastal Piracy. The trigger was read and registered on arrival,
                # and no loop ever cast the card -- the class this predicate keeps relearning.
                # Mirrored in `model_coverage.never_cast`.
                if model_combat and any(c["combat"][k] for k in (
                        "attack_draw", "attack_damage", "attack_mana", "attack_treasure",
                        # and an Equipment cast for its stats (Champion's Helm, Embercleave)
                        "equip_power", "equip_double_strike")):
                    return True
                # A DISCARD OR DRAW PAYOFF WITH NO BODY -- Improbable Alliance is
                # an enchantment that draws nothing and makes no mana -- is an
                # engine permanent, in the predicate in the same commit as the
                # channel, the eighth time this class has bitten.
                if model_discard and has_event_payoff(c.get("event")):
                    return True
                # A CAST-TOKEN ENGINE IS A BODY ENGINE. Sigil of the Empty Throne
                # has no body of its own, makes no mana and draws nothing, so
                # without this it sits in hand while its profile says what it would
                # have minted — the seventh time this class has bitten.
                if model_combat and c["cast_token"]:
                    return True
                # A COUNTER REPLACEMENT IS A PERMANENT TOO (2026-10-11), taught in
                # the same commit as the channel: Hardened Scales has no body, no
                # mana and no draw, and without this it reads perfectly and sits in
                # hand — the class this predicate has now caught nine times.
                if model_combat and (c["counter_mod"]["plus"] or c["counter_mod"]["times"] > 1):
                    return True
                # A DAMAGE REPLACEMENT with no body (Mechanized Warfare, Aether
                # Revolt) — the same class, the same commit as its channel.
                if (model_combat or model_discard) and c["damage_bonus"]["amount"]:
                    return True
                # THE ENGINES THAT WORK ON A CAST, AN EQUIP OR A LOYALTY ABILITY (2026-11-04), taught
                # with `engine_profile` and mirrored in `model_coverage.never_cast`: named in a
                # target group and read as seen, and never once on the table.
                _eng = c["engine"]
                if _eng["cast_token_x"] and (model_combat or model_draw):
                    return True
                if model_combat and (_eng["cast_team_pump"] or _eng["draw_pump"]
                                     or _eng["equip_haste"] is not None
                                     or _eng["cast_double_strike_cost"] is not None):
                    return True
                if model_draw and model_discard and (_eng["cast_loot"] or _eng["loyalty_loot"]):
                    return True
                if _eng["activation_discount"]:
                    return True
                # A COPY NEEDS SOMETHING WORTH COPYING. Mirrormade is taken once one is out.
                if _eng["copy_entry"] and _copy_target(_eng["copy_entry_any"]) is not None:
                    return True
                # A PERMANENT WHOSE VALUE IS BEING COUNTED BY SOMETHING ELSE.
                # Sanctum of Tranquil Light does almost nothing on its own — its job
                # is to be a SHRINE, so that the two cards reading "X is the number
                # of Shrines you control" see a bigger number. It feeds no channel,
                # so nothing would ever cast it, so the count it exists to raise
                # stayed low and the whole package measured worse than it is.
                #
                # Derived from the deck, not declared: if any card here scales with
                # a type, a permanent of that type is worth playing.
                if model_drain and scaled_types and not c["is_land"]:
                    tl = c["type_line"] or ""
                    if any(s in tl for s in scaled_types):
                        return True
                return bool(model_sacrifice and c["sac_outlet"])

            # THE LOOP'S OWN GATE HAD DRIFTED FROM ITS PREDICATE (2026-10-11).
            # `_engine_permanent` answers True for a discard payoff under
            # model_discard and for cast-token, mass-animate, counter and damage
            # replacements under model_combat, but this loop only ran under the four
            # channels below — so on sharknado (combat + discard + draw, none of the
            # four) Rhystic Study and Mind's Eye were read, called castable by
            # `model_coverage`, and never cast. Fleet check: those two were the only
            # cards it held back.
            # IT DRIFTED AGAIN (2026-12-17, Glarb): Exploration, Case of the Locked Hothouse and
            # Crucible of Worlds answer True with none of those six channels on, so on a deck with
            # none (glarb, hapatra, radagast, sisay, yawgmoth-swarm) they sat in hand all game. The
            # predicate alone decides now; it already carries every channel condition it needs.
            if any(_engine_permanent(c) for c in hand):
                for card in sorted((c for c in hand if _engine_permanent(c)),
                                   key=lambda c: reduced_cost(c, reductions, chosen_type)):
                    _led_iter(card, 15)
                    if card not in hand:      # a free cast's discard took it
                        continue
                    if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions),
                                 reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    _register_wheel(card)
                    _register_statics(card)
                    if card["engine"]["copy_entry"]:
                        _enter_as_copy(_copy_target(card["engine"]["copy_entry_any"]))
                    if card["engine"]["etb_discover_cap"]:
                        _discover(card["engine"]["etb_discover_cap"])
                    if card["engine"]["cast_power_discover"]:
                        cast_power_discovers.append(card["engine"]["cast_power_discover"])
                    if card["engine"]["etb_discover"]:
                        _discover(card["engine"]["etb_discover"]["n"])
                    battlefield_pips.append(card["pips"])
                    battlefield_types.append(card.get("type_line") or "")
                    # THREE PARALLEL LISTS AND THIS LOOP FED TWO OF THEM. Every
                    # permanent cast here — a drain payoff, a sac outlet, a death
                    # engine, an attack enabler — grew `battlefield_types` while
                    # `battlefield_mv` stood still, so the animate scan's
                    # `zip(battlefield_types, battlefield_mv)` paired a type line
                    # with ANOTHER card's mana value and then truncated at the
                    # shorter list, hiding every later permanent from animation
                    # entirely. It bites exactly the deck that has both halves:
                    # zur-enchantress runs model_drain AND model_commander_animate.
                    battlefield_mv.append(card["cmc"])
                    battlefield_rooms.append(dict(card["room"], open=False)
                                             if card["room"] else None)
                    if "Enchantment" in (card.get("type_line") or ""):
                        enchantments_entered += 1
                    # CAST-TRIGGERED BODIES, same door and the same rule: engines
                    # already in play only. `gate_kind` decides what is matched —
                    # a CARD TYPE against the type line (Sigil: any enchantment) or
                    # a creature SUBTYPE against the card's subtypes (eminence:
                    # Vampire). Matching a card type against subtypes is what made
                    # this channel invisible.
                    if model_combat or model_draw:   # `arrivals_matter` is bound at the other door only
                        _tl2 = card.get("type_line") or ""
                        for _eng in cast_token_engines:
                            if (_eng["subtype"] in _tl2 if _eng["gate_kind"] == "type"
                                    else _eng["subtype"] in card["subtypes"]):
                                _n = _eng["bodies"] * token_multiplier
                                for _ in range(_n):
                                    creature_entered(_eng["power"], turn, False, 1,
                                                     is_token=True)
                                bodies_cum += _n
                    if card["cast_token"]:
                        cast_token_engines.append(card["cast_token"])
                    # CAST-TRIGGERED DRAW fires here because in this model a
                    # permanent spell is CAST and ENTERS in the same step, so
                    # this door is every cast of one. Engines already in play
                    # only — a card does not trigger itself, and the registration
                    # below happens after this loop for exactly that reason.
                    if model_draw:
                        _tl = card.get("type_line") or ""
                        for _eng in draw_engines:
                            # gate first: a mana-value gate has no type gate
                            if (_eng["cast_draw_gate"] and not _eng["cast_draw_cost"]
                                    and _eng["cast_draw"] and _eng["cast_draw_gate"] in _tl):
                                draw_n(_eng["cast_draw"])
                    _cast_triggers(card["cmc"], card.get("type_line") or "",
                                   card["combat"]["power"] if card["combat"]["is_creature"] else 0,
                                   card["combat"]["is_creature"])
                    if model_discard and has_event_payoff(card.get("event")):
                        _payoff_arrives(card["event"])
                        first_right_card_turn = first_right_card_turn or turn
                    if model_treasures and card["treasure_trigger"] in (
                            "opponent_draw_tax", "opponent_second_draw"):
                        _treasure_engine_arrives(card["treasure_n"], card["treasure_trigger"])
                    if model_drain:
                        if any(card["drain"][k] for k in (
                                "payoff_equal", "payoff_fixed", "gain_recurring",
                                "gain_per_enchantment", "gain_per_creature",
                                "drain_recurring", "drain_per_enchantment",
                            "gain_team_counters", "gain_self_counter")):
                            drain_permanents.append(card["drain"])
                        # AN AURA GRANTS LIFELINK TO ONE CREATURE, so it is worth
                        # the power of the body you would put it on — the biggest
                        # one — and nothing at all with an empty board. Capped by
                        # total board power so two Auras cannot credit more life
                        # than the whole team can deal.
                        if card["drain"]["lifelink"] and battlefield:
                            best = max(p for p, *_ in battlefield)
                            total = sum(p for p, *_ in battlefield)
                            lifelink_power = min(lifelink_power + best, total)
                    if model_sacrifice:
                        if is_death_engine(card["death"]):
                            death_engines.append(card["death"])
                        if card["sac_outlet"] == "free":
                            free_sac_outlet = True
                            sac_mana_per = max(sac_mana_per, card["sac_mana"])
                            latch_src["free_sac"] += 1
                            latch_src["sac_mana"].append(card["sac_mana"])
                            if card["sac_consolidate"]:
                                consolidators.append(card["name"])
                    _register_own_death(card, enters=False)
                    if model_deaths:
                        # EVERY DEATH PAYOFF BELONGS HERE (2026-10-19) — see the
                        # body door above; `_deaths_after_combat` fires them all.
                        if is_death_engine(card["death"]):
                            death_drains.append(card["death"])
                        if card["death"]["gain_on_opponent_death"]:
                            opponent_death_gains.append(card["death"])
                        if card["death"]["opp_death_token"]:
                            opponent_death_replacers.append(card["death"]["opp_death_token"])
                    if card["attack_enabler"]:
                        attack_enabler_out = True
                        latch_src["attack_enabler"] += 1
                    if card["combat"]["mass_animate_threshold"]:
                        # THE EASIEST THRESHOLD WINS, not the last one drawn. Two
                        # cards in the corpus mass-animate and they do it
                        # independently: Opalescence at 1 (unconditional) and
                        # Starfield of Nyx at 5. Either one being satisfied stands
                        # the board up, so holding both must not be WORSE than
                        # holding the unconditional one alone — which is exactly
                        # what a plain assignment did, silently, whenever Starfield
                        # happened to resolve second.
                        _mat = card["combat"]["mass_animate_threshold"]
                        latch_src["mass_animate"].append(_mat)
                        mass_animate_threshold = (
                            _mat if not mass_animate_threshold
                            else min(mass_animate_threshold, _mat))
                    if model_drain:
                        d_ = card["drain"]
                        # PAYS ONCE, ON ENTRY — scaled by its own named type if it
                        # names one, counted on the board it is joining.
                        if d_["drain_etb"] or d_["gain_etb"]:
                            x_ = 1
                            if d_.get("devotion"):
                                # GRAY MERCHANT (2026-12-14): its devotion, itself included (its pips are on
                                # the battlefield list by now).
                                x_ = max(1, devotion_of(battlefield_pips, d_["devotion"]))
                            if d_["scales_with"]:
                                # Tokens count here too (2026-11-11), as at the cast door.
                                x_ = max(1, sum(1 for tl_ in battlefield_types
                                                if d_["scales_with"] in tl_),
                                         sum(1 for tl_ in creature_types
                                             if d_["scales_with"] in (tl_ or "")))
                            etb_drained += d_["drain_etb"] * x_
                            etb_gained += d_["gain_etb"] * x_
                        # And every permanent of a named type that lands afterwards
                        # pays the ones already out.
                        for prof_ in per_type_watchers:
                            if prof_["per_type"] in (card.get("type_line") or ""):
                                etb_drained += prof_["drain_per_type"]
                                etb_gained += prof_["gain_per_type"]
                        if d_["per_type"]:
                            per_type_watchers.append(d_)
                    # THE SPELL-COUNT ENGINES, registered where every other engine is.
                    # A card read perfectly and never registered is this file's
                    # documented failure; both registries are populated here.
                    sc_ = card["spell_count"]
                    if sc_["per_cast_damage"]:
                        per_cast_engines.append(sc_)
                    if sc_["magecraft_treasure"] or sc_.get("magecraft_draw"):
                        magecraft_engines.append(sc_)
                    cb_ = card["combat"]
                    if model_combat and cb_["team_haste"]:
                        haste_grants.append(cb_["team_haste"])
                    if cb_["team_counters_etb"]:
                        n_ = cb_["team_counters_etb"]
                        if n_ < 0:            # X = the count of its own named type
                            ty_ = cb_["team_counters_scale_type"] or ""
                            n_ = sum(1 for tl_ in battlefield_types if ty_ and ty_ in tl_)
                        team_anthem += apply_counter_mod(n_, counter_plus, counter_times)
                    if cb_["team_counters_scale_type"]:
                        team_anthem_on_type.append(
                            (cb_["team_counters_scale_type"], cb_["team_counters_per_type"]))
                    for ty_, per_ in team_anthem_on_type:
                        if ty_ in (card.get("type_line") or "") and cb_ is not card["combat"]:
                            team_anthem += apply_counter_mod(per_, counter_plus, counter_times)
                    # ITS COMBAT TRIGGER, registered at the door it was cast through
                    # (2026-11-06): an Equipment's hit, Coastal Piracy. The body door
                    # registers a creature's; this one registered none.
                    if model_combat and any(cb_[k] for k in (
                            "attack_mana", "attack_treasure", "attack_draw",
                            "attack_damage", "attack_token_bodies")):
                        combat_engines.append(cb_)
                    if model_combat and cb_["equip_cost"] is not None:
                        equipment_out.append(cb_)
                _led_iter_end(15)

            # A NONCREATURE ANTHEM IS CAST WHEN THERE IS A BOARD FOR IT, taught in the
            # same commit as the channel (the never-cast class, a ninth time): it
            # matches no other loop, so without this Glorious Anthem sits in hand.
            # Two bodies is the bar — below it the mana buys more on a body.
            if model_combat and len(battlefield) >= 2:
                for card in sorted((c for c in hand if not c["is_land"]
                                    and not c["combat"]["is_creature"]
                                    and c["combat"]["static_lord"]),
                                   key=lambda c: reduced_cost(c, reductions, chosen_type)):
                    _led_iter(card, 16)
                    if card not in hand:      # a free cast's discard took it
                        continue
                    if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    battlefield_pips.append(card["pips"])
                    battlefield_types.append(card.get("type_line") or "")
                    battlefield_mv.append(card["cmc"])
                    battlefield_rooms.append(None)
                    if "Enchantment" in (card.get("type_line") or ""):
                        enchantments_entered += 1
                    static_anthems.append(card["combat"]["static_lord"])
                    _register_wheel(card)
                    _register_statics(card)
                _led_iter_end(16)

            # Spend what's left on bodies, cheapest-first. Never a spell no mana may pay for
            # (Hogaak: convoke and delve, cast after combat below).
            # APPROACH OF THE SECOND SUN, a stated policy (2026-11-23): cast the moment the mana
            # pays for it, before any body -- the first cast puts it seventh from the top (its 7
            # life is not tracked), the second, from hand, wins. Unopposed like every kill here:
            # no counterspell, no discard, no "can't win" piece at the table.
            if model_approach and kill_turn is None:
                for card in [c for c in hand if c["approach"]]:
                    _led_iter(card, 17)
                    if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    if _countered(card):      # the cast counted; it is in the graveyard
                        if approach_first_turn is None:
                            approach_first_turn = turn
                        continue
                    if approach_first_turn is not None:
                        approach_win_turn = turn
                        kill_turn, kill_by = turn, "approach"
                        break
                    approach_first_turn = turn
                    _bn = next((c for c in hand if c["window"]["self_bounce"]), None)
                    if _bn is not None and spend(reduced_cost(_bn, reductions, chosen_type, pip_reductions), reduced_pips(_bn, pip_reductions, chosen_type), creature_wilds=_creature_wilds(_bn)):
                        _note_cast(_bn)
                        if _bn["bodies"] > 0 and "Creature" in (_bn["type_line"] or ""):
                            _resolve_body(_bn)
                        if _bn["window"]["bounce_draws"]:
                            draw_n(_bn["window"]["bounce_draws"])
                        hand.append(card)            # back in hand: the first cast counted
                        if spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                            _note_cast(card)
                            if _countered(card):
                                continue
                            approach_win_turn = turn
                            kill_turn, kill_by = turn, "approach"
                            break
                        continue
                    deck.insert(min(6, len(deck)), card)
                _led_iter_end(17)
            # A body that dies as it enters is held until Meren is out (2026-11-23): before her,
            # its death pays nothing. Mirrored in `model_coverage.never_cast`'s note.
            for card in sorted((c for c in hand if c["bodies"] > 0
                                and not (c.get("own_death") or {}).get("no_mana")
                                and not (commander_recursion and commander_turn is None
                                         and (c.get("own_death") or {}).get("dies_on_entry"))),
                               key=lambda c: reduced_cost(c, reductions, chosen_type)):
                _led_iter(card, 18)
                if card not in hand:      # a free cast's discard took it
                    continue
                if spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    bodies_cum += card["creature_bodies"] if model_combat else card["bodies"]
                    _note_cast(card)
                    _resolve_body(card)
                elif (model_combat and card["engine"]["warp"]
                      and card["combat"]["team_combat_draw"]
                      and any(_e[0] > 0 and (_e[1] < turn or _e[2]) for _e in battlefield)
                      and spend(card["engine"]["warp"]["cost"], card["engine"]["warp"]["pips"], creature_wilds=_creature_wilds(card))):
                    # WARP, A STATED POLICY (2026-12-07): the full cost is out of reach, so a
                    # pilot warps it -- only a card whose value lands THIS turn (Starwinder's draw
                    # on the hit) and only with a creature that can swing. Cheapest-first, so the
                    # bodies that cost less were paid for before it. It leaves at the end step.
                    # A floor: the other warp cards (an entry trigger for a turn) are not warped,
                    # and no cost reduction reaches a warp cost.
                    bodies_cum += card["creature_bodies"] if model_combat else card["bodies"]
                    _note_cast(card)
                    _resolve_body(card)
                    warped_this_turn.append(card)
            _led_iter_end(18)
            # A WARPED CARD IN EXILE IS CAST FOR ITS MANA COST on a later turn (CR 702.185a), when
            # the mana pays for it -- a 7/7 that stays this time.
            for card in list(warp_exile):
                _led_iter(card, 19)
                if spend(reduced_cost(card, reductions, chosen_type, pip_reductions),
                         reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    warp_exile.remove(card)
                    hand.append(card)
                    bodies_cum += card["creature_bodies"] if model_combat else card["bodies"]
                    _note_cast(card)
                    _resolve_body(card)
            _led_iter_end(19)

            # CASCADE, CAST FOR THE CASCADE. A cascade card that is a body, a pump
            # or anything else a loop above selects was cast there, and its
            # cascade fired in `_note_cast`. What is LEFT is a card whose only
            # effect this model can price IS the cascade — Demonic Dread, Captured
            # Sunlight, Ardent Plea, Bituminous Blast — and without this loop it
            # would be read and never cast, the failure this file has documented
            # nine times. THE CASTING PREDICATE SHIPS WITH THE CHANNEL.
            #
            # Last, on what is left, most expensive first (a bigger spell cascades
            # into a bigger hit), and after the storm loop, so it adds nothing to
            # this turn's storm count — understated, the safe direction. An
            # interaction spell is cast too: at a real table its target exists
            # (a goldfish has no opponent's creature to Blast), and the cascade is
            # what it is played for. A noncreature permanent joins the
            # battlefield's parallel lists like the anthem loop's.
            for card in sorted((c for c in hand if c["cascade"] and not c["is_land"]),
                               key=lambda c: -reduced_cost(c, reductions, chosen_type)):
                _led_iter(card, 20)
                if card not in hand:
                    continue
                if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    continue
                if card["bodies"] > 0:
                    bodies_cum += card["creature_bodies"] if model_combat else card["bodies"]
                    _note_cast(card)
                    _resolve_body(card)
                    continue
                _note_cast(card)
                _tl = card.get("type_line") or ""
                if "Instant" not in _tl and "Sorcery" not in _tl:
                    battlefield_pips.append(card["pips"])
                    battlefield_types.append(_tl)
                    battlefield_mv.append(card["cmc"])
                    battlefield_rooms.append(None)
                    if "Enchantment" in _tl:
                        enchantments_entered += 1
                    _register_wheel(card)
                    _register_statics(card)
            _led_iter_end(20)


        def _can_tap(name):
            """The row a {T} ability belongs to, or None: it must be on the battlefield,
            untapped, and not summoning sick (CR 302.6). A haste creature may tap the turn it
            lands; a noncreature has no row and no sickness, and answers -1."""
            for i, e in enumerate(battlefield):
                if e[12] and e[12]["name"] == name and not e[7]:
                    if e[1] < turn or e[2]:
                        return i
            return None

        def _attack_worth(i):
            """What this creature would swing for, near enough: its power as the attack reads it."""
            return battlefield[i][0] + team_anthem + _lord_bonuses()[i] + turn_pump

        def _tap_for_loot(i):
            """A {T} LOOT AGAINST AN ATTACK (2026-11-04). Mary Read and Anne Bonny looted and
            swung every turn; she has no vigilance, so she does one. Policy: loot when the card
            it pays through is worth at least her swing, each point of damage or counter a
            discard and a draw pay counted as a point. Vigilance (Kitsa) gets both."""
            if battlefield[i][12]["vigilance"]:
                return True
            value = sum(_e["per_discard_damage"] + _e["per_discard_counter"]
                        + _e["per_draw_damage"] + _e["per_draw_counter"]
                        for _e in event_payoff_permanents)
            return value >= _attack_worth(i) or _digging()

        def _pop_own_row(name):
            """A COST THAT EATS ITS OWN SOURCE TAKES THE BODY WITH IT, and only that body. This
            matched on power: Magus of the Wheel's sacrifice could pop a 3/3 commander."""
            for i, e in enumerate(battlefield):
                if e[12] and e[12]["name"] == name:
                    battlefield.pop(i)
                    creature_types.pop(i)
                    creature_flying.pop(i)
                    return

        def _hand_is_next_turns():
            """WITH NOTHING ON THE TABLE TO PAY, A WHEEL WAITS FOR WHAT IS ABOUT TO LAND (2026-11-04).
            The thin-hand clause threw away a Tithe on turn three to draw seven with no payoff
            out, and a commander on curve the same way: next turn's mana can pay them. Once a
            payoff is out the wheel is the play, and digging is the exception as ever."""
            if _wheel_payoffs() or _digging():
                return False
            _next = (lands_in_play * (1 + land_mana_bonus) + rock_production + treasures
                     + (1 if any(c["is_land"] for c in hand) else 0))
            if commander_turn is None and commander_cmc + commander_tax <= _next:
                return True
            return any(not c["is_land"] and not c["draw"]["wheel_draws"]
                       and reduced_cost(c, reductions, chosen_type) <= _next for c in hand)

        def _fire_wheels():
            """THE WHEELS: the spells and the one a permanent carries. One gate, `_wheel_castable`,
            and the hand has been spent before it is asked (2026-11-04)."""
            if not (model_discard and model_draw) or _hand_is_next_turns():
                return
            _fire_engine_wheels()
            _regrow_wheel()
            for card in sorted((c for c in hand if not c["is_land"] and c["draw"]["wheel_draws"]),
                               key=lambda c: reduced_cost(c, reductions, chosen_type)):
                _led_iter(card, 21)
                if card not in hand:
                    continue
                if not _wheel_castable(sum(1 for c in hand if not c["is_land"]) - 1):
                    continue          # the hand is worth more than seven fresh cards
                if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    continue
                _note_cast(card)
                _copy_spell(card)
                _resolve_draw(card)
            _led_iter_end(21)
            # A WHEEL IN THE GRAVEYARD IS A WHEEL (Shattered Perception), a loot a loot (Faithless
            # Looting), 2026-11-04. The gates are the same; the card goes to exile, so `_note_cast`
            # does not put it back. Other flashback spells are not cast from there: a floor.
            for card in sorted((c for c in flashback_yard
                                if c["draw"]["wheel_draws"] or c["draw"]["spell_draw"]),
                               key=lambda c: c["engine"]["flashback"]["cost"]):
                _led_iter(card, 22)
                if card["draw"]["wheel_draws"]:
                    if not _wheel_castable(sum(1 for c in hand if not c["is_land"])):
                        continue
                elif not _loot_ok():
                    continue
                if not spend(card["engine"]["flashback"]["cost"],
                             card["engine"]["flashback"]["pips"], creature_wilds=_creature_wilds(card)):
                    continue
                flashback_yard.remove(card)
                # IT LEAVES THE GRAVEYARD (exiled): the card itself, or the one a grant copied.
                _orig = next((y for g, y in granted_flashback if g is card), card)
                if any(y is _orig for y in yard_spell_cards):
                    yard_spell_cards[:] = [y for y in yard_spell_cards if y is not _orig]
                hand.append(card)
                _note_cast(card, from_yard=True)
                if card["draw"]["wheel_draws"]:
                    _copy_spell(card)
                _resolve_draw(card)
            _led_iter_end(22)

        def _regrow_wheel():
            """PROFESSOR ZEI (2026-11-26): "{1}, {T}, Sacrifice ~: Return target instant or sorcery
            card from your graveyard to your hand. Activate only during your turn." POLICY,
            AUTHORED: with no wheel in hand and one in the graveyard, a pilot sacrifices a copier
            that can tap to bring back the cheapest wheel, and only when the mana left after the
            activation still casts it this turn. Any other spell regrown is not modelled: a floor."""
            if not spell_regrowers or any(c["draw"]["wheel_draws"] for c in hand):
                return
            _yw = [y for y in yard_spell_cards if y["draw"]["wheel_draws"]]
            if not _yw:
                return
            _w = min(_yw, key=lambda c: reduced_cost(c, reductions, chosen_type))
            for _rg in list(spell_regrowers):
                if _can_tap(_rg["name"]) is None:
                    continue
                if pool + treasures < _rg["cost"] + reduced_cost(_w, reductions, chosen_type):
                    return
                if not spend(_rg["cost"]):
                    return
                spell_regrowers.remove(_rg)
                _pop_own_row(_rg["name"])
                # Its other abilities leave with it (Zei's loot).
                bought_draws[:] = [b for b in bought_draws if b["name"] != _rg["name"]]
                yard_spell_cards[:] = [y for y in yard_spell_cards if y is not _w]
                flashback_yard[:] = [f for f in flashback_yard if f is not _w]
                hand.append(dict(_w))
                return

        def _copy_spell(card):
            """LEAGUE GUILDMAGE (2026-11-26): "{X}{R}, {T}: Copy target instant or sorcery spell you
            control with mana value X." The copy goes on the stack above the wheel and resolves
            first, so the wheel resolves twice: every discard and every draw happens again, and
            the opponents refill twice. A copy is not a cast (no cast triggers, no cascade, no
            storm), but magecraft says "cast or copy". POLICY, AUTHORED: a pilot copies every wheel
            they can pay for, with a copier that can tap (untapped, not summoning sick). Copying a
            draw spell or anything else is not modelled: a floor."""
            if not spell_copiers:
                return
            for _sc in spell_copiers:
                _row = _can_tap(_sc["name"])
                if _row is None:
                    continue
                if not spend(int(card["cmc"]) + len(_sc["pips"]), _sc["pips"] or None, creature_wilds=_creature_wilds(card)):
                    return
                if not battlefield[_row][12]["vigilance"]:
                    _e = battlefield[_row]
                    battlefield[_row] = _e[:7] + (True,) + _e[8:]
                _magecraft(1)
                _resolve_draw(card)
                return

        def _fire_engine_wheels():
            """THE WHEEL THAT IS ALREADY ON THE TABLE (the comment above `_can_tap`'s block)."""
            nonlocal opponent_draws_this_turn
            for _we in list(wheel_engines):
                _wp = _we["draw"]
                if not _wheel_castable(sum(1 for c in hand if not c["is_land"])):
                    continue
                # A {T} COST TAPS IT (2026-11-04): Jace's Archivist never tapped, so he wheeled
                # and swung every turn. And it cannot fire the turn he lands: the old placement
                # gave that for free, before the casting loops, and this one does not.
                _row = None
                if _wp["activated_wheel_taps"] and _we["is_creature"]:
                    _row = _can_tap(_we["name"])
                    if _row is None:
                        continue
                if not spend(_act_cost(_wp["activated_wheel_cost"]),
                             _wp["activated_wheel_pips"]):
                    continue
                if _row is not None:
                    _e = battlefield[_row]
                    battlefield[_row] = _e[:7] + (True,) + _e[8:]
                _held = len(hand)
                _note_wheel()
                discard_n(0, everything=True,
                          shuffled=_wp["activated_wheel_shuffles"])
                _an, _theirs = _wheel_counts(_held, _wp["activated_wheel"],
                                             _wp["activated_wheel_greatest"])
                draw_n(_an)
                opponent_draws_this_turn += _theirs   # symmetrical, as above
                _tax_opponent_draws()
                if not _wp["activated_wheel_once"]:
                    continue
                wheel_engines.remove(_we)
                # A COST THAT EATS ITS OWN SOURCE TAKES THE BODY WITH IT. Magus of the Wheel and
                # Whirlpool Warrior both say "Sacrifice this creature", and leaving a 3/3 on the
                # board after it has been sacrificed is the over-credit that the sacrifice
                # channel already learned to avoid.
                if _wp["activated_wheel_sacs_self"] and _we["is_creature"]:
                    _pop_own_row(_we["name"])

        # SNEAK ATTACK (2026-11-28): BEFORE the main phase spends it (a pilot holds the {R}), each {R} puts the biggest
        # creature still in hand onto the battlefield with haste; it dies at the end step. Its
        # body swings and the entry triggers already out fire; its own text is not read, a floor.
        # A STATED POLICY: only a creature out of reach -- more than two mana past next turn's -- or
        # anything on the last turn played. Sneaking a Dragon
        # the deck casts next turn throws it away at the end step (six copies read 46.5 damage @T10
        # against 66.0 for blanks before). Requiring an entry payoff out as well left it firing in
        # 3 of 300 games (2026-11-28).
        if sneak_attacks[0] and model_combat:
            _red = [frozenset("R")]
            _next_mana = lands_in_play * (1 + land_mana_bonus) + rock_production + treasures + 1
            while True:
                _ci = max((i for i, c in enumerate(hand) if c["combat"]["is_creature"]
                           and (c["cmc"] > _next_mana + 2 or turn == max_turn)),
                          key=lambda i: hand[i]["combat"]["power"], default=None)
                if _ci is None or not spend(1, _red):
                    break
                _sn = hand.pop(_ci)
                _sc = _sn["combat"]
                _tl = _sn.get("type_line") or ""
                seen.add(_sn["name"])
                creature_entered(_sc["power"], turn, True, 2 if _sc["double_strike"] else 1,
                                 toughness=_sc["toughness"], is_legendary="Legendary" in _tl,
                                 type_line=_tl, flying=_sc["flying"], temporary=True,
                                 attack_gate=_sc.get("attack_gate"))
                bodies_cum += 1
                _to_yard([_sn])

        # A SPELL OFF THE TOP (2026-12-17, Glarb: mana value 4 or greater): the top card joins the
        # main phase as if in hand; uncast, it goes back on top. Cast, the next top is offered, as
        # many times as the main phase pays for (each offer is a card the library gave).
        # Copies of a card are ONE object here, so "is it still in hand?" is a count of that
        # object before and after the main phase, never an identity test.
        def _offer_top():
            if deck and _top_castable(deck[0]):
                _o = deck.pop(0)
                hand.insert(0, _o)      # first among equals: the pilot casts the top card first
                return (_o, sum(1 for c in hand if c is _o))
            return None

        def _settle_top(offer):
            nonlocal gained_free
            if offer is None:
                return False
            _o, _n = offer
            if sum(1 for c in hand if c is _o) >= _n:
                hand.pop(next(i for i, c in enumerate(hand) if c is _o))
                deck.insert(0, _o)
                return False
            casts_from_top[0] += 1
            gained_free += 1
            return True

        def _settle_landfalls():
            """PAY THE LAND EVENTS (`model_lands`, 2026-12-17): each payoff on the battlefield, per
            event of its kind -- a token, a card, life lost by the one measured opponent, mana this
            turn, a mill, +1/+1 counters on a type or on itself. Ancient Greenwarden makes each
            landfall trigger twice. Field of the Dead waits for seven land names (a cracked fetch
            counts as one new name each, up to three: what it finds is not tracked)."""
            nonlocal bodies_cum, pool
            if not model_lands:
                for _k in lf_q:
                    lf_q[_k] = 0
                return
            for _cnt, _spec in pending_plants:
                for _ in range(_cnt * token_multiplier):
                    creature_entered(_spec["power"], turn, False, 1, is_token=True,
                                     toughness=_spec["toughness"], type_line="Creature — " + _spec["type"],
                                     info={"name": _spec["type"] + " token", "scales": None, "prowess": 0,
                                           "vigilance": False, "lf_token": _spec["type"]})
                    bodies_cum += 1
                    lf_paid["tokens"] += 1
            pending_plants.clear()
            if not any(lf_q.values()):
                return
            # Without `model_combat` no creature has a row on the battlefield, so a payoff that
            # arrived stays, as an extra land drop's static does; with it, a dead one stops paying.
            _srcs = [c for c in permanents_in_play if c["engine"].get("landfall")
                     and (_on_board(c) or not model_combat)]
            _srcs += [c for c in _lands_played if c["engine"].get("landfall")
                      and not c["experience"]["fetch_landfall"]]
            _mult = 1 + sum(1 for c in _srcs if c["engine"]["landfall"]["doubler"])
            _names = (len({c["name"] for c in _lands_played if not c["experience"]["fetch_landfall"]})
                      + min(3, sum(1 for c in _lands_played if c["experience"]["fetch_landfall"])))
            for _c in _srcs:
                for _tr in _c["engine"]["landfall"]["triggers"]:
                    _k = lf_q[_tr["on"]] * (_mult if _tr["on"] == "landfall" else 1)
                    if not _k or (_tr["names"] and _names < _tr["names"]):
                        continue
                    if _tr["token"]:
                        _tk = _tr["token"]
                        for _ in range(_k * _tk["n"] * token_multiplier):
                            creature_entered(_tk["power"], turn, False, 1, is_token=True,
                                             toughness=_tk["toughness"], type_line="Creature — " + _tk["type"],
                                             info={"name": _tk["type"] + " token", "scales": None,
                                                   "prowess": 0, "vigilance": False,
                                                   "lf_token": _tk["type"]})
                            bodies_cum += 1
                            lf_paid["tokens"] += 1
                    if _tr["draw"]:
                        draw_n(_k * _tr["draw"])
                        lf_paid["draws"] += _k * _tr["draw"]
                    if _tr["drain"]:
                        landfall_drain[0] += _k * _tr["drain"]
                        lf_paid["drain"] += _k * _tr["drain"]
                    if _tr["mana"]:
                        pool += _k * _tr["mana"]
                        _add = [frozenset("WUBRG")] * (_k * _tr["mana"])
                        sources.extend(_add)
                        ritual_sources.extend(_add)
                        lf_paid["mana"] += _k * _tr["mana"]
                    if _tr["mill"]:
                        _mill = deck[:_k * _tr["mill"]]
                        del deck[:len(_mill)]
                        _to_yard(_mill, discarded=False)
                    for _i, _e in enumerate(battlefield):
                        _inf = _e[12] if len(_e) > 12 else None
                        if not _inf:
                            continue
                        if _tr["pump"] and _inf.get("lf_token") == _tr["pump"]:
                            battlefield[_i] = (_e[0] + _k,) + tuple(_e[1:])
                        elif _tr["self_counters"] and _inf.get("card") is _c:
                            battlefield[_i] = (_e[0] + _k * _tr["self_counters"],) + tuple(_e[1:])
            for _k in lf_q:
                lf_q[_k] = 0

        _settle_landfalls()
        # LIFE FROM THE LOAM (`model_lands`): cast when the graveyard holds a land, for up to its N
        # land cards back to hand (fetches first), each a card gained; the spell goes to the yard.
        # Its dredge is not modelled (a floor). The lands it returns wait for next turn's drops.
        if model_lands and yard_lands:
            for _lc in [c for c in hand if (c["engine"].get("land_yard") or {}).get("regrowth")]:
                if not yard_lands or not spend(int(_lc["cmc"]), _lc.get("pips")):
                    continue
                _note_cast(_lc)      # out of hand, a spell cast, into the graveyard
                yard_lands.sort(key=lambda c: not c["experience"]["fetch_landfall"])
                _back = yard_lands[:_lc["engine"]["land_yard"]["regrowth"]]
                del yard_lands[:len(_back)]
                hand.extend(_back)
                gained_free += len(_back)
                if _back:
                    lf_q["yard_leave"] += 1
        _top_offer = _offer_top()
        if _digging() and (model_draw and model_discard):
            _fire_wheels()
        _deploy()
        _fire_wheels()
        _deploy()
        for _ in range(4):
            if not _settle_top(_top_offer):
                break
            _top_offer = _offer_top()
            if _top_offer is None:
                break
            _deploy()
        else:
            _settle_top(_top_offer)
        # THE BIG TURN (`model_lands`, `MASS_RETURN_MIN`): a mass return cast or sacrificed for once
        # the graveyard holds enough lands, after the casts above.
        if model_lands and len(yard_lands) >= MASS_RETURN_MIN:
            for _rc in [c for c in hand if (c["engine"].get("land_return") or {}).get("when") == "cast"]:
                if len(yard_lands) < MASS_RETURN_MIN or not spend(int(_rc["cmc"]), _rc.get("pips")):
                    continue
                _note_cast(_rc)      # out of hand, a spell cast, into the graveyard
                _return_lands(_rc["engine"]["land_return"]["all"])
            for _rc in [c for c in permanents_in_play
                        if (c["engine"].get("land_return") or {}).get("when") == "sac"]:
                _cost = _rc["engine"]["land_return"]["sac_cost"]
                if not _cost or len(yard_lands) < MASS_RETURN_MIN or (model_combat and not _on_board(_rc)) \
                        or not spend(_cost["generic"] + len(_cost["pips"]),
                                     [frozenset(_p) for _p in _cost["pips"]]):
                    continue
                permanents_in_play.pop(next(i for i, c in enumerate(permanents_in_play) if c is _rc))
                _row = next((i for i, _e in enumerate(battlefield) if len(_e) > 12 and _e[12]
                             and _e[12].get("card") is _rc), None)
                if _row is not None:
                    battlefield.pop(_row)
                    creature_types.pop(_row)
                    creature_flying.pop(_row)
                _return_lands(_rc["engine"]["land_return"]["all"])
        _settle_landfalls()


        # ── X SPELLS: the mana sink, cast LAST with whatever is left ─────
        #
        # Deliberately after every other loop, because that is how the card is
        # played and because it makes the channel CONSERVATIVE: an X spell here
        # can only ever spend mana nothing else wanted. A loop placed earlier
        # would have eaten the whole pool and starved the board.
        #
        # `cmc` is the fixed part (Scryfall counts {X} as zero) and
        # `x_draw_multiplier` is how many {X} symbols the cost carries, so
        # {X}{X}{U}{U} buys one card per two mana. Largest X first: with two in
        # hand the deck casts the one that draws more, and the second is left
        # for a later turn rather than cast for nothing.
        # A SYMMETRIC X DRAW IS A DIFFERENT CARD (2026-11-04): Prosperity hands the table X each, so
        # it waits for something that pays on their draws, and then those draws are paid for.
        def _table_draws_pay():
            return bool(any(_e["per_opponent_draw_damage"] or _e["per_opponent_draw_our_draw"]
                            or _e["opponent_second_draw_our_draw"]
                            for _e in event_payoff_permanents)
                        or any(_r["trigger"] in ("opponent_draw_tax", "opponent_second_draw")
                               for _r in treasure_engines))

        if model_draw:
            while True:
                _avail = pool + treasures
                _best, _bx = None, 0
                for _c in hand:
                    _m = _c["draw"]["x_draw_multiplier"]
                    if not _m or (_c["draw"]["x_draw_each_player"] and not _table_draws_pay()):
                        continue
                    _x = (_avail - _c["cmc"]) // _m
                    if _x > _bx:
                        _best, _bx = _c, _x
                if _best is None or _bx < X_DRAW_MIN:
                    break
                _cost = _best["cmc"] + _bx * _best["draw"]["x_draw_multiplier"]
                if not spend(_cost, _best["pips"]):
                    break
                _note_cast(_best)
                draw_n(max(0, _bx - _best["draw"]["x_draw_discard"]))
                if _best["draw"]["x_draw_each_player"]:
                    opponent_draws_this_turn += _bx
                    _tax_opponent_draws()

        # ── MANA INTO CARDS ─────────────────────────────────────────────
        #
        # WELL OF LOST DREAMS WITH A LIFE-PER-DRAW CARD (Shabraz): every {1} is a card,
        # that card is a counter, and its life gain arms the next payment (rules checked
        # 2026-11-04: CR 603.5, 118.12, 119.9, 605.3a). `draw_n` applies a doubler, so
        # Bard or Teferi's Ageless Insight make it two cards a mana. Spends what is left,
        # Treasure included, for the reason the block below gives. CONSERVATIVE on the
        # seed: both pieces must have been out at the end of LAST turn, so this turn's
        # draw step armed it; a pair arriving mid-turn waits. It stops at
        # `LIFE_CHAIN_LIBRARY_FLOOR`, because the pilot chooses to stop and a goldfish
        # that decks itself on a may-pay is not a reading of anything.
        if model_draw and life_chain_armed:
            while len(deck) > LIFE_CHAIN_LIBRARY_FLOOR and spend(1):
                draw_n(1)
        life_chain_armed = bool(life_paid_draws and any(
            _e["per_draw_gain"] for _e in event_payoff_permanents))

        # ── BLOOD, AND THE DRAWS YOU BUY ────────────────────────────────
        #
        # LAST, ON WHAT IS LEFT, for the same reason the X spells above are:
        # a loop placed earlier eats the pool and starves the board, and
        # spending only the leftovers makes the channel CONSERVATIVE. A real
        # pilot cracks a Blood early to dig for a land; this model cannot, and
        # understates in the direction every other choice in this file does.
        #
        # WHY BLOOD IS WORTH A CHANNEL AT ALL, since it draws no cards on net:
        # one leaves the hand and one arrives, so the card economy is flat and
        # the EVENTS are the whole point. A deck whose commanders charge for a
        # discard and for a draw is paid twice for every token it cracks, which
        # is why this arrived for sharknado and not for anybody else.
        #
        # REPEATABLE, AND THE STOP IS STATED (2026-11-04). This fired once per engine per
        # turn, so Faerie Mastermind with fifteen spare mana drew one card and the Tithe +
        # Mastermind + Bard line could not be seen. An activation now runs until one of:
        #   MANA     untapped mana pays for it. TREASURE pays the first of each engine, as it
        #            always did, and a repeat only where Smothering Tithe is out: there the
        #            activation makes Treasure back, at the AUTHORED `TITHE_PAY_RATE`.
        #   LIBRARY  `LIFE_CHAIN_LIBRARY_FLOOR` cards stay in it: a pilot stops, and decking
        #            himself on a may-pay is not a line.
        #   HAND     it stops at seven cards, unless the draw is being paid for by a per-draw
        #            or per-opponent-draw payoff (Shabraz, Crawler, Needlehead, Sphinx), or the
        #            limit is off: then the cards are the point and cleanup pays Brallin.
        #   {T}      once a turn, by `_can_tap` and `_tap_for_loot`.
        # A SYMMETRIC DRAW IS NOT FREE: "each player draws" hands the table cards, so it runs
        # only while something pays for their half or ours.
        #
        # THE FLOOR: what these draws find is not castable this turn, wheel Treasure and engine
        # draws arrive after casting, and an activation's Treasure can pay only for more
        # activations.
        def _draw_is_paid():
            return any(_e["per_draw_damage"] or _e["per_draw_counter"]
                       or _e["per_opponent_draw_damage"] or _e["per_opponent_draw_our_draw"]
                       or _e["opponent_second_draw_our_draw"]
                       for _e in event_payoff_permanents)

        def _tithe_out():
            return any(_r["trigger"] == "opponent_draw_tax" for _r in treasure_engines)

        def _one_activation(_de, tapped_once, repeat):
            """One go of a bought draw. True if it fired."""
            nonlocal opponent_draws_this_turn, opponent_activated_draws, opponent_one_seat_draws
            nonlocal artifact_sacs_this_turn, artifact_sacs, rock_production, lands_in_play
            nonlocal pool, draw_life_paid
            _dp = _de["draw"]
            _players = _dp["activated_draw_players"]
            if _dp["activated_draw_discards"] and not model_discard:
                return False
            # A DRAW PAID WITH LIFE (2026-12-14), the pilot's policy in config: never below
            # LIFE_PAID_FLOOR, and a refill of three or more only once the hand is nearly empty.
            _life = _dp.get("activated_draw_life", 0)
            if _life:
                if (sac_life_paid + draw_life_paid + _life
                        > GOLDFISH_OPPONENT_LIFE - LIFE_PAID_FLOOR):
                    return False
                if _dp["activated_draw"] >= 3 and len(hand) > LIFE_REFILL_HAND_MAX:
                    return False
            if _dp["activated_draw_discards"] and not hand:
                return False
            if len(deck) <= LIFE_CHAIN_LIBRARY_FLOOR:
                return False
            if len(hand) >= 7 and not (hand_limit_off or _draw_is_paid()):
                return False
            if _players and not (_draw_is_paid() or _tithe_out()):
                return False
            # A DISCARD IN THE COST OR THE RIDER IS A LOOT, and it keeps the loot's rule.
            if _dp["activated_draw_discards"] and not _dp["activated_draw_sacs_self"] \
                    and not _loot_ok() and not blood:
                return False
            _cost = _act_cost(_dp["activated_draw_cost"])
            # X IS BOUGHT WITH WHAT THE TURN LEFT (2026-12-13, Folio of Fancies' {X}{X}): the
            # largest X the untapped mana pays, and not below `X_DRAW_MIN`, the floor every X
            # draw in this model keeps (an X of one is a card for two mana and a seat's card).
            _n_draw = _dp["activated_draw"]
            if _dp.get("activated_draw_x"):
                _n_draw = (pool - _cost) // _dp["activated_draw_x"]
                if _n_draw < X_DRAW_MIN:
                    return False
                _cost += _n_draw * _dp["activated_draw_x"]
            # A ROCK OR A LAND THAT EATS ITSELF (Mind Stone, Fiery Islet): only once the deck
            # has the mana to spare and nothing in hand wants it (ROCK_SAC_MIN_MANA, AUTHORED),
            # and it must be untapped, so its own mana is not in the pool that pays.
            _self_mana = 0
            if _dp["activated_draw_sacs_self"] and not _de["is_creature"] \
                    and (_de["produces"] or _de["is_land"]):
                _self_mana = 1 if _de["is_land"] else _de["produces"]
                _left = (lands_in_play * (1 + land_mana_bonus) + rock_production) - _self_mana
                if _left < ROCK_SAC_MIN_MANA or pool < _cost + _self_mana:
                    return False
                if any(not c["is_land"] and c["cmc"] <= _left + 1 for c in hand):
                    return False
            # {T} IS ONCE A TURN ON ANY PERMANENT (2026-11-04). The noncreature has no row to tap,
            # and the repeat loop read Jayemdae Tome as four draws off sixteen mana.
            _row = None
            if _dp["activated_draw_taps"]:
                if _de["name"] in tapped_once:
                    return False
                if _de["is_creature"]:
                    _row = _can_tap(_de["name"])
                    if _row is None or not _tap_for_loot(_row):
                        return False
            # "ACTIVATE ONLY IF THIS CREATURE IS ATTACKING" (Glint-Horn): the body must be able
            # to attack this turn. Spent here, read at the end of the main phase like the rest.
            if _dp["activated_draw_needs_attack"]:
                _i = next((i for i, e in enumerate(battlefield)
                           if e[12] and e[12]["name"] == _de["name"]), None)
                if _i is None or battlefield[_i][7] or not (battlefield[_i][1] < turn
                                                            or battlefield[_i][2]):
                    return False
            if repeat and not _tithe_out() and pool < _cost:
                return False
            if not spend(_cost, _dp["activated_draw_pips"]):
                return False
            if _dp["activated_draw_taps"]:
                tapped_once.add(_de["name"])
            if _row is not None:
                if not battlefield[_row][12]["vigilance"]:
                    _e = battlefield[_row]
                    battlefield[_row] = _e[:7] + (True,) + _e[8:]
            draw_life_paid += _life
            if _dp["activated_draw_discards"]:
                discard_n(_dp["activated_draw_discards"])
            draw_n(_n_draw)
            if _players == "each":
                opponent_draws_this_turn += _n_draw
                opponent_activated_draws += _n_draw
            elif _players == "two":
                # "Two target players": ourselves and one seat, and that seat is one draw.
                opponent_one_seat_draws += _n_draw
            if _players:
                _tax_opponent_draws()
            if _dp["activated_draw_sacs_self"] and not _de["is_creature"]:
                # Mind Stone, Commander's Sphere, a Blood token: the cost
                # ate an ARTIFACT, which is the event Jaws charges for.
                if not _de["is_land"]:
                    artifact_sacs_this_turn += 1
                    artifact_sacs += 1
                if _self_mana:
                    pool -= _self_mana
                    if _de["is_land"]:
                        lands_in_play -= 1
                    else:
                        rock_production -= _self_mana
                    _gone = _de["colors"] or frozenset()
                    for _ in range(_self_mana):
                        if _gone in sources:
                            sources.remove(_gone)
            if _dp["activated_draw_once"]:
                bought_draws.remove(_de)
                # A COST THAT EATS ITS OWN SOURCE TAKES THE BODY WITH IT -- Living Lectern says
                # "Sacrifice this creature" -- and only that body.
                if _dp["activated_draw_sacs_self"] and _de["is_creature"]:
                    _pop_own_row(_de["name"])
            return True

        def _cycle_what_is_left():
            """CYCLING (2026-11-04), read on no card until now: Marauding Mako, Magmakin
            Artillerist, Shark Typhoon, Glittering Massif, Raugrin Triome. A discard and a draw
            at instant speed on what the turn did not spend, so it pays Brallin and Shabraz.
            Policy, stated: a nonland card that could not be cast cycles while a payoff is out
            or the deck is digging; a land cycles only as a spare beyond the next drop; an {X}
            cost takes all the spare mana, X of at least `X_DRAW_MIN`, and holds for a hard
            cast it can reach next turn unless X is four or more."""
            nonlocal bodies_cum, pool
            if not (model_draw and model_discard):
                return
            for card in sorted((c for c in _held() if c["engine"]["cycling"]),
                               key=lambda c: c["engine"]["cycling"]["cost"]):
                if card not in hand:
                    continue
                _cy = card["engine"]["cycling"]
                if card["is_land"]:
                    if sum(1 for c in hand if c["is_land"]) < 2:
                        continue
                elif not _loot_ok():
                    continue
                _cost = _act_cost(_cy["cost"])
                _x = 0
                if _cy["x"]:
                    _x = pool - _cost
                    _reach = (lands_in_play * (1 + land_mana_bonus) + rock_production + treasures
                              + (1 if any(c["is_land"] for c in hand) else 0))
                    if _x < X_DRAW_MIN or (_x < 4 and _reach >= card["cmc"]):
                        continue
                    _cost += _x
                if len(deck) <= LIFE_CHAIN_LIBRARY_FLOOR or not spend(_cost, _cy["pips"]):
                    continue
                discard_n(1, which=card)
                draw_n(1)
                if _cy["damage"]:
                    _b_ = bonus_for(card["damage_source"], damage_bonuses)
                    _evt_extra["creature" if card["is_creature"] else "other"] += _cy["damage"] + _b_
                if _cy["token_x"] and _x > 0 and (model_combat or model_draw):
                    for _ in range(token_multiplier):
                        creature_entered(_x, turn, False, 1, is_token=True, flying=True,
                                         toughness=_x, type_line="Creature — Shark")
                    bodies_cum += token_multiplier

        # Spent once a cycle on each of the seats' turns, Teferi's own wording: a loot a turn on
        # every player's turn, from the turn he lands. Nothing here attacks him: a ceiling.
        _settle_landfalls()
        _evt_extra = {"creature": 0, "other": 0, "life": landfall_drain[0]}
        landfall_drain[0] = 0
        if model_draw and model_discard:
            for _ in loyalty_looters:
                for _seat in range(1 + GOLDFISH_OPPONENTS):
                    if len(deck) <= LIFE_CHAIN_LIBRARY_FLOOR or not _loot_ok():
                        break
                    draw_n(1)
                    discard_n(1)
            _cycle_what_is_left()
        # A BOUGHT DRAW NEEDS ONLY THE DRAW CHANNEL (2026-12-14): it sat under the discard gate,
        # so on a deck that declares no discard (Edgar, Meren, Yawgmoth, Ur-Dragon, Ingris) Castle
        # Locthwain, Mind Stone and Griselbrand never drew. A loot still needs discard.
        if model_draw:
            _tapped_once = set()
            _fired = set()
            _progress = True
            while _progress:
                _progress = False
                for _de in list(bought_draws):
                    if _de not in bought_draws:
                        continue
                    if _one_activation(_de, _tapped_once, repeat=id(_de) in _fired):
                        _fired.add(id(_de))
                        # A ONE-SHOT'S SECOND GO DOES NOT EXIST; everything else tries again.
                        _progress = True

        # THE HIDDEN CAVES (2026-12-08): "{4}{C}, {T}, Sacrifice this land: Discover 4. Activate
        # only as a sorcery." After combat, on mana the main phase did not spend -- what was
        # castable was cast -- while the deck keeps CAVE_SAC_MIN_MANA (AUTHORED) after the land is
        # gone; the land taps itself for the cost, so its own mana is not in the pool that pays.
        # ROCK_SAC_MIN_MANA's rule (a card for a land) cracked it 3 times in 800 games. A floor:
        # a pilot also cracks it in the first main phase over a worse cast. Discover is always on.
        for _cave in list(caves_out):
            _cd = _cave["engine"]["cave_discover"]
            _left = (lands_in_play * (1 + land_mana_bonus) + rock_production) - 1
            if _left < CAVE_SAC_MIN_MANA or pool < _act_cost(_cd["cost"]) + 1:
                continue
            if len(deck) <= LIFE_CHAIN_LIBRARY_FLOOR or not spend(_act_cost(_cd["cost"]), _cd["pips"]):
                continue
            caves_out.remove(_cave)
            pool -= 1
            lands_in_play -= 1
            if _cave in _lands_played:
                _lands_played.remove(_cave)
            _gone = _cave["colors"] or frozenset()
            if _gone in sources:
                sources.remove(_gone)
            _discover(_cd["n"])
        # THE PREPARED COPIES (2026-12-09), the second main phase, on what the turn did not spend.
        # A floor: the first main phase never casts one ahead of a creature, so a card it returns
        # waits a turn to be cast.
        _cast_prepared()

        # THE DISCARD AND DRAW PAYOFFS, paid on the turn's events. Applied
        # OUTSIDE the combat gate, the way drain is, so Brallin's ping counts
        # under model_discard alone rather than dying silently inside
        # `if model_combat:` -- and multiplied by the team damage multiplier
        # explicitly, because it is damage. Counters accumulate as power the
        # swing adds while the commander is out (an approximation, stated).
        # THREE BUCKETS SINCE 2026-11-04, because a doubler asks what dealt it: a creature, any
        # other source, or life loss, which is not damage and which nothing multiplies.
        _evt_by = _evt_extra
        # WHAT THE SACRIFICES PAID. Folded in so it is multiplied and checked against the kill
        # exactly like Brallin's ping, which is the same kind of number. Counters go to
        # `counter_power` the same way, and a draw off a sacrifice terminates by construction:
        # cracking a token is not caused by drawing. A payoff is paid for what happened after
        # it arrived.
        if model_discard and model_draw and artifact_sac_payoff_permanents \
                and artifact_sacs_this_turn:
            for _a, _ar in zip(artifact_sac_payoff_permanents, artifact_sac_arrivals):
                _sacs = artifact_sacs_this_turn - (_ar["sacs"] if _ar["turn"] == turn else 0)
                _evt_by[_damage_kind(damage_sources.get(id(_a)))] += (
                    _a["per_artifact_sac_damage"] * _sacs)
                counter_power += apply_counter_mod(_a["per_artifact_sac_counter"],
                                                   counter_plus, counter_times) * _sacs
                if _a["per_artifact_sac_draw"]:
                    draw_n(_a["per_artifact_sac_draw"] * _sacs)
        # This cycle's draw step for every Tithe; a wheel's and an activation's were taxed as
        # they happened. See `_tax_opponent_draws`.
        _tax_opponent_draws(natural=True)
        # BURN, WITH WHAT IS LEFT (2026-10-11). A spell whose only read effect
        # is damage to the opponent's face (Lava Spike, Boros Charm's other
        # mode is read and keeps it out) is cast at the end of the main phase,
        # cheapest first, after everything that develops the board — the same
        # spend-it-all policy as every loop here.
        if model_combat:
            for card in sorted((c for c in hand if _is_burn(c)),
                               key=lambda c: reduced_cost(c, reductions, chosen_type)):
                _led_iter(card, 23)
                if card not in hand:
                    continue
                if not spend(reduced_cost(card, reductions, chosen_type, pip_reductions), reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                    continue
                _note_cast(card)
                _face_spell(card, len(hand))
            _led_iter_end(23)
        # OUR DRAWS ON THEIR TURNS (2026-10-11), drawn BEFORE the payoffs read
        # this turn's draws, so Shabraz and every per-draw payoff are paid for
        # them. Rhystic Study: each opponent casts OPPONENT_CASTS_PER_TURN
        # spells (MEASURED, sim/pod_behaviour) and each pays the tax at
        # TITHE_PAY_RATE (AUTHORED). Mystic Remora thins that by the
        # OPPONENT_NONCREATURE_SHARE (AUTHORED) and takes the same pay rate for its {4},
        # stated rather than guessed at. Mind's Eye: one paid draw per opponent draw,
        # paid from the mana left untapped at the end of our turn — a floor,
        # since Treasure could pay too.
        if model_discard and event_payoff_permanents:
            for _e, _ar in list(zip(event_payoff_permanents, event_arrivals)):
                if _e["per_opponent_cast_draw"]:
                    _whole = int(OPPONENT_CASTS_PER_TURN)
                    _frac = OPPONENT_CASTS_PER_TURN - _whole
                    _per_seat = [_whole + (rng.random() < _frac)
                                 for _ in range(GOLDFISH_OPPONENTS)]
                    if _e["per_opponent_cast_noncreature"]:
                        _per_seat = [sum(1 for _ in range(_n)
                                         if rng.random() < OPPONENT_NONCREATURE_SHARE)
                                     for _n in _per_seat]
                    # ESPER SENTINEL (2026-11-06): their FIRST such spell each turn, so one
                    # trigger at most per seat.
                    if _e.get("per_opponent_cast_first"):
                        _per_seat = [min(_n, 1) for _n in _per_seat]
                    _casts = sum(_per_seat)
                    _drawn = sum(1 for _ in range(_casts)
                                 if not _e["per_opponent_cast_taxed"]
                                 or rng.random() >= TITHE_PAY_RATE)
                    if _drawn:
                        draw_n(_drawn * _e["per_opponent_cast_draw"])
                _same = _ar["turn"] == turn
                _opp_t = opponent_draws_this_turn - (_ar["opp"] if _same else 0)
                _one_t = opponent_one_seat_draws - (_ar["one"] if _same else 0)
                if _e["per_opponent_draw_paid_draw"] and _opp_t:
                    _cost = max(_e["per_opponent_draw_paid_cost"], 1)
                    _paid = min(_opp_t * GOLDFISH_OPPONENTS + _one_t, pool // _cost)
                    if _paid > 0:
                        pool -= _paid * _cost
                        draw_n(_paid * _e["per_opponent_draw_paid_draw"])
                # EVERY DRAW COMES BEFORE ANY PAYOFF READS THE COUNT (2026-11-04). Consecrated
                # Sphinx added six cards a turn and paid Shabraz one counter, because she drew
                # inside the loop below, after he had read `drawn_this_turn`. These draws are
                # safe where the same field on our own draws is refused as a Curiosity loop: our
                # draws do not cause theirs, and nothing here discards.
                if _e["per_opponent_draw_our_draw"] and (_opp_t or _one_t):
                    draw_n(_e["per_opponent_draw_our_draw"]
                           * (_opp_t * GOLDFISH_OPPONENTS + _one_t) * _kt())
                _seats = _second_draw_seats(_ar["opp"], _ar["act"], _ar["one"], _same)
                if _e["opponent_second_draw_our_draw"] and _seats:
                    draw_n(_e["opponent_second_draw_our_draw"] * _seats * _kt())
        if model_discard and event_payoff_permanents:
            _t0_disc = discarded_by_turn[-1] if discarded_by_turn else 0
            # Before the loop, so Shabraz is paid for them. The first BATCH of the turn, read
            # here rather than when it happened, so these cards are not castable this turn: a
            # floor. A cleanup discard does not fire her: another floor.
            for _e, _ar in zip(event_payoff_permanents, event_arrivals):
                if _e["first_discard_draw"] and first_discard_batch \
                        and not (_ar["turn"] == turn and _ar["first_batch"]):
                    draw_n(first_discard_batch)
                if _e["per_discard_draw"]:
                    _d0 = discarded - max(_t0_disc, _ar["disc"])
                    if _d0:
                        draw_n(_e["per_discard_draw"] * _d0)
                # ONE MODE A DISCARD, EACH ONCE A TURN (Monument to Endurance): the card, then the
                # Treasure, then the life loss, a stated order and no rng.
                if _e["per_discard_modes"]:
                    _d0 = discarded - max(_t0_disc, _ar["disc"])
                    _modes = _e["per_discard_modes"]
                    if _d0 >= 1 and _modes["draw"]:
                        draw_n(1)
                    if _d0 >= 2 and _modes["treasure"] and model_treasures:
                        treasures += (1 + treasure_bonus) * treasure_multiplier
                    if _d0 >= 3:
                        _evt_by["life"] += _modes["life"]
            for _e, _ar in zip(list(event_payoff_permanents), list(event_arrivals)):
                # WHAT HAS HAPPENED SINCE THIS PAYOFF ARRIVED, and only that.
                _same = _ar["turn"] == turn
                _disc_t = discarded - max(_t0_disc, _ar["disc"])
                _drawn_t = drawn_this_turn - _ar["drawn"] if _same else drawn_this_turn + carried_draws
                _opp_t = opponent_draws_this_turn - (_ar["opp"] if _same else 0)
                _one_t = opponent_one_seat_draws - (_ar["one"] if _same else 0)
                # +N PER DAMAGE INSTANCE (Torbran), before the multiplier. One
                # instance per discard and per draw — each is its own trigger —
                # except a "one or more cards" payoff (Magmakin), which is ONE
                # instance per batch; a turn's discards are taken as one batch,
                # a floor where a turn holds a loot and a wheel.
                _src = damage_sources.get(id(_e))
                _b = bonus_for(_src, damage_bonuses)
                _k = _damage_kind(_src)
                # KRANG: every draw-caused trigger below fires `_kt()` times.
                _k2 = _kt()
                if _e["per_draw_gain"] and _drawn_t:
                    event_gain_events += _drawn_t * _k2
                    event_gain_total += _e["per_draw_gain"] * _drawn_t * _k2
                if _e["per_discard_gain"] and _disc_t:
                    event_gain_events += _disc_t
                    event_gain_total += _e["per_discard_gain"] * _disc_t
                if _e["per_discard_damage"] and _disc_t:
                    _evt_by[_k] += _e["per_discard_damage"] * _disc_t \
                        + (_b if _e["per_discard_batch"] else _b * _disc_t)
                # DAMAGE ON THEIR TURN (2026-10-18): one instance a turn against
                # the one seat, when its hand meets the card's condition. The
                # hand is the authored OPPONENT_HAND, 7 on a turn a wheel
                # refilled it — the same rule Jeska's Will reads.
                if _e["per_opponent_turn_damage"]:
                    if _opp_hand_now() >= _e["per_opponent_turn_damage_hand_min"]:
                        _evt_by[_k] += _e["per_opponent_turn_damage"] + _b
                if _e["per_draw_damage"]:
                    _evt_by[_k] += (_e["per_draw_damage"] + _b) * _drawn_t * _k2
                # THE TAX ON THEIR HALF. DAMAGE stays one seat (the clock is per seat).
                if _e["per_opponent_draw_damage"]:
                    _evt_by[_k] += (_e["per_opponent_draw_damage"] + _b) * (_opp_t + _one_t) * _k2
                if _second_draw_seats(_ar["opp"], _ar["act"], _ar["one"], _same) \
                        and _e["opponent_second_draw_damage"]:
                    _evt_by[_k] += (_e["opponent_second_draw_damage"] + _b) * _k2
                # EACH TRIGGER IS ITS OWN COUNTER EVENT — Shabraz is paid once
                # per card drawn — so a +1 replacement adds per card, not once.
                # A "THAT MANY" TRIGGER IS ONE EVENT (Marauding Mako): that many, then the +1.
                _ctr_disc = (apply_counter_mod(_disc_t, counter_plus, counter_times)
                             if _e["per_discard_counter_batch"] and _disc_t
                             else apply_counter_mod(_e["per_discard_counter"], counter_plus,
                                                    counter_times) * _disc_t)
                _ctr = _ctr_disc + apply_counter_mod(_e["per_draw_counter"], counter_plus,
                                                     counter_times) * _drawn_t * _k2
                counter_power += _ctr
                _ar["counters"] += _ctr
                # SHANG-CHI'S TENTH COUNTER (2026-11-06): once, on the payoff's own counters.
                # Fired after this loop, so every payoff here has already read the turn's draws.
                if _e.get("tenth_counter_draw") and not _ar.get("tenth_fired") \
                        and _ar["counters"] >= 10:
                    _ar["tenth_fired"] = True
                    tenth_counter_fires.append(_e)
                # IRON MAN, ARMORED AVENGER (2026-11-25): a per-draw counter on TARGET creature is
                # aimed at the biggest commander out, so it joins that commander's damage clock.
                # Its power still rides on the payoff's own arrival in the swing above -- the
                # same total on the board, waiting for one body rather than the other.
                if _e["per_draw_counter_target"] and _ctr and commander_event_objs \
                        and not any(_e is _c for _c in commander_event_objs):
                    _drw_ctr = apply_counter_mod(_e["per_draw_counter"], counter_plus,
                                                 counter_times) * _drawn_t * _k2
                    if _drw_ctr:
                        _tc = max(commander_event_objs,
                                  key=lambda _c: commander_counter_of.get(id(_c), 0))
                        commander_counters += _drw_ctr
                        commander_counter_of[id(_tc)] = commander_counter_of.get(id(_tc), 0) \
                            + _drw_ctr
                if any(_e is _c for _c in commander_event_objs):
                    commander_counters += _ctr
                    if _ctr and id(_e) not in commander_first_counter:
                        commander_first_counter[id(_e)] = turn - _ar["turn"]
                    commander_counter_of[id(_e)] = commander_counter_of.get(id(_e), 0) + _ctr
                if drawn_this_turn >= 2 and (not _same or _ar["drawn"] < 2):
                    if _e["second_draw_damage"]:
                        _evt_by[_k] += (_e["second_draw_damage"] + _b) * _k2
                    for _ in range(_k2 if _e["second_draw_token_power"] else 0):
                        creature_entered(_e["second_draw_token_power"], turn, False, 1,
                                         is_token=True, colors=_e["token_colors"])
                        bodies_cum += 1
                for _pw, _n in ((_e["per_discard_token_power"], _disc_t),
                                (_e["per_draw_token_power"], _drawn_t * _k2)):
                    for _ in range(_n if _pw else 0):
                        creature_entered(_pw, turn, False, 1, is_token=True,
                                         colors=_e["token_colors"])
                        bodies_cum += 1
        # THE MULTIPLIERS APPLY LAST, each to what it reaches.
        carried_draws = 0
        # The tenth-counter draws, CARRIED like a combat draw: the payoffs have settled.
        for _e in tenth_counter_fires:
            _b4 = drawn_this_turn
            draw_n(_e["tenth_counter_draw"])
            carried_draws += drawn_this_turn - _b4
            if _e["tenth_counter_gain"]:
                event_gain_events += 1
                event_gain_total += _e["tenth_counter_gain"]
        tenth_counter_fires.clear()
        _evt_dmg = sum(_n * _noncombat_mult(_kind) for _kind, _n in _evt_by.items()) * life_loss_mult
        if _evt_dmg:
            opponent_life -= _evt_dmg
            if kill_turn is None and opponent_life <= 0:
                kill_turn = turn
                kill_by = "life"
        event_damage_by_turn.append(_evt_dmg)
        blood_by_turn.append(blood)
        artifact_sacs_by_turn.append(artifact_sacs)
        discarded_by_turn.append(discarded)
        wheels_cast_by_turn.append(wheels_cast)      # cumulative, like its neighbour
        # CUMULATIVE, like `discarded_by_turn` beside it: the size the pair has
        # reached, not what they gained this turn.
        commander_counters_by_turn.append(commander_counters)

        bodies_cum += bodies_cum_bump[0]
        bodies_by_turn.append(bodies_cum)
        _lf_this = landfalls_total[0] - (landfalls_by_turn[-1] if landfalls_by_turn else 0)
        landfall_peak_by_turn.append(max(_lf_this, landfall_peak_by_turn[-1] if landfall_peak_by_turn else 0))
        landfalls_by_turn.append(landfalls_total[0])
        lands_by_turn.append(lands_in_play)
        for _p in permanents_in_play:      # A CASE IS SOLVED at our end step, its lands out
            _tp = _p["engine"].get("top_play")
            if _tp and _tp["solve_lands"] and lands_in_play >= _tp["solve_lands"]:
                solved_top.add(id(_p))
        held = [c for c in hand if c["name"] in interaction_names]
        interaction_in_hand_by_turn.append(bool(held))
        # "IF YOU CONTROL A COMMANDER, YOU MAY CAST THIS SPELL WITHOUT PAYING" (2026-11-04):
        # Deflecting Swat and Flawless Maneuver were priced at three they do not cost.
        # CONVOKE COUNTS THE BOARD (2026-11-24): every creature, summoning-sick or not, pays {1}
        # of a convoke spell (Lethal Scheme, Clever Concealment), so Edgar's tokens are mana here.
        interaction_castable_by_turn.append(
            any(c["cmc"] <= pool + treasures
                or (c["convoke"] and c["cmc"] <= pool + treasures + len(battlefield))
                or (c["engine"]["free_with_commander"] and _cmd_out() >= 1) for c in held))

        # ONE-TURN GRANTS WITH WHAT IS LEFT (2026-11-04). Akroma's Will's first mode is the team
        # double striking: held by the pump loop's rule it would be cast on the first attacker
        # with four mana a body wanted, so it waits here, on mana nothing spent, for a board
        # that attacks. Shu Yun's trigger pays {R/W}{R/W} per noncreature spell cast this turn
        # for double strike on one attacker: bought here, on the same mana, from the biggest
        # attacker down, and a floor against the mana a pilot would hold back for it.
        # THE HELD PARTNER, LAST IN THE MAIN PHASE (2026-11-06): from what the turn left, once
        # the commanders the rule counts are out. Before the one-turn grants, so it can
        # attack next turn like any creature cast this main phase. Sharknado's pilot: "Brallin
        # only comes in to give sharks trample at the end".
        if _hold_partner and partner and partner_turn is None:
            _out = (commander_turn is not None) + (partner_turn is not None)
            if all(_out >= n for c, n in _hold_partner.items() if c == "commanders_out"):
                _cast_partner()
        _single_ds = set()
        if model_combat and battlefield:
            _ready = [i for i, e in enumerate(battlefield) if not e[7] and (e[1] < turn or e[2])]
            if _ready:
                for card in sorted((c for c in hand if not c["is_land"]
                                    and c["combat"]["spell_team_double_strike"]),
                                   key=lambda c: reduced_cost(c, reductions, chosen_type)):
                    _led_iter(card, 24)
                    if turn_double_strike or team_double_strike:
                        break
                    if card not in hand or not spend(reduced_cost(card, reductions, chosen_type, pip_reductions),
                                                     reduced_pips(card, pip_reductions, chosen_type), creature_wilds=_creature_wilds(card)):
                        continue
                    _note_cast(card)
                    turn_double_strike = True
                _led_iter_end(24)
                _by_power = sorted((i for i in _ready if battlefield[i][3] <= 1),
                                   key=lambda i: -_attack_worth(i))
                if not (turn_double_strike or team_double_strike):
                    for _eng in cast_engines:
                        if _eng["cast_double_strike_cost"] is None:
                            continue
                        for _ in range(noncreature_casts_this_turn):
                            if len(_single_ds) >= len(_by_power) or not spend(
                                    _act_cost(_eng["cast_double_strike_cost"]),
                                    _eng["cast_double_strike_pips"]):
                                break
                            _single_ds.add(_by_power[len(_single_ds)])

        # ── Combat step ────────────────────────────────────────────────────
        # Nothing blocks, so every creature that can attack does. Each combat
        # phase fires the attack triggers again, which is what makes an
        # additional combat phase worth more than its own power.
        if model_combat:
            # DOUBLE STRIKE IS PER CREATURE; the team multiplier is per board.
            # Kept apart because they have different scopes and stack: a
            # double-striker under Twinflame Tyrant deals its power four times.
            # THE ANTHEM IS PER CREATURE AND IS PART OF ITS POWER, so it
            # rides inside the double-strike multiplier exactly as printed power
            # does. A +6/+6 team on a double-striker swings twelve extra.
            # A GRANT REACHES A CREATURE THAT ARRIVED THIS TURN. `haste` on
            # the entry is the creature's own keyword; the grants are read
            # here, against the type line and flying that ride beside it.
            def _granted(tl_, fl_, tok_):
                for g_ in haste_grants:
                    if (g_ == "all" or (g_ == "nontoken" and not tok_)
                            or (g_ == "flying" and fl_)
                            or (g_ not in ("all", "nontoken", "flying") and g_ in tl_)):
                        return True
                return False
            # A TAPPED CREATURE CANNOT ATTACK (CR 508.1a), and the indices are
            # kept so the ones that DO attack can be tapped afterwards. Before
            # this the same board swung in every combat phase, which made an
            # additional combat free damage.
            # `*_` ON THE ENTRY, not a fixed arity. The docstring at the one
            # door says every unpack takes it; these two combat unpacks did not,
            # so the ninth field raised `too many values to unpack (expected 8)`
            # here rather than anywhere near the field that was added.
            def _combat_bonus(idx):
                """+N per COMBAT damage instance from a qualifying attacker
                (Torbran: a red source), per strike, before the multiplier. An
                infect attacker's damage is poison and is not counted here."""
                if not damage_bonuses:
                    return 0
                total = 0
                for i in idx:
                    e = battlefield[i]
                    if e[5][0]:
                        continue
                    total += _strikes(i) * bonus_for({"colors": e[11], "deals": True},
                                                     damage_bonuses, combat=True)
                return total

            def _cmdr_of(i):
                """The id of the commander's combat profile this entry IS, else None."""
                _inf = battlefield[i][12] if len(battlefield[i]) > 12 else None
                return _inf.get("commander") if _inf else None

            def _strikes(i):
                """One attacker's strikes this combat. DOUBLE STRIKE DOES NOT STACK: its own, a
                standing grant (Blade Historian), this turn's spell, one bought for it, or an
                Equipment on the commander (2026-11-06)."""
                return 2 if (battlefield[i][3] > 1 or team_double_strike or turn_double_strike
                             or i in _single_ds or _cmdr_of(i) in _eq_ds) else 1

            def _may_attack(entry):
                """The attack gate (field 10): Defender and "can't attack" never;
                a hand-size condition against the hand right now; any other
                condition held back, the conservative reading."""
                gate = entry[9] if len(entry) > 9 else None
                if not gate:
                    return True
                if gate.get("kind") == "hand":
                    if "min_hand" in gate:
                        return len(hand) >= gate["min_hand"]
                    return len(hand) <= gate.get("max_hand", 0)
                return False
            # EQUIP FOR HASTE (Lightning Greaves, 2026-11-04): one creature, the biggest one that
            # landed this turn, for the equip cost. The other half of "Greaves on the commander".
            _haste_idx = set()
            for _ec in equip_haste_costs:
                _fresh = [i for i, e in enumerate(battlefield)
                          if e[1] == turn and not e[2] and not e[7] and i not in _haste_idx
                          and _may_attack(e)]
                if _fresh and spend(_act_cost(_ec)):
                    _haste_idx.add(max(_fresh, key=lambda i: battlefield[i][0]))
            # KNOWLEDGE IS POWER reads the turn's draws here, after the main phase has drawn them.
            for _ in draw_pumps:
                turn_pump += drawn_this_turn
            _power_mult = turn_power_mult * team_power_mult
            _able = [i for i, ((p, arrived, haste, mult, _tok, pz, _t, tapped, *_), tl_, fl_)
                     in enumerate(zip(battlefield, creature_types, creature_flying))
                     if not tapped and _may_attack(battlefield[i])
                     and (haste or arrived < turn or i in _haste_idx
                          or (haste_grants and _granted(tl_, fl_, _tok)))]
            # EQUIP, BEFORE THE SWING (2026-11-06). Sorcery speed, from what the main phase left,
            # cheapest first; nothing here removes a creature, so an Equipment stays attached.
            # THE PILOT'S PLAN ON A VOLTRON DECK: every Equipment goes on the first commander
            # out (Shabraz before Brallin), and one with stats waits until a commander is. A
            # trigger-only Equipment with no commander out takes any attacker. Embercleave
            # attaches itself when it enters, once, free.
            _equip_pass(any_attacker=bool(_able))
            _pending = {id(e): e for e in list(equipment_out) + [
                e for e in combat_engines if e.get("equip_cost") is not None]}
            # What the commanders carry, read off `equip_on` (an Equipment on "any attacker"
            # adds no stats: only a trigger-only one goes there).
            _eq_pow, _eq_ds = {}, set()
            for _eng in _pending.values():
                _t = equip_on.get(id(_eng))
                if _t is None:
                    continue
                _eq_pow[_t] = _eq_pow.get(_t, 0) + _eng["equip_power"]
                if _eng["equip_double_strike"]:
                    _eq_ds.add(_t)
            # COUNTERS ON A TYPE WHEN THE SOURCE ATTACKS (2026-11-24, Edgar Markov: "put a +1/+1
            # counter on each Vampire you control"). The trigger resolves in the declare-attackers
            # step, so this swing carries them. A commander's fires only when IT is attacking; a
            # card in the 99 whenever anything attacks (its own attack is not tracked, a ceiling).
            if _able:
                _cmd_att = {_cmdr_of(i) for i in _able}
                _cmd_ids = {id(commander_combat)} | ({id((partner or {}).get("combat"))}
                                                     if (partner or {}).get("combat") else set())
                for _eng in combat_engines:
                    _ct = _eng.get("attack_counters_typed")
                    if not _ct or (id(_eng) in _cmd_ids and id(_eng) not in _cmd_att):
                        continue
                    _n = apply_counter_mod(_ct["n"], counter_plus, counter_times)
                    _all = _ct["type"].lower() == "creature"
                    for _i, _tl in enumerate(creature_types):
                        if _all or _ct["type"] in (_tl or ""):
                            _e = battlefield[_i]
                            battlefield[_i] = (_e[0] + _n,) + _e[1:6] + (_e[6] + _n,) + _e[7:]
                # A DISCARD ON THE SWING FOR A COUNTER (2026-11-25, Inti, Seneschal of the Sun):
                # "Whenever you attack, you may discard a card. When you do, put a +1/+1 counter on
                # target attacking creature." AUTHORED: only a spare land is pitched -- the hand
                # holds two or more -- and the counter goes on the biggest attacker. The discard
                # pays Brallin at the next settlement, like Mask of Memory's; the trample is moot
                # with no blockers.
                if model_discard:
                    for _eng in combat_engines:
                        _adc = _eng.get("attack_discard_counter")
                        if not _adc or sum(1 for c in hand if c["is_land"]) < 2:
                            continue
                        discard_n(1)
                        _n = apply_counter_mod(_adc, counter_plus, counter_times)
                        _i = max(_able, key=lambda i: battlefield[i][0])
                        _e = battlefield[_i]
                        battlefield[_i] = (_e[0] + _n,) + _e[1:6] + (_e[6] + _n,) + _e[7:]
            # PATHBREAKER IBEX (2026-12-17): when it attacks, every creature gets +X (X the
            # greatest power among them) and trample for the turn.
            for _i in _able:
                _ic = ((battlefield[_i][12] or {}).get("card") if len(battlefield[_i]) > 12
                       else None) or {}
                _tpa = (_ic.get("own_death") or {}).get("team_pump_x")
                if _tpa and _tpa["when"] == "attacks":
                    turn_pump += _pump_x(_tpa["x"])
                    turn_trample = True
            _lbs = _lord_bonuses()
            attackers = [(((battlefield[i][0] + team_anthem + _lbs[i] + turn_pump
                            + _eq_pow.get(_cmdr_of(i), 0)) * _power_mult)
                          * _strikes(i), battlefield[i][5])
                         for i in _able]
            _blk_i = None
            _blk_tr = False
            if blocker_from is not None and turn >= blocker_from and attackers:
                _bk = max(range(len(attackers)), key=lambda k: attackers[k][0])
                _rm = None
                if attackers[_bk][0] > 0 and not blockers_banked:
                    _rm = min((c for c in hand if c.get("removal") == "spell"
                               and ((c["engine"]["free_with_commander"] and _cmd_out() >= 1)
                                    or c["cmc"] <= pool + treasures)),
                              key=lambda c: (not (c["engine"]["free_with_commander"]
                                                  and _cmd_out() >= 1), c["cmc"]), default=None)
                    if _rm is not None and not (_rm["engine"]["free_with_commander"]
                                                and _cmd_out() >= 1) \
                            and not spend(int(_rm["cmc"]), _rm["pips"], creature_wilds=_creature_wilds(_rm)):
                        _rm = None
                    if _rm is not None:
                        hand.remove(_rm)
                        yard_spells += 1
                        yard_spell_cards.append(_rm)
                        stress_removed_blocker_by.append(_rm["name"])
                        blockers_banked += 1
                if attackers[_bk][0] > 0 and blockers_banked:
                    blockers_banked -= 1
                    stress_blockers_removed += 1
                elif attackers[_bk][0] > 0:
                    _blk_i = _able[_bk]
                    # ITS OWN TRAMPLE carries the damage over the chump's toughness through;
                    # trample another card grants is read below (a team grant, 2026-12-17).
                    _inf = battlefield[_blk_i][12] if len(battlefield[_blk_i]) > 12 else None
                    _cid = _inf.get("commander") if _inf else None
                    _bcp = next((_c for _c in (commander_combat, (partner or {}).get("combat"))
                                 if _c is not None and id(_c) == _cid), None) if _cid else None
                    _bcard = (_inf or {}).get("card") if _inf else None
                    # A TEAM GRANT CARRIES IT TOO (2026-12-17): trample from this turn's cast or
                    # entry (Overrun, Craterhoof, Ibex's attack) or a static "creatures you
                    # control have trample" (Garruk's Uprising).
                    _blk_tr = bool((_bcp or {}).get("trample")
                                   or ((_bcard or {}).get("combat") or {}).get("trample")
                                   or turn_trample
                                   or any((c.get("combat") or {}).get("team_trample")
                                          for c in permanents_in_play))
                    _thru = max(0, attackers[_bk][0] - BLOCKER_TOUGHNESS) if _blk_tr else 0
                    stress_blocks += 1
                    stress_blocked_damage += attackers[_bk][0] - _thru
                    attackers[_bk] = (_thru, (attackers[_bk][1][0], 0))
            # TWO CLOCKS FROM ONE SWING. An infect attacker's damage is poison
            # (702.90b) and never touches the life total; a toxic attacker
            # deals its damage AND adds N counters on connecting, which with
            # no blockers is every attack. Double strike rides in `mult` for
            # both, as printed.
            swing = (sum(d for d, pz in attackers if not pz[0])
                     + _combat_bonus([i for i in _able if i != _blk_i]))
            # QALA'S PUMP (2026-11-25): when she attacks, every OTHER attacker gets +X power, X her
            # own counters -- the commander's hit below included. A floor: her counters from this
            # turn's gains land after combat, like every life-gain counter here.
            # LIVING LASER (2026-11-25): on attack, one hasty copy per card discarded THIS turn,
            # tapped and attacking, exiled at the end step -- power on this swing only, with the
            # team's anthem and pumps. The copies are not the commander and leave no body.
            # From the START of the turn: `discarded_by_turn` is appended for this turn before combat,
            # so the previous turn's entry is the baseline.
            _disc_now = discarded - (discarded_by_turn[turn - 2] if turn >= 2 else 0)
            if _disc_now > 0:
                for _eng in combat_engines:
                    _lp = _eng["attack_copies_per_discard"]
                    if _lp and any(len(battlefield[i]) > 12 and battlefield[i][12]
                                   and battlefield[i][12].get("name")
                                   == _eng["attack_copies_name"] for i in _able):
                        swing += _disc_now * (_lp + team_anthem + turn_pump) * _power_mult
            qala_pump = 0
            for _qn, _qd in own_counter_pumps:
                _x = own_counters.get(id(_qd), 0)
                if _x and any(len(battlefield[i]) > 12 and battlefield[i][12]
                              and battlefield[i][12].get("name") == _qn for i in _able):
                    qala_pump += _x
                    swing += _x * _power_mult * max(0, len(attackers) - 1)
            # An uncopied single-target pump landed on ONE attacker.
            if flat_pump and any(not pz[0] for _d, pz in attackers):
                swing += flat_pump
            # Chandra's Ignition is NOT combat damage — it is dealt on resolution,
            # so it does not need an attacker and is not doubled by double strike.
            if spell_each_opponent:
                etb_by["creature"] += spell_each_opponent
                spell_each_opponent = 0
            # THE COUNTERS ARE POWER, ON BODIES THAT CAN SWING (2026-11-04). A payoff's counters
            # ride on the permanent that made them, so they wait for THAT body, not for the
            # commander: Mako's are worth nothing until Mako can attack. Double strike doubles
            # them with the rest of its power where the grant is the whole team's. Anything else
            # adding to `counter_power` (a sacrifice payoff, a life-gain counter) keeps the old rule.
            _event_ctrs = sum(_ar["counters"] for _ar in event_arrivals)
            _ready_ctrs = sum(_ar["counters"] for _ar in event_arrivals if _ar["turn"] < turn)
            _other_ctrs = counter_power - _event_ctrs
            _ctr_strikes = 2 if (team_double_strike or turn_double_strike) else 1
            if attackers:
                swing += _ready_ctrs * _power_mult * _ctr_strikes
                if _other_ctrs and commander_turn is not None and turn > commander_turn:
                    swing += _other_ctrs * _power_mult * _ctr_strikes
            for _cp, _ce, _t0, _src in (
                    (commander_combat, commander_event, commander_turn,
                     (commander_damage or {}).get("source")),
                    ((partner or {}).get("combat"), (partner or {}).get("event"), partner_turn,
                     ((partner or {}).get("damage") or {}).get("source"))):
                if not _cp or not _cp["is_creature"] or _t0 is None or (turn <= _t0 and not _cp["haste"]):
                    continue
                if _blk_i is not None and _cmdr_of(_blk_i) == id(_cp) and not _blk_tr:
                    continue                      # blocked: no commander damage this turn
                # A STRIKE IS A DAMAGE INSTANCE, so Torbran's +2 on red Brallin is per strike and
                # before the doublers (2026-11-04): this read 21 two swings late on his deck.
                _strk = 2 if (_cp["double_strike"] or team_double_strike or turn_double_strike
                              or id(_cp) in _eq_ds) else 1
                _b_c = bonus_for({"colors": (_src or {}).get("colors", ()), "deals": True},
                                 damage_bonuses, combat=True)
                _pw_c = (_cp["power"] + team_anthem + turn_pump + _eq_pow.get(id(_cp), 0)
                         + commander_counter_of.get(id(_ce), 0) + qala_pump)
                # The uncopied doubling lands on the first commander that swings, once.
                _dbl = 0
                if single_double_on_commander:
                    _dbl = _pw_c
                    _pw_c *= 2
                    single_double_on_commander = False
                _hit = ((_pw_c * _power_mult + _b_c) * _strk * _combat_mult())
                # ...and the extra power is damage dealt, so it joins the swing too.
                if _dbl:
                    swing += _dbl * _power_mult * _strk * _combat_mult()
                # HIS COUNTERS STRIKE TWICE TOO when the double strike is his own Equipment's
                # (a team grant already doubled them in `_ctr_strikes` above).
                if id(_cp) in _eq_ds and not (team_double_strike or turn_double_strike) \
                        and attackers:
                    swing += commander_counter_of.get(id(_ce), 0) * _power_mult
                if _blk_i is not None and _cmdr_of(_blk_i) == id(_cp):
                    _hit = max(0, _hit - BLOCKER_TOUGHNESS)     # it trampled over the chump
                commander_damage_of[id(_cp)] = commander_damage_of.get(id(_cp), 0) + _hit
                if commander_lethal_turn is None and commander_damage_of[id(_cp)] >= 21:
                    commander_lethal_turn = turn
            # ATTACKING TAPS (CR 508.1f). Vigilance is not modelled and is named
            # as a gap rather than assumed: no deck in the fleet grants it today.
            for _i in _able:
                _e = battlefield[_i]
                battlefield[_i] = _e[:7] + (True,) + _e[8:]
            # EARTHBEND ON THE ATTACK (Toph, 2026-11-08): the trigger resolves after attackers
            # are declared, so the land joins NEXT turn's swing. One land, chosen every time, so
            # its counters accumulate; the counters pass through the creature replacements
            # (Constrictor's +1). Not modelled: the land no longer taps for mana once it attacks.
            if commander_recursion and earthbenders and _able:
                for _eb in earthbenders:
                    _n = experience if _eb == "experience" else int(_eb)
                    _n = apply_counter_mod(_n, counter_plus, counter_times)
                    if _n <= 0:
                        continue
                    _ei = next((i for i, e in enumerate(battlefield)
                                if len(e) > 12 and e[12] and e[12].get("earthbent")), None)
                    if _ei is None:
                        creature_entered(_n, turn, True, 1, toughness=_n,
                                         info={"name": "earthbent land", "scales": None,
                                               "prowess": 0, "vigilance": False,
                                               "earthbent": True})
                    else:
                        _e = battlefield[_ei]
                        battlefield[_ei] = (_e[0] + _n,) + _e[1:6] + (_e[6] + _n,) + _e[7:]
            swing_poison = (sum(d for d, pz in attackers if pz[0])
                            + sum(pz[1] for _d, pz in attackers))
            # The per-attacker ping is dealt BY the attacker, so an infect
            # attacker's ping is a counter and a plain one's is damage.
            ping = sum(e["attack_ping_per_attacker"] for e in combat_engines)
            ping_poison = ping * sum(1 for _d, pz in attackers if pz[0])
            ping_life = ping * sum(1 for _d, pz in attackers if not pz[0])
            phases = 1 + extra_combat_free
            # Buy as many extra combats as the leftover mana allows, cheapest
            # first. `pool` is what survived the main phase.
            for cost in sorted(extra_combat_costs):
                while pool + treasures >= cost:
                    if not spend(cost):
                        break
                    phases += 1
                    if phases > 20:       # runaway guard; an infinite is a win
                        break
                if phases > 20:
                    break

            # EACH PHASE RE-SELECTS ITS ATTACKERS, and this is the half that
            # made the tapped state matter. The swing used to be computed once
            # and multiplied by `phases`, so an additional combat was free
            # damage from a board that had already attacked — Seize the Day read
            # as eight attacks when it is one.
            #
            # BETWEEN PHASES, AN UNTAPPER IS CAST IF ONE IS IN HAND. That is the
            # pilot's own line and the only way an extra phase is worth anything:
            # attack, then in the second main phase untap everything and attack
            # again. Copied by the commander it untaps the whole board.
            def _recount():
                _ab = [i for i, ((p_, arr_, hs_, ml_, tok_, pz_, _t_, tp_, *_), tl_, fl_)
                       in enumerate(zip(battlefield, creature_types, creature_flying))
                       if not tp_ and _may_attack(battlefield[i])
                       and (hs_ or arr_ < turn or i in _haste_idx
                            or (haste_grants and _granted(tl_, fl_, tok_)))]
                _lbs = _lord_bonuses()
                _at = [(((battlefield[i][0] + team_anthem + _lbs[i] + turn_pump
                          + _eq_pow.get(_cmdr_of(i), 0)) * _power_mult)
                        * _strikes(i), battlefield[i][5])
                       for i in _ab]
                return _ab, _at

            def _try_untap():
                """Cast an untapper from hand between combats, cheapest first."""
                for c in sorted((x for x in hand
                                 if x["combat"]["spell_untap"]
                                 and not x["is_land"]),
                                key=lambda x: reduced_cost(x, reductions, chosen_type)):
                    _led_iter(c, 25)
                    if not spend(reduced_cost(c, reductions, chosen_type, pip_reductions), reduced_pips(c, pip_reductions, chosen_type), creature_wilds=_creature_wilds(c)):
                        continue
                    _note_cast(c)
                    _all = (commander_copy and commander_turn is not None
                            and c["copy_fodder"] and len(battlefield) > 1)
                    if _all:
                        _magecraft(len(battlefield) - 1)   # cast OR copy
                    for _i in range(len(battlefield)):
                        _e = battlefield[_i]
                        if _e[7] and (_all or _i == 0):
                            battlefield[_i] = _e[:7] + (False,) + _e[8:]
                    return True
                _led_iter_end(25)
                return False

            dealt = 0
            poisoned = 0
            for _phase in range(phases):
                if _phase:
                    _try_untap()
                    _able, attackers = _recount()
                if not attackers:
                    break
                bonus = treasures if any(
                    e["damage_scales_with_treasure"] for e in combat_engines) else 0
                if _phase:
                    swing = sum(d for d, pz in attackers if not pz[0]) + _combat_bonus(_able)
                    swing_poison = (sum(d for d, pz in attackers if pz[0])
                                    + sum(pz[1] for _d, pz in attackers))
                    ping_life = ping * sum(1 for _d, pz in attackers if not pz[0])
                    ping_poison = ping * sum(1 for _d, pz in attackers if pz[0])
                dealt += swing
                # QUARTZWOOD CRASHER (2026-12-15): "Whenever one or more creatures you control with
                # trample deal combat damage to a player, create an X/X ... with trample, where X
                # is the amount of damage those creatures dealt." Each phase, per Crasher: X is
                # the whole swing when something gives the team trample (Garruk's Uprising), else
                # what the tramplers themselves dealt. The token arrives now and swings next turn.
                if model_combat and swing > 0:
                    def _cb(_e):
                        return ((((_e[12] or {}).get("card") or {}).get("combat") or {})
                                if len(_e) > 12 else {})
                    _crash = sum(1 for _e in battlefield if _cb(_e).get("trample_damage_token"))
                    if _crash:
                        _tt = (any((c.get("combat") or {}).get("team_trample")
                                   for c in permanents_in_play)
                               or any(_cb(_e).get("team_trample") for _e in battlefield))
                        _x = int(swing if _tt else sum(
                            _d for _i, (_d, _pz) in zip(_able, attackers)
                            if not _pz[0] and _cb(battlefield[_i]).get("trample")))
                        for _k in range(_crash if _x > 0 else 0):
                            creature_entered(_x, turn, toughness=_x, is_token=True,
                                             type_line="Token Creature — Dinosaur Beast",
                                             info={"name": "Crasher's token", "scales": None,
                                                   "prowess": 0, "vigilance": False})
                # A TRIGGER ON THE ATTACK IS NOT COMBAT DAMAGE, whoever deals it (2026-11-04):
                # double strike and combat doublers do not reach it.
                etb_by["other"] += bonus
                etb_by["creature"] += ping_life
                # and THIS phase's attackers tap
                for _i in _able:
                    _e = battlefield[_i]
                    battlefield[_i] = _e[:7] + (True,) + _e[8:]
                poisoned += swing_poison + ping_poison
                # A MILL ON ITS OWN ATTACK (Six, 2026-12-13): only when that creature swung.
                for _c, _m, _arr in own_deaths["attack_mills"]:
                    if any(len(battlefield[i]) > 12 and battlefield[i][12]
                           and battlefield[i][12].get("card") is _c for i in _able):
                        _self_mill(_m)
                for engine in combat_engines:
                    # AN EQUIPMENT ONLY TRIGGERS ON A CREATURE IT IS ATTACHED TO, and its equip
                    # was paid before the attack (2026-11-06). Sokka needs company.
                    if engine.get("equip_cost") is not None and id(engine) not in equipped_engines:
                        continue
                    # ...and only when the creature carrying it is one of this phase's attackers.
                    _carrier = equip_on.get(id(engine))
                    if _carrier is not None and not any(_cmdr_of(i) == _carrier for i in _able):
                        continue
                    if engine.get("attack_needs_company") \
                            and len(attackers) < 1 + engine["attack_needs_company"]:
                        continue
                    # A DRAIN PER ATTACKER OF A TYPE (2026-11-24, Sanctum Seeker): life loss, not
                    # combat damage, and each gain its own event for Vito and Blight-Priest.
                    _dt = engine["attack_drain_typed"]
                    if _dt:
                        _k = sum(1 for _i in _able
                                 if _dt["type"].lower() == "creature"
                                 or _dt["type"] in (creature_types[_i] or ""))
                        etb_by["life"] += _dt["drain"] * _k
                        if _dt["gain"] and _k:
                            event_gain_events += _k
                            event_gain_total += _dt["gain"] * _k
                    pool += engine["attack_mana"]
                    etb_by["creature" if engine["is_creature"] else "other"] += engine["attack_damage"]
                    if model_treasures:
                        treasures += engine["attack_treasure"]
                    # A COMBAT DRAW IS A DRAW (2026-11-06). These went straight from the deck to
                    # the hand, so no doubler touched them and no per-draw payoff saw them:
                    # Shabraz never grew off a Sword of Fire and Ice hit. Through `draw_n` now,
                    # and CARRIED, because the payoffs settled before combat this turn; they are
                    # paid at the next settlement, before the next swing -- when a counter counts.
                    # DISCOVER ON ITS OWN ATTACK (2026-12-15, Caparocti Sunborn): only when the card
                    # itself is one of this phase's attackers, and only if the tap can be paid by
                    # creatures that are NOT attacking (summoning-sick, held back, vigilant); our
                    # artifacts are not counted, so the read is a floor.
                    if engine["attack_discover"]:
                        _self = [i for i in _able if len(battlefield[i]) > 12 and battlefield[i][12]
                                 and (battlefield[i][12].get("card") or {}).get("combat") is engine]
                        _need = engine["attack_discover_tap"]
                        _payers = [i for i in range(len(battlefield))
                                   if i not in _able and not battlefield[i][7]]
                        if _self and len(_payers) >= _need:
                            for _i in _payers[:_need]:
                                _e = battlefield[_i]
                                battlefield[_i] = _e[:7] + (True,) + _e[8:]
                            _discover(engine["attack_discover"])
                    if engine["attack_draw"]:
                        _b4 = drawn_this_turn
                        draw_n(engine["attack_draw"])
                        carried_draws += drawn_this_turn - _b4
                        if model_discard and engine.get("attack_discard"):
                            discard_n(engine["attack_discard"])
                    # MOBILIZE N (2026-11-27): tapped and ATTACKING, so they hit this combat; they
                    # are one-turn tokens, sacrificed at the next end step through the one
                    # temporary-token door, which pays every death trigger out.
                    if engine["mobilize"]:
                        for _ in range(engine["mobilize"]):
                            creature_entered(1, turn, True, 1, is_token=True,
                                             type_line="Creature — Warrior", colors=("R",),
                                             temporary=True)
                        bodies_cum += engine["mobilize"]
                        swing += engine["mobilize"] * (1 + team_anthem + turn_pump) * _power_mult
                    # Tokens made mid-combat are summoning-sick, so they swell
                    # the board for NEXT turn rather than this swing.
                    if engine["attack_token_bodies"]:
                        each = (engine["attack_token_power"]
                                // max(engine["attack_token_bodies"], 1))
                        if engine["attack_token_scales"]:
                            # As big as the best OTHER attacker (Ghalta and
                            # Mavren): the second-largest swing on the board.
                            _ranked = sorted((p for p, _pz in attackers), reverse=True)
                            each = _ranked[1] if len(_ranked) > 1 else 0
                        for _ in range(engine["attack_token_bodies"]):
                            creature_entered(each, turn, False, 1, is_token=True)
                        bodies_cum += engine["attack_token_bodies"]
                # THE DECLARED COMBAT-DAMAGE REVEAL (Gishath, Sun's Avatar): the
                # commander connects for its damage, that many cards are
                # revealed, every creature of the named type among them enters
                # through the one door, the rest go to the bottom. The connect
                # rate is MEASURED from a Forge run and named in the record;
                # this model has no blockers, so its own rate would be 1.0.
                if (commander_reveal and commander_turn is not None and attackers
                        and commander_combat and commander_combat["is_creature"]
                        and rng.random() < commander_reveal["connects_per_attack"]):
                    _n_reveal = ((commander_combat["power"] + team_anthem)
                                 * (2 if commander_combat["double_strike"] else 1))
                    # ROAMING THRONE (2026-12-16): the reveal is the commander's trigger, so a
                    # Throne naming its type reveals that many again from the new top.
                    _reps = 1 + (type_doublers[0] if chosen_type
                                 and chosen_type in commander_subtypes else 0)
                    for _rep in range(_reps):
                        _top, _rest = deck[:_n_reveal], []
                        del deck[:_n_reveal]
                        for _c in _top:
                            _tl = _c.get("type_line") or ""
                            if commander_reveal["type"] in _tl and "Creature" in _tl:
                                _free_creature_enters(_c)
                                reveal_bodies += 1
                                gained_free += 1
                            else:
                                _rest.append(_c)
                        rng.shuffle(_rest)
                        deck.extend(_rest)
                        reveal_fired += 1
            # THE REPLACEMENT EFFECT APPLIES LAST, to everything this deck
            # dealt — combat swings and the attack triggers alike, because
            # Twinflame Tyrant says "a source you control" and an attack
            # trigger is one.
            # ETB damage is NONCOMBAT and already happened this main phase, so
            # it is added before the multiplier rather than per combat phase —
            # Twinflame Tyrant says "a source you control", and a Terror trigger
            # is one, but it fires once per creature and not once per swing.
            # SACRIFICE, AFTER THE SWING IS SNAPSHOTTED. `attackers` was taken
            # above, so a token converted here has already attacked — this is a
            # conversion, not a trade against this turn's combat.
            # COSTED SACRIFICES WITH WHAT THE TURN LEFT (2026-11-24, Edgar: "tokens into value").
            # A STATED POLICY, after the swing, before the free sweep: the lands' and rocks' mana
            # left over (never a Treasure -- that is next turn's mana) goes on the costed payoffs,
            # drains before draws, one activation at a time while mana and fodder last. Anje eats
            # a Blood token before a body. Each creature token sacrificed dies through the one
            # death door, so every payoff out sees it. Then Mentor of the Meek's {1} per small
            # creature that entered this turn, from what is still left.
            if model_sacrifice and (costed_sac_engines or paid_arrival_engines):
                for _ce in sorted(costed_sac_engines, key=lambda e: (-e["drain"], -e["draw"])):
                    while pool >= _ce["cost"]:
                        # THE PILOT'S LIFE FLOOR (config.LIFE_PAID_FLOOR) holds for a sacrifice
                        # paid with life as it does for a draw (Yawgmoth, 2026-12-14).
                        if _ce.get("life") and (sac_life_paid + draw_life_paid + _ce["life"]
                                                > GOLDFISH_OPPONENT_LIFE - LIFE_PAID_FLOOR):
                            break
                        _use_blood = _ce["blood_ok"] and blood > 0
                        _toks = [i for i, e in enumerate(battlefield) if e[4]]
                        if not _use_blood and not _toks:
                            break
                        if not spend(_ce["cost"], list(_ce["pips"])):
                            break
                        if _use_blood:
                            blood -= 1
                            artifact_sacs += 1
                            artifact_sacs_this_turn += 1
                        else:
                            _ti = min(_toks, key=lambda i: battlefield[i][0])
                            battlefield.pop(_ti)
                            creature_types.pop(_ti)
                            creature_flying.pop(_ti)
                            sacrifices += 1
                            own_deaths["sacs"] += 1
                            _before = tokens_converted
                            _deaths_after_combat(1, True)
                            if tokens_converted == _before:   # the activation is the value
                                tokens_converted += 1
                        etb_by["life"] += _ce["drain"]
                        sac_life_paid += _ce.get("life", 0)
                        if _ce["gain"]:
                            event_gain_events += 1
                            event_gain_total += _ce["gain"]
                        if _ce["draw"] and model_draw:
                            draw_n(_ce["draw"])
                if model_draw:
                    for _pe in paid_arrival_engines:
                        for _ in range(small_arrivals[0]):
                            if pool < _pe["cost"] or not spend(_pe["cost"], []):
                                break
                            draw_n(1)
            # A CONSOLIDATOR IS A REASON TO SACRIFICE ON ITS OWN (2026-11-24): the tokens that
            # already attacked go into Vish Kal as counters, a stated policy, whether or not a
            # death payoff is out. Its body must be on the battlefield to grow.
            _cons_at = next((i for i, e in enumerate(battlefield)
                             if len(e) > 12 and e[12] and e[12].get("name") in consolidators),
                            None) if consolidators else None
            if model_sacrifice and free_sac_outlet and (death_engines or _cons_at is not None):
                # THE GUARD IS ABOUT RE-ENTRANCY, NOT BOARD WIDTH (#34,
                # 2026-09-13). It was `n_sac >= SAC_LIMIT_PER_TURN`, which
                # STOPPED CONVERTING at twenty tokens — and twenty tokens is a
                # board Edgar genuinely reaches on turn ten under eminence with
                # Anointed Procession and Mondrak. Measured: lift the cap and
                # the hit rate goes 0.007 -> 0, with the per-turn series
                # unchanged, because nothing was ever runaway. The guard was
                # truncating a real board and calling it a loop.
                #
                # What its docstring names — "a death payoff that makes a token
                # is a loop" — is a genuine hazard and none of today's payoffs
                # do it: they drain, draw and make Treasure, none of which is a
                # battlefield entry. So the sweep iterates a SNAPSHOT of a list
                # it never appends to, and terminates structurally.
                #
                # `board_before` is the assertion that keeps it that way: if a
                # death payoff ever starts creating a creature, the battlefield
                # grows during the sweep and THAT is the runaway, caught by the
                # thing it actually is rather than by a number somebody tuned.
                board_before = len(battlefield)
                kept, kept_idx, n_sac = [], [], 0
                _eaten = []
                for idx_, entry in enumerate(battlefield):
                    is_tok = entry[4]
                    if not is_tok:
                        kept.append(entry)
                        kept_idx.append(idx_)
                        continue
                    n_sac += 1
                    _eaten.append(entry[0])
                    for eng in death_engines:
                        if eng.get("nontoken_only"):
                            continue  # a TOKEN died; "nontoken" payoffs do not see it
                        if eng.get("death_once"):
                            if id(eng) in death_once_used:
                                continue  # "triggers only once each turn"
                            death_once_used.add(id(eng))
                        # Life loss comes off the same number for the same reason the arrival
                        # channel says so, one opponent at 40 life, and no doubler reaches it.
                        _m = 1 if eng.get("death_once") else death_trigger_mult
                        etb_by["life"] += eng["death_drain"] * _m
                        draw_n(eng["death_draw"] * _m)
                        if model_treasures:
                            treasures += eng["death_treasure"] * _m
                if len(battlefield) > board_before:
                    # A death payoff put something onto the battlefield while we
                    # were sacrificing. That is the loop the guard is named for.
                    sac_cap_hits += 1
                battlefield[:] = kept
                if _cons_at is not None and _eaten:
                    # Each sacrifice is its own counter event, through the replacements.
                    _ci = kept_idx.index(_cons_at)
                    _grow = sum(apply_counter_mod(p_, counter_plus, counter_times)
                                for p_ in _eaten if p_ > 0)
                    _e = battlefield[_ci]
                    battlefield[_ci] = (_e[0] + _grow,) + _e[1:6] + (_e[6] + _grow,) + _e[7:]
                    consolidated += _grow
                # THE PARALLEL LISTS FOLLOW THE REBUILD. They did not until
                # 2026-09-11, so after a sacrifice the typed lifelink grant
                # read another creature's type line, and the haste grants
                # below would have done the same.
                creature_types[:] = [creature_types[i] for i in kept_idx]
                creature_flying[:] = [creature_flying[i] for i in kept_idx]
                sacrifices += n_sac
                own_deaths["sacs"] += n_sac
                # Every token here died to a payoff (the sweep runs only with one out).
                tokens_converted += n_sac
                sac_mana += n_sac * sac_mana_per
                if commander_recursion and commander_turn is not None:
                    _gain_experience(n_sac)
            # A SACRIFICE THAT DRAWS THE BODY'S POWER (2026-12-14, Tom, Bert, and William; Greater
            # Good), a STATED POLICY under Meren's declaration: once a turn per outlet, after
            # combat, the biggest creature she can return tonight (mana value <= experience + 1,
            # the counter its death earns), only when its power beats the discard by two; the
            # discard pitches spare lands, then the most expensive card, which feeds her yard.
            if (commander_recursion and commander_turn is not None and model_sacrifice
                    and model_draw and power_sac_draws):
                # drains before draws, as the costed loop does
                for _ps in sorted(power_sac_draws, key=lambda e: e.get("effect") != "drain"):
                    _best, _best_p = None, 0
                    for _i, _e in enumerate(battlefield):
                        _c = _e[12].get("card") if len(_e) > 12 and _e[12] else None
                        if _e[4] or _c is None or _c.get("is_commander"):
                            continue
                        if _ps["another"] and _c["name"] == _ps["name"]:
                            continue
                        _p_ = _e[0] + _read_power(_e, True)   # what it reads counts
                        if _c.get("cmc", 99) > experience + 1 or _p_ < _ps["discard"] + 2:
                            continue
                        if _best is None or _p_ > _best_p:
                            _best, _best_p = _i, _p_
                    if _best is None or pool < _ps["cost"] \
                            or not spend(_ps["cost"], list(_ps["pips"])):
                        continue
                    _sac_e = battlefield[_best]
                    _card = _sac_e[12]["card"]
                    _pw = _best_p
                    del battlefield[_best]
                    del creature_types[_best]
                    del creature_flying[_best]
                    _died_to_yard(_card)
                    _body_died(_sac_e)
                    sacrifices += 1
                    own_deaths["sacs"] += 1
                    _deaths_after_combat(1, is_token=False)
                    if _ps.get("effect") == "drain":
                        # Jarad: each opponent loses the body's power, off the same number the
                        # costed loop's drains come off (one seat at 40).
                        etb_by["life"] += _pw
                        power_sac_drained += _pw
                    else:
                        _n0 = len(hand)
                        draw_n(_pw)
                        power_sac_drawn += len(hand) - _n0
                        discard_n(_ps["discard"])
            # MEREN'S HALF OF THE OUTLET (2026-11-06): one non-token fodder creature, the
            # smallest body, after combat, so the end step has something to return. Its death
            # pays every death payoff (nontoken ones included) and an experience counter.
            if (commander_recursion and commander_turn is not None and model_sacrifice
                    and (free_sac_outlet or own_deaths["costed_outlet"])):
                _fod = [i for i, e in enumerate(battlefield)
                        if len(e) > 12 and e[12] and _is_fodder(e[12].get("card"))]
                # "all_fodder_with_payoff": with a death payoff out, every fodder body goes, a
                # drain for each; Meren still returns one. Otherwise the smallest one alone.
                _all = (commander_recursion["sacrifice"] == "all_fodder_with_payoff"
                        and (death_engines or death_drains))
                # A FODDER WHOSE DEATH PAYS GOES FIRST (2026-12-13): a pilot sacrifices Protean
                # Hulk on purpose; otherwise the smallest body, as before.
                # THE KOKUSHO LOOP (2026-12-14), a stated policy: a body whose own death drains
                # goes first when the counter its death earns lets her return it tonight
                # (experience + 1 >= its mana value): sacrifice, drain, back at the end step.
                def _pays_tonight(i):
                    _c = battlefield[i][12]["card"]
                    return bool(_c.get("death_tutor")) or bool(
                        _c.get("self_death_drain") and experience + 1 >= _c.get("cmc", 99))
                for _i in sorted(_fod if _all else _fod[:0] + ([min(
                        _fod, key=lambda i: (not _pays_tonight(i),
                                             battlefield[i][0]))] if _fod else []), reverse=True):
                    _card = battlefield[_i][12]["card"]
                    _sac_e = battlefield[_i]
                    del battlefield[_i]
                    del creature_types[_i]
                    del creature_flying[_i]
                    _died_to_yard(_card)
                    # ITS DEATH TRIGGER FIRES (2026-12-13): this outlet sent fodder to the yard
                    # without the death handler, so Ozox's Jumblebones and Hulk's fetch were
                    # read only under a wipe.
                    _body_died(_sac_e)
                    sacrifices += 1
                    own_deaths["sacs"] += 1
                    _deaths_after_combat(1, is_token=False)   # pays her experience counter
                    # THROUGH THE OUTLET THAT PAYS (2026-12-14, "fix Yawgmoth"): with a life-cost
                    # outlet that draws in play, the pilot sacrifices through it, a card for a life.
                    _lo = next((e for e in costed_sac_engines
                                if not e["cost"] and e.get("life") and e["draw"]), None)
                    if _lo is not None and model_draw and (
                            sac_life_paid + draw_life_paid + _lo["life"]
                            <= GOLDFISH_OPPONENT_LIFE - LIFE_PAID_FLOOR):
                        draw_n(_lo["draw"])
                        sac_life_paid += _lo["life"]
            # THE OTHER DEATHS OUR OWN CARDS CAUSE (2026-11-07, `own_death_profile`), after the
            # outlet and before her end step, so what died is there for her to return.
            def _kill(i, sacrificed=True):
                if sacrificed:
                    own_deaths["sacs"] += 1
                _e = battlefield.pop(i)
                creature_types.pop(i)
                creature_flying.pop(i)
                _body_died(_e)
                _c = (_e[12].get("card") if len(_e) > 12 and _e[12] else None)
                if commander_recursion and _c and not _e[4]:
                    _died_to_yard(_c)
                _deaths_after_combat(1, bool(_e[4]))

            def _expendable(i):
                # a token, or a spare body that makes no mana: killing a mana creature here
                # would leave its mana counted, so the policy never picks one
                _e = battlefield[i]
                _c = (_e[12].get("card") if len(_e) > 12 and _e[12] else None)
                if _e[4]:
                    return True
                return bool(_c and _is_fodder(_c) and not _c.get("produces"))
            # An edict is mandatory: one of our creatures dies for each, a spare one if there
            # is one (the edict creature itself is one), else the smallest that is not the
            # commander.
            while own_deaths["pending_edicts"]:
                own_deaths["pending_edicts"] -= 1
                _pool = [i for i in range(len(battlefield)) if _expendable(i)] or [
                    i for i in range(len(battlefield))
                    if not (len(battlefield[i]) > 12 and battlefield[i][12]
                            and (battlefield[i][12].get("card") or {}).get("is_commander"))]
                if _pool:
                    _kill(min(_pool, key=lambda i: battlefield[i][0]))
            # DIES AS IT ENTERS (2026-11-23): the card itself, never a spare -- Dreadnought's
            # "sacrifice it unless" left unpaid, a 0/0 cast at X=0. No outlet is needed.
            for _c in own_deaths["dying"]:
                _at = next((i for i in range(len(battlefield) - 1, -1, -1)
                            if len(battlefield[i]) > 12 and battlefield[i][12]
                            and battlefield[i][12].get("card") is _c), None)
                if _at is not None:
                    _kill(_at)
            own_deaths["dying"].clear()
            # EXPLOIT (2026-11-23): the smallest spare body, else the exploiter itself (it is a
            # body Meren brings back); its payoff's draw is read, a tutor payoff is not.
            for _draw in own_deaths["exploits"]:
                _pool = [i for i in range(len(battlefield)) if _expendable(i)] or [
                    i for i in range(len(battlefield))
                    if not (len(battlefield[i]) > 12 and battlefield[i][12]
                            and (battlefield[i][12].get("card") or {}).get("is_commander"))]
                if not _pool:
                    break
                _kill(min(_pool, key=lambda i: battlefield[i][0]))
                if model_draw and _draw:
                    draw_n(_draw)
            own_deaths["exploits"].clear()
            # THE BODIES THAT COME BACK (2026-11-07, `recurring_body_profile`), read under
            # Meren's declaration. A token made at an upkeep is summoning-sick, so making it here,
            # after combat, changes no attack; it is there for the outlet and her counter.
            def _maker_token(mk):
                creature_entered(mk["power"], turn, False, 1, toughness=mk["toughness"],
                                 is_token=True,
                                 info={"name": f'{mk["src"]} token', "scales": None,
                                       "prowess": 0, "vigilance": False, "maker": id(mk)})

            def _maker_has_one(mk):
                return any(len(e) > 12 and e[12] and e[12].get("maker") == id(mk)
                           for e in battlefield)
            _outlet = bool(free_sac_outlet) and commander_turn is not None
            if commander_recursion:
                # SHEOLDRED, WHISPERING ONE: one creature card back at each of our upkeeps after
                # the turn she arrived (made here, after combat: it would be summoning-sick).
                for _arr in own_deaths["upkeep_reanimators"]:
                    if _arr < turn and yard_creatures:
                        _pick = max(yard_creatures, key=lambda c: c["cmc"])
                        yard_creatures.remove(_pick)
                        _enter_by(_pick, "reanimate")
                # FOOTSTEPS OF THE GORYO: the body it returned dies at the end step.
                for _c in own_deaths["temp"]:
                    _at = next((i for i in range(len(battlefield) - 1, -1, -1)
                                if len(battlefield[i]) > 12 and battlefield[i][12]
                                and battlefield[i][12].get("card") is _c), None)
                    if _at is not None:
                        _kill(_at)
                own_deaths["temp"].clear()
                for _mk in own_deaths["makers"]:
                    if _mk["kind"] != "upkeep":
                        continue
                    # EACH upkeep (Ophiomancer): the opponents' upkeeps since our last turn,
                    # one seat each. With a free outlet and Meren out the token is sacrificed on
                    # the spot, so "if you control no Snakes" holds again at the next one.
                    if _mk["each"] and _mk["arrived"] < turn:
                        for _seat in range(GOLDFISH_OPPONENTS):
                            if _mk["only_if_none"] and _maker_has_one(_mk):
                                break
                            for _ in range(_mk["n"]):
                                _maker_token(_mk)
                            if _outlet and _mk["only_if_none"]:
                                _kill(next(i for i in range(len(battlefield) - 1, -1, -1)
                                           if len(battlefield[i]) > 12 and battlefield[i][12]
                                           and battlefield[i][12].get("maker") == id(_mk)))
                    # our own upkeep
                    if not (_mk["only_if_none"] and _maker_has_one(_mk)):
                        for _ in range(_mk["n"]):
                            _maker_token(_mk)
                # SELF-RETURNING CREATURES: Bloodghast on the turn a land entered, Reassembling
                # Skeleton and Teacher's Pest for their cost -- back, then (with a free outlet and
                # Meren out) sacrificed again. Capped at three trips a turn per card.
                for _c in [c for c in yard_creatures if (c.get("recurring") or {}).get(
                        "return_landfall") or (c.get("recurring") or {}).get("return_cost")]:
                    _rc = _c["recurring"]
                    _trips = 0
                    while _c in yard_creatures and _trips < 3:
                        if _rc["return_landfall"]:
                            if own_deaths["landfall_turn"] != turn or _trips:
                                break
                        elif not spend(_rc["return_cost"]):
                            break
                        yard_creatures.remove(_c)
                        _free_creature_enters(_c)
                        _trips += 1
                        if not _outlet:
                            break
                        _at = next((i for i in range(len(battlefield) - 1, -1, -1)
                                    if len(battlefield[i]) > 12 and battlefield[i][12]
                                    and battlefield[i][12].get("card") is _c), None)
                        if _at is None:
                            break
                        _kill(_at)
                # HOGAAK (2026-11-07): no mana may pay; convoke taps creatures that did not attack
                # (here: the ones that arrived this turn, the tokens just made included -- a floor),
                # and delve exiles graveyard cards, spells first, then the smallest creature cards.
                # Its two hybrid pips need two convoking creatures.
                # From the graveyard too: "You may cast this card from your graveyard" (V6's
                # reason for running it -- a wipe does not strand it).
                for card in [c for c in hand if (c.get("own_death") or {}).get("no_mana")] + [
                        c for c in yard_creatures if (c.get("own_death") or {}).get("no_mana")
                        and c["own_death"].get("cast_from_yard")]:
                    _led_iter(card, 26)
                    _in_yard = card in yard_creatures
                    _cv = sum(1 for e in battlefield if e[1] == turn)
                    _yard = len(yard_creatures) + yard_spells - (1 if _in_yard else 0)
                    if _cv < 2 or _cv + _yard < card["cmc"]:
                        continue
                    if _in_yard:
                        yard_creatures.remove(card)
                    _delve = max(0, int(card["cmc"]) - _cv)
                    _from_spells = min(_delve, yard_spells)
                    yard_spells -= _from_spells
                    for _c in sorted(yard_creatures, key=lambda c: c["cmc"])[:_delve - _from_spells]:
                        yard_creatures.remove(_c)
                    if _in_yard:
                        hand.append(card)
                    _note_cast(card, from_yard=_in_yard)
                    bodies_cum += card["creature_bodies"] if model_combat else card["bodies"]
                    _resolve_body(card)
                _led_iter_end(26)
                # EVERY TOKEN GOES TO THE OUTLET with Meren out: each one is a counter. A token
                # that sacrifices itself (Spawn, Scion) is its own outlet, so it goes with no
                # altar out too (2026-11-23); the {C} it makes is not counted, a floor.
                if _outlet or commander_turn is not None:
                    for _i in sorted((i for i, e in enumerate(battlefield) if e[4] and (
                            _outlet or (len(e) > 12 and e[12] and e[12].get("self_sac")))),
                            reverse=True):
                        _kill(_i)
            if commander_recursion and commander_turn is not None:
                # SELF-SACRIFICE, the Meren pilot's habit: Sakura-Tribe Elder, Spore Frog,
                # Cankerbloom and Haywire Mite go every turn she is out (paying any mana in front
                # of the sacrifice), because her end step brings the best of them back. What
                # the sacrifice does (Elder's land, Frog's fog) is not read.
                for _i in sorted((i for i, e in enumerate(battlefield)
                                  if len(e) > 12 and e[12] and e[12].get("card")
                                  and (e[12]["card"].get("own_death") or {}).get("self_sac")
                                  and _is_fodder(e[12]["card"])), reverse=True):
                    if spend(battlefield[_i][12]["card"]["own_death"]["self_sac_cost"]):    # an ability: no creature-only mana
                        _sl = battlefield[_i][12]["card"]["own_death"].get("self_sac_lands") or 0
                        _kill(_i)
                        # ITS LAND (2026-12-16): Elder's basic onto the battlefield, a landfall.
                        for _k in range(_sl):
                            _got = _ramp_fetch("basic")
                            if _got is None:
                                break
                            lands_in_play += 1
                            sources.append(_got["colors"])
                            _effect_landfall()
            # THE EARTHBEND LOOP (`EARTHBEND_SAC`): the earthbent land is sacrificed after combat,
            # the turn it became a creature, and returns tapped -- a death, then a landfall.
            if commander_recursion and EARTHBEND_SAC != "never" and (
                    EARTHBEND_SAC == "always" or free_sac_outlet):
                _ei = next((i for i, e in enumerate(battlefield)
                            if len(e) > 12 and e[12] and e[12].get("earthbent")), None)
                if _ei is not None:
                    _kill(_ei)
                    earthbend_loops += 1
                    _effect_landfall()
            # A CLAMP kills an X/1 for its equip cost and draws on the death, as long as there is
            # mana and a spare body small enough. Out of Meren's block since 2026-11-11: any deck
            # with the sacrifice channel on clamps its tokens (Edgar). The draw is a death
            # trigger, so a Teysa doubles it.
            for _clamp in own_deaths["clamps"]:
                while True:
                    _small = [i for i in range(len(battlefield)) if _expendable(i)
                              and battlefield[i][6] <= _clamp["toughness_minus"]]
                    if not _small or not spend(_clamp["equip"]):
                        break
                    _kill(min(_small, key=lambda i: battlefield[i][0]), sacrificed=False)
                    if model_draw:
                        draw_n(_clamp["draw"] * death_trigger_mult)
            # MAZIREK: a +1/+1 counter on each creature we control for every sacrifice this turn,
            # through the counter replacements; applied after combat, so it grows next turn's swing.
            if own_deaths["sac_counters"] and own_deaths["sacs"]:
                _k = apply_counter_mod(1, counter_plus, counter_times) * own_deaths["sacs"] \
                    * own_deaths["sac_counters"]
                for _i, _c in enumerate(battlefield):
                    battlefield[_i] = (_c[0] + _k,) + _c[1:]
                commander_counters += _k * _cmd_out()
            own_deaths["sacs"] = 0
            # ACTIVATED PROLIFERATE (2026-11-08), after combat and before Meren's end step reads
            # the count. A tap ability once a turn; an untapped one (Yawgmoth) up to three times.
            # A discard pays with a spare card: a land beyond the first in hand once five are in
            # play, else the highest mana value creature card (it lands in the graveyard, where
            # Meren and the reanimation spells want it). Life costs are not tracked.
            if commander_recursion and prolif_activators and experience > 0:
                for _pc in prolif_activators:
                    for _ in range(1 if _pc["tap"] else 3):
                        if experience <= 0:
                            break
                        _spare = None
                        if _pc["discard"]:
                            _lands_h = [c for c in hand if c["is_land"]]
                            _crs = [c for c in hand if not c["is_land"]
                                    and "Creature" in (c.get("type_line") or "")]
                            if len(_lands_h) > 1 and lands_in_play >= 5:
                                _spare = _lands_h[-1]
                            elif _crs:
                                _spare = max(_crs, key=lambda c: c["cmc"])
                            else:
                                break
                        _pp = [frozenset({x}) for x in _pc["pips"]]
                        if not spend(_pc["generic"] + len(_pc["pips"]), _pp or None):
                            break
                        if _spare is not None:
                            hand.remove(_spare)
                            _to_yard([_spare])
                        _proliferate()
            # END-STEP TOKENS (Jadar): made now, there for the outlet next turn.
            if commander_recursion:
                for _mk in own_deaths["makers"]:
                    if _mk["kind"] == "end_step" and not (_mk["only_if_none"]
                                                          and _maker_has_one(_mk)):
                        for _ in range(_mk["n"]):
                            _maker_token(_mk)
            # MEREN'S END STEP: the best creature card in the graveyard. To the battlefield if
            # its mana value is within the experience, through the one free-entry door (its
            # ETB fires, its payoffs register); otherwise to hand. Best = highest mana value,
            # a stated policy.
            if commander_recursion and commander_turn is not None and yard_creatures:
                _ok = [c for c in yard_creatures if c["cmc"] <= experience]
                _pick = max(_ok or yard_creatures, key=lambda c: c["cmc"])
                yard_creatures.remove(_pick)
                # WHAT SHE BROUGHT BACK, AND WHAT IT DID (2026-12-14, the pilot: "how many
                # creatures she brings back, their mana cost, damage, etb's"): one record per
                # return, its entry's damage and drain, tokens and cards read as the difference
                # across the entry (raw, before any damage multiplier).
                _before = (sum(etb_by.values()), etb_drained, tokens_made, drawn_extra + gained_free)
                if _ok:
                    recursion_to_battlefield += 1
                    meren_returns.append((int(_pick["cmc"]), turn))
                    _enter_by(_pick, "meren")
                    meren_return_log.append({
                        "turn": turn, "name": _pick["name"], "mv": int(_pick["cmc"]), "to": "battlefield",
                        "damage": (sum(etb_by.values()) - _before[0]) + (etb_drained - _before[1]),
                        "tokens": tokens_made - _before[2],
                        "cards": drawn_extra + gained_free - _before[3]})
                    # A body that dies as it enters dies here, in her end step (2026-11-23):
                    # Hangarback Walker back at X=0 is a counter every end step.
                    if _pick in own_deaths["dying"]:
                        own_deaths["dying"].remove(_pick)
                        _at = next((i for i in range(len(battlefield) - 1, -1, -1)
                                    if len(battlefield[i]) > 12 and battlefield[i][12]
                                    and battlefield[i][12].get("card") is _pick), None)
                        if _at is not None:
                            _kill(_at)
                else:
                    recursion_to_hand += 1
                    hand.append(_pick)
                    seen.add(_pick["name"])
                    meren_return_log.append({"turn": turn, "name": _pick["name"],
                                             "mv": int(_pick["cmc"]), "to": "hand",
                                             "damage": 0, "tokens": 0, "cards": 0})
            # THE SWING ALONE, KEPT APART (2026-11-24): `damage_by_turn` also carries what
            # entered, died and pinged this turn (`etb_by`: the sacrifice sweep's drains
            # included), so it could not say whether a kill came from attacking an empty board
            # or from the drain the deck is built on. `combat_only_by_turn` is the attack.
            # STARWINDER (2026-12-07, sharknado study 059): "Whenever a creature you control deals
            # combat damage to a player, you may draw that many cards." Summed over the swing it is
            # the combat damage dealt, after the combat multipliers (Fiery Emancipation triples the
            # hit, so it triples the draw). CARRIED like every combat draw: the payoffs settled
            # before combat, so Shabraz takes his counters at the next settlement. "You may": the
            # stated policy draws all of it but never below `LIFE_CHAIN_LIBRARY_FLOOR`. A warped
            # Starwinder is still here -- it leaves at the end step, below.
            if model_combat and dealt > 0:
                _tcd = sum(1 for _e in battlefield if len(_e) > 12 and _e[12]
                           and (((_e[12].get("card") or {}).get("combat") or {})
                                .get("team_combat_draw")))
                if _tcd:
                    _n_tcd = min(int(dealt * _combat_mult()) * _tcd,
                                 max(0, len(deck) - LIFE_CHAIN_LIBRARY_FLOOR))
                    if _n_tcd > 0:
                        _b4 = drawn_this_turn
                        draw_n(_n_tcd)
                        carried_draws += drawn_this_turn - _b4
            _swing = dealt * _combat_mult() * life_loss_mult
            dealt = (dealt * _combat_mult() + sum(_n * _noncombat_mult(_kind)
                                                  for _kind, _n in etb_by.items())) * life_loss_mult
            opponent_life -= dealt
            damage_by_turn.append(dealt)
            combat_only_by_turn.append(_swing)
            # A damage doubler doubles the damage a source deals, and infect
            # converts what is dealt, so the multiplier applies to counters too.
            poisoned *= _combat_mult()
            opponent_poison += poisoned
            poison_by_turn.append(poisoned)
            # OCELOT PRIDE, at the beginning of our end step (2026-11-27): a Cat if we gained life
            # this turn, then -- with the city's blessing, ten or more permanents once -- a copy of
            # every token that entered this turn and is still ours: creature tokens on the board,
            # and the Treasure and Blood made this turn that are still unspent. A FLOOR: a Treasure
            # spent this turn may have been an old one, and the copies are not doubled again.
            if ocelot_engines:
                _perms = (lands_in_play + len(battlefield) + treasures + tapped_treasures + blood
                          + sum(1 for c in permanents_in_play
                                if "Creature" not in (c.get("type_line") or "")))
                if any((e["end_step_token_copy"] or {}).get("ascend") for e in ocelot_engines) \
                        and _perms >= 10:
                    city_blessing = True
                _gained = event_gain_events > 0 or lifelink_power > 0
                for _oe in ocelot_engines:
                    _lt = _oe["end_step_life_token"]
                    if _lt and _gained:
                        creature_entered(_lt["power"], turn, False, 1, toughness=_lt["toughness"],
                                         is_token=True, type_line="Creature — " + _lt["type"],
                                         colors=("W",))
                        bodies_cum += 1
                    _cp = _oe["end_step_token_copy"]
                    if _cp and (city_blessing or not _cp["ascend"]):
                        _new = [i for i, e in enumerate(battlefield) if e[4] and e[1] == turn]
                        for i in _new:
                            _e = battlefield[i]
                            creature_entered(_e[0], turn, _e[2], _e[3], toughness=_e[6],
                                             is_token=True, type_line=creature_types[i],
                                             flying=creature_flying[i], colors=tuple(_e[11]))
                        bodies_cum += len(_new)
                        _tr_now = treasures + tapped_treasures
                        _tr_made = _tr_now - _tr_start + (treasures_spent - _tr_spent_start)
                        if model_treasures:
                            treasures += max(0, min(_tr_made, _tr_now))
                        blood += max(0, min(blood - _blood_start, blood))
            # A WARPED PERMANENT IS EXILED at the beginning of the end step (CR 702.185a): it
            # leaves, and nothing dies -- no death trigger, no graveyard. Its combat draw was paid
            # above. Its engines registered on arrival are not unregistered: a floor the other way
            # for any warp card with a standing engine (Starwinder has none but the draw).
            for _wc in warped_this_turn:
                _at = next((i for i in range(len(battlefield) - 1, -1, -1)
                            if len(battlefield[i]) > 12 and battlefield[i][12]
                            and battlefield[i][12].get("card") is _wc), None)
                if _at is not None:
                    battlefield.pop(_at)
                    creature_types.pop(_at)
                    creature_flying.pop(_at)
                _tl_w = _wc.get("type_line") or ""
                _pi = next((i for i in range(len(battlefield_types) - 1, -1, -1)
                            if battlefield_types[i] == _tl_w and battlefield_mv[i] == _wc["cmc"]),
                           None)
                if _pi is not None:
                    for _lst in (battlefield_pips, battlefield_types, battlefield_mv,
                                 battlefield_rooms):
                        _lst.pop(_pi)
                warp_exile.append(_wc)
            warped_this_turn.clear()
            # THE ONE-TURN TOKEN COPIES LEAVE, at the end step, after they have
            # attacked and after their arrival payoffs have been counted. Placed
            # HERE on purpose: above `board_power_by_turn` below, so a board
            # doubling that lasts one turn never shows up as a permanent board.
            # Reported as a FLOOR in both directions — the tokens are gone from
            # the board series, and the deaths they cause are not credited.
            if any(e[8] for e in battlefield):
                _keep = [i for i, e in enumerate(battlefield) if not e[8]]
                # THESE ARE DEATHS, AND THE DECK IS PAID FOR THEM. Molten
                # Duplication's copies are sacrificed at the beginning of the
                # next end step, so on a board of eight that is eight Goblins
                # dying at once — which is the SECOND HALF of the line, and the
                # reason goblin-storm runs Pashalik Mons and Boggart Shenanigans
                # at all. Until `death_damage` existed neither was read, so this
                # was a real effect the model had no field for.
                #
                # AN EVENT, NOT THE RATE. `model_deaths` carries a per-turn
                # average read off a Forge run; these deaths are caused by the
                # card's own text and are counted as they happen. Gated on the
                # same flag, because a deck that has not declared a death rate
                # has no death payoffs in `death_drains` to fire.
                _n_died = len(battlefield) - len(_keep)
                _deaths_after_combat(_n_died, True)      # copies are tokens
                battlefield[:] = [battlefield[i] for i in _keep]
                creature_types[:] = [creature_types[i] for i in _keep]
                creature_flying[:] = [creature_flying[i] for i in _keep]
            # BOARD POWER IS ACTUAL POWER. A double-striker is not a bigger
            # creature, so the multiplier belongs to the damage series and
            # never to this one.
            # A TOKEN PER ENCHANTMENT THAT LANDED THIS TURN. Summoning-sick
            # like any other arrival, so it swells NEXT turn's swing — the same
            # call the attack-trigger tokens above already make.
            for eng in enchantment_token_engines:
                for _ in range(eng["enchantment_token_bodies"] * enchantments_entered):
                    creature_entered(eng["enchantment_token_power"], turn,
                                     False, 1, is_token=True)
                    bodies_cum += 1

            # A GOD SWITCHES ON when devotion reaches its threshold, and it is
            # checked AFTER the turn's permanents have resolved because they are
            # what moves devotion. It arrives with summoning sickness like any
            # other creature: `creature_entered` stamps this turn.
            if pending_gods:
                still = []
                for card, combat in pending_gods:
                    gate = card["devotion_gate"]
                    if devotion_of(battlefield_pips, gate["colors"]) >= gate["threshold"]:
                        creature_entered(
                            combat["power"], turn, combat["haste"],
                            2 if combat["double_strike"] else 1, is_legendary=True,
                            type_line=card.get("type_line") or "",
                            flying=combat["flying"])
                        if model_combat and combat["team_haste"]:
                            haste_grants.append(combat["team_haste"])
                    else:
                        still.append((card, combat))
                pending_gods[:] = still

            # THE COUNTERS ARE ON THE BOARD (2026-11-04). `counter_power` was folded into the swing
            # and left out of here, so a 3/3 with twenty counters read as three: "Total power on
            # the battlefield" meant printed power. A prowess pump has worn off by now.
            # WHAT IS STANDING (2026-12-13): the creatures on the battlefield at the end of the
            # turn, tokens included, after the one-turn copies have left. `bodies_by_turn` counts
            # the bodies MADE since the last wipe, and a body sacrificed or dead still counts
            # there; a gate that says "on the table" reads this one.
            standing_by_turn.append(len(battlefield))
            board_power_by_turn.append(
                sum(p for p, *_ in battlefield)
                + team_anthem * len(battlefield)
                + sum(_lord_bonuses(transient=False))
                + counter_power)
            # AN ASSEMBLED INFINITE ENDS THE GAME (`model_combos`, 2026-11-09). Every piece of a
            # Spellbook line on the battlefield at the end of the turn, AND a way for the loop to
            # finish: the line itself mills, damages or drains, or it makes infinite deaths while
            # a death-drain payoff is out (The Meathook Massacre). A loop of infinite tokens or
            # mana with no finisher is not a kill. Creatures are read off the battlefield (a
            # sacrificed piece is gone); other permanents off `permanents_in_play`, which nothing
            # removes. Unopposed, like every kill here: no counterspell, no removal in response.
            if combo_lines and kill_turn is None:
                _on = {e[12].get("name") for e in battlefield if len(e) > 12 and e[12]}
                _on |= {c["name"] for c in permanents_in_play
                        if "Creature" not in (c.get("type_line") or "")}
                for _ln in combo_lines:
                    if not _ln["cards"] <= _on:
                        continue
                    # WHOLE, WHETHER OR NOT IT FINISHES (2026-11-24): the turn a line first
                    # had every piece on the battlefield. Edgar's loop is a line here
                    # (Plunderer, Altar, Skeleton); a kill also needs its finisher out.
                    if combo_assembled_turn is None:
                        combo_assembled_turn = turn
                    if _combo_finishes(_ln, True):
                        kill_turn, kill_by, combo_win = turn, "combo", _ln["id"]
                        break
            if kill_turn is None and (opponent_life <= 0
                                      or opponent_poison >= GOLDFISH_POISON_TO_LOSE):
                kill_turn = turn
                kill_by = "life" if opponent_life <= 0 else "poison"

        # ── the commander animates an enchantment ───────────────────────────
        #
        # "{1}{W}: Target non-Aura enchantment you control becomes a creature in
        # addition to its other types and has base power and base toughness each
        # equal to its mana value." UNIQUE IN THE CORPUS — one card — so it is
        # DECLARED per deck like the attack tutor was, not pattern-matched.
        #
        # An animated permanent has been under your control since the turn began,
        # so it is NOT summoning sick and can attack the same turn. Biggest mana
        # value first, because power is mana value here and the ability is
        # repeatable but mana-limited.
        # ── unlocking a Room ────────────────────────────────────────────────
        #
        # CR 709.5e: paying a locked half's mana cost is a SPECIAL ACTION, taken
        # at sorcery speed in your own main phase with an empty stack — so it
        # belongs here, after the turn's casting and before animation, and it
        # spends from the same pool.
        #
        # It buys two things a card in hand does not. The permanent's mana value
        # becomes both doors combined (CR 709.5 + 202.3d), which is what the
        # animate scan below reads to set base power; and it FULLY UNLOCKS a
        # Room, which re-fires every Eerie payoff for no card from hand. Cheapest
        # door first, because opening two small ones beats opening one large one
        # when the Eerie trigger is the point.
        for _i, _room in sorted(
                ((i, r) for i, r in enumerate(battlefield_rooms)
                 if r and not r["open"]),
                key=lambda ir: ir[1]["unlock_cost"]):
            if not spend(_room["unlock_cost"], _room["unlock_pips"]):
                continue
            _room["open"] = True
            battlefield_mv[_i] = _room["full_mv"]
            rooms_unlocked += 1

            # WHAT THE DOOR ACTUALLY DOES, applied here and nowhere earlier.
            # 26 of the 30 Rooms in the corpus carry a "When you unlock this
            # door" clause and none of it was read: the model paid the unlock
            # cost and got a bigger animation target for it, which made an
            # 8-mana investment look like a body and nothing else.
            _on = _room.get("on_unlock") or {}
            # The same token convention the cast path uses: `token_power` is the
            # TOTAL across bodies, so a 6/6 Demon is (6, 1) and not (6, 6). Doing
            # this by hand was worth catching -- `combat_profile(card)["power"]`
            # is the CARD's power, which is 0 for a Room, so a 6/6 would have
            # entered as a 1/1.
            _uc = _on.get("combat") or {}
            if (model_combat or model_draw) and _uc.get("token_bodies"):
                _each = _uc["token_power"] // max(_uc["token_bodies"], 1)
                for _ in range(_uc["token_bodies"] * token_multiplier):
                    creature_entered(_each, turn, False, 1, is_token=True)
                    bodies_cum += 1
            _ud = _on.get("drain")
            if model_drain and _ud and any(
                    _ud[k] for k in ("payoff_equal", "payoff_fixed",
                                     "gain_recurring", "gain_per_enchantment",
                                     "gain_per_creature", "drain_recurring",
                                     "drain_per_enchantment", "gain_team_counters",
                                     "gain_self_counter")):
                drain_permanents.append(_ud)
            _udr = _on.get("draw") or {}
            if model_draw and _udr.get("etb_draw"):
                drawn_extra += _udr["etb_draw"]

        if commander_animate and commander_turn is not None:
            cost = commander_animate["cost"]
            while pool >= cost:
                best, best_mv = -1, 0
                for i, (tl_, mv_) in enumerate(zip(battlefield_types, battlefield_mv)):
                    if i in animated_idx:
                        continue
                    if commander_animate["scope"] not in tl_:
                        continue
                    if commander_animate.get("exclude", "Aura") in tl_:
                        continue
                    if "Creature" in tl_:      # already a body
                        continue
                    if mv_ > best_mv:
                        best, best_mv = i, mv_
                if best < 0 or best_mv <= 0:
                    break
                pool -= cost
                animated_idx.add(best)
                # "becomes a creature IN ADDITION TO ITS OTHER TYPES" — so an
                # animated enchantment is now an ENCHANTMENT CREATURE, and the
                # commander's own grant of deathtouch, lifelink and hexproof
                # covers it. That is the synergy, and it only works if the type
                # line travels with the body.
                creature_entered(int(best_mv), turn - 1, False, 1,
                                 type_line=battlefield_types[best] + " Creature")

        # ── mass animation ──────────────────────────────────────────────────
        #
        # Starfield of Nyx: once five or more enchantments are out, every OTHER
        # non-Aura enchantment is a creature with power equal to its mana value.
        # Free, static, and board-wide — the commander's {1}{W} without the
        # mana. Applied after the turn's permanents have resolved, because they
        # are what crosses the threshold.
        if model_combat and mass_animate_threshold:
            ench = sum(1 for tl_ in battlefield_types if "Enchantment" in tl_)
            if ench >= mass_animate_threshold:
                for i, (tl_, mv_) in enumerate(zip(battlefield_types, battlefield_mv)):
                    if i in animated_idx or "Aura" in tl_ or "Creature" in tl_:
                        continue
                    if "Enchantment" not in tl_ or mv_ <= 0:
                        continue
                    animated_idx.add(i)
                    creature_entered(int(mv_), turn - 1, False, 1,
                                     type_line=tl_ + " Creature")

        # ── deaths ──────────────────────────────────────────────────────────
        #
        # NOTHING DIED IN THIS SIMULATION UNTIL NOW, and that blanked two cards
        # in zur-enchantress outright: The Meathook Massacre and Bastion of
        # Remembrance, both named in `meta.drain_not_modelled`. In a deck with
        # eleven token-makers feeding them, that is not a rounding error.
        #
        # THE RATE IS MEASURED, NOT AUTHORED. `model_deaths` carries a
        # per-own-turn rate for our creatures and for the opponents', and a
        # `source` naming the Forge run it was read off. That distinction is the
        # whole design: a figure computed from a rate somebody invented is the
        # deleted engine lift again, where three defensible declarations of one
        # list gave +0.007, -0.036 and +0.014 on the same 10,000 games.
        #
        # AND THE CREATURES ACTUALLY LEAVE. Firing the drain without removing
        # the body would hand the deck free damage and no cost, which is worse
        # than not modelling it at all — the board is already overstated here by
        # never losing anything. Weakest first: chump blockers and tokens die
        # before real threats.
        if model_deaths and turn > 1:
            own_death_debt += model_deaths["own_per_turn"]
            opponent_death_debt += model_deaths["opponent_per_turn"]
            n_own = int(own_death_debt)
            own_death_debt -= n_own
            n_opp = int(opponent_death_debt)
            opponent_death_debt -= n_opp

            for _ in range(n_own):
                if not battlefield:
                    break
                # The weakest body dies -- the first of the lowest power, which
                # is what the stable sort-then-pop this replaces removed -- and
                # the parallel lists lose the same index.
                weakest = min(range(len(battlefield)), key=lambda k: battlefield[k][0])
                _died = battlefield.pop(weakest)
                creature_types.pop(weakest)
                creature_flying.pop(weakest)
                _body_died(_died)
                bodies_cum = max(0, bodies_cum - 1)
                # A goldfish has one opponent at 40 life, so damage and life
                # loss reduce the same number — but they are counted from
                # separate fields because they are NOT the same at a table:
                # life loss ignores damage prevention and hits through a
                # Platinum Angel. Folding them into one number could not be
                # unfolded later without re-reading every card. The body that
                # died says whether it was a token, so a "nontoken" payoff
                # sees the real creature and not the token (2026-10-19).
                _deaths_after_combat(1, bool(_died[4]))
            for _ in range(n_opp):
                # KALITAS FIRST (2026-11-24): the creature is exiled instead, so nothing sees
                # it die, and we get the token. Every opponent death is read as nontoken here
                # (the measured rate does not split them), a ceiling on the tokens.
                if opponent_death_replacers:
                    _tk = opponent_death_replacers[0]
                    creature_entered(_tk["power"], turn, False, 1, toughness=_tk["toughness"],
                                     is_token=True, type_line="Token Creature — " + _tk["type"])
                    continue
                for prof in opponent_death_gains:
                    deaths_gained += prof["gain_on_opponent_death"] * death_trigger_mult
                _grow_on_death(1)
                # ANY CREATURE DYING PAYS (2026-11-24): Blood Artist and Falkenrath Noble see an
                # opponent's creature die too; "you control" payoffs do not.
                _fired_opp = set()
                for eng in death_drains:
                    if not eng.get("death_any_controller") or id(eng) in _fired_opp:
                        continue
                    _fired_opp.add(id(eng))
                    if eng.get("death_once"):
                        if id(eng) in death_once_used:
                            continue
                        death_once_used.add(id(eng))
                        _reps = 1
                    else:
                        _reps = death_trigger_mult
                    deaths_drained += eng["death_drain"] * _reps
                    deaths_damaged += eng["death_damage"] * _reps
                    if eng["death_draw"]:
                        draw_n(eng["death_draw"] * _reps)
                    if model_treasures:
                        treasures += eng["death_treasure"] * _reps

        # ── the drain pillar ────────────────────────────────────────────────
        #
        # Runs OUTSIDE the combat block, because a drain deck kills without ever
        # attacking and gating this on `model_combat` would reproduce the bug it
        # exists to fix.
        #
        # EVENTS AND TOTAL ARE TRACKED SEPARATELY, and they have to be: "target
        # opponent loses that much life" (Vito) scales with the AMOUNT gained,
        # while "each opponent loses 1 life" (Marauding Blight-Priest) fires once
        # per GAIN EVENT whatever the amount. Aggregating a turn into one event
        # would understate the second by however many times you gained.
        if model_drain:
            def _x_for(d):
                """X, as a real count of what the card names. 1 when the subject
                is one this model cannot count — never 0, because the card does
                do something."""
                if not d["scales_with"]:
                    return 1
                return max(1, sum(1 for tl in battlefield_types
                                  if d["scales_with"] in tl))

            gain_total = gain_events = 0
            gained_this_turn = 0
            for d in drain_permanents:
                # EERIE FIRES ON AN UNLOCK AND CONSTELLATION DOES NOT. Both read
                # "whenever an enchantment you control enters"; only Eerie adds
                # "and whenever you fully unlock a Room". Crediting the unlock to
                # every per-enchantment payoff would over-pay the plain
                # constellation cards, which is the whole reason the flag exists.
                _events = enchantments_entered + (
                    rooms_unlocked if d.get("eerie") else 0)
                if d["gain_recurring"]:
                    gain_total += d["gain_recurring"] * _x_for(d); gain_events += 1
                if d["gain_per_enchantment"] and _events:
                    gain_total += d["gain_per_enchantment"] * _events
                    gain_events += _events
                if d["gain_per_creature"] and creatures_entered_this_turn:
                    gain_total += d["gain_per_creature"] * creatures_entered_this_turn
                    gain_events += creatures_entered_this_turn
            # Lifelink gains what those creatures DEALT, so it is capped by the
            # damage actually dealt this turn — one event, because the combat
            # model resolves a swing as a single number.
            # A death that gains life is a GAIN EVENT like any other, so it
            # feeds Vito and Marauding Blight-Priest exactly as a Shrine tick
            # does. That chain is the reason the Meathook's third ability is
            # worth anything here.
            if deaths_gained:
                gain_total += deaths_gained
                gain_events += 1
            if etb_gained:
                gain_total += etb_gained
                gain_events += 1
            # EACH TRIGGER IS ITS OWN GAIN EVENT: Shabraz's life on a
            # seven-card wheel is seven events, which is what Archangel of
            # Thune and Marauding Blight-Priest are paid on.
            gain_total += event_gain_total
            gain_events += event_gain_events
            # A GRANT COVERS THE WHOLE TYPE, and it is worth far more than any
            # one lifelink creature: Zur, Eternal Schemer gives it to EVERY
            # enchantment creature, and this deck runs twenty-odd. Summed over
            # the board rather than accumulated on arrival, because a grant that
            # lands later covers everything already out.
            # ZIPPED TWO DIFFERENT LISTS. `battlefield_types` holds every
            # nonland permanent; `battlefield` holds only creatures. Pairing
            # them positionally matched a creature's power against an unrelated
            # permanent's type line, so the grant figure was computed from
            # garbage. The type line now rides WITH the creature.
            granted = 0
            if lifelink_granted_types:
                for tl_, (pw_, _a, _h, _m, _tok, *_) in zip(creature_types, battlefield):
                    if any(ty_ in tl_ for ty_ in lifelink_granted_types) or (
                            _tok and "<tokens>" in lifelink_granted_types):
                        granted += pw_
            effective_lifelink = max(lifelink_power, granted)
            if effective_lifelink and damage_by_turn:
                # Lifelink gains the DAMAGE dealt, not the life lost: Bloodletter's doubling
                # (`life_loss_mult`) is taken back out (2026-11-11).
                linked = min(effective_lifelink, damage_by_turn[-1] / life_loss_mult)
                if linked > 0:
                    gain_total += linked; gain_events += 1

            # THE LIFE WE GAINED, cumulative (2026-11-24): every gain event this turn, lifelink
            # included -- the half of the pilot's "life gain, life drain" nothing reported.
            life_gained += gain_total
            gained_this_turn = gain_total
            life_gained_by_turn.append(life_gained)
            # COUNTERS ON A GAIN EVENT (Archangel of Thune, Ajani's Pridemate),
            # through the counter replacements like every other counter event.
            # Applied here, after combat, so this turn's gains grow next turn's
            # swing — a floor where a wheel resolved before combat.
            _cmd_out_now = _cmd_out()
            for d in drain_permanents:
                if d["gain_team_counters"] and gain_events:
                    _k = apply_counter_mod(d["gain_team_counters"], counter_plus,
                                           counter_times) * gain_events
                    for _i, _c in enumerate(battlefield):
                        battlefield[_i] = (_c[0] + _k,) + _c[1:]
                    commander_counters += _k * _cmd_out_now
                if d["gain_self_counter"] and gain_events:
                    _gk = apply_counter_mod(d["gain_self_counter"], counter_plus,
                                            counter_times) * gain_events
                    counter_power += _gk
                    if d["attack_pump_own_counters"]:
                        own_counters[id(d)] = own_counters.get(id(d), 0) + _gk
            drained = deaths_drained + deaths_damaged + etb_drained
            for d in drain_permanents:
                drained += d["drain_recurring"] * _x_for(d)
                drained += d["drain_per_enchantment"] * (
                    enchantments_entered + (rooms_unlocked if d.get("eerie") else 0))
                if d["payoff_equal"]:
                    drained += gain_total
                drained += d["payoff_fixed"] * gain_events
            drained *= life_loss_mult
            drain_by_turn.append(drained)
            if drained:
                opponent_life -= drained
                if kill_turn is None and opponent_life <= 0:
                    kill_turn = turn
                    kill_by = "life"

        # ALL THE DAMAGE THIS TURN (2026-11-04): the swing and its triggers, the discard and draw
        # payoffs, and the drain. `damage_by_turn` holds the first alone, so "damage @T10" could
        # not see a Brallin ping or a Needlehead, on the deck that wins with them.
        total_damage_by_turn.append(
            (damage_by_turn[-1] if model_combat else 0) + _evt_dmg
            + (drain_by_turn[-1] if model_drain else 0))

        # Measured against the turn's FULL mana — lands, rocks and the
        # Treasure stockpile — because a Treasure you are holding is mana you
        # could have spent. `pool` has already been drawn down by the main
        # phase, so this asks what was reachable at the START of it.
        available = lands_in_play * (1 + land_mana_bonus) + rock_production + treasures
        stall_by_turn.append(not any(
            (not c["is_land"]) and c["cmc"] <= available for c in hand))
        for _rs in ritual_sources:          # ritual mana does not outlive its turn
            if _rs in sources:
                sources.remove(_rs)
        # NARSET'S END STEP (2026-11-04). After `discarded_by_turn` for the same reason as the hand
        # limit below: a discard here pays next main phase, a turn late for a ping and in time
        # for a counter's next swing. The draws are carried beside it. Taken when the turn cast
        # at least as many spells as the hand holds, so it never loses cards. A floor: Rielle's
        # first discard of the turn is not fired off it.
        if end_step_wheels and model_draw and model_discard and spells_cast_this_turn \
                and spells_cast_this_turn >= len(hand) and len(deck) > LIFE_CHAIN_LIBRARY_FLOOR:
            _before = drawn_this_turn
            discard_n(0, everything=True)
            draw_n(spells_cast_this_turn)
            # `+=` since 2026-11-06: combat draws are carried too.
            carried_draws += drawn_this_turn - _before
        # THE HAND LIMIT. After `discarded_by_turn` is taken, so these discards pay Brallin
        # and friends NEXT turn: a turn late against a table, a floor. `discard_n`'s stated
        # policy picks them, spare lands first and then the most expensive.
        # SMUGGLER'S SHARE (2026-11-25): at OUR end step, a card for each opponent who drew two or
        # more this turn -- `opponent_draws_this_turn` is per seat and includes their draw step, so
        # one extra draw of ours (a wheel, an each-player draw) qualifies every seat. CARRIED, like a
        # combat draw: the payoffs settled this turn, so Shabraz is paid at the next settlement. A
        # floor: their own turns (their own extra draws) and the Treasure clause are not read.
        # CHIMIL, THE INNER SUN (2026-11-27): "At the beginning of your end step, discover 5." The
        # one discover door: a free cast when the dispatcher can resolve the hit, else to hand.
        for _n_disc in end_step_discovers:
            _discover(_n_disc)
        if model_draw and opponent_draws_this_turn >= 2:
            _ssh = sum(e["end_step_opp_two_draws"] for e in draw_engines)
            if _ssh:
                _b4 = drawn_this_turn
                draw_n(_ssh * GOLDFISH_OPPONENTS)
                carried_draws += drawn_this_turn - _b4
        # AN IMPULSE CARD NOT PLAYED BY THE END STEP AFTER NEXT LEAVES (2026-11-25, Inti); a
        # played one already left the hand through `_note_cast`.
        # A FLASHBACK GRANT LASTS UNTIL END OF TURN (Will of the Jeskai): an uncast copy leaves.
        if granted_flashback:
            _gids = {id(g) for g, _y in granted_flashback}
            flashback_yard[:] = [c for c in flashback_yard if id(c) not in _gids]
            granted_flashback.clear()
        # By IDENTITY: two copies of a card are equal dicts, and only the exiled one leaves.
        _in_hand = {id(c) for c in hand}
        _gone = {id(c) for c, t in impulse_cards if t <= turn}
        hand[:] = [c for c in hand if id(c) not in _gone]
        impulse_cards[:] = [(c, t) for c, t in impulse_cards if id(c) in _in_hand and t > turn]
        _exiled_ids = {id(c) for c, _t in impulse_cards}
        _held = [c for c in hand if id(c) not in _exiled_ids]
        if model_hand_limit and not hand_limit_off and hand_limit_off_turn != turn \
                and len(_held) > 7:
            discard_n(len(_held) - 7)
        hand_size_by_turn.append(len(hand))
        opponent_cards_given += max(0, opponent_draws_this_turn - 1)
        opponent_cards_given_by_turn.append(opponent_cards_given)
        seen_by_turn.append(cards_to_hand)
        dead_wheels_in_hand_by_turn.append(_dead_wheels())
        # AT THE END OF THE TURN, which is what the row has always said (2026-11-04). This was
        # recorded before the turn spent anything, so "hoard @T10" counted Treasure the same
        # turn then broke. Mary Read's tapped ones are standing too.
        treasures_by_turn.append(treasures + tapped_treasures)
        # AT THE END OF THE TURN, because the sacrifice step runs inside combat.
        # This was recorded BEFORE the combat step, so every entry held the
        # total as it stood at the START of its turn — the series was shifted by
        # one and the LAST turn's sacrifices were never recorded at all. That is
        # how a game could report `sac_cap_hits: 1` beside
        # `sacrifices_by_turn: [0,0,0,0,0,0,0,0,0,0]`: the board went wide and
        # converted on turn ten, and the only field that could have shown it had
        # already been written (#34).
        # ── HELIOD'S FLASH WINDOW: the last opponent's end step (2026-11-23) ──────────────
        # Every spell has flash and costs {1} less per card the opponents drew THIS turn. The
        # mana is what this turn left untapped plus what the main phase held. The opponents'
        # draws are counted PER SEAT: the active opponent starts at their own draws (their draw
        # step, Howling Mine-style extras, Forced Fruition at FRUITION_OPPONENT_SPELLS_PER_TURN),
        # the other two at none; an each-player draw adds to every seat, a "target player draws"
        # to the active one. The discount is the sum. Each card they draw is taxed by Smothering
        # Tithe at TITHE_PAY_RATE, and a seat reaching its second card pays Gleaming Splendor:
        # the Treasure is window mana at once. The line, a stated policy: find Approach (a
        # tutor, then Sensei's Top or Scroll Rack; Dig Through Time after a first cast), force
        # just enough draws that it costs its {W}, cast it; after a first cast, find it again
        # and cast it -- the win. Unopposed. NOT read here: colour requirements, Mikokoro and
        # Loran's activations, the discount on our own turn's spells.
        if commander_flash_discount and heliod_flip_turn is not None:
            # A FRACTIONAL RATE IS SAMPLED (2026-11-23), as Rhystic Study's is: 1.264 is one
            # spell, and a second with probability 0.264.
            _fs = commander_flash_discount["fruition_spells"]
            _spells = [int(_fs) + (rng.random() < _fs - int(_fs)) for _ in range(GOLDFISH_OPPONENTS)]
            _fruit = sum(c["window"]["fruition"] for c in permanents_in_play)
            _nat = 1 + sum(c["window"]["static_extra"] for c in permanents_in_play)
            _w = {"m": pool + held_pool, "t": treasures + held_treasures,
                  "seats": [_nat] + [0] * (GOLDFISH_OPPONENTS - 1),
                  "spells": 0, "mv": 0, "saved": 0, "dmg": 0, "drawn0": drawn_extra}
            held_pool = held_treasures = 0

            def _disc():
                return sum(_w["seats"])

            def _wpay(n):
                if _w["m"] + _w["t"] < n:
                    return False
                _take = min(n, _w["m"])
                _w["m"] -= _take
                _w["t"] -= n - _take
                return True

            def _wcost(card, x=0):
                # the static reducers first (Sapphire Medallion), then Heliod's discount
                _pips = len(card["pips"] or [])
                _gen = reduced_cost(card, reductions, chosen_type) - _pips
                return max(0, _gen + x - _disc()) + _pips

            def _wcast(card, x=0):
                """Pay for a spell in the window and record it: its mana value (X included),
                and what Heliod's discount saved beyond the static reducers."""
                _pips = len(card["pips"] or [])
                _gen = reduced_cost(card, reductions, chosen_type) - _pips + x
                _paid = max(0, _gen - _disc()) + _pips
                if not _wpay(_paid):
                    return False
                _w["spells"] += 1
                _w["mv"] += int(card["cmc"]) + x
                _w["saved"] += min(_gen, _disc())
                return True

            def _worth(spend_n, gain):
                """A draw that makes Approach affordable after it is paid for -- otherwise the
                card is kept, not burned for a discount nobody can use (2026-11-23)."""
                _ap = next((c for c in hand if c["approach"]), None)
                if _ap is None:
                    return False
                _pips = len(_ap["pips"] or [])
                _after = max(0, int(_ap["cmc"]) - _pips - _disc() - gain) + _pips
                return _w["m"] + _w["t"] - spend_n >= _after

            def _they_draw(n, seats):
                """`n` cards to each seat named: the discount grows, Tithe and Splendor pay, and
                so does every "whenever an opponent draws" payoff in play (2026-11-23): Consecrated
                Sphinx's two, Faerie Mastermind on a seat's second card, Scrawling Crawler's life
                loss (the one tracked seat, the damage pillar's convention)."""
                for _s in seats:
                    _before = _w["seats"][_s]
                    _w["seats"][_s] += n
                    for _e in event_payoff_permanents:
                        if _e["per_opponent_draw_our_draw"]:
                            draw_n(_e["per_opponent_draw_our_draw"] * n)
                        if _e["opponent_second_draw_our_draw"] and _before < 2 <= _w["seats"][_s]:
                            draw_n(_e["opponent_second_draw_our_draw"])
                        if _s == 0 and _e["per_opponent_draw_damage"]:
                            _w["dmg"] += _e["per_opponent_draw_damage"] * n
                        if _s == 0 and _e["opponent_second_draw_damage"] \
                                and _before < 2 <= _w["seats"][_s]:
                            _w["dmg"] += _e["opponent_second_draw_damage"]
                    for _rec in treasure_engines:
                        if _rec["trigger"] == "opponent_draw_tax":
                            _made = sum(1 for _ in range(n) if rng.random() >= TITHE_PAY_RATE)
                        elif _rec["trigger"] == "opponent_second_draw":
                            _made = 1 if _before < 2 <= _w["seats"][_s] else 0
                        else:
                            continue
                        _w["t"] += _made * (_rec["n"] + treasure_bonus) * treasure_multiplier

            def _other_seat_draws(n):
                """`n` cards an opponent drew on THEIR OWN turn this cycle (Forced Fruition): no
                discount here, but Tithe, Splendor and the opponent-draw payoffs pay (2026-11-23)."""
                for _rec in treasure_engines:
                    if _rec["trigger"] == "opponent_draw_tax":
                        _w["t"] += sum(1 for _ in range(n) if rng.random() >= TITHE_PAY_RATE) \
                            * (_rec["n"] + treasure_bonus) * treasure_multiplier
                    elif _rec["trigger"] == "opponent_second_draw" and n:
                        _w["t"] += (_rec["n"] + treasure_bonus) * treasure_multiplier
                for _e in event_payoff_permanents:
                    if _e["per_opponent_draw_our_draw"]:
                        draw_n(_e["per_opponent_draw_our_draw"] * n)
                    if _e["opponent_second_draw_our_draw"] and n:
                        draw_n(_e["opponent_second_draw_our_draw"])

            # FORCED FRUITION'S SEVENS (2026-11-23): the active opponent's are this turn's --
            # they grow the discount and pay every payoff, Scrawling Crawler's life loss
            # included; the other seats' came on their own turns this cycle and pay, nothing more.
            if _fruit:
                _they_draw(_fruit * _spells[0], [0])
                for _s in range(1, GOLDFISH_OPPONENTS):
                    _other_seat_draws(_fruit * _spells[_s])
            _base = sum(_w["seats"])
            window_base_by_turn[turn - 1] = _base
            window_reach_by_turn[turn - 1] = _base + _reachable_forced(_w["m"] + _w["t"], _base)

            def _ap_index():
                return next((i for i, c in enumerate(deck) if c["approach"]), None)

            def _grab_from_top():
                """Sensei's Top (the top three, then draw it) or Scroll Rack (as deep as the hand)."""
                _i = _ap_index()
                if _i is None:
                    return False
                for _p in list(permanents_in_play):
                    if _p["window"]["top"] and _i <= 2 and _wpay(1):
                        hand.append(deck.pop(_i))
                        permanents_in_play.remove(_p)      # {T}: it goes on top of the library
                        deck.insert(0, _p)
                        return True
                    if _p["window"]["scroll_rack"] and _i < len(hand) and _wpay(1):
                        hand.append(deck.pop(_i))
                        _back = next((c for c in hand if not c["approach"]), None)
                        if _back is not None:
                            hand.remove(_back)
                            deck.insert(0, _back)
                        return True
                return False

            def _find():
                if any(c["approach"] for c in hand) or _ap_index() is None:
                    return
                if approach_first_turn is not None:      # seventh down: Dig sees it exactly
                    for _dg in [c for c in hand if c["window"]["dig"]]:
                        _led_iter(_dg, 27)
                        _i = _ap_index()
                        _delve = min(int(_dg["cmc"]) - len(_dg["pips"] or []),
                                     yard_spells + len(yard_creatures)) if _dg["window"]["delve"] else 0
                        if _i is not None and _i < _dg["window"]["dig"] \
                                and _wpay(max(0, _wcost(_dg) - _delve)):
                            _note_cast(_dg)
                            hand.append(deck.pop(_i))
                            return
                    _led_iter_end(27)
                if _grab_from_top():
                    return
                for _tu in sorted((c for c in hand if c["tutor"]
                                   and tutor_reaches(c["tutor_filter"], "Sorcery")),
                                  key=lambda c: ({"hand": 0, "top": 1, "third": 2}.get(
                                      c["window"]["tutor_dest"], 3), c["cmc"])):
                    _led_iter(_tu, 28)
                    if not _wcast(_tu):
                        continue
                    _note_cast(_tu)
                    _ap = deck.pop(_ap_index())
                    _dest = _tu["window"]["tutor_dest"]
                    if _dest == "hand":
                        hand.append(_ap)
                    else:
                        deck.insert(0 if _dest == "top" else min(2, len(deck)), _ap)
                        _grab_from_top()
                    return
                _led_iter_end(28)
                # NO TUTOR REACHES IT: a target-player X draw aimed at US digs for it, with the
                # mana left (Stroke of Genius, Blue Sun's Zenith; Mathemagics' 2^X).
                for _sd in sorted((c for c in hand if c["window"]["target_draw"] in ("x", "pow2")),
                                  key=lambda c: c["window"]["target_draw"] != "pow2"):
                    _led_iter(_sd, 29)
                    _p = len(_sd["pips"] or [])
                    _spare = _w["m"] + _w["t"] - _p + _disc() - (int(_sd["cmc"]) - _p)
                    _x = (min(_spare // 2, 7) if _sd["window"]["target_draw"] == "pow2"
                          else min(_spare, len(deck)))      # never more than the library holds
                    _gen = 2 * _x if _sd["window"]["target_draw"] == "pow2" else _x
                    if _x > 0 and _wcast(_sd, _gen):
                        _note_cast(_sd)
                        draw_n(min(2 ** _x, len(deck)) if _sd["window"]["target_draw"] == "pow2"
                               else _x)
                        return
                _led_iter_end(29)

            def _force_draws(need):
                """Opponents' draws until Approach costs only its {W}, the most discount per mana
                first: an each-player draw (three seats a card), then Mathemagics (2^X to one
                seat), then a target-player draw (one seat a card)."""
                _all = range(GOLDFISH_OPPONENTS)

                def _seats_x():
                    return max(0, -(-(need - _disc()) // GOLDFISH_OPPONENTS))
                for _vs in [c for c in hand if c["window"]["spell_each_draw"]]:
                    _led_iter(_vs, 30)
                    if _disc() >= need:
                        return
                    if _worth(_wcost(_vs), _vs["window"]["spell_each_draw"] * GOLDFISH_OPPONENTS) \
                            and _wcast(_vs):
                        _note_cast(_vs)
                        _they_draw(_vs["window"]["spell_each_draw"], _all)
                        draw_n(_self_draw(_vs))
                _led_iter_end(30)
                for _xs in [c for c in hand if c["draw"]["x_draw_each_player"]]:
                    _led_iter(_xs, 31)
                    _x = _seats_x()
                    if _x and _worth(_wcost(_xs, _x), _x * GOLDFISH_OPPONENTS) \
                            and _wcast(_xs, _x):
                        _note_cast(_xs)
                        _they_draw(_x, _all)
                        draw_n(_x)
                _led_iter_end(31)
                for _fo in [c for c in permanents_in_play if c["window"]["folio"]]:
                    _x = _seats_x()
                    if _x and _worth(2 * _x, _x * GOLDFISH_OPPONENTS) and _wpay(2 * _x):
                        _they_draw(_x, _all)
                        draw_n(_x)
                for _mm in [c for c in hand if c["window"]["target_draw"] == "pow2"]:
                    _led_iter(_mm, 32)
                    _left = need - _disc()
                    if _left <= 0:
                        return
                    _x = max(0, (_left - 1).bit_length())
                    if _worth(_wcost(_mm, 2 * _x), 2 ** _x) and _wcast(_mm, 2 * _x):
                        _note_cast(_mm)
                        _they_draw(2 ** _x, [0])
                _led_iter_end(32)
                for _ch in [c for c in hand if isinstance(c["window"]["target_draw"], int)
                            and c["window"]["target_draw"]]:
                    _led_iter(_ch, 33)
                    if _disc() >= need:
                        return
                    if _worth(_wcost(_ch), _ch["window"]["target_draw"]) and _wcast(_ch):
                        _note_cast(_ch)
                        _they_draw(_ch["window"]["target_draw"], [0])
                _led_iter_end(33)
                for _ts in [c for c in hand if c["window"]["target_draw"] == "x"]:
                    _led_iter(_ts, 34)
                    _left = need - _disc()
                    if _left > 0 and _worth(_wcost(_ts, _left), _left) \
                            and _wcast(_ts, _left):
                        _note_cast(_ts)
                        _they_draw(_left, [0])
                _led_iter_end(34)

            # THE CRAWLER KILL FIRST (2026-11-23): with a per-draw damage payoff out (Psychosis
            # Crawler), an X draw aimed at us that would take the tracked seat to 0 is cast
            # before anything else -- the "massive draw into a massive payoff" line.
            _per_draw = sum(_e["per_draw_damage"] for _e in event_payoff_permanents)
            if _per_draw and kill_turn is None:
                for _sd in sorted((c for c in hand if c["window"]["target_draw"] in ("x", "pow2")),
                                  key=lambda c: c["window"]["target_draw"] != "pow2"):
                    _led_iter(_sd, 35)
                    _p = len(_sd["pips"] or [])
                    _spare = _w["m"] + _w["t"] - _p + _disc() \
                        - (reduced_cost(_sd, reductions, chosen_type) - _p)
                    _pow = _sd["window"]["target_draw"] == "pow2"
                    _x = min(_spare // 2, 7) if _pow else min(_spare, len(deck))
                    _cards = min(2 ** _x if _pow else _x, len(deck)) if _x > 0 else 0
                    if _cards and _cards * _per_draw + _w["dmg"] >= opponent_life \
                            and _wcast(_sd, 2 * _x if _pow else _x):
                        _note_cast(_sd)
                        window_engine["max_x"] = max(window_engine["max_x"], _x)
                        draw_n(_cards)
                        break
                _led_iter_end(35)
            if model_approach and kill_turn is None:
                for _pass in range(2):
                    _find()
                    _ap = next((c for c in hand if c["approach"]), None)
                    if _ap is None:
                        break
                    _force_draws(int(_ap["cmc"]) - len(_ap["pips"] or []))
                    if not _wcast(_ap):
                        break
                    _note_cast(_ap)
                    if _countered(_ap):       # the cast counted; it is in the graveyard
                        if approach_first_turn is None:
                            approach_first_turn = turn
                        continue
                    if approach_first_turn is not None:
                        approach_win_turn = turn
                        kill_turn, kill_by = turn, "approach"
                        window_wins += 1
                        break
                    approach_first_turn = turn
                    # BOUNCE OUR OWN APPROACH (2026-11-23): Remand or Venser on the first cast puts
                    # it back in hand -- the cast counted -- and the next pass casts it again, the
                    # win, when the mana covers the bounce and the second cast.
                    _bn = next((c for c in hand if c["window"]["self_bounce"]
                                and _wcost(c) + _wcost(_ap) <= _w["m"] + _w["t"]), None)
                    if _bn is not None and _wcast(_bn):
                        _note_cast(_bn)
                        if _bn["bodies"] > 0 and "Creature" in (_bn["type_line"] or ""):
                            _resolve_body(_bn)
                        hand.append(_ap)
                        if _bn["window"]["bounce_draws"]:
                            draw_n(_bn["window"]["bounce_draws"])
                        continue
                    deck.insert(min(6, len(deck)), _ap)
            # THE ENGINE, after the Approach line or in its place (2026-11-23), a stated policy:
            # with a payoff that makes the table's draws ours (Tithe, Splendor, Sphinx, Mastermind,
            # Scrawling Crawler), force each-player draws with half the window's mana; then cast
            # the best of the hand at flash with the discount -- an X draw aimed at us with all
            # that is left (Mathemagics' 2^X, Stroke, Blue Sun's Zenith), then the creatures,
            # biggest first. Noncreature permanents wait for the main phase, a floor.
            if kill_turn is None:
                if _table_draws_pay():
                    _half = (_w["m"] + _w["t"]) // 2
                    for _vs in [c for c in hand if c["window"]["spell_each_draw"]]:
                        _led_iter(_vs, 36)
                        if _wcast(_vs):
                            _note_cast(_vs)
                            _they_draw(_vs["window"]["spell_each_draw"], range(GOLDFISH_OPPONENTS))
                            draw_n(_self_draw(_vs))
                    _led_iter_end(36)
                    for _xs in [c for c in hand if c["draw"]["x_draw_each_player"]]:
                        _led_iter(_xs, 37)
                        _p = len(_xs["pips"] or [])
                        _x = max(0, min(_half, _w["m"] + _w["t"]) - _p + _disc()
                                 - (reduced_cost(_xs, reductions, chosen_type) - _p))
                        if _x >= X_DRAW_MIN and _wcast(_xs, _x):
                            _note_cast(_xs)
                            window_engine["max_x"] = max(window_engine["max_x"], _x)
                            _they_draw(_x, range(GOLDFISH_OPPONENTS))
                            draw_n(_x)
                    _led_iter_end(37)
                    for _fo in [c for c in permanents_in_play if c["window"]["folio"]]:
                        _x = min(_half, _w["m"] + _w["t"]) // 2
                        if _x and _wpay(2 * _x):
                            window_engine["max_x"] = max(window_engine["max_x"], _x)
                            _they_draw(_x, range(GOLDFISH_OPPONENTS))
                            draw_n(_x)
                for _sd in sorted((c for c in hand if c["window"]["target_draw"] in ("x", "pow2")),
                                  key=lambda c: c["window"]["target_draw"] != "pow2"):
                    _led_iter(_sd, 38)
                    _p = len(_sd["pips"] or [])
                    _spare = _w["m"] + _w["t"] - _p + _disc() \
                        - (reduced_cost(_sd, reductions, chosen_type) - _p)
                    _pow = _sd["window"]["target_draw"] == "pow2"
                    _x = min(_spare // 2, 7) if _pow else min(_spare, len(deck))
                    if _x > 0 and _wcast(_sd, 2 * _x if _pow else _x):
                        _note_cast(_sd)
                        window_engine["max_x"] = max(window_engine["max_x"], _x)
                        draw_n(min(2 ** _x, len(deck)) if _pow else _x)
                _led_iter_end(38)
                # TRISKAIDEKAPHILE OUT: draw to EXACTLY thirteen for the win at our upkeep -- a
                # target-player X draw sized to the gap, else its own {3}{U} a card (2026-11-23).
                if any(len(e) > 12 and e[12] and ((e[12].get("card") or {}).get("window") or {})
                       .get("trisk") for e in battlefield) and len(hand) < 13:
                    _gap = 13 - len(hand)
                    _xd = next((c for c in hand if c["window"]["target_draw"] == "x"), None)
                    if _xd is not None and _gap > 1 and _wcast(_xd, _gap):
                        _note_cast(_xd)
                        draw_n(_gap)
                    while len(hand) < 13 and deck and _wpay(4):
                        draw_n(1)
                # WALKING BALLISTA AS THE SINK (2026-11-23): every mana left, discounted, into X;
                # each counter is a point of damage to the tracked seat -- {X}{X} is two a counter.
                for _bl in [c for c in hand if c["window"]["x_pinger"] and c["window"]["x_count"]]:
                    _led_iter(_bl, 39)
                    _per = _bl["window"]["x_count"]
                    _x = (_w["m"] + _w["t"] + _disc()) // _per
                    if _x >= 2 and _wcast(_bl, _per * _x):
                        _note_cast(_bl)
                        window_engine["max_x"] = max(window_engine["max_x"], _x)
                        _w["dmg"] += _x
                _led_iter_end(39)
                # A WARPED CARD IN EXILE, RECAST IN THE WINDOW (2026-12-16, `WINDOW_WARP`): its
                # mana cost less the discount, at flash; it stays this time (CR 702.185a).
                if WINDOW_WARP:
                    for _wx in list(warp_exile):
                        _led_iter(_wx, 41)
                        if _wcast(_wx):
                            warp_exile.remove(_wx)
                            hand.append(_wx)
                            bodies_cum += _wx["creature_bodies"] if model_combat else _wx["bodies"]
                            _note_cast(_wx)
                            _resolve_body(_wx)
                    _led_iter_end(41)

                def _wwarp(card):
                    """Pay a warp cost in the window: its generic part less the discount, its pips
                    in full (CR 601.2f, 118.9d: a reduction applies to an alternative cost)."""
                    _wp = card["engine"]["warp"]
                    _pips = len(_wp["pips"] or [])
                    _gen = int(_wp["cost"]) - _pips
                    if not _wpay(max(0, _gen - _disc()) + _pips):
                        return False
                    _w["spells"] += 1
                    _w["mv"] += int(card["cmc"])
                    _w["saved"] += min(_gen, _disc())
                    return True

                for _cr in sorted((c for c in hand if c["bodies"] > 0 and not c["is_land"]
                                   and "Creature" in (c["type_line"] or "")
                                   and not (c.get("own_death") or {}).get("no_mana")),
                                  key=lambda c: -int(c["cmc"])):
                    _led_iter(_cr, 40)
                    if _cr in hand and _wcast(_cr):
                        bodies_cum += _cr["creature_bodies"] if model_combat else _cr["bodies"]
                        _note_cast(_cr)
                        _resolve_body(_cr)
                    elif (WINDOW_WARP and _cr in hand and model_combat and _cr["engine"]["warp"]
                          and _cr["combat"]["team_combat_draw"] and _wwarp(_cr)):
                        # WARPED AT AN OPPONENT'S END STEP (`WINDOW_WARP`): this turn's end-step
                        # exile has already run, so `warped_this_turn` is next turn's -- it is
                        # exiled at our next end step, after it has swung (CR 513.2).
                        bodies_cum += _cr["creature_bodies"] if model_combat else _cr["bodies"]
                        _note_cast(_cr)
                        _resolve_body(_cr)
                        warped_this_turn.append(_cr)
                _led_iter_end(40)
            # OUR DRAWS ON THEIR TURN pay the per-draw damage (Psychosis Crawler), and the life
            # the table lost this window is taken off the tracked seat.
            _our = drawn_extra - _w["drawn0"]
            _w["dmg"] += sum(_e["per_draw_damage"] for _e in event_payoff_permanents) * _our
            if _w["dmg"]:
                opponent_life -= _w["dmg"]
                if kill_turn is None and opponent_life <= 0:
                    kill_turn, kill_by = turn, "life"
            for _k, _v in (("spells", _w["spells"]), ("mv", _w["mv"]), ("saved", _w["saved"]),
                           ("drawn", _our), ("damage", _w["dmg"])):
                window_engine[_k][turn - 1] = _v
            window_disc_by_turn[turn - 1] = _disc()
            treasures = _w["t"]
        sacrifices_by_turn.append(sacrifices)
        tokens_made_by_turn.append(tokens_made)
        tokens_converted_by_turn.append(tokens_converted)
        sac_mana_by_turn.append(sac_mana)
        consolidated_by_turn.append(consolidated)
        experience_by_turn.append(experience)
        yard_creatures_by_turn.append(len(yard_creatures))
        # THE SAME FIX FOR THE DRAW SERIES (2026-10-19): it was appended before
        # combat, so every draw made in the sacrifice sweep, on an attack or on
        # a death landed one turn late and turn ten's were never recorded —
        # the defect #34 fixed for `sacrifices_by_turn`, one series over.
        drawn_extra_by_turn.append(drawn_extra)
        cards_gained_by_turn.append(drawn_extra + gained_free)

        # A TUTOR FILLS ONLY WHAT IT CAN REACH (2026-11-04): Idyllic Tutor filled a wheel group.
        tutors = [f for t, f in tutor_ready_turns if t <= turn]
        for i, target in enumerate(targets):
            commander_cast = commander_turn is not None
            if target_turns[i] is None and _target_met(target, seen, commander_cast, tutors,
                                                       library_types):
                target_turns[i] = turn
            if target_turns_unassisted[i] is None and _target_met(target, seen, commander_cast):
                target_turns_unassisted[i] = turn

        # A SCRIPTED WIPE, before our next turn (2026-12-12): every creature we control is
        # destroyed between this turn and the next. It is landed here, after this turn's series
        # are written, because every helper a death needs is bound here. In order: the bodies
        # leave (every token, every creature card; a row that is neither is a god or an
        # animated enchantment and stays, a stated limit), their deaths pay while the engines
        # are still registered (they see each other die), then each creature card's ledger is
        # undone and every switch is recomputed from the sources left. The commanders go to
        # the command zone, the first through the removal at the top of the next turn. Nothing
        # is cast in response: this is the cost when the wipe RESOLVES.
        # THE RETURNERS (2026-12-13): after the turn's mana and its life gain are known, each
        # comes back on its own condition -- Bloodghast on a turn a land entered, a cost paid
        # from what the turn left, Oathsworn cast for its mana cost on a turn we gained life.
        for _rt in list(returners):
            _rc = _rt["recurring"]
            if _rc["return_landfall"]:
                if own_deaths["landfall_turn"] != turn:
                    continue
            elif _rc["return_cost"]:
                if not spend(_rc["return_cost"]):
                    continue
            elif _rc["cast_if_gained"]:
                if gained_this_turn <= 0 or not spend(_rt["cmc"], _rt["pips"], creature_wilds=_creature_wilds(_rt)):
                    continue
            returners.remove(_rt)
            returned_from_yard += 1
            _free_creature_enters(_rt)
        while led_stack:              # a loop a helper returned out of: nothing is arriving now
            led_stack[-1][2] = 0
            _led_close()
        _wp_todo = []
        _wp_wiped = False
        if stress:
            _answer_mana["left"] = pool
            _answer_mana["held"] = lands_in_play * (1 + land_mana_bonus) + rock_production
        for _st in stress:
            # ONE NAMED PERMANENT, REMOVED (2026-12-12): from the declared turn, the first of
            # our turns that finds it out since an earlier one, once a game. An exile: no
            # death trigger, nothing to the graveyard. Its row goes if it has one (tokens it
            # made stay), and every ledger its arrivals kept is undone below. THE HIT WAITS FOR
            # A CARD THAT IS NOT ON THE BATTLEFIELD: one back in the hand or the library (a
            # Dragonstorm, Sensei's Top), one in the graveyard (fodder Meren has not returned
            # yet, an Omen cast as its spell), a creature whose body has died.
            if _st.get("kind") == "permanent_removal" and stress_perm_removed_turn is None \
                    and stress_perm_out_turn is not None and stress_answered_turn is None:
                _wp_keep = [not (not _wp_e[4] and len(_wp_e) > 12 and _wp_e[12]
                                 and (_wp_e[12].get("card") or {}).get("name") == _st["target"])
                            for _wp_e in battlefield]
                if not all(_wp_keep):
                    stress_perm_rowed = True
                if turn + 1 < _st.get("turn", 1) or turn >= max_turn \
                        or (stress_perm_rowed and all(_wp_keep)) \
                        or any(_wp_c.get("name") == _st["target"] for _wp_z in
                               (hand, deck, yard_creatures, yard_spell_cards) for _wp_c in _wp_z):
                    continue
                if _st.get("answered") and _answer("target", _st["answered"]) is not None:
                    _spend_answer(_answer("target", _st["answered"]), _st["answered"])
                    stress_answered_turn = turn + 1
                    continue
                stress_perm_removed_turn = turn + 1
                for _wp_lst in (battlefield, creature_types, creature_flying):
                    _wp_lst[:] = [_wp_x for _wp_x, _wp_g in zip(_wp_lst, _wp_keep) if _wp_g]
                _wp_todo += [_wp_l for _wp_l in creature_ledgers
                             if _wp_l[5] is not None and _wp_l[5].get("name") == _st["target"]
                             and not any(_wp_l is _wp_t for _wp_t in _wp_todo)]
                continue
            if _st.get("kind") != "wipe" or _st.get("turn") != turn + 1:
                continue
            if _st.get("answered") and _answer("wipe", _st["answered"]) is not None:
                _spend_answer(_answer("wipe", _st["answered"]), _st["answered"])
                stress_answered_turn = turn + 1
                continue
            _wp_wiped = True
            _wp_goes = [bool(_wp_e[4] or (len(_wp_e) > 12 and _wp_e[12]))
                        for _wp_e in battlefield]
            _wp_dead = [_wp_e for _wp_e, _wp_g in zip(battlefield, _wp_goes) if _wp_g]
            _wp_cmdr = [_wp_e for _wp_e in _wp_dead
                        if not _wp_e[4] and _wp_e[12].get("commander") is not None]
            _wp_ntok = sum(1 for _wp_e in _wp_dead if _wp_e[4])
            _wp_ncard = len(_wp_dead) - _wp_ntok - len(_wp_cmdr)
            stress_wipe_tokens = _wp_ntok
            stress_wipe_cards = _wp_ncard
            for _wp_lst in (battlefield, creature_types, creature_flying):
                _wp_lst[:] = [_wp_x for _wp_x, _wp_g in zip(_wp_lst, _wp_goes) if not _wp_g]
            _wp_d0, _wp_g0 = deaths_drained, deaths_damaged
            death_once_used = set()
            if _wp_ntok:
                _deaths_after_combat(_wp_ntok, True)
            if _wp_ncard:
                _deaths_after_combat(_wp_ncard, False)
            stress_carry = (deaths_drained - _wp_d0, deaths_damaged - _wp_g0)
            _wp_todo += [_wp_l for _wp_l in creature_ledgers
                         if _wp_l[6] and not any(_wp_l is _wp_t for _wp_t in _wp_todo)]
        if _wp_todo:
            for _wp_ll, _wp_la, _wp_lm, _wp_lt, _wp_ls, _wp_lc, _wp_lw in _wp_todo:
                for _wp_nm, _wp_items in _wp_ll:
                    _wp_lst = LED_LISTS[_wp_nm]
                    for _wp_it in _wp_items:
                        _wp_ix = next((i for i, _wp_x in enumerate(_wp_lst) if _wp_x is _wp_it), None)
                        if _wp_ix is None:
                            _wp_ix = next((i for i, _wp_x in enumerate(_wp_lst) if _wp_x == _wp_it), None)
                        if _wp_ix is None:
                            continue
                        del _wp_lst[_wp_ix]
                        if _wp_nm == "battlefield_pips":
                            del battlefield_types[_wp_ix]
                            del battlefield_mv[_wp_ix]
                            del battlefield_rooms[_wp_ix]
                            _wp_ai = {j - (j > _wp_ix) for j in animated_idx if j != _wp_ix}
                            animated_idx.clear()
                            animated_idx.update(_wp_ai)
                        elif _wp_nm == "event_payoff_permanents":
                            counter_power -= event_arrivals[_wp_ix]["counters"]
                            del event_arrivals[_wp_ix]
                        elif _wp_nm == "artifact_sac_payoff_permanents":
                            del artifact_sac_arrivals[_wp_ix]
                        elif _wp_nm == "own_counter_pumps":
                            own_counters.pop(id(_wp_it[1]), None)
                        elif _wp_nm == "gated_rocks" and _wp_it[3]:
                            rock_production -= _wp_it[1]      # it had switched on since
                            for _ in range(_wp_it[1]):
                                _wp_sx = next((i for i, _wp_x in enumerate(sources)
                                            if _wp_x is _wp_it[2]), None)
                                if _wp_sx is not None:
                                    del sources[_wp_sx]
                counter_plus -= _wp_la[0]
                extra_land_drops[0] -= _wp_la[1]
                token_ladders[0] -= _wp_la[2]
                etb_doublers[0] -= _wp_la[3]
                sneak_attacks[0] -= _wp_la[4]
                token_anthem[0] -= _wp_la[5]
                player_plus -= _wp_la[6]
                landfall_experience -= _wp_la[7]
                landfall_proliferate -= _wp_la[8]
                activation_discount -= _wp_la[9]
                end_step_wheels -= _wp_la[10]
                lifelink_power -= _wp_la[11]
                extra_combat_free -= _wp_la[12]
                death_trigger_mult -= _wp_la[13]
                team_anthem -= _wp_la[14]
                treasure_bonus -= _wp_la[15]
                discover_doublers -= _wp_la[16]
                dino_discover_engines -= _wp_la[17]
                treasure_cascade_grants -= _wp_la[18]
                rock_production -= _wp_la[19]
                land_mana_bonus -= _wp_la[20]
                strike_sources -= _wp_la[21]
                own_deaths["sac_counters"] -= _wp_la[22]
                type_doublers[0] -= _wp_la[23]
                counter_times //= _wp_lm[0]
                player_times //= _wp_lm[1]
                draw_multiplier //= _wp_lm[2]
                mult_any //= _wp_lm[3]
                mult_creature //= _wp_lm[4]
                mult_combat //= _wp_lm[5]
                mult_noncombat //= _wp_lm[6]
                team_power_mult //= _wp_lm[7]
                token_multiplier //= _wp_lm[8]
                life_loss_mult //= _wp_lm[9]
                treasure_multiplier //= _wp_lm[10]
                for _wp_k, _wp_v in zip(LATCH_INTS, _wp_lt):
                    latch_src[_wp_k] -= _wp_v
                for _wp_obj, _wp_n in _wp_ls:
                    for _ in range(_wp_n):
                        _wp_sx = next((i for i, _wp_x in enumerate(sources) if _wp_x is _wp_obj), None)
                        if _wp_sx is not None:
                            del sources[_wp_sx]
            creature_ledgers[:] = [_wp_l for _wp_l in creature_ledgers
                                   if not any(_wp_l is _wp_t for _wp_t in _wp_todo)]
            free_sac_outlet = latch_src["free_sac"] > 0
            sac_mana_per = max(latch_src["sac_mana"], default=0)
            attack_enabler_out = latch_src["attack_enabler"] > 0
            mass_animate_threshold = min(latch_src["mass_animate"], default=0)
            hand_limit_off = latch_src["hand_limit"] > 0
            discard_to_top = latch_src["discard_top"] > 0
            krang_turn = min(latch_src["krang"], default=None)
            own_deaths["costed_outlet"] = latch_src["costed_outlet"] > 0
            token_replace[0] = (latch_src["token_replace"][-1]
                                if latch_src["token_replace"] else None)
            lifelink_granted_types.clear()
            lifelink_granted_types.update(latch_src["lifelink_types"])
            team_double_strike = strike_sources > 0
            _refresh_gated_lands()
        if _wp_wiped:
            bodies_cum = 0
            if partner and partner_turn is not None:
                partner_turn = None
                partner_tax += 2
                commander_counters -= commander_counter_of.pop(id(partner.get("event")), 0)
            for _wp_e in _wp_dead:
                if _wp_e in _wp_cmdr:
                    continue
                _wp_c = _wp_e[12].get("card") if len(_wp_e) > 12 and _wp_e[12] else None
                if commander_recursion and _wp_c and not _wp_e[4]:
                    _died_to_yard(_wp_c)
                elif _wp_c and not _wp_e[4] and any(
                        (_wp_c.get("recurring") or {}).get(k)
                        for k in ("return_landfall", "return_cost", "cast_if_gained")):
                    returners.append(_wp_c)
                _body_died(_wp_e)

    _dmg_cap = GOLDFISH_OPPONENT_LIFE if DAMAGE_CAP_AT_LETHAL else float("inf")
    return {
        **({"stress_exiled": stress_exiled, "stress_removed_turn": stress_removed_turn,
            "stress_recast_turn": stress_recast_turn, "stress_wipe_cards": stress_wipe_cards,
            "stress_wipe_tokens": stress_wipe_tokens,
            "stress_returned": returned_from_yard,
            "stress_perm_removed_turn": stress_perm_removed_turn,
            "stress_unbracketed": stress_unbracketed,
            "stress_countered_turn": stress_countered_turn,
            "stress_counter_missed": stress_counter_missed or counter_live is not None,
            "stress_answered_turn": stress_answered_turn,
            "stress_blocks": stress_blocks, "stress_blocked_damage": stress_blocked_damage,
            "stress_blockers_removed": stress_blockers_removed,
            "stress_removed_blocker_by": stress_removed_blocker_by,
            "stress_answered_by": stress_answered_by}
           if stress else {}),
        "first_seven_lands": first_seven_lands,
        "kept_hand_lands": kept_hand_lands,
        "keep_can_act_by_t3": keep_can_act_by_t3,
        "mulligans": mulligans,
        "attack_tutor_fired": attack_tutor_fired,
        "free_casts": free_casts,
        "free_cast_depth_max": free_cast_depth_max,
        "free_cast_depth_hits": free_cast_depth_hits,
        "discover_to_hand": discover_to_hand,
        "cascades": cascades,
        "cards_gained_by_turn": cards_gained_by_turn,
        "reveal_fired": reveal_fired,
        "earthbend_loops": earthbend_loops,
        "reveal_bodies": reveal_bodies,
        "tutor_enabled_turns": tutor_enabled_turns,
        "tutor_eligible_turns": tutor_eligible_turns,
        "land_hits": land_hits,
        "stall_by_turn": stall_by_turn,
        "hand_size_by_turn": hand_size_by_turn,
        "mana_by_turn": mana_by_turn,
        "commander_turn": commander_first_turn,
        "commander_counters_by_turn": commander_counters_by_turn,
        "commander_lethal_turn": commander_lethal_turn,
        "commander_first_counter_delays": sorted(commander_first_counter.values()),
        "first_right_card_turn": first_right_card_turn,
        # The stockpile STANDING at the end of each turn, not what was made:
        # the same reading `treasures_by_turn` takes, so the two can be read
        # beside each other without a footnote.
        "blood_by_turn": blood_by_turn,
        "artifact_sacs_by_turn": artifact_sacs_by_turn,
        "bodies_by_turn": bodies_by_turn,
        "lands_by_turn": lands_by_turn,
        "lands_from_top": lands_from_top[0],
        "lands_from_yard": lands_from_yard[0],
        "landfall_paid": dict(lf_paid),
        "lands_returned": returned_lands[0],
        "lands_to_yard": lands_to_yard[0],
        "casts_from_top": casts_from_top[0],
        "landfalls_by_turn": landfalls_by_turn,
        "landfall_peak_by_turn": landfall_peak_by_turn,
        "drawn_extra_by_turn": drawn_extra_by_turn,
        "discarded_by_turn": discarded_by_turn,
        "event_damage_by_turn": event_damage_by_turn,
        "partner_turn": partner_first_turn,
        # The wheels' timing: observed at the fire sites, decided on by nothing.
        # ABSENT (None) off the discard channel: no wheel is modelled there, and
        # a series of zeros would read as "never wheels".
        "wheels_cast_by_turn": wheels_cast_by_turn if model_discard else None,
        # The wheels' cost to us, beside their count: absent where no wheel is modelled.
        "opponent_cards_given_by_turn": opponent_cards_given_by_turn if model_discard else None,
        # How deep the deck digs: distinct cards seen, beside the wheels that dig.
        "cards_seen_by_turn": seen_by_turn if model_discard else None,
        "wheels_with_payoff": wheels_with_payoff if model_discard else None,
        "first_wheel_turn": first_wheel_turn if model_discard else None,
        "finisher_wheel_turn": finisher_wheel_turn if model_discard else None,
        "dead_wheels_in_hand_by_turn": dead_wheels_in_hand_by_turn if model_discard else None,
        "keep_rule_pass": keep_rule_pass,
        "sacrifices_by_turn": sacrifices_by_turn,
        # FODDER INTO VALUE (2026-11-24): present under the sacrifice channel only, so a
        # deck that never declared it reads absent rather than a column of zeros.
        **({"tokens_made_by_turn": tokens_made_by_turn,
            "tokens_converted_by_turn": tokens_converted_by_turn,
            "sac_mana_by_turn": sac_mana_by_turn,
            "consolidated_by_turn": consolidated_by_turn} if model_sacrifice else {}),
        **({"life_gained_by_turn": life_gained_by_turn} if model_drain else {}),
        "combat_only_by_turn": combat_only_by_turn,
        # Declared and no line in the list is a ZERO, not an absence: the channel looked.
        **({"combo_assembled_turn": combo_assembled_turn} if combo_lines is not None else {}),
        **({"spirit_ready_turn": spirit_ready_turn} if spirit_deck else {}),
        **({"castable_turn": castable_turn, "castable_watch": castable_watch["name"]}
           if castable_watch is not None else {}),
        **({"dragon_colours_by_turn": dragon_colours_by_turn} if track_dragon_colours else {}),
        **({"call_counters_by_turn": call_counters_by_turn,
            "call_out_by_turn": call_out_by_turn} if spirit_deck else {}),
        **({"experience_by_turn": experience_by_turn,
            # (mana value, turn, route) of the first arrival of each big body (2026-11-07)
            "big_arrivals": list(own_deaths["arrivals"].values()),
            "big_arrival_names": list(own_deaths["arrivals"]),     # same order, for a reader
            "recursion_to_battlefield": recursion_to_battlefield,
            "meren_returns": meren_returns,
            "meren_return_log": meren_return_log,
            "dies_back_returns": dies_back_returns,
            "sac_life_paid": sac_life_paid,
            "power_sac_drawn": power_sac_drawn,
            "power_sac_drained": power_sac_drained,
            "draw_life_paid": draw_life_paid,
            "recursion_to_hand": recursion_to_hand,
            "prepared_regrown": prepared_regrown,
            "yard_creatures_by_turn": yard_creatures_by_turn,
            "self_milled": own_deaths["milled"]} if commander_recursion else {}),
        "sac_cap_hits": sac_cap_hits,
        "interaction_in_hand_by_turn": interaction_in_hand_by_turn,
        "interaction_castable_by_turn": interaction_castable_by_turn,
        "target_turns": target_turns,
        "target_turns_unassisted": target_turns_unassisted,
        "treasures_by_turn": treasures_by_turn,
        "treasure_online_by_turn": treasure_online_by_turn,
        # CAPPED AT LETHAL (2026-12-15, the pilot's call): a turn's damage counts up to one
        # opponent's life and no further. Crasher with Garruk's Uprising doubles the board every
        # swing with nothing to block it, and the sleeved list read 1,140 damage ON turn 10
        # against a 40-life seat; damage past a kill is not a figure about the deck. The
        # kill itself is `opponent_life`'s, untouched.
        "damage_by_turn": [min(d, _dmg_cap) for d in damage_by_turn],
        "total_damage_by_turn": [min(d, _dmg_cap) for d in total_damage_by_turn],
        "board_power_by_turn": board_power_by_turn,
        "standing_by_turn": standing_by_turn,
        "kill_turn": kill_turn,
        "poison_by_turn": poison_by_turn,
        "kill_by": kill_by,
        "combo_win": combo_win,
        "approach_first_turn": approach_first_turn,
        "heliod_flip_turn": heliod_flip_turn,
        "window_base_by_turn": window_base_by_turn,
        "window_reach_by_turn": window_reach_by_turn,
        "window_disc_by_turn": window_disc_by_turn,
        "window_engine": window_engine,
        "approach_window_win": bool(window_wins),
        "approach_win_turn": approach_win_turn,
        "drain_by_turn": drain_by_turn,
    }
