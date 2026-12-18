# Simulation — both engines

*Two engines, two jobs. The **goldfish** (`src/manamap/pilot/goldfish*.py`) is the fast
instrument: seeded, paired, about ten seconds a question — one input to a study, never the
decider (2026-11-21, `docs/study.md`). **Forge** is the probe:
real rules and a real AI, asked narrow questions. The `game_state` v2 schema is in
`docs/pilot.md`. Rewritten at the top 2026-10-05; everything from "The 2026-09-02 audit"
down is the Forge record, still how a probe works.*

## The goldfish is the fast instrument (2026-10-04; one input to a study since 2026-11-21)

**The goldfish and Forge are Commander-only; a 60-card deck records the reason.** Both seat a
commander and deal against a table — the goldfish at one seat of 40 life with the authored
rates in `config.py`, Forge in a four-seat pod — so a Modern or Standard deck
(`formats.for_deck(slug).commanders == 0`) gets neither: `regen` and `check-in` skip the
stages and say `not modelled for Modern`, `deck-status` reads them `n/a`, and `deck-info`'s
goldfish block is the same absent shape with the format as its reason (`docs/pilot.md`,
"60-card formats").

The pilot ruled overnight pod runs out of the decision loop: a day per answer, runs killed
by a sleeping laptop and the two-hour background cap, an MDE of ~0.14 at 200 games, and a
Forge AI that mis-pilots some decks so their rates are floors. A swap is now answered by
`manamap pilot try <slug> --out A --in B` in about ten seconds, and a branch is graded by
`net-change`. What makes the goldfish fit for that job:

**It is PAIRED.** Every game takes its own seed, `random.Random(f"{seed}:{i}")`
(`diagnostic.HARNESS` version 2), and `diagnostic.align` lines two lists up slot for slot,
so game *i* of the champion and game *i* of the candidate deal the same shuffle wherever
the lists agree. `net_change._paired` takes the per-game differences (`keep_games=True`)
and reports a paired t interval, MDE = 2.8016 × se, a call only when the ROUNDED bounds
exclude zero. Pairing roughly halved interval widths; a list against itself reads exactly
zero and makes no call.

**It reads what it claims to.** `model-coverage <slug>` names per card the channel it feeds
and whether that channel is on — seen, PARTIAL, DARK (its channel is off) or invisible. `try`
prints it for every card in and out. A card the model cannot read looks exactly like a card that
does not help, so read that line before believing a null. **PARTIAL** (2026-12-13) covers a card
whose body is read and whose ability is not: classified with its rules text removed, it gives the
same profile (Protean Hulk read as a 6/6 for ten days and was called seen). It says which kind:
*body read, ability not*, or *its ability needs an opponent* (theft, discard, graveyard hate),
or *removal: priced in the blocker stress only*, or an unread replacement. `try` treats a partly read card as blind
and withholds its rows. A reader's own `unmodelled` mark is not used: it is per reader and flagged
82 cards on the 2026-12-13 fleet, most of them read by another channel.

**It obeys attack restrictions.** `goldfish_profiles.attack_gate` reads Defender (never
attacks), "can't attack unless …" (held back, with the reason) and the two hand conditions
it can evaluate (Kefnet the Mindful, seven or more cards; Hazoret, one or fewer). Before
this, Kefnet was a free 5/5 flyer every turn.

**It seats three opponents for what WE gain off them, and one for damage.**
`GOLDFISH_OPPONENTS = 3` multiplies triggers on opponents' draws — Faerie Mastermind's card,
Smothering Tithe's Treasure — because a four-player table has three opponents
drawing. Damage is still measured against one seat at 40 life: the clock is "how fast does
this kill one player", and nobody blocks or removes anything.

**Its authored rates are stated, in `config.py`, and `try` names them** when a card on
either side depends on one:

| constant | value | what it stands in for |
|---|---:|---|
| `GOLDFISH_OPPONENTS` | 3 | opponents whose draws trigger our payoffs |
| `TITHE_PAY_RATE` | 0.5 | share of opponents who pay {2} to Smothering Tithe rather than give a Treasure |
| `GEYSER_TAPPED_SHARE` | 0.5 | share of an opponent's lands tapped when Mana Geyser resolves |
| `OPPONENT_HAND` | 4 | cards in a target opponent's hand (Jeska's Will) |

**Rituals are cast when they are the difference** (2026-10-05). `ritual_profile` reads a
fixed ritual (Dark Ritual), per-creature (Battle Hymn), per-type (Brightstone Ritual),
per-opponent-hand (Jeska's Will, with its impulse mode) and per-tapped-land (Mana Geyser);
it refuses a ritual with an additional cost or restricted mana rather than reading it as
free. A ritual is cast in the main phase only when the mana it adds reaches a spell, or the
commander, that the turn could not otherwise cast; its mana is gone at end of turn.

**A transforming card is its front face** (2026-10-05). The land test read the whole
type line, so Legion's Landing ("Legendary Enchantment // Legendary Land") was played as a
land drop — a phantom 37th land in Edgar, Treasure Map in sharknado, Profane Procession in
zur-enchantress. `transform`, `flip` and `meld` layouts now read the front face; a modal
DFC's land face is still a land drop. 32 corpus cards.

**`try` screens what it names** (2026-10-05). `goldfish.model_version()` is stamped once
at import, so `manamap serve`'s warm worker can no longer cache a pre-edit champion under a
post-edit key (it had: Edgar's draw read +0.031 against a true +0.151). And the bulk-dump
lookup skips art-series cards, tokens and emblems, which carry a real card's name and no
text (Phyrexian Arena and Yawgmoth had screened as blank).

**A "nontoken" death payoff never fires on a sacrificed token** (2026-10-05). The
sacrifice sweep converts tokens only; it fired every death engine on each, so Midnight
Reaper ("Whenever a nontoken creature you control dies … draw a card") read +0.14
extra cards by T8 in Edgar on deaths its text rules out. `death_profile` now carries
`nontoken_only` (13 corpus cards: Reaper, High-Society Hunter, Grim Haruspex, Judith,
Life Insurance, …) and the sweep skips them; they still fire on the measured
own-death rate. Found by the edgar skeptic.

**It reads static lords and anthems** (2026-10-05): "Other Vampires you control get
+1/+1" pumps what it names while the lord lives; Glorious Anthem is cast once there is a
board for it.

**What it still cannot see** is in the channel table's named gaps below, and the largest is
structural: no blockers, no removal, no interaction. Its verdict on board QUALITY is not
evidence — a go-wide refactor it preferred lost 31/400 to 50/400 in Forge because 1/1
tokens do not connect. That is what a Forge probe is for.

### Stress tests: one scripted hit on the same seeds (2026-12-12)

A deck declares the hits it must take (`stress` in `goldfish_targets.json`, beside its
primary and secondary KPIs and its guardrails). `manamap pilot stress <slug>` plays the
clean games and the same games taking one hit, and reads the paired difference on the
deck's own profile rows. A hit with a `turn` lands before that turn of ours begins.

A profile leads with **the gate**: the pilot's rule (2026-12-12) is that a T10 outcome is
too coarse and the primary is the condition cleared by turn four or five that sets up the
T8 to T10 win. The gate rows (`net_change.GATE_ROWS`: commander out, 4+ power on board, a
mana ahead, each by T4 and T5; killed by T8; commander lethal by T8) are shares of games,
read from the reading's `gate` block, each on its own paired interval and outside the
sixteen-row family. A hit that lands after the gate's turn cannot move it; its cost shows
on the win beside it. The board gate has no blockers against it and reads generously.

**A deck writes its own gate** (2026-12-12): `gate` in `goldfish_targets.json` is
`{"name", "why", "all": [condition, …]}`, at most three conditions, each by turn six at the
latest: `{"series", "turn", "min"}` over a per-game series that is setup rather than damage
(`diagnostic.GATE_SERIES`: bodies made, creatures standing, tokens made, mana, extra cards
drawn, experience, …),
`{"commander_by": T}`, or `{"group": "<a target's label>", "by": T}`. A game clears it when
every condition holds; a game that cannot answer one (the deck's channels do not produce
the series) makes the gate absent, never missed. The row is "the deck's own gate"; the
reading also carries each condition's own share and the win when the gate was cleared
against when it was missed. It is always read from the DECK's declaration, so a branch
and its deck are judged by one condition. The gates in use were picked by a search over
each deck's games on the win gap, raw and with land drops and mulligans held equal, on two
halves; "power on board" was set aside where a setup condition did as well, because with
no blockers it is the kill clock read early. **Bodies made is not what is standing**
(2026-12-13): `bodies_by_turn` counts every body made since the last wipe, a one-turn copy and a
sacrificed body included; `standing_by_turn` is the creatures on the battlefield at the end of
the turn, after the one-turn copies leave. A gate that means "on the table" reads the second.
**Persist, undying and two mills** (2026-12-14, found on Meren's left-v1). A creature with
persist or undying comes back once after it dies (`dies_back`, read from the keyword's own
reminder text: 46 in the corpus; a grant such as "has persist as long as" is not read); a second
death is final, and a return from the yard is a new object that can come back again. Its +1/+1 or
-1/-1 counter's power is not read. "You may mill N" reads as "mill N" (16 cards). A tap that mills
("{T}: Mill two cards.", Skull Prophet) is a stated policy under Meren's declaration: the card taps
for mana until she is out, and from the turn after she lands it mills instead and its mana leaves
the pool.

**A sacrifice paid with life** (2026-12-14, the pilot: "fix Yawgmoth"). "Pay 1 life, Sacrifice
another creature:" is a free outlet (five creatures newly read: Yawgmoth, Thran Physician,
Razaketh, The Multifaceted Phyrexian, Warren Soultrader, Ellie, Vengeful Hunter; Strands of Night
eats a Swamp and is not one), and when its effect is a fixed draw (Yawgmoth alone) it is a paid
sacrifice with `cost` 0 and `life` N: the costed loop eats tokens for a card each, and Meren's
fodder goes through it for a card, a stated policy. The life paid is tallied (`sac_life_paid`),
a ceiling, since nothing attacks us. Only Yawgmoth's draw is read; the others' Treasure, damage
and tutor are not. A paid sacrifice that draws (Skullport Merchant and 14 more in the corpus)
was read by the turn and also named unmodelled by the draw reader; it no longer is. On left-v1
Yawgmoth carried 0.04 extra cards by T8 before and 0.81 after.

**A draw paid with life, and bought draws without discard** (2026-12-14, Griselbrand on Meren's
draw-depth pile). "Pay 7 life: Draw seven cards." read as no draw at all and was not named
unmodelled: "Pay N life" is now an activation cost (`activated_draw_life`) and the effect reads up
to seven. Corpus sweep: 14 cards change, 12 now read (Erebos, God of the Dead; Greed; Arguel's
Blood Fast; Book of Rass; Staff of Compleation; Stirge's {1}{B} is no longer lost from its cost),
and two stay named unmodelled because the card rewrites its own draw (Asmodeus exiles it,
Yawgmoth's Bargain skips the draw step). THE PILOT'S POLICY, authored in `config.py`: life is paid
for draws and sacrifices only down to `LIFE_PAID_FLOOR` (15), and a refill of three or more only
with `LIFE_REFILL_HAND_MAX` (2) cards or fewer in hand; nothing attacks us, so a ceiling
(`draw_life_paid`, `sac_life_paid`). AND A BOUGHT DRAW NEEDS ONLY THE DRAW CHANNEL: it was
registered and spent under the discard gate, so on the six decks that declare no discard (Edgar,
Meren, Yawgmoth, Ur-Dragon, Ingris, Sisay) Castle Locthwain, Mind Stone and Staff of Compleation
never drew; a loot still needs discard. A creature's bought draw now leaves with its body.

**A sacrifice that draws the body's power** (2026-12-14, the pilot: Tom, Bert, and William, "great
for card draw and works with Meren"). "{1}, Sacrifice another creature: Draw cards equal to the
sacrificed creature's power, then discard a card." (`power_sac_draw`; corpus sweep: Tom, Bert, and
William and Greater Good; Susur Secundi's tapped, life-paid, planar-gated one is not read and stays
named). A STATED POLICY under Meren's declaration: once a turn per outlet, after combat and before
her fodder sacrifice, the biggest creature she can return that night (mana value <= experience + 1,
the counter its death earns), only when its power beats the discard by two; the discard pitches
spare lands, then the most expensive card, which feeds her yard (`power_sac_drawn`). Its return as
an artifact when it dies is not read: the outlet simply stays (the card does too). On left-v1 in
Ghoulcaller Gisa's slot: extra cards by T8 4.32 -> 4.86, games with 0-1 extra 39.0% -> 35.7%.

**Jarad, both halves** (2026-12-14, the pilot: "if we can drop Jarad with no impact, the goldfish
probably isn't modeling him correctly"). It was not: Jarad read as a 2/2 costed outlet. HIS SIZE:
"+1/+1 for each creature card in your graveyard" is `power_scales: "yard_creatures"`, the graveyard
Meren's declaration keeps (sweep: 12 corpus creatures, Fiend Artisan among them, which read as a
1/1 in left-v1; a two-faced card is not read, the Bloodsworn Squire match being its back face). HIS
DRAIN: "Sacrifice another creature: Each opponent loses life equal to the sacrificed creature's
power" (the corpus's only one) is the power sacrifice above with `effect: "drain"`, spent before
the draws, the body's power read with what it reads (`power_sac_drained`). On left-v1: killed by T8
67.6% -> 70.0% (mostly Fiend Artisan's size); Jarad drains in about one game in six and is worth
1.3 damage by T10; the kill rows do not move on him alone.

**Drains it did not read** (2026-12-14, found screening Meren's curve-v1 pool). An entry drain
on "target opponent" reads like "each opponent" (one seat is measured either way: Vampire
Sovereign, Highway Robber, nine in the corpus). Gray Merchant drains by devotion to that colour,
itself included, counted where it lands. A creature's OWN death drain is read on its death
(`self_death_drain`: Kokusho, Junji's drain mode, eleven in the corpus; an X drain is not read),
and the Meren pilot sacrifices such a body first when the counter its death earns lets her
return it that night (experience + 1 >= its mana value): the Kokusho loop. A sacrificed Kokusho
is a 5/5 flier not attacking, so the loop trades combat damage for drain; Junji's other mode
(reanimate) is not read, a floor. An entry removal (Ravenous Chupacabra, Shriekmaw) has nothing
to hit in a goldfish and is read only by the blocker stress.

**Meren's end step, read** (2026-12-14, the pilot: "how many creatures she brings back, their
mana cost, damage, etb's"). Under `model_commander_recursion` every end-step return is logged
(`meren_return_log`: turn, card, mana value, battlefield or hand, and the damage and drain,
tokens and cards its entry produced, read across the entry before any multiplier). The reading
carries `meren`: returns, returns to hand, mana value returned, damage, and tokens and cards from
returns, by turn, each a mean with its interval. Net-change reads four of them beside the family
on their own paired interval ("Meren returns by T8", "mana value Meren returned by T8", "damage
from Meren's returns by T10", "tokens and cards from Meren's returns by T10"); "mana value Meren
returned by T8" is a Meren KPI. The same audit fixed three misreads: Archon of Cruelty's
"enters or attacks" trigger was unread (now drain 3, gain 3, draw 1 on entry; the attack half is
a floor); an entry drain was paid on a cast and never on a free entry (Meren, Reanimate, a
reveal); and a recurring maker (Bitterblossom, Bitterbloom Bearer, Jadar, Ophiomancer) made a
token on arrival as well as at its trigger. Wriggling Grub's Worms are still read on entry, not
death (a known shortcut).

**A flip gate and the routes it sets up** (2026-12-14). A commander the model flips
(`model_commander_flash_discount`, Heliod) may be gated on `{"flipped_by": T}` (the pilot:
"the gate is Heliod out and flipped by some turn.. that is what everything else hinges on").
`routes` lists up to four ways the deck can win once the gate is cleared, each `{name, why,
win, all: [condition, …]}`; the conditions are a gate's kinds plus `{"any": [...]}` and
`{"window_reach": N, "by": T}`, by turn ten at the latest. `diagnostic.routes` reads them over
the gate-cleared games only: the share SET UP, the route's win by T10 (`win`: approach, life,
combo or any) among the set-up games against the rest (two kinds of game, not an effect),
and the share set up for at least one. Rows `route set up: <name>` and `route wins once set
up: <name>` resolve by their prefix, sit beside the family in net-change on the interval of
two independent proportions (each list clears the gate in different games, so nothing
pairs), and may be KPIs: a deck with routes may declare five (the gate and one per route).
`signs` (2026-12-17, Glarb) lists up to three LEADING READS the pilot names, each `{name,
why, all: [condition, …]}` in the same grammar, read by `diagnostic.signs` over EVERY game (not
only the gate-cleared ones): the share of games in which every condition held. Row `sign:
<name>` pairs game by game (both lists read every game on the same seeds) and may be a KPI or
a guardrail; a guardrail may name any row the bench reads, a gate's, a route's or a sign's.
On 6,000 games standing separated the win better than made on every deck it was tried on
(Goblin Storm, Meren, Edgar); the declared gates are the pilot's and were left as written.

**The jobs the 2026-12-13 reads named as unread** were taught in one release:
- **Cards gained** (`cards_gained_by_turn`, the row "cards gained by T8", kept outside the
  family): every extra draw, plus every card a discover, a cascade, an Etali exile or a
  commander's reveal took from our library without a draw (cast free, put in hand or put
  onto the battlefield). On Gishath it read 9.5 by T8 where draws alone read 4.9.
- **Symmetric draw permanents** (Heliod): Howling Mine's "if this artifact is untapped" holds
  in a goldfish; The Second Doctor's "each player may draw" is read as every player drawing;
  Loran's "You and target opponent each draw" is a draw for us and one seat; Folio of
  Fancies' and Bruce Banner's `{X}{X}` buys the largest X the untapped mana pays, never
  below `X_DRAW_MIN`. A corpus sweep moved seven cards, read one by one.
- **Self-mill** (`mill_profile`, Meren): a permanent's own ETB, death, upkeep or attack
  trigger that mills or surveils, read only under `model_commander_recursion`, the one
  channel that reads the graveyard. A surveil is a stated policy: creature cards go to the
  yard, the rest stay on top. A reveal or mill that may keep a land (Satyr Wayfinder, Six)
  puts the first land in hand, a card gained. 182 corpus cards, read one by one; a granted
  ability in quotes, another creature's trigger and a back face are not read.
- **Creatures that come back by themselves** on a deck that does not read the graveyard
  (Edgar): a wiped Bloodghast returns on a turn a land entered, a Reassembling Skeleton for
  its cost, and Oathsworn Vampire is cast for its mana cost on a turn we gained life
  (`stress_returned`). Only the scripted wipe names the cards that died, so this is read
  under a wipe; the deaths `model_deaths` counts as a rate return nothing.
- **A named death token** (Ozox's Jumblebones, Tuktuk the Returned): one legendary token of the
  stated size; where the graveyard is read, a token that says "return target card named <its
  maker> from your graveyard to your hand" brings that card back to hand when it dies. Found by
  the 2026-12-13 Meren re-diagnosis's skeptic: the model had read Ozox as a plain 3/2.
- **A death that fetches creatures** (Protean Hulk, the corpus's one such card, 2026-12-13,
  `death_tutor_profile`): when it dies, creatures from the library with total mana value up to 6
  enter the battlefield without being cast. Stated policy: the biggest that still fit, first
  (Meren's own return policy). Meren's outlet sacrifices a fodder whose death pays (Hulk) ahead of
  the smallest body, and since the same date the outlet fires the sacrificed creature's death
  trigger; before, Hulk's fetch and Ozox's Jumblebones fired only under a wipe. Floor: the fetch
  takes the biggest bodies, never a combo piece the pilot would choose.

Three more rows sit beside the gate rows for a deck whose commander is slow or whose T8
figure is at its ceiling (2026-12-12, Ur-Dragon): **commander out by T6 / T7**, **killed by
T7**, and **damage outside combat by T8**, which is all the damage less what the attack
dealt (`output.noncombat_damage_by_turn`; present where the model keeps both series). The
last is a mean over a skewed sample: on Ur-Dragon half the games deal none.

**Call the Spirit Dragons places its counters (2026-12-12).** At each upkeep with Call out,
one +1/+1 counter a colour goes on the Dragon the colour matching assigns it (a commander is
counted and not grown); five in one upkeep is the win, as before. Two rows read it on a list
that runs Call: **Call the Spirit Dragons out by T8** and **Call's counters placed by T10**
(`dragons.call_out_by_turn`, `dragons.call_counters_by_turn`). Nothing removes a Dragon in
a goldfish, so the counter figure is a ceiling.

**The kill by route (2026-12-13).** Every reading splits the kill three ways at every turn
(`output.kill_{combat,noncombat,alt}_by_turn`, `diagnostic.KILL_ROUTES`): **in combat** when the
attack dealt at least as much as everything else by the kill turn (`goldfish.kill_source`),
**outside combat** when drains, pings and triggers dealt more, and **a combo or own clock** for a
combo line, Approach, Call the Spirit Dragons, poison or Trisk (`kill_alt_sources` names which, by
T10). The three partition the kill, so each is measured wherever the kill is. Rows `killed by
T{7,8,10}: in combat / outside combat / a combo or own clock` sit outside the family like the gate
rows, and every stress run reads the three at the turn the deck's win is read on. The first
reading: at T10, Sharknado's kills were 99.5% combat, Gishath's 94%, Ur-Dragon's 94.5%,
Edgar's 75.7% of 85.1%, Heliod's 51.5% of 65% Approach (2,000 games each, 2026-12-13). Since
nobody blocks in the goldfish, a deck whose kill is all combat has the clock most in question.

**A hit at every turn (`stress --sweep 4-8`, 2026-12-13).** The declared turn is one point; the
sweep runs the same hit at each turn of the range, one paired run per turn, all logged, and the
goldfish page draws the cost on the gate and the win by the turn the hit lands.

**A blocker, on every deck (2026-12-13).** Nothing blocks in the goldfish, so every profiled
deck takes one standard hit beside its own: from turn five, one chump a turn on our biggest
attacker in the first combat. Its attack triggers fire; it deals no damage to the player and no
commander damage, except what trample carries over a 1/1: its own printed trample, a static
"creatures you control have trample" (Garruk's Uprising), or, since 2026-12-17 (Glarb's Q093),
trample a cast or an entry granted the team this turn (`grants_team_trample`: Overrun,
Craterhoof, Overwhelming Stampede, Triumph of the Hordes, End-Raze Forerunners; 17 cards in the
corpus, an instant or sorcery's own effect or a "When … enters", never an activated ability, a
modal spell, a condition or another face) or Pathbreaker Ibex's attack. Trample one creature
is granted (an Equipment, a targeted pump) is not read: a floor. It is
the first measure of board quality the goldfish has, and like every hit it is authored: how
much of the clock rests on nothing blocking, never how often a table blocks. First read (2,000
games): one chump a turn takes Sharknado's commander kill by T8 from 93% to 31%, Edgar's kill by
T8 from 57% to 38%, and Heliod's kill by T10 from 65% to 62%.

**Removal clears a chump (2026-12-13, `removal_profile`).** Under the blocker hit each removal of
ours prevents one block. A creature whose entry destroys or exiles a target creature (Noxious
Gearhulk, Meteor Golem, Duplicant) or gives the opponents' creatures -N/-N (Massacre Wurm) banks
one clear for the next combat; Meren's end-step return clears the next turn's. A removal
instant or sorcery in hand is cast at combat on the chump when it is free (Deadly Rollick with
the commander out) or the mana the main phase left pays for it; stated policy, never held for a
better target. The stress summary reports `cleared_mean` and `cleared_by`. This is the only
place removal is read: coverage calls these cards PARTIAL, *priced in the blocker stress only*,
and `try` withholds their plain rows. Not read: a condition on the target (nonblack, dealt
damage this turn), a ceiling; "for each opponent, exile up to one target" (Bronzebeak
Foragers), a floor.

**A hit answered (2026-12-13).** Each wipe, commander removal and permanent removal also runs
twice more: answered when an answer is in hand and affordable from what the turn left untapped,
and when held up (all the deck's mana, the turn's mana a pilot would hold back not charged).
Unanswered is the floor and held up the ceiling. An answer is an instant or flash spell
(`goldfish_profiles.answer_profile`, corpus sweep 2026-12-13: 319 board answers, 64 one-target
answers): creatures or permanents made indestructible, phased out, or the spell countered answer
both, and since 2026-12-17 (Meren's Q102) so does "regenerate each creature you control" (Golgari
Charm, Wail of the Nim, Wrap in Vigor; a floor's worth of the same: a destroy wipe); hexproof, indestructible, shroud or protection on one target, or the spell redirected,
answer a removal. The answer is spent and the hit is not dealt again. Battlefield answers
(Selfless Spirit, Swiftfoot Boots, Lightning Greaves) are not read.

The hit is authored. "Graveyard exile before turn 4" is a condition the pilot chose, so
the result is how the deck takes that hit, never how often a table deals it; the report
also prints what the hit actually took, because a hit that found an empty graveyard cost
nothing.

| kind | runnable | what it does, or why not |
|---|---|---|
| `graveyard_exile` | yes | every card the model holds in our graveyard is gone: the creature cards (kept only under a commander-recursion declaration), the instants and sorceries, every flashback. One-shot, not a Rest in Peace that stays. Self-mill is read since 2026-12-13 (`mill_profile`: ETB, dies, upkeep and attack mills, surveil); a mill the model still misses makes the hit a floor |
| `commander_removal` | yes | from the declared turn on, the first turn of ours that finds the commander out since an earlier turn, once a game: it goes to the command zone (no death trigger), the next cast costs two more, and everything it registered through `_commander_arrives` is undone (its row and the counters on it, its payoff, its haste and damage grants, its extra combat, the Equipment on it), so the recast registers it once. The first commander only; a partner stays. Commander damage already dealt stays; experience stays. The report says how often it landed, when, and how soon it was recast |
| `wipe` | yes | every creature we control is destroyed between our turn N−1 and our turn N. While a wipe is declared, each creature card's arrival is bracketed and what it registered is kept as that card's ledger (`_led_open`: about seventy registries measured before and after; a card resolved inside another's arrival, a discover or a cascade, suspends the outer ledger). The wipe removes every token and every creature card's row, pays the deaths while the engines are still registered (they see each other die; the drain lands in turn N), undoes every ledger, and recomputes each switch (free sacrifice outlet, attack enabler, hand limit and the rest) from the sources left. A commander that was out goes to the command zone and costs two more; a partner too. **Limits, stated:** nothing is cast in response (this is the cost when the wipe RESOLVES; a held protection spell is not counted); indestructible is not read; a god or an animated enchantment stays (its row carries no card); a mana creature's mana leaves though it never had a body; what an engine accrued AFTER it arrived (counters it grew on other things) is not unwound. The report says how many creature cards and tokens it took and how often the commander went with them |
| `permanent_removal` | yes, per card | one NAMED permanent (`target`, with an optional `turn` it waits for): from that turn, the first of our turns that finds it on the battlefield since an earlier one, once a game. An exile: no death trigger, nothing to the graveyard. While one is declared, every arrival of that card is bracketed (the creature doors, and one pass of each of the forty inline cast loops, `_led_iter`) and kept as its ledger; the hit undoes every ledger, removes its row if it has one, and recomputes the switches. Tokens and counters it already made stay. It waits for a card that is back in the hand or library (a Dragonstorm, Sensei's Top), in the graveyard, or whose body has died. A copy of it (Clever Impersonator) is its own permanent and stays. **Reported NOT RUNNABLE for a card** when any game cast it at a site that keeps no ledger (`stress_unbracketed`; none on the eight decks today), when the card is not in the list, or when it is the commander, a land, or not a permanent. A card the model never casts reads as "removed in 0% of games". Checked on all eight decks: after the hit nothing standing points at the removed card |
| `counterspell` | yes, per spell | one NAMED spell (`target`, optional `turn`): its first cast from that turn is countered, once a game. The cast counts (the mana is spent, the spell count and cast triggers fire in `_note_cast`, an instant or sorcery goes to the graveyard) and nothing resolves. Only a cast site that asks `_countered` straight after `_note_cast` can take one. **Today that is Approach of the Second Sun**: its main-phase cast, its cast in Heliod's window, the recast after a self-bounce, and the infinite-draw line that casts it twice. A countered Approach still counts as the first cast (CR: "you've cast another spell named..."), so a second copy or a way to get it back would win; the model has neither for a singleton, and says so by the win rate. Any other target is resolved by a site that does not ask, the game flags it (`stress_counter_missed`) and the report names the test NOT RUNNABLE for that spell, never run as a miss. Nothing is cast in response |

`goldfish_turn.STRESS_RUNNABLE` is the list; a kind outside it changes no game. A hit that
names a card is runnable card by card: `stress.target_problem` and the two game flags
decide, and the report gives the reason.

## Forge is the probe

`forge-cast-check <slug> --card "<name>"` asks the one question Forge answers better than
anything: **does the AI play this card?** A two-seat shell, about a minute. Every add that
must be cast or activated for a branch's objective is proven this way before it enters an
arm (`--branch B --adds --write`). A pod run (`simulate`, `experiment`) is optional
evidence; in `net-change` a Forge loss whose interval excludes zero is a `forge_warning`
beside the verdict, never a block. Read `engine_casts` and HELD-WHILE-CASTABLE before any
Forge rate, and no Forge rate is graded without an A/A at the same N.

> **2026-09-03 — A COMMANDER-DAMAGE KILL IS A GO-WIDE KILL WEARING A CROWN, and
> the goldfish cannot judge either.** Zur's V6 engine is *"Zur attacks, fetches
> an aura, connects with lifelink, Vito drains"* — every step gated on a 1/4
> commander connecting. The goldfish reported that route assembled by turn six
> in **23.6%** of games. Forty Forge games against the pilot's own table:
> **0.35 commander damage a game, best single game 2, and 0 of 39 reaching 21.**
> Total combat damage 2.33 a game against edgar's 32.3 on the same table; first
> attack on turn 21.05 against edgar's 16.69. The route was never wrong about
> the DRAW and was never evidence about the KILL.
>
> Same class as the Edgar go-wide refactor the model preferred and Forge scored
> 31/400 against 50/400, one turn further along: there it was 1/1 tokens that do
> not connect, here it is one creature that has to connect twenty-one times.
> `validate-goldfish-targets` notes a combat-dependent route now — measured
> across the fleet first, it fires on 2 of 10 decks and both are genuine — and
> says sharply more when `model_combat` is off, which is what Zur had.

> **2026-09-03 — THE NULL IS NOT 0.25, AND THE POD THAT REPLACED THE UNFAIR ONE
> IS ALSO UNEVEN.** `pods <name> --calibration` pools every tracked run that
> faced a table and reports how it actually divides its wins. `vito-era` was
> dropped on 2026-09-02 for being unfair — vito and giada took 85% between them.
> Measured the same way, **`standard` gives giada-angels 0.572 (2.3x its fair
> share) and baylen-tokens 0.052 (a fifth of one)**, and the subject chair
> **0.159**. The dominant seat moved; the table did not level out. `baylen-tokens`
> is the floor in BOTH pods, which is a fact about that deck under Forge's AI
> rather than about either table.
>
> So a deck scoring 0.16 on `standard` is AT the typical subject rate, not two
> thirds below a quarter — and `simulate --list` now prints the null beside the
> rate. Two nulls exist and they are not the same: this one pools OUR decks and
> describes the fleet as much as the table, while `pod-control` (an opponent's
> own average deck in the subject chair, 0.099) is the neutral one and has been
> run once. Neither is 1/n.

> **2026-09-03 — WHO WENT FIRST IS NOT THE `-d` ORDER, and the difference
> reports backwards.** PRD §14 asks for win rate by turn order position, and the
> obvious source is `outcomes[].seat_order` — which is the order the decks were
> passed to Forge, not the order they play. `determineFirstTurnPlayer` gives the
> first turn, from game 2 of a job onward, to the lowest-indexed seat that DID
> NOT WIN the previous game, so the deck that loses most starts most: over the
> 400-game run **edgar-vampires started 81% of games**. A figure built from `-d`
> position would have credited the losing seat with a turn-order advantage.
> `Turn: Turn 1 (seat)` names who actually started, and `started_rate` travels
> beside the split so the confound cannot be read past. `placement` lands in the
> same pass — 1 is the survivor, the rest ordered by how late they died, and a
> clock-out is excluded rather than filed as a first place. All 19 records
> re-derived; no other figure moved.

> **2026-09-03 — the standard pod is an artifact, not a sentence.** It was
> described here and nowhere in the code — `grep STANDARD_POD` found an AI
> profile and no roster — so the most load-bearing configuration in this layer
> lived in shell history. `data/pods/*.json` is tracked and carries each seat's
> archetype and bracket, which is what lets B-2's "report by pod composition" be
> more than a slug list. `--pod standard` expands to the same ordered slugs and
> therefore **the same run id**, asserted through `run_id_for`, the function
> `run` itself calls. `vito-era` is kept so every pre-2026-09-02 record stays
> reproducible. A seat may carry its own AI profile — the Forge seam always
> existed (`-a` is index-aligned, `command()` took a list) and nothing could
> reach it; a table whose seats disagree gets `-podMixed<8hex>` so two pods that
> play differently cannot share a path.

> **2026-09-03 — FORGE GIVES THE FIRST MULLIGAN FREE.** A rules-coverage gap,
> found by wiring up a measurement that had been taken and thrown away: Forge
> emits `has mulliganed down to N cards.` once per mulligan and `has kept a hand
> of N cards` for the final size, and the parser matched only the second while
> `compact()` dropped even that. Measured across all 130 tracked logs and
> **5,056 seat-hands with zero exceptions**: 0 mulligans keeps 7, **one mulligan
> also keeps 7**, two keeps 6, three keeps 5 — so `kept = 7 - max(0, taken - 1)`.
> Under the London mulligan a single mulligan draws seven and bottoms one, for a
> hand of SIX. **A deck that mulligans is flattered by one card here.** Both
> figures are now reported per seat because neither is derivable from the other
> under real rules, `analysis.limits` carries the gap, and all 19 tracked records
> were re-derived from their logs in the same commit — **no other figure moved.**

> **2026-09-03 — four defects fixed in `experiment`, and one of them re-bases the
> table.** Its final print read `ci95_a`/`ci95_b`, keys `delta()` has never
> emitted, so **every real run raised `KeyError` after writing its artifact** and
> exited 1; the measurement survived and only the exit code said anything. It
> lived because the tests exercised `--dry-run` and `--analyze` and the branch
> that runs had no seam — it is `_print_result` now. Alongside it: `_run_arm` had
> **no `timeout=`**, so the 3.7-/4.2-hour runaway class was unguarded on the
> flagship while being capped on `simulate`; and the pod ran on **Default** while
> `simulate` has run it on `STANDARD_POD_PROFILE = "Experimental"` since
> 2026-08-30, so the two commands measured different populations. The pod default
> now matches, `--vs-profile Default` reproduces the old one, and
> `experiment_id` carries `profile_tag` so the two cannot share a path. **Both
> tracked experiments predate this and were measured against the Default pod**;
> their ids are unchanged and still mean what they said.

## THE 2026-09-02 AUDIT: one real bug, and a table that was never fair

The pilot said the simulations looked broken. They were, in one specific way,
and three others turned out to be method rather than code.

### The bug: a clock-out was awarded to the last seat

Forge's `-c` clock does not end a game, it **abandons** one. Decompiled: Forge
catches its own timeout, prints `"Stopping slow match as draw"`, calls
`setGameOver(GameEndReason.Draw)` — and then prints `has won because all
opponents have lost` for **every seat still alive**. Both parsers (`forge.py`
and `parse.py` carried separate copies) assigned `winner` on each such line, so
the **last** one won: the highest-numbered survivor.

**Our deck is always `Ai(1)`.** Across 121 truncated games it was credited with
**zero**, while surviving to the clock in 93 of them. `baylen-tokens`, always
the final seat, took **73 of its 85 recorded wins** that way.

It is also the entire "win rate falls as N grows" signature — the clock-hit
share runs 0% at n=20, 9% at n=100, **18% at n=400**.

Fixed: a truncated game is `truncated: true` with **no winner**, excluded from
the win rate. `summary.truncated` and `summary.decided` state the denominator.
All 16 tracked records were re-derived and re-proven from their own logs.

| seat | before | after |
|---|---|---|
| vito | 0.433 | 0.447 |
| giada-angels | 0.358 | 0.405 |
| our seat (pooled) | 0.114 | **0.132** |
| baylen-tokens | 0.094 | **0.015** |

**Why nothing caught it.** `validate-sim`'s invariant was `wins + draws == n`,
and it held *through* the bug — the parser REASSIGNED wins rather than losing
them, so the books balanced while the attribution was wrong. An accounting check
cannot see a misattribution that conserves the total. It is now
`wins + draws + truncated == n`.

### The table was never fair: vito is the only combo deck in it

| pod deck | bracket | contained combos | two-card infinites |
|---|---|---|---|
| **vito** | **4** | **13** | **13** |
| giada-angels | 3 | 0 | 0 |
| baylen-tokens | 3 | 0 | 0 |
| abaddon | 3 | 0 | 0 |

Vito's thirteen lines come from about seven interchangeable pieces — `Exquisite
Blood` or `Bloodthirsty Conqueror`, plus any of `Sanguine Bond` / `Enduring
Tenacity` / `Marauding Blight-Priest` / `Aetherflux Reservoir` — so it assembles
nearly every game, and it wins by LIFE LOSS, which the AI does not block and the
damage parser cannot see.

**The standard pod is now `giada-angels`, `baylen-tokens`, `abaddon`** — three
bracket-3 decks with zero combos between them, within one bracket of each other
and of the fleet. Vito remains fetched and is a legitimate opponent to name
deliberately; it is no longer the default table.

### 2026-09-10: the round robin, and `standard-v3`

That table lasted eight days. Over 549 decided games giada-angels took **0.537
(2.15x fair)** and baylen-tokens **0.080**, so the subject null was 0.180 and no
deck of ours could read well at it. `standard-v2` (nekusar / muldrotha / abaddon)
was tried on 09-06 and was worse: nekusar 0.637. Both tables were chosen on
POOLED SHARES from tables the seats happened to sit at, which the v2 note already
said does not transfer.

The measurement that had never been made was a **round robin among candidate
opponents with none of our decks seated** — eight seats, ten tables of eight,
every seat on Experimental, 74 decided games (`data/opponents/*/sim/`). It
became expressible when `seat_home` let an opponent be the subject (09-09):

| seat | share | x fair | note |
|---|---|---|---|
| giada-angels | 0.528 [0.370, 0.680] | 2.11x | genuinely too strong, not just fed by baylen |
| nekusar-discard | 0.436 | 1.74x | |
| muldrotha-value | 0.351 | 1.41x | floor 4, Hermit Druid + Jace — OUT by the zero-combo rule |
| sythis-enchantress | 0.235 | 0.94x | |
| jarad-graveyard | 0.189 | 0.76x | |
| abaddon | 0.175 | 0.70x | |
| baylen-tokens | 0.029 | 0.11x | a floor at every table |
| talrand-spells | 0.026 | 0.11x | |

**`standard-v3` is sythis-enchantress / jarad-graveyard / abaddon**, the three
nearest fair that are bracket 3 with zero combos. Then the part v2 skipped: five
of our decks sat at it, 185 decided games, default profiles.

| subject | W/N | rate | ci95 | clocked out | sythis | abaddon | jarad |
|---|---|---|---|---|---|---|---|
| edgar-vampires | 19/46 | 0.413 | [0.283, 0.557] | 14 | 0.348 | 0.174 | 0.065 |
| ur-dragon | 12/35 | 0.343 | [0.208, 0.508] | 5 | 0.314 | 0.200 | 0.114 |
| gishath | 12/36 | 0.333 | [0.202, 0.497] | 4 | 0.361 | 0.167 | 0.111 |
| heliod | 10/36 | 0.278 | [0.158, 0.440] | 4 | 0.250 | 0.278 | 0.167 |
| goblin-storm | 1/32 | 0.031 | [0.006, 0.157] | 8 | 0.562 | 0.250 | 0.156 |
| zur-enchantress † | 4/47 | 0.085 | [0.034, 0.199] | 12 | 0.660 | 0.191 | 0.064 |

† killed at 59/60 by hand, no record; `sim-progress` reads the logs.

Pooled (`pods standard-v3 --calibration`): **sythis 0.362 [0.296, 0.434] 1.45x,
subject 0.292, abaddon 0.211, jarad 0.119 (floor)**. Not level, but the most even
table measured, and the default from this date.

**The ranking did not predict the calibration, and that is the finding.** Sythis
was 0.94x on the level field and is 1.45x here — and the per-subject column is
the reason: 0.25 against heliod, 0.31–0.36 against the three that attack with
real bodies, 0.56 against goblin-storm, 0.66 against zur. Sphere of Safety
behind forty enchantments stops a deck that has to CONNECT and barely slows one
that swings every turn. **A pod's null is a property of the table with the
subject in it.** Report every rate against this table beside that spread, and
re-read the calibration after each new subject. The clock-out column matters
too: edgar's 14 were mostly games it was ahead in at the 600s limit.


**0.25 was never the null.** Two seats took 85% of decided games. Every run
before this date was measured against a table where a perfectly average deck in
the subject seat could not have scored 0.25.

### Seats now rotate, and the old intervals were not intervals

`GameAction.determineFirstTurnPlayer` picks, from game 2 onward, the
**lowest-indexed seat that did not win the previous game** — and all N games of
a job run inside one `Match` carrying `lastOutcome` forward. Our deck started
**323 of 400** games in one tracked run, and the games are a Markov chain rather
than independent draws.

Every `win_rate_ci95` written before 2026-09-02 therefore assumes an
independence the data does not have. The `-d` order now rotates per job;
`_seat_label` and `record_commanders` were made position-independent so
attribution follows the deck rather than the chair.

### The control: the subject seat is not handicapped

The obvious suspicion, once the pod turned out to be lopsided, is that the fault
is the seat rather than the decks — that whatever sits in the `-d` first position
loses. It does not, and the way to know is a control rather than an argument.

`pod-control` is **abaddon's own EDHREC average deck** run in the subject seat
against giada / vito / baylen — a deck with no relationship to the fleet, so any
handicap in the seat shows up as a handicap on it. 100 games, seeds rotated,
600 s clock:

| seat | wins | rate | 95% CI |
|---|---:|---:|---|
| **vito** | 47 | **0.516** | [0.415, 0.616] |
| giada-angels | 34 | 0.374 | [0.281, 0.476] |
| **pod-control** (subject seat) | 9 | **0.099** | [0.053, 0.177] |
| baylen-tokens | 1 | 0.011 | [0.002, 0.060] |

To reproduce it — the control is a FIXTURE, not one of the pilot's decks, so it
does not live in `data/decks/` and its record is not tracked:

```bash
mkdir -p data/decks/pod-control
cp data/opponents/abaddon/decklist.txt data/decks/pod-control/decklist.txt
manamap pilot simulate pod-control --vs giada-angels --vs vito --vs baylen-tokens --games 100
manamap pilot validate-sim pod-control      # re-proves it from the logs
rm -rf data/decks/pod-control               # a fixture deck on the bench is a lie
```

100 games, 91 decided, 9 truncated. **The neutral deck reads 0.099 in the subject
seat and the fleet pools at 0.132 above it** — so the seat is not the problem and
never was. What the control does show is the other half: vito alone takes more
than half of all decided games and vito + giada take **89%** between them. The
pod was doing the deciding.

### The rotation broke the per-seat analysis block, and the validator caught it

Rotating the `-d` order gave every deck FOUR Forge labels — `Ai(1)-mm-vito`
through `Ai(4)-mm-vito`. `forge.tally_wins` was made position-independent for
exactly this; `parse.aggregate` was not, and it assigned into a dict keyed by
deck name inside a loop over raw seat labels. **Each rotation overwrote the
last.** Every per-seat figure in `analysis` — wins, combat damage, eliminations,
interaction — was computed from only the games where that deck happened to sit at
whichever index was processed last. On the control run the analysis block
reported vito with **6** wins against the summary's **47**.

Two smaller faults travelled with it, both found by tests rather than by reading:

- `win_rate` in `analysis` still divided by ALL games. The truncation fix reached
  `summary` and never reached here, so one record disagreed with itself.
- `commanders.get(s)` read a variable LEAKED from the grouping loop, so every
  seat was published under the LAST seat's commander.

`validate-sim` flagged the disagreement before anyone read the record, which is
the whole reason it re-derives from logs instead of trusting the file. All 18
tracked records were re-derived.

`bridge.build_scenario` had the same shape of bug one layer up: it zipped
`_seat_label`'s keys — a CROSS PRODUCT, N x N — against the record's seat list by
position, giving each seat the wrong decklist and commander, and it called seat
index 0 `"you"`, which under rotation is whichever deck sat first. A board lifted
for `/resolve-stack` could therefore be argued from an opponent's side of the
table. It now reads the game's own `seat_order`.

### The clock is 600 s, and the run id carries it

The distribution, over 1023 games: median 111 s, p75 173 s, p90 227 s, p95 257 s
— and then **12.6% piled up AT the 300 s wall against 6.4% in the 60 s bucket
before it**. A wall truncating twice the mass of the bucket preceding it is
cutting through a second population, not the tail of the first.

Two things followed. `run_id` now carries a non-baseline clock (`-c600`), because
without it a 600 s run writes to the exact path a 300 s run already occupies —
the same silent overwrite `profile_tag` exists to stop, and worse here, since the
clock decides which games are truncated and pooling two clocks mixes populations.
`SIM_CLOCK_ID_BASELINE = 300` is frozen so no record on disk is renamed.

And **the default JVM count is 4, not `cpu_count() - 1` = 7**. This machine has 4
performance and 4 efficiency cores; a JVM on an E-core runs the same game at
roughly half speed, and `-c` is WALL time, so those seats hit the clock and were
recorded as truncated. That is a property of the scheduler wearing the name of a
property of the decks. It matches the censoring exactly: **every 4-JVM run
truncated 0%, every 7-JVM run truncated 5-18%**.

### What the record measures, and the two things it cannot

An audit of the telemetry, against the question "are these games diagnosable".
26 per-seat measures per game, including tokens (six), counters and proliferate,
commander damage per defender, elimination cause, and combat / non-combat damage
split.

**Added 2026-09-02: `interaction_cast` / `interaction_received`.** The targets
were in the log the whole time — `Add To Stack: SEAT cast X targeting [...]`,
captured by the regex and then discarded before reaching a fact. Resolved through
the same learned `owner` map the elimination attribution uses. It answers what
`creatures_lost` could not: that figure counts a creature leaving the
battlefield and cannot separate a removal spell from a chump block from a
sacrifice outlet, which is the entire distinction on Edgar and Yawgmoth.

It is deliberately **not** called removal. The log records that a spell targeted
something and never what the spell did, so a Swords, an edict, a drain and a pump
spell aimed at an opponent's creature are identical to it. Coverage is **59%**: a
cast line carries no permanent id, so ownership comes only from lands, attacks
and blocks, and 43 of 105 targets in one 15-game log were unattributable. It is a
FLOOR on interaction, and `limits` says so.

**Card advantage, tutoring and recursion are ABSENT and cannot be added.** Forge
logs exactly two zone transitions, `Battlefield -> Graveyard` and
`Battlefield -> Exile`. Measured on a 100-game pod run: **zero `from Library`
lines of any kind**. No parser change recovers them — but a one-method patch to
Forge's log FORMATTER does, and the spike below measured it (2026-09-30). Until it
is productionised the goldfish is the only
place card advantage is measured — and the goldfish has no blockers, so a Forge
result must never be read as a verdict on a draw engine.

### Both partners, and when the wheels fired (2026-10-21)

Two record blocks changed for sharknado's `finisher-v1`, the branch the pilot wants
measured at a table and not by the goldfish ("fuck the goldfish"):

- **`board_series` reads BOTH partners.** `from_logs` took the first name sorted —
  "Brallin, Skyshark Rider" — so a game Shabraz carried alone read "never resolved"
  (V6: 190 games resolved a commander, 170 had an uptime reading). `series` now
  reconstructs once per partner (`_variants`) and `commander_on_battlefield` is true when
  either is. Every other field is unchanged; the two sharknado records with logs on disk
  were re-analysed (`simulate --analyze`), a decided branch's record is left as written.
- **`wheel_timing`** (`src/manamap/sim/wheel_timing.py`), a top-level block beside
  `board_series`, absent when the list holds no card the goldfish's readers call a wheel:
  per game `first_wheel_turn` (own turn, None = never), `wheels_cast` (wheel SPELLS only,
  a split card by the face that wheels — 2026-10-21, after Commit and Queen Kayla's own
  cast were read as wheels; activated wheels are in `engine_casts`) and `wheels_with_commander` (cast on an own turn whose
  CLEANUP board held a commander — a floor: the log has no mid-turn board). Aggregated with
  intervals, `wheels_with_commander` as a Wilson rate over wheels. **The kept seven is not
  in the log**: the telemetry's zone lines begin with turn 1's draw, so the keep question is
  the pilot's marks (`deck-notes mark`) and the goldfish's keep-rule row, never this block.
  `validate-sim` checks it on form where present and re-derives it where the logs exist.
- **Four Forge axes** a branch may aim at or watch (`candidates.FORGE_OBJECTIVE_AXES`):
  `forge.commander_uptime` (mean of the board series' per-game uptime, conditional),
  `forge.wheels_with_commander_share` (a proportion over pooled counts — the first axis read
  from counts rather than per-seat values), `forge.first_wheel_turn` (conditional),
  `forge.mulligans` (lower is better). `net-change` pools them from the record blocks and
  the experiment's `mulligans` reader; an older record without the blocks pools nothing.
  **Counts are readable without an A/A; a win rate is not** — the branch's Forge report is
  these counts with intervals and the A/A line, never a verdict.
- **`answers`** (`src/manamap/sim/answers.py`, 2026-10-22), a top-level block beside
  `wheel_timing`: per game, the answers (removal, bounce, sweeper, edict, fight, tax;
  damage removal only on a noncreature card), counterspells and protection our seat cast
  or activated, classed by `card_roles.json`; absent when the roles artifact is not on
  disk. Five more axes read it and parse's targeting channel: `forge.answers_cast`,
  `forge.counters_cast`, `forge.protection_cast`, `forge.interaction_cast` and
  `forge.interaction_received` (lower is better).
- **An experiment is two runs, and `net-change` reads it as two** (2026-10-22). Each arm's
  per-game rows carry the answers and wheel values (`experiment._enrich`), `delta` reports
  them beside the win rate with an interval on the difference, and `net-change`'s Forge
  block pools an arm whose ref is `@<branch>` as the branch's run and an arm on the list on
  disk as the deck's — an A/A never. `experiment --analyze` scores through the run's own
  rotation-safe seat map; until 2026-10-22 it knew only `Ai(1)` and re-derived a rotated
  300-a-side A/B as 0.04 a side.

### Mana into cards, and the clock on 21 (2026-11-04)

Three things this model could not see on Sharknado's `draw-engine-v1`, each read now. **Rush
of Knowledge** (`spell_draw_greatest_mv`) draws the greatest mana value on the board; it missed
`_DRAW_RE`, so it scored a silent zero and was not even named. A `draw cards` no channel reads
is `unmodelled` now, and net-change's blind spots flag it even with no `draw:` role, because
"no card in this change is flagged" was false on that branch. **Well of Lost Dreams**
(`life_gain_paid_draw`) spends what is left of the mana, Treasure included, at one mana a card
(two under a doubler, through `draw_n`) while a life-per-draw source such as Shabraz is out. It
is conservative on the seed, since both pieces must have been out at the end of last turn, and
it stops at the authored `LIFE_CHAIN_LIBRARY_FLOOR`. The swap to the new channel left every
existing figure on the deck's list byte-identical.

**The hand limit is opt-in, `model_hand_limit`, like every channel.** A hand over seven discards
down at end of turn (CR 514.1), through `discard_n`'s stated policy, unless a permanent or a
rest-of-the-game sorcery says no maximum hand size (`no_max_hand`; a land counts, a one-turn or
conditional grant does not). The discards pay Brallin NEXT turn, a floor. Sharknado was first: its
hand at T10 fell from 6.7 to about 4. A deck that has not opted in keeps every figure it had,
and goes on over-crediting late draws until it does. A commander's own text and a raised limit
("your maximum hand size is ten") are not read.

**Rielle, the Everwise** (`first_discard_draw`) draws the first batch of discards each turn again,
so a wheel under her draws the hand twice. She read as `unmodelled`, a body worth nothing, and
a sweep scored her below a blank until the pilot objected; on the wheel-heavy branch, removing her
costs about 5.9 damage by T10. Her +1/+0 per instant and sorcery in the graveyard is still unread,
and a cleanup discard does not fire her: both floors.

With that flag come two readings on `metrics`, outside net-change's Holm family:
`commander_lethal` is the turn one commander's cumulative combat damage reaches 21 against the
one seat (first combat only, no blockers, no removal, so it is a clock and not a kill), and
`mean_hand_size_by_turn`.

### Still open

- **Our seat's AI profile rests on six games.** `mde_proportion(0.5, 6, 6)`
  returns `None` — the repo's own power function says no difference is
  detectable at that N. The pod's profile was chosen on 100 games.
- **A real draw was a latent landmine.** Forge prints `ended in a Draw! Took N
  ms.` and the pattern matched only `ended in N ms.`; since a game closes only
  on that line, a genuine draw would have merged two games into one. It had
  never fired *because* the clock-outs were being handed to a survivor. Fixed
  with the truncation work, which is what would otherwise have armed it.


## What it is for

The goldfish measures resource development against nobody. The workbench needs what
happens **against a table**: blockers, removal, counterspells, wraths, an opponent who
holds up two; and the figures that only exist under those conditions — how often the
token plan actually converts, what a board of four bodies is worth when one gets
chumped, whether the deck's kill turn survives a seat that answers the first finisher.
That is "token generation pay-off" and "deeper interaction" in one sentence: **a
distribution over many games with real rules and real opponents, plus the ability to
pull one board out and ask the resolver about it.**

## What the goldfish models, channel by channel (2026-09-26)

**Each channel is also an EVENT kind in the engine graph** (`config.ENGINE_EVENTS`, 2026-11-22;
`docs/research/engine-model.md`): mana → MANA, bodies → ETB/TOKEN, tutor → TUTOR, treasure →
TREASURE, combat → DAMAGE/COMBAT_DAMAGE/ATTACK/PUMP, draw → DRAW, sacrifice → DIES, drain →
LIFE_GAIN/LIFE_LOSS, discard → DISCARD/CYCLE, recursion → MILL/RECURSION, attack_enabler → ATTACK,
discover → DISCOVER, cascade → CASCADE. A test holds every channel to a registry row, so `try`'s
coverage line and `engine-graph`'s components name the same thing. **One model (2026-11-22):** a
deck whose declaration says `"targets_from": "engine.json"` has its `targets[]` GENERATED from
the graph's components by `engine-graph --write` — one target per consumed event with a producer
and a deck-fed consumer, the AND-of-ORs `_target_met` already reads — with the pilot's marks kept
in a `components` block (`required`, `routes`, `overrides` with a why, `authored_targets`
verbatim after the generated ones); `validate-goldfish-targets` refuses a generated target that
differs from a fresh derivation. A deck without `targets_from` is untouched, byte for byte.

Every channel below is **OFF unless its flag is set** in the deck's
`goldfish_targets.json`, and the default figures on a deck that declares nothing are
mana, bodies, land drops, tutors, Discover and Cascade (the last two rows, always on). `model-coverage <slug>` names, per card, which channel it
feeds and whether that channel is on — **a card the model cannot read looks exactly like
a card that does not help**, and that confusion has cost this project a whole branch.

| flag | what it switches on |
|---|---|
| `model_draw` | a card's own ETB draw, a spell's draw, a recurring draw (the SUBJECT decides whose: "your <step>, draw" is yours; "your <step>, each player draws" and "each player's <step>, that player draws" are yours AND the opponents' extra draw a turn, so the taxes on their draws fire; "each opponent draws" is theirs only; "may draw", a Class level and a card that discards your hand at end step stay unread and named — the 35-card sweep of 2026-10-18), an arrival draw, the draw you buy, draw doublers. `meta.card_advantage.draw_not_modelled` names what is still unread, and is **absent** rather than empty when nothing is |
| `model_combat` | attacks, board power, the damage clock, tokens as attackers |
| `model_treasures` | Treasure creation and spending, including Treasure off opponents' draws (Smothering Tithe at `TITHE_PAY_RATE`) |
| `model_sacrifice` / `model_deaths` / `model_drain` | outlets, deaths and the damage they convert into — and since 2026-10-19 EVERY death payoff on EVERY death path: drain, damage, draw and Treasure fire in the sacrifice sweep (tokens), when a one-turn copy leaves, and on the measured death rate, honouring "nontoken" and "this ability triggers only once each turn" (Morbid Opportunist, Vraan); the plural "whenever one or more … die" is a trigger (19 corpus cards); a payload behind a price or a condition ("you may pay 2 life. If you do, draw") is NAMED in `unreadable`, never credited — Erebos, Bleak-Hearted and Crossway Troublemakers read a free draw per death for a month |
| `model_discard` | wheels, loots, the discard half of a draw you pay for, and the event payoffs on discards and draws — including "that much damage to any target" (Spider-Man, one batch per turn) and, since 2026-10-18, **damage at the start of their step** from a permanent (Fevered Visions, Sulfuric Vortex): one instance a turn against the one seat, read only when unconditional or when its only condition is a hand size, checked against the authored `OPPONENT_HAND` (4, 7 on a wheel turn) — `try` says so beside the figure |
| `model_colors` | on by default; a colourless mana model is simply wrong |
| `model_lands` (2026-12-17, Glarb) | the lands in the graveyard: a cracked fetch stays there, a land's own surveil and the commander's "{T}: Surveil N" (once a turn from the turn after it lands, before the draw) follow the lands policy (the top is kept for what can be played off it; a land goes to the graveyard when something there replays it), "you may play lands from your graveyard" (Crucible, Ramunap, Icetill, Greenwarden) plays them at the land step after the top and before the hand, a fetch first, and Life from the Loam returns up to three to hand (its dredge is not read). Graveyard exile takes them. THE LAND-EVENT PAYOFFS (`landfall_profile`), paid at the top of the main phase and after it: a token per landfall (Rampaging Baloths, Zendikar's Roil, Field of the Dead once seven land names are out, a cracked fetch counting as one new name up to three), a card (Tatyova, Aesi), life lost by the one measured opponent into the turn's "life" bucket with Ob Nixilis's own counters, mana this turn (Lotus Cobra), a mill (Icetill), +1/+1 on each Plant (Avenger, whose entry makes a 0/1 per land); a token per land put into the graveyard from the battlefield (Titania, a cracked fetch), per batch of cards leaving the graveyard (Teval), a card per batch of land cards reaching it (The Gitrog Monster); Ancient Greenwarden makes each landfall trigger twice. Under the flag a landfall maker's arrival token is struck (the token reader took each as one token on cast); without it the old reading stands. Tracker's Clues, Courser's life and Scute Swarm's copy are not read. LANDS BACK FROM THE GRAVEYARD (`land_return_profile`): an entry that returns lands (Lumra after its mill of four, Titania, Quarry Beetle) fires on arrival; a mass return cast (Splendid Reclamation) or sacrificed for (Aftermath Analyst, `{3}{G}`) fires after the main phase's casts once the graveyard holds `MASS_RETURN_MIN` (3, AUTHORED) land cards. Every returned land is a landfall, and a returned fetch cracks again (two, and back to the graveyard). An entry mill (Analyst's three) feeds the yard. World Shaper's death return is not read (nothing kills it); an attack, upkeep, saga chapter or discard return is not read. *(Always on, not a flag:)* lands off the top, and Glarb's spells of mana value 4 or greater (`top_play`); the land and landfall counts (`lands_by_turn`, `landfalls_by_turn`, `landfall_peak_by_turn`); and since 2026-12-18 (R&D Q104, Growth Spiral read as a cantrip) A LAND FROM HAND: an instant or sorcery whose own unconditional sentence puts a land card from your hand onto the battlefield or lets you play N additional lands this turn (Growth Spiral, Explore, Urban Evolution, Eureka Moment, Summer Bloom; nine in the corpus) is cast at the ramp step only when a land is already in hand, draws first, then puts the land down as a landfall (tapped ones read the same, a floor). A spell needing a target the goldfish cannot give, a mode, a kicker or an adventure half is not read; nor are the permanents that say it (Uro, Arboreal Grazer, Burgeoning). |
| the pilot's policy (`pilot_policy.json`, not a flag) | the pilot's own decisions, consulted by the turn loop and stamped as `meta.pilot_policy`. `hold_until` on a channel: `spell_token_copy` until `other_creatures >= n` (Zada, stack 011), and since 2026-10-21 `wheel` until `commanders_out >= n` or `event_payoffs >= n` (sharknado log 002: a wheel is a finisher dropped onto a commander, never early tempo); and since 2026-11-06 `partner` until `commanders_out >= n`: a held partner is also cast LAST in the main phase, from what the turn left (sharknado: "Brallin only comes in to give sharks trample at the end"). Unlike the other holds, a partner hold at zero is not the control: the late slot still moves the cast. **A hold is an AND-gate on the built-in rule**, so a threshold of zero is byte-identical to no policy — that is the control — and `commanders_out >= 1` makes the thin-hand clause unreachable. A branch inherits its deck's policy, so both arms of a comparison are flown by the same hand. `keep` (`max` per class, `needs_any` of wheel / body / ramp) is read on the hand the model kept and REPORTED as a pass rate, never used to mulligan. Absent file, absent key, every figure as it was |
| `model_commander_animate`, `model_commander_attack_tutor`, `model_commander_combat_reveal`, `model_commander_copy` | commander abilities only one corpus card has, declared per deck |
| *(always on)* Discover | an instant or sorcery with "Discover N" is cast through the normal cast path (it counts for storm, magecraft and per-cast damage) and each resolution, plus one per Zada copy, walks the library to the first nonland card with mana value N or less and **casts it free** through the resolution a paid cast of it gets — ritual, draw spell (Zada's copies included), discover, storm, pump / token copy, or a body (every registration a cast permanent makes). A hit with no free door (a rock, a reducer, an engine permanent, a wheel, an untap-only card, interaction) goes to HAND, its other option; the rest go to the bottom in a random order. A chain stops at `FREE_CAST_DEPTH_LIMIT` (8), reported in `metrics.free_cast` (2026-10-11; a floor since C1, the hand half only) |
| *(always on, 2026-11-23)* Reducers that are not about a creature | `cost_reduction` read only creature and tribal reducers; "Blue spells you cast cost {1} less" matched and was refused because Blue is not a creature type. Now read: a colour (the five Medallions, Final Fantasy's crystals, Grand Arbiter Augustin's first clause), instant and sorcery spells (Goblin Electromancer, Baral), and every spell (Helm of Awakening, the Calendars, The Immortal Sun) — generic only, floored at the pips, through `reduced_cost` wherever a spell is priced, Heliod's window included. Corpus sweep: 32 cards; in the fleet, heliod's Pearl and Sapphire Medallion and yawgmoth-swarm's Jet Medallion. |
| *(`model_combos`, the finishers, 2026-11-23)* An infinite with a sink | Beside a line that mills, damages or drains by itself and Meathook's infinite deaths: near-infinite mana with a counter-to-damage sink in hand or out (Walking Ballista: `window.x_pinger`), or infinite card draw and mana with Approach of the Second Sun in the list under `model_approach` (draw it, cast it, draw it again, cast it). Heliod b3-v1's two Smothering Tithe lines (Faerie Mastermind + Mirrormade; Gleaming Splendor + Bard) end games through these: 1.1% of b3-v1's games by T10, measured 2026-11-23. |
| *(`model_sacrifice`, 2026-11-24)* Fodder into value, and which clock wins | Edgar's thesis (the pilot: "the tokens are the fodder for the engine"). Cumulative per game under the sacrifice channel: `tokens_made_by_turn` (every creature token through the one battlefield door), `tokens_converted_by_turn` (a token that died while a death payoff was out to pay on it — the sweep, an edict, the measured death rate) and `sac_mana_by_turn` (what a free outlet adds per creature it eats, read by `sac_mana_profile`: Ashnod's Altar 2, Phyrexian Altar 1; corpus sweep 3, Everythingamajig the third; it arrives after combat and is NOT spent, a floor); reported as `fodder`. `combat_only_by_turn` keeps the attack apart from the arrival, death and ping damage that rides in `damage_by_turn` (the sweep's drains among it), so `clock.mean_noncombat_life_by_turn` is every point lost to anything but the attack and `clock.kill_source_by_turn_10` credits a life kill to combat when the attacks dealt at least as much by the kill turn, else non-combat; combo, approach, trisk and poison keep their own clocks. `clock.combo_assembled_by_turn` is the turn a Spellbook line first had every piece out (`model_combos`), finisher or not. Four net-change rows, present only on a deck declaring `model_sacrifice`: `tokens converted by T8`, `life lost outside combat @T10`, `killed outside combat by T10`, `a combo line whole by T8`. NOT read, and what it means: a death payoff stays registered after its body dies (the model has no removal of payoffs), so drains are a ceiling on that axis; the measured death rate kills the lowest-power body (a 0/1 Blood Artist before a token), which moves the board and the nontoken death draws, not the drain. THE SECOND PASS (2026-11-24, items 4-5): under `model_deaths` an OPPONENT'S creature dying now pays every death payoff whose subject is any creature (`death_any_controller`: Blood Artist, Falkenrath Noble — "another creature dies"; not "you control", not a typed subject like "another Zombie", not "that creature's controller" (Fecundity); corpus sweep 26), at the measured opponent rate, through Teysa's doubling; a Kalitas replacement (`opp_death_token`, corpus 1) exiles it instead — no death trigger sees it — and makes our token, every opponent death read as nontoken (the rate does not split them, a ceiling). Edgar's eminence tokens carry their creature type (`cast_token.token_type`), so Malakir Bloodwitch's count, typed lords and the two typed attack triggers see them: `attack_drain_typed` (Sanctum Seeker: each attacking Vampire drains 1 and gains 1, life loss not combat damage, each gain its own event; corpus 2) and `attack_counters_typed` (Edgar Markov: a +1/+1 counter on each Vampire when he attacks, before the damage; a commander's only when it attacks, a card in the 99 whenever anything attacks; a qualifier after "you control" is not read; corpus 17). Life gained is recorded per turn under `model_drain` (`clock.mean_life_gained_by_turn`), and two more rows read on a fodder deck: `life gained by T8` and `cards in hand @T8`. Still not read: Anje, Maid of Dishonor's {2}-and-a-sacrifice drain and her Blood tokens; Twilight Prophet. THE THIRD PASS (2026-11-24, item 6, the draw it could not read): Black Market Connections (`first_main_modes`, corpus 1) fires every mode at each first main phase from the turn after it lands — a Treasure, a card, a 3/2 Shapeshifter token — a stated policy, its six life a turn not tracked; its cast no longer mints the token. Champion of Dusk (`etb_draw_per_type_self`, corpus 2 with Be'lakor) draws one per creature of the type, itself and tokens included, and every per-type ETB draw counts tokens now. Every token a card makes carries its creature type from the maker's text (`combat.token_type`; 1,938 of 1,958 corpus token makers). Skullclamp's draw (`own_death.clamp`) and Black Market Connections' leave `draw_not_modelled`. A CORRECTION: a card whose text names a CHANGELING TOKEN read as every creature type itself (12 non-creature cards in the corpus, Black Market Connections among them), so Edgar's eminence made a Vampire for casting it; a card is every type only when it is a creature or kindred card. Lethal Scheme is NOT read and stays so: it is removal (the goldfish has no creature to destroy) and its connive is a loot, net zero cards. THE FOURTH PASS (2026-11-24, item 7 and the pilot's "Crossway Troublemakers giving all vampires deathtouch and ways to convert fodder vampires to consolidate into other creatures"): THE OUTLET ANCHOR — the free-outlet pattern wanted a space after a line break, so an outlet on its own line was no outlet (Vish Kal, Yahenni, Carrion Feeder, Woe Strider, Immersturm Predator, Falkenrath Aristocrat in the fleet's lists); a bare line break now opens it. CONSOLIDATION (`sac_consolidate`, corpus 1: Vish Kal): with it on the battlefield the sweep runs whether or not a death payoff is out, and the eaten tokens' power goes onto it as +1/+1 counters, each through the counter replacements (`fodder.mean_consolidated_by_turn`); the costed consolidators (Kalitas, Edgar, Ancient Bloodlord) are not read. A PLURAL TYPE GRANT (`_LIFELINK_GRANT_PLURAL_RE`: "Attacking Vampires you control have deathtouch and lifelink", Crossway Troublemakers; fleet and corpus 6) gives the type lifelink and the card none of its own; deathtouch is not read (no blockers). Edgar's declaration re-declared around the thesis the same day: fodder, the converter, value, consolidate, the drain doubler on every drain source, the loop, and mana, removal and protection as drawn. THE FIFTH PASS (2026-11-24, the pilot: "update the goldfish to support some of these experiments"): COSTED SACRIFICES (`costed_sac`, corpus 19: Anje, Maid of Dishonor's {2}-and-a-sacrifice drain, Skullport Merchant, Dockside Chef, Bontu; a conditional payoff (Lyzolda), a loot (Drowned Rusalka), a tap outlet and a typed sacrifice are not read) — a STATED POLICY after the swing and before the free sweep: the lands' and rocks' leftover mana, never a Treasure, drains before draws, a Blood token before a body, each creature token through the one death door. ANJE'S BLOOD (`blood_arrival`, corpus 1): one a turn when a Vampire enters. MENTOR OF THE MEEK (`paid_arrival_draw`, corpus 1): {1} per small creature that entered this turn, from what is still left. A SPELL THAT COSTS A BODY (`sac_cost_spell`, corpus 13: Village Rites, Deadly Dispute, Altar's Reap): cast only with a creature token to pay, a summoning-sick one first. ELENDA (`grows_on_death`, `self_death_tokens`; corpus 14 and 98): a +1/+1 counter on every death, ours and the opponents', and X Vampire tokens at her power when she dies (their lifelink not read); Carrier Thrall's Scion likewise. CONVOKE (`convoke`): every creature pays {1} of Lethal Scheme or Clever Concealment in the interaction-affordable check. Still not read: the pay-2-life draws (Crossway Troublemakers, Erebos), which want a life total of ours the model does not keep. |
| *(`model_discard`, 2026-11-25)* The wheel deck's own cards | Sharknado (the pilot: assess whether the goldfish measures a deck "built around wheels"). LIBRARY OF LENG (`discard_to_top`, corpus 1): a redirected discard is still a discard, so every per-discard payoff is paid; under a wheel each nonland, non-flashback card goes on top and the wheel's draw takes it back first, while lands and a flashback card go to the graveyard — a STATED POLICY (putting the whole hand back, spare lands included, measured fewer bodies than no Leng at all). A loot still discards to the graveyard. INTI, SENESCHAL OF THE SUN: `attack_discard_counter` (corpus 1) — on every swing with two or more lands in hand a spare land is discarded for a +1/+1 counter on the biggest attacker (its trample moot, no blockers); `per_discard_impulse` (corpus 1) — once per discard batch the top card is exiled and playable until the end step after next, NOT a draw (no doubler, no per-draw payoff), set aside from every discard, and gone if unplayed. A wheel's hold (a good hand waits) is unchanged under Leng: lifting it measured no difference, so it was not shipped. The same day the coverage report stopped misreporting five of the deck's cards (the equipment-hit keys, no-maximum-hand-size, a flashback wheel, a wheel whose sacrifice is its own cost — the fifth drift of that mirror). THE WHEELS' COST (item 4, the same day): `opponent_cards_given_by_turn` is every card each opponent drew off our effects beyond their own draw step, cumulative — a symmetric wheel's seven (a one-sided wheel hands nobody anything), an each-player draw, a draw activated for every player — and the net-change row `cards handed to each opponent by T8` (lower is better; a deck without `model_discard` has no such row). A cost, never a verdict: what the table does with the cards is not modelled. THE DISCOUNT AND WILL (the same day, the pilot's item 1-2): a CARD-TYPE cost reduction is read -- "Noncreature spells you cast cost {1} less" (Valeria Richards, Longshot, Rebel Bowman; corpus 7) and the Artifact and Enchantment forms (corpus 11) -- generic only, floored at the pips, as every reduction is; Valeria's "whenever you cast your first noncreature spell each turn, draw a card" fires once a turn on that cast (`FIRST_NONCREATURE_GATE`). The wheel reader takes "each player may discard their hand and draw" (Will of the Jeskai, Snort, Raphael's Technique, Arc of Fortune; a die roll, an energy-sized draw and a vote are excluded), and Will's other mode -- with a commander out, every instant and sorcery in the graveyard gains flashback until end of turn -- casts a graveyard wheel or draw spell again at its own cost (`yard_spell_cards`, `granted_flashback`). KRANG (the same day): "if a player drawing a card causes a triggered ability of a permanent you control to trigger, that ability triggers an additional time" (`draw_trigger_doubler`, corpus 1) -- every draw-caused trigger of ours fires twice from the turn AFTER Krang lands (a floor): Shabraz's counter and life, a per-draw damage, Smothering Tithe (each trigger its own pay-or-not), Consecrated Sphinx, the second-draw triggers. Krang's own counter is not read. CARDS SEEN: `cards_seen_by_turn`, every distinct card that reached the hand, and the row `cards seen by T5` with the wheels (a floor: what opponents' effects hand us beyond the modelled rates is not counted). Still not read: Shabraz's {W/U} flying for a Human (moot without blockers). |
| *(`model_approach`, declared, 2026-11-23)* Approach of the Second Sun | The card's own text ("you win the game ... seventh from the top"; the corpus holds one). Cast the moment the mana pays for it, before any body; the first cast goes seventh from the top (its 7 life is not tracked), the second cast from hand wins (`kill_by: approach`); a tutor that can reach it takes it first whenever it is not in hand. Reported as `approach.first_cast_by_turn`, `approach.win_by_turn`, `median_win_turn` and `kill_by_approach_rate`. Unopposed: no counterspell, no discard, no can't-win piece. Mystic Sanctuary's rebuy is not read. With Heliod's window below it is cast at flash, near free. |
| *(`model_commander_flash_discount`, declared, 2026-11-23)* Heliod, the Warped Eclipse | Checked against the commander's faces (a {N}{U/P} transform, flash, {1} off per card the opponents drew this turn). THE FLIP: at sorcery speed the moment Heliod is out and {3}{U} (else {3} and 2 life, not tracked) is there. THE HOLD, the pilot's call: once flipped, while Approach is in hand or the window can reach it, the main phase casts nothing that costs mana. THE WINDOW, the last opponent's end step: the mana is what the turn left untapped plus what was held. The opponents' draws are counted PER SEAT: the active opponent starts at their own draws (the draw step, `window.static_extra` — Howling Mine, Dictate of Kruphix, Font of Mythos — and Forced Fruition at the authored FRUITION_OPPONENT_SPELLS_PER_TURN = 1, his choice), the other seats at none; the discount is the sum. Opponents are made to draw, the most discount per mana first: each-player draws to every seat (Vision Skeins; Prosperity and Fascination, X sized to need; Folio of Fancies' {X}{X}; and, 2026-12-14, the table draws whose two halves differ: Wheel and Deal's seven to each opponent and one to us, Cut a Deal's one to each opponent and one per seat to us — `window.spell_self_draw`, `spell_self_per_opp`; corpus sweep: one card each, and the main-phase draw channel leaves both to the window, as it does Vision Skeins), then Mathemagics (2^X to one seat), then target-player draws (Archmage's Charm, Stroke of Genius, Blue Sun's Zenith) — each only if Approach is still affordable after it. Every card they draw is taxed by Smothering Tithe at TITHE_PAY_RATE and a seat reaching its second card pays Gleaming Splendor (`model_treasures`, switched on for Heliod the same day): the Treasure is window mana at once. Finding Approach: Dig Through Time after a first cast (the top seven); Sensei's Top within three, Scroll Rack as deep as the hand; a tutor (to hand, then top, then third from the top), Top or Rack grabbing it at once; with no tutor, a target-player X draw aimed at us digs for it. Then it is cast near free, and after a first cast found again and cast — the win. The window's permanents (Howling Mine, Forced Fruition, Folio, Scroll Rack) are cast in the main phase when the mana pays. THE DISCOUNT ON THEIR STEP, measured per turn after the flip (absent before): `heliod_window.mean_base_discount_by_turn` (their own draws), `median_reachable_discount_by_turn` (base plus what our cards could force with the window's mana, a dry run, Mathemagics capped at an opponent's library), `reachable_discount_at_least_6_by_turn` (Approach costs only its {W}) and `mean_reached_discount_by_turn` (what the window did). NOT read: colour requirements in the window, Mikokoro and Loran's activated draws, The Second Doctor and Scrawling Crawler (our own turn), the discount on our own turn's spells, the general draw channel's reading of Vision Skeins and Howling Mine on our own turn (a corpus-swept fix is owed). Rhystic Study and Mystic Remora are read on the event channel (`model_discard`, switched on for Heliod 2026-11-23: OPPONENT_CASTS_PER_TURN, measured from Forge pod logs, taxed at TITHE_PAY_RATE) — the largest single gain: without it b3-v1 reads 30.8% by T10. Measured 2026-11-23, 10,000 games: b3-v1 flips by T5 in 68%; Approach wins by T8 19.1% and by T10 46.0% (8.7% without the window), median T9; any kill by T10 52.4%; the discount on their step is base 2.4 at T8, reachable 6 or more in 43% of windows by T8 and 51% by T10. | THE GROUP-HUG ENGINE (2026-11-23, the pilot: "it overlaps with a group hug/discount flash engine too, that can force big draws that convert into big spells"): every card the window makes the table draw also pays the "whenever an opponent draws" payoffs in play (Consecrated Sphinx's two, Faerie Mastermind on a seat's second card, Scrawling Crawler's life loss on the tracked seat), and our own draws there pay the per-draw damage (Psychosis Crawler). After the Approach line, or in its place, a stated policy: with a payoff that makes the table's draws ours, each-player draws with half the window's mana; then the hand at flash with the discount — an X draw aimed at us with what is left (Mathemagics, Stroke of Genius, Blue Sun's Zenith), then the creatures, biggest first (noncreature permanents wait for the main phase, a floor). Reported, cumulative per game after the flip: `heliod_window.engine_spells_by_turn`, `engine_mv_by_turn` (mana value cast, X included), `engine_saved_by_turn` (mana the discount saved), `engine_drawn_by_turn` (cards we drew on their turns), `engine_damage_by_turn`, and `engine_max_x`. Measured 2026-11-23 by T10: b3-v1 casts 3.4 spells worth 16.6 mana value in its windows, the discount saves 9.3 mana and it draws 5.2 cards on their turns; the sleeved v1.4.0 casts 3.3 worth 14.7, saves 6.9 and draws 3.8. FORCED FRUITION'S SEVENS pay too (2026-11-23): the active opponent's grow the discount and pay every payoff, Scrawling Crawler's life loss on the tracked seat included; the other seats' came on their own turns that cycle and pay Tithe, Splendor and the draw payoffs without adding to the discount. THE CRAWLER KILL FIRST: with a per-draw damage payoff out (Psychosis Crawler), an X draw aimed at us that would take the tracked seat to 0 is cast before the Approach line. WHICH LIFE KILL WAS WHICH: `heliod_window.life_kill_source_by_turn_10` credits each life kill to the source that dealt the most by its kill turn — combat, drain (event payoffs on our turn) or the window. Measured 2026-11-23 by T10: b3-v1 kills 60.7% (Approach 45.4%, combat 10.6%, window 3.2%, drain 0.3%, the Tithe infinites 1.2%); the sleeved v1.4.0 kills 50.9% (Approach 30.1%, combat 19.1%, window 1.5%, drain 0.2%). THREE MORE WAYS TO SPEND A DISCOUNT (2026-11-23, study 006): BOUNCING OUR OWN APPROACH — `window.self_bounce` (Remand's "put it into its owner's hand instead", Venser's "return target spell or permanent to its owner's hand"; corpus sweep 7): after a first cast, when the mana covers the bounce and a second cast, the bounce puts Approach back in hand — the cast counted — and it is cast again, the win; in the window and in the main phase. WALKING BALLISTA AS THE SINK — `window.x_pinger` with `x_count` ({X}{X} is two a counter): every mana left in the window, discounted, into X, each counter a point of damage to the tracked seat. TRISKAIDEKAPHILE — `window.trisk`: with it out, the window draws to exactly thirteen (a target-player X draw sized to the gap, else its {3}{U}), and the game is won at our upkeep before the draw (`kill_by: trisk`). Measured on b3-v1 as staged (Venser's bounce now read): Approach wins by T8 21.1% (19.2% before), any kill by T10 61.3%. NOT read: Scour for Scrap's modal artifact search.
| *(always on)* Cascade | the card's OWN keyword, counted (Maelstrom Wanderer 2, Apex Devastator 4): on every CAST — paid, free, or a cascade hit's own — walk to the first nonland card with mana value STRICTLY LESS, cast it free through the same dispatcher, and put every card not cast on the bottom in a random order. Copies do not cascade (a copy is never cast). A cascade card no other loop selects is cast late in the main phase for its cascade (2026-10-11) |

| *(always on, 2026-11-04)* The pilot's library | Borrowed Knowledge is a one-sided wheel at the bigger of its two counts. A symmetric X draw (Prosperity, Fascination, Skyscribing) waits for a payoff on the table's draws and then gives the table X. Monument to Endurance pays each mode once a turn, card then Treasure then life loss. Narset's end step fires when the turn cast at least as many spells as the hand holds; its discards and draws pay at the next main phase, a floor for pings. Even the Score's discount, Occult Epiphany's Spirits and Rielle off Narset's discard are not read. |
| *(always on, 2026-11-04)* What a doubler reaches | `permanent_damage_scale`, read off the sentence's subject. Double strike grants and doubled power reach combat only, and a second strike does not stack; "a creature you control" reaches combat and a creature's noncombat damage; "a source" reaches all damage (triple too: Fiery Emancipation); "noncombat" reaches noncombat. **Life loss is not damage**: nothing multiplies it and Torbran does not add to it. |
| *(2026-11-11, Edgar threat-v1)* Death and drain multipliers | **Teysa Karlov / Drivnod** (`death_trigger_doubler`): every death trigger of ours fires once more per copy, on every death path (the sacrifice sweep, `_deaths_after_combat`, the clamp's draw, opponent-death gains); a "triggers only once each turn" payoff is NOT multiplied (a floor). Teysa's "creature tokens you control have … lifelink" is a token grant (`LIFELINK_TO_TOKENS`), not her own lifelink. **Bloodletter of Aclazotz** (`life_loss_doubler`): an opponent's life loss on our turn doubles per copy — the swing, the pings and the drain, since damage causes life loss; lifelink still gains the damage dealt; the measured death rate's drain is counted as ours (a ceiling). **Malakir Bloodwitch**: an entry drain-and-gain scaled by the Vampires you control, tokens included (`creature_types`, which also corrects every other type-scaled entry drain). **Skullclamp** clamps under `model_sacrifice`, not under Meren's declaration alone. Each is a one- or two-card corpus sweep, locked by a test. |
| *(`model_draw` + `model_discard`, 2026-11-04)* Cast, equip and activation engines | `engine_profile`. On a noncreature cast: Shark Typhoon's X/X, Jeskai Ascendancy's pump and loot, Artist's Talent's rummage, Shu Yun's bought strike (one attacker, `{R/W}{R/W}` from what is left). Cycling, with a stated policy (`_cycle_what_is_left`). Flashback for a wheel or a loot. Lightning Greaves' haste, one fresh creature a turn. Teferi's +1 on every seat's turn. Mirrormade as the best artifact or enchantment on the board. Knowledge Is Power on the turn's draws. Zirda's {2} off an activation. |
| *(`model_combat`, 2026-11-06)* A combat draw is a draw | A hit's draw (Leitmotif Composer, Willie Lumpkin "to an opponent", Sword of Fire and Ice, Mask of Memory's loot) goes through `draw_n`. A doubler reaches it, and every per-draw payoff is paid for it at the next settlement (`carried_draws`), before the next swing. Until then these cards went straight to the hand and paid nobody: Shabraz never grew off a hit. An Equipment's trigger waits until its equip has been paid once, cheapest first, before the first swing. A bodiless combat trigger is now cast and registered. "X and at least N other creatures attack" (Sokka, battalion) needs that many attackers. |
| *(`model_combat`, 2026-11-06)* The kit on the commander | An Equipment's printed "+N/+N" (power only; a bonus that lowers toughness, Skullclamp's, is not read) and its double strike go on the first commander out, Shabraz before Brallin: the pilot's plan on a voltron deck. They reach every swing, his commander damage and, for double strike, his counters. An Equipment with stats is cast for them and waits for a commander. Its equip is paid once, cheapest first, at the START of the main phase (the pilot's order: the commander is equipped before the turn's spells take the mana) and again before combat. "Reconfigure" is an equip (Lizard Blades), and an Equipment creature is offered to the equip step from the body door. A double strike behind "as long as" is a condition and is not read (Gavel of the Righteous, Brass Knuckles). Embercleave attaches itself free when it enters, but is charged its full cost: the per-attacker discount is not read, a floor. A triggered Equipment fires only when its carrier attacks. Trample, protection and hexproof read as nothing: nothing blocks and nothing removes. |
| *(`model_commander_recursion`, declared, 2026-11-06)* Meren of Clan Nel Toth | Checked against the commander's text. An experience counter for every other creature of yours that dies, paid in the one death helper (2026-11-07; before that only the token sweep and her own sacrifice counted, and 45% of games reached turn ten with none). The deaths the deck's own cards cause are read from their text (`own_death_profile`): a creature that sacrifices itself as a cost (Sakura-Tribe Elder, Spore Frog, Cankerbloom, Haywire Mite; any mana in front is paid, the effect is not read) goes every turn she is out if it is fodder; an enter-the-battlefield edict (Plaguecrafter) kills a spare body of ours, mandatory; a clamp (Skullclamp) kills a spare X/1 for its equip cost and draws; a costed outlet (Birthing Pod, Fiend Artisan) enables her one-a-turn sacrifice like a free one, its tutor unread; the body a sacrifice-tutor costs dies like any other. Mana creatures are never picked, because their mana would stay counted. The SUPPLY of bodies is read too (`recurring_body_profile`, 2026-11-07, under her declaration only): upkeep token makers make their token every turn (Bitterblossom), and an EACH-upkeep maker that wants none in play (Ophiomancer) also makes one at each of the three opponents' upkeeps, sacrificed on the spot with a free outlet and Meren out; end-step makers (Jadar) make theirs for the next turn; a creature that returns itself from the graveyard comes back for its cost (Reassembling Skeleton, Teacher's Pest, up to three trips a turn) or on the turn a land entered (Bloodghast). With Meren out and a free outlet every token is sacrificed after combat, each one a counter. The REANIMATOR HALF (`graveyard_profile`, 2026-11-07, under her declaration): Entomb, Buried Alive and Vile Entomber's ETB put the biggest creature cards into the graveyard (they had read as tutors to HAND); a reanimation spell (Animate Dead, Reanimate, Dread Return, Necromancy, Persist; its nonlegendary or mana-value limit kept) returns the biggest creature card it may when that is two mana more than the spell; Footsteps of the Goryo's body dies at the end step; Sheoldred, Whispering One returns one each upkeep. Every big body's first arrival (mana value 5+) is recorded with its turn and route (cast, meren, reanimate, tutor), and the diagnostic's `recursion` block reads three paired net-change rows from it: `a 6+ drop out by T6`, `turns saved on big bodies` (arrival against the first turn that game's mana could cast it) and `experience @T7`. Survival of the Fittest and Fauna Shaman (the corpus's only two discard-a-creature tutors) discard the biggest creature card in hand into the graveyard and fetch the biggest left, Survival up to three times a turn, the Shaman once; Unmarked Grave loads no legendary card; Jarad's Orders and Final Parting put the other card in hand (a reanimation spell if one is left, else the biggest creature); Oriq Loremage loads one every turn after it arrives. Hogaak, Arisen Necropolis ("you can't spend mana") is never hard-cast: after combat it is cast by convoke (creatures that arrived this turn, a floor) and delve (spells first, then the smallest creature cards), needing two convokers for its hybrid pips, from hand or (its "you may cast this card from your graveyard") from the graveyard; Mazirek, Kraul Death Priest puts a +1/+1 counter on each of our creatures per sacrifice this turn, through the counter replacements, after combat. THE SELF-FEEDING BODIES (2026-11-23, study 010: "bodies with built in sac outlets solve for the early engine assembly problem"), read by `own_death_profile` and applied under her declaration only: a creature that dies as it enters ("sacrifice it unless" left unpaid, Phyrexian Dreadnought; a printed 0/0 that enters with X +1/+1 counters and costs only X, Hangarback Walker and Walking Ballista, cast at X=0) is held until Meren is out, dies after combat with no outlet, and dies again in her end step when she returns it; an exploiter sacrifices the smallest spare body or itself, and its payoff's card draw is read (Fell Stinger, Vulturous Aven), a tutor payoff (Sidisi) is not; the tokens a card makes that sacrifice themselves (Eldrazi Spawn and Scion, or a token granted "Sacrifice this token") are their own outlet and die with Meren out and no altar, their {C} not counted; "When this creature enters, sacrifice a creature" (Accursed Centaur) is an edict on our own board. Corpus sweep: 45 dies-on-entry, 23 exploit (3 with a read draw), 59 self-sacrificing token makers, 5 new edicts, none lost. MOBILIZE and DECAYED (tokens and bodies sacrificed after attacking, Avenger of the Fallen, Rot-Curse Rakshasa) are not read. Every Meren return to the battlefield is recorded as `meren_returns` (mana value, turn), read by `a 5+ drop via Meren by T6`. A run records `big_arrival_names` beside `big_arrivals`. Victimize (the corpus's only two-for-a-sacrifice) returns the two biggest creature cards it may for a spare body of ours. The corpus's three X team pumps are read under her declaration and, since 2026-12-17, under `model_combat` on any deck: Craterhoof Behemoth on entering (+X/+X, X the creatures we control, for the turn), Overwhelming Stampede as a sorcery (X the greatest power, paid ONCE: it had been read twice under her declaration, as a greatest-power team pump and as an X team pump), and Pathbreaker Ibex when it attacks (X the greatest power, and trample). Living Death and Reanimate's life loss are not read. At each end step the highest mana value creature card in the graveyard comes back: to the battlefield through the free-entry door if it is within her experience, its ETB and payoffs firing, otherwise to hand. A discarded creature card lands in that graveyard too. The pilot half is a STATED policy, `sacrifice`: `one_fodder_per_turn` (the smallest fodder body after combat, with a free outlet and Meren out) or `all_fodder_with_payoff` (every fodder body while a death payoff is out). Fodder is a creature that is not a payoff, engine or outlet, because a sacrificed engine's registrations would outlive it in a model with no removal. Self-recursion (Reassembling Skeleton's {1}{B}) and Buried Alive are not read. THE EXPERIENCE ECONOMY (`experience_profile`, 2026-11-08, under her declaration): experience counters are the PLAYER'S, so every source raises her ceiling. Each experience event passes through the player's counter replacements, adding before multiplying (Winding Constrictor's "that many plus one" per event, Vorinclex's doubling); Toph, Earthbending Master pays one per landfall, whether or not Meren is out; a fetchland is two landfall events (itself, then what it finds); since 2026-12-16 a land a ramp spell, a self-sacrificing creature (Sakura-Tribe Elder) or an earthbent land returning puts onto the battlefield is a landfall too (`EFFECT_LANDFALL`); a landfall proliferate (Evolution Sage) and an enters-the-battlefield proliferate (Glistening Sphere) add one to experience if there is any. An ACTIVATED proliferate whose cost the loop can pay (mana, tap, a discard; Yawgmoth's {B}{B}-and-discard up to three times a turn, Karn's Bastion once, its own mana forgone) fires after combat and before her end step, a discard paying with a land beyond the first in hand once five are in play, else the highest mana value creature card in hand, which lands in the graveyard for her; life costs are not tracked, and a cast proliferate (Drown in Ichor) or one costing a sacrifice is read and not applied. EARTHBEND on the attack (Toph): after attackers are declared, one land becomes a haste creature with X +1/+1 counters (X her experience, through the creature counter replacements), growing on every later attack and swinging from the next turn; the land's lost mana is not modelled. THE EARTHBEND LOOP (2026-12-16, R&D Q064, the pilot: "sacrificing it after it's a creature, it re-enters and triggers another landfall"): an earthbent land that dies returns tapped, so a sacrifice is a death (Meren's counter) and a landfall (Toph's). A stated policy with bounds, `EARTHBEND_SAC`: `never` (the floor), `outlet` (the default: sacrificed after combat the turn it is earthbent, whenever a free sacrifice outlet is in play), `always` (the ceiling). Its counters go with it. Dying in combat is not modelled. Reported as `commander_recursion.earthbend_loops` (mean, games, policy). Meren V-current, 3,000 games, seed 3, experience by T10: never 23.10, outlet 24.23, always 24.72; the loop fires in 554 and 692 games of 3,000, because Toph must be out and attacking. LAND-RAMP SPELLS THAT SACRIFICE A LAND FIRST (Harrow, Entish Restoration, Cycle of Renewal, Roiling Regrowth) are read since 2026-12-16; the land sacrificed is the narrowest-coloured source in play (a stated policy); a land for a land (Crop Rotation, Renewal) is not ramp. A SELF-SACRIFICE THAT FETCHES A BASIC (`self_sac_lands`: Sakura-Tribe Elder, Burnished Hart and five more in the corpus) puts its land onto the battlefield; Elder still goes only once Meren is out, a floor. Springbloom Druid and Myriad Landscape are not read. The economy's cards (Toph, Constrictor, Sage, Yawgmoth) are never fodder; Cankerbloom, whose proliferate is its sacrifice, still is. SURVIVAL'S PITCH (2026-11-09) is a creature card above next turn's mana, never a body the deck could cast; it fetches a missing combo piece first, then a free sacrifice outlet when none is out or in hand, else the biggest creature left. ASSEMBLED INFINITES (`model_combos`, opt-in, 2026-11-09): Spellbook's infinite lines fully in the list (`deck_combos.included_combos`) end the game at the end of a turn when every piece is on the battlefield (creatures off the battlefield, other permanents off what entered) AND the line can finish: it mills, damages or drains by itself, it makes infinite deaths with a death-drain payoff out (The Meathook Massacre), or it makes infinite mana with an X team pump in hand (Craterhoof). Tutors and Survival fetch the one missing piece of a line, or its finisher once it is whole. `kill_by_combo_rate` and `combo_wins` (by line id) report it; unopposed, like every kill here. On Meren V17 the lines finish 1.3% of games (2,000, seed 7): they hang on Hogaak's convoke-and-delve cast and on Meathook. A Class's level text is refused. `resource-scan` and `try`'s blind gate read the same profile (`model_coverage._experience_read`). |
| *(`model_combat`, 2026-12-07)* Warp, and a draw of "that many" on any hit | Starwinder, sharknado study 059. "Whenever a creature you control deals combat damage to a player, you may draw that many cards" (`team_combat_draw`, corpus 1) draws the turn's combat damage after the combat multipliers (Fiery Emancipation triples the draw), paid at the damage settlement, carried like every combat draw, and never below `LIFE_CHAIN_LIBRARY_FLOOR` (the "may", a stated policy). WARP (`engine_profile` `warp`, corpus 36 cards, none in the fleet): CR 702.185a, a cast from HAND only; the permanent is exiled at the end step, which is not a death (no trigger, no graveyard), and may be cast from exile on a later turn for its MANA COST. A STATED POLICY: a card is warped only when its full cost is out of reach, its value lands that turn (`team_combat_draw`) and a creature can swing; cheapest-first, so cheaper bodies are paid first. HELIOD'S WINDOW (`WINDOW_WARP`, 2026-12-16, heliod study 013): under the Warped Eclipse the window warps such a card for its warp cost less the discount when its mana cost is out of reach, and recasts one from exile for its mana cost less the discount (CR 601.2f, 118.9d); warped at an opponent's end step it is exiled at our next end step, after it has swung (CR 513.2). The report reads `team_combat_draw` as read under `model_combat` (`draw_is_unread`). Floors: the other 35 warp cards are read and never warped (an entry trigger for one turn); no cost reduction reaches a warp cost on our own turn; the 14 "this creature" / "equipped creature" draws of "that many" (Glint-Eye Nephilim, Robe of the Archmagi) still read no draw; an engine a warped card registered on arrival stays registered after it leaves. `tests/test_pilot_goldfish_warp.py`. |
| *(always on, 2026-12-08)* A permanent's discover | gishath study 021. Corpus sweep: 27 permanents say "discover"; four shapes are read (`engine_profile`). ENTRY, "When this <type> enters, [if you cast it,] discover N" (`etb_discover`: Trumpeting Carnosaur 5, Geological Appraiser 3 cast-only, Etali's Favor 3), fired from the cast door and from the put-onto door, so Gishath's reveal fires it. PANTLAZA (`dino_enter_discover`, the one card): a Dinosaur's entry, its own included, discovers X = its toughness, once a turn. CURATOR OF SUN'S CREATION (`discover_again`, the one card): every discover discovers again for the same value, once a turn. THE HIDDEN CAVES (`cave_discover`, all five): sacrificed after combat on mana the main phase did not spend while the deck keeps `CAVE_SAC_MIN_MANA` (5, AUTHORED; `ROCK_SAC_MIN_MANA`'s rule cracked it 3 times in 800 games). Floors: a Cave is never cracked in the first main phase over a worse cast; a Dinosaur token's entry is not Pantlaza's; Etali's Favor reaches the free door only when the aura is cast. DARK, named: a death's discover (Dinosaur Egg, Primordial Gnawer, Digsite Conservator: no removal, no wipe), a hit's (Scalesoul Gnome, Aloy), a yard or counter activation (Ellie and Alan, Buried Treasure, Long-Range Sensor, Swashbuckler's Whip), Franklin Richards, Quintorius Kand. **Read since 2026-12-15** (the pilot: "fix the blind spots on Caparocti and Monstrous Vortex"): MONSTROUS VORTEX (`cast_power_discover`), a discover X = mana value on every creature CAST with printed power 5 or more, paid, free or the commander from the command zone, never a creature put onto the battlefield; cast through `_engine_permanent`. CAPAROCTI SUNBORN (`attack_discover`), discover 3 when it is one of the phase's attackers and two untapped creatures that are not attacking can pay the tap. Our artifacts are not counted as payers, so it is a floor. DESCENDANTS' PATH (`upkeep_reveal_cast`, the one card): each upkeep after it arrived, the top card is revealed; a creature sharing a creature type with one of ours is cast free, anything else goes to the bottom. It is settled at the top of the main phase, and `_engine_permanent` casts it after the bodies, so it often arrives later than a pilot would play it: a floor. ETALI'S FAVOR: its entry discover was read and the aura was never cast; `_engine_permanent` now casts it, as any noncreature with an entry discover. The four cards of Gishath's speed-discover-v1, read before it was measured (2026-12-15). TRIBUTE TO THE WORLD TREE drew off every creature that entered and once when it entered itself: its power condition comes after the draw ("draw a card if its power is 3 or greater"), where the arrival reader did not look, and its sentence also matched the entry-draw reader. Now it draws for power 3 or more (`_ARRIVAL_POST_POWER_RE`) and puts two +1/+1 counters on the rest (`arrival_else_counters`). KOGLA AND YIDARO and RAVENOUS SAILBACK give themselves haste in an entry mode (`_ENTRY_MODE_HASTE_RE`); the goldfish has nothing to fight or destroy, so that mode is chosen. QUARTZWOOD CRASHER makes an X/X per combat phase, X the damage its tramplers dealt, or the whole swing when something gives the team trample (`team_trample`: Garruk's Uprising and five others). DELIGHTED HALFLING and PLAZA OF HEROES pay a legendary spell's pips with any colour (`legendary_wild`, read with the creature-only lands in `_creature_wilds`); the Halfling's wild counts from the turn it is cast, a little generous. Each shape is the only one of its kind in the corpus, apart from the trample grants. `model-coverage` called Crasher visible while its trigger was unread, a gap in the coverage reader. `tests/test_discover_vortex_caparocti.py`. DAMAGE IS CAPPED AT LETHAL (2026-12-15, the pilot's call): each turn's `damage_by_turn` and `total_damage_by_turn` count at most `GOLDFISH_OPPONENT_LIFE` (40), because Crasher with Garruk's Uprising read 1,140 damage on turn 10 with nothing to block it. The kill is untouched. The cap is the report's, not the turn loop's: `DAMAGE_CAP_AT_LETHAL` (on) applies it, and a model test that proves a card adds damage turns it off with the `uncapped_damage` fixture, since both of its arms otherwise sit at 40 by turn ten (2026-12-16). Each is the one corpus card of its shape. `tests/test_discover_vortex_caparocti.py`. `tests/test_pilot_goldfish_permanent_discover.py`. |
| *(always on, 2026-12-16)* Roaming Throne: a typed trigger doubler | R&D Q056 (gishath). "If a triggered ability of another creature you control of the chosen type triggers, it triggers an additional time" (`engine_profile` `type_trigger_doubler`; not Panharmonicon's wording, which `etb_trigger_doubler` reads). The chosen type is the deck's (`chosen_type_for`). Each Throne out adds one firing to every trigger a creature of that type owns: the commander's declared combat reveal (Gishath reveals again from the new top), a permanent's entry discover (Trumpeting Carnosaur), an entry payoff, and an arrival draw. Floors: a once-a-turn trigger (Pantlaza, a once-a-turn arrival draw, Curator) still resolves once, so its second firing does nothing; attack and death triggers of the type are not doubled; the Throne is the chosen type but is "another", so it never doubles itself. Gishath, 3,000 games, seed 3: Dinosaurs put onto the battlefield by the reveal 5.54 → 6.35 a game, reveals 3.32 → 3.95. `tests/test_pilot_goldfish_warp.py`. |
| *(`commander_recursion`, 2026-12-09)* Prepared: a Raise Dead copy | meren study 039. Corpus sweep: 75 cards say "prepared"; ONE is read (`engine_profile` `prepared_regrow`): a creature that ENTERS prepared and whose spell face returns a creature card from the graveyard to hand, Cheerful Osteomancer // Raise Dead. Every entry prepares it again (a cast, Gishath's put-onto, Meren's end-step return), and the copy is cast in the second main phase on mana the turn did not spend, taking the highest-mana-value creature card in the graveyard (Meren's own stated policy) to hand. Reported as `commander_recursion.mean_regrown_by_prepared`, absent unless the list runs one. Floors: the first main phase never casts it ahead of a creature, so a card it returns waits a turn; off `commander_recursion` the yard is not kept and it is dark. DARK, named: the other 74 prepare cards' spells (Regrowth returns ANY card; Reanimate, Demonic Tutor, Seething Song...) and every "becomes prepared" trigger. `tests/test_pilot_goldfish_prepared.py`. |
| *(`model_draw`, 2026-11-06)* Spell draw shapes | Archmage of Runes draws on every instant or sorcery CAST (`SPELL_CAST_GATE`, never a copy); its {1} discount is not read. "Draw four" is read; Brainstorm and Brainsurge put two back on top by the loot's pick, with no fetch shuffle (a floor). Breakthrough and Meditate stay unread: they carry a price the model cannot charge. Shang-Chi's tenth counter draws five and gains 5, once, carried like a combat draw. Esper Sentinel is Rhystic Study capped at one trigger per opponent a turn, taxed at `TITHE_PAY_RATE`. Magecraft draw (Archmage Emeritus) draws on every cast or copy, through `_magecraft`. |
| *(`model_draw` + `model_discard`, 2026-11-04)* Activations repeat | Faerie Mastermind's `{3}{U}` and Gleaming Splendor's `{2}{W}` are read and a Tithe taxes each one as it happens, so the Tithe + Mastermind + Bard line and its Needlehead and Crawler kills can be seen. Stops on mana, on `LIFE_CHAIN_LIBRARY_FLOOR` (authored 10) and on a hand of seven unless a draw is being paid for. Treasure pays a repeat only under Tithe, at the authored `TITHE_PAY_RATE`. A symmetric draw with nothing paying for it is not bought. **A floor**: what these draws find is not castable this turn. |

**The main phase runs in the pilot's order since 2026-11-04**: commander, `_deploy`, `_fire_wheels`
on what is left, `_deploy` again on what the wheel found. A wheel or a loot fires ahead of that only
to dig (`_digging`: no land in hand, and a commander still in the zone or under four lands). With no
payoff out, a wheel waits for a card or a commander next turn's mana can pay. A loot waits for a
payoff like a wheel. A payoff is paid only for what happens after it arrives (`event_arrivals`, and
the `seen` on a Treasure engine); every draw is made before any payoff reads the turn's count.

**The copy channel is the one that needs no authored rate**, and that is why it can be
trusted more than its neighbours. `model_commander_attack_tutor` reported 5.70 fires a
game against Forge's 1.22 and cost half a day's measured gains when corrected. The copy
count IS the number of other creatures you control, which the model already measures —
there is no number to write down, so none can be wrong. The flag is checked against the
commander's own text, so a deck cannot declare it on a commander without the ability.

### What a copied spell does

A single-target spell copied across the board is read per effect, each ONE TURN unless
noted. `copy_fodder` decides what qualifies: the spell must target one creature and
nothing else, and its effect must be one you want on every body you control.

| effect | read as | notes |
|---|---|---|
| its draw | multiplied by the board | the archetype's whole engine |
| a pump | power only | this model has no blockers, so toughness changes no damage |
| a **+1/+1 counter** | PERMANENT | measured as a *wash* against a bigger temporary pump on a board of 1/1s |
| a Treasure | one per copy | the mana for the follow-up |
| double strike | doubles the board's combat damage | |
| doubled power | scales with the board | LOSES to `+3/+3` below average power 3 |
| damage each creature deals to each opponent | one seat's worth | Chandra's Ignition |
| an additional combat phase | **not** multiplied by the copy count | there is no way to know which creatures untapped; see below |
| an untap | untaps the whole board | held for BETWEEN combats, never cast on curve |

### Storm, magecraft and per-cast damage

The spell count is tracked — before 2026-09-26 there was no spells-cast-this-turn
variable at all, so **storm was unreadable** and Grapeshot scored as a 1-damage ping
however many spells preceded it. Every cast routes through one helper, guarded by a
structural test that fails if any of the twelve cast sites bypasses it.

**Magecraft fires on a cast OR A COPY; per-cast damage fires on a cast only.** That is a
rules fact and the two flags are separate because of it: with a copy commander out, one
cantrip is eight magecraft triggers and ONE Guttersnipe trigger. Collapsing them would
hand every such deck a burn kill it does not have.

### Creatures tap; lands do not

Creatures tap when they attack (CR 508.1f) and untap at the start of your turn, and each
combat phase re-selects its attackers. Before this the swing was computed once and
multiplied by the phase count, so **an additional combat was free damage from a board
that had already attacked** — ur-dragon's damage at turn ten fell 68.798 → 59.499 when it
was corrected, and it was the only deck in the fleet claiming an extra combat.

An extra combat is therefore worth nothing on its own. Something must untap the team,
which is why an untapper is HELD for between combats rather than cast in the main phase —
cast early it untaps creatures that are already untapped, the same mistake a pilot makes
with Seize the Day.

**LANDS still enter untapped, always.** That assumption is unchanged, is about lands, and
is why `mana-analysis` and `mana-fit` remain the whole of the evidence for a land swap.

### Four mana reads the Gishath audit found missing (2026-12-15)

The pilot asked that every card behind Gishath's gate be read correctly. Four were not:

- **Mana at the start of the first main phase** (Hulking Raptor, {G}{G}): `phase_mana` makes it
  a producer of that size from the next turn. The three corpus cards that restrict the mana
  (Smoky Lounge, Karolina Dean, Abstract Paintmage) stay unread.
- **Extra mana per land while the monarch** (Regal Behemoth): `_land_mana_bonus` reads it. The
  goldfish has no attacker to take the crown, so this is a **ceiling**, like every unblocked
  figure. The monarch's own draw is deliberately NOT modelled, for the same reason: it would
  be a draw a card every turn that no table allows.
- **Selvala's X, the greatest power among our creatures**: `produces` still credits 1; the
  turn adds the greatest printed power less 2 (the {G} and that 1), from the turn after she
  arrives. Printed power only, so a pumped board is a floor.
- **Creature-only rainbow lands** (Ancient Ziggurat; Cavern of Souls, Secluded Courtyard and
  Unclaimed Territory for the chosen type): `manabase.land_colors` keeps them colourless for
  every other spell, and `spend(..., creature_wilds=)` counts each one as a wildcard for a
  creature's pips. The commander counts as a creature of its own subtypes.

- **Land auras that add mana** (Wild Growth, Utopia Sprawl, Fertile Ground, Overgrowth; 13 of
  the 15 corpus cards that say "Whenever enchanted land is tapped for mana, its controller adds
  an additional…"): `land_aura_mana` reads one more mana a turn of the named colour, or any
  colour, from the next turn. That is a floor, since an aura on an untapped land pays the
  same turn. "Enchant Forest" is assumed to find a Forest, and the aura never loses its land.
  Runaway Growth and Elvish Guidance are variable and stay unread.

On Gishath's list, same 2,000 seeds, Gishath out by T5 moved 30.8% → 35.0% and by T6
51.6% → 58.1% (`tests/test_gishath_mana_reads.py` takes each read away in turn).

### Named gaps

- **Left unmodelled by the 2026-11-04 audit, each with its reason.** Reforge the Soul's miracle (it
  fires in the draw step, ahead of the land and the deploy the turn is built on). Embercleave's
  attacker-count discount (its stats and double strike are read since 2026-11-06). Artist's Talent's and Sorcerer Class's
  levels (nothing buys a level). Akroma's Will's protection mode and every counterspell: no opposing
  action to answer. Frantic Search's untap. An `X` spell's mana value on a Shark (read as 0). 41 corpus
  cards make an X/X token sized by something other than a cast or a cycling: still a 0-power body.
  A filter land's mana past one and any net-zero filter rock's colour fixing (Prophetic Prism). A
  Pathway's face is chosen by what the hand wants, once. Mirrormade's copy fires no enters trigger.
  Prismari Command takes its loot and Treasure, never its 2 to the face. A loot's discard policy is
  still the stated one, most expensive nonland, so a loot can pitch a payoff a pilot would keep.
  Counters beyond an event payoff's are not read per body. Teferi is never attacked: a ceiling.
- **`manabase.land_colors` still answers the mana-base question and was left alone**: Gemstone Caverns
  and Spire of Industry read five colours there, a Pathway both faces, in `mana_analysis` and
  `mana-fit`. Only the turn loop reads `land_gate`.
- **Vigilance is read for a tap ability only** (Kitsa loots and swings); attacking still taps.
- **Death-triggered draw fires only on the deaths this model produces** (2026-10-19): a
  deck with neither `model_sacrifice` nor `model_deaths` on has no deaths, so Liliana,
  Dreadhorde General and Morbid Opportunist are ABSENT there, not zero. A granted
  self-death draw (Clavileño's "when this creature dies" on an attacking Vampire) needs a
  combat death and there are none. The draw series is appended at the END of the turn now,
  like the sacrifice series since #34 — a draw in the sweep lands on its own turn.
- **An arrival-draw gate on mana value is read** (Tocasia's Welcome, "with mana value 3
  or less", the one corpus card): a token enters at mana value 0, a cast body at its cost;
  an entry whose mana value the caller does not pass (the commander's own arrival, a copy
  of a cast creature) is NOT counted — conservative. `card_state` still reports a card
  whose death payload is `unreadable` as "seen" when its body is read (known-issues §29).

- **X-based pumps and X-based counters are not read** — X is a count this reader has no
  board to resolve, the same refusal `land_colors` makes for a fetchland without a pool.
- **A ritual with an additional cost or restricted mana is refused**, not read as free
  mana (Infernal Plunge, Geosurge); the unconditional shapes are read (see the top).
- ~~A static lord or anthem is not read~~ — **read since 2026-10-05** (`static_lord`).
  "Other Vampires you control get +1/+1" pumps the creatures it names for as long as the
  lord is on the battlefield (it rides in the creature's entry, so it dies with it); a
  noncreature anthem is cast once there are two bodies and stays. Swept: 218 corpus cards
  read, refused when scoped by colour, tokens, commander or a condition. Legion Lieutenant
  -> Vampire Interloper went from +0.022 damage@T10 (a phantom gain) to -1.088.
- **Discover is read on an instant or sorcery with a fixed N only** (Daring Discovery,
  Hit the Mother Lode, Walk with the Ancestors — three cards of the 21 that say
  "discover N"). The free cast is TAKEN since 2026-10-11 when the hit has a free door;
  what is still a FLOOR: a hit with no free door goes to hand and waits for full cost
  (rocks, reducers, engine permanents, wheels, interaction); a free-cast creature does
  not see the X-spell or Blood sinks. A PERMANENT'S discover is read since 2026-12-08 in
  four shapes (an entry's, Pantlaza's, Curator's, a Hidden Cave's; Chimil's end step since
  2026-11-27) -- see the channel row. NOT read at all: a permanent that discovers on death,
  attack or a yard or counter activation (Dinosaur Egg, Caparocti Sunborn, Ellie and Alan,
  …), every other "discover X", and the riders beside a spell's (Hit the Mother Lode's
  Treasures, Walk with the Ancestors' return).
- **Cascade is read as the card's own keyword only** (38 of the 56 corpus cards that
  say "cascade"). NOT read: GRANTS — Maelstrom Nexus, Flamekin Herald, Wildsear,
  Yidris, Zhulodok, Abaddon, Rain of Riches, Bigger on the Inside, Dark Apostle,
  Sloppity Bilepiper, Smoldering Stagecoach, TARDIS, Wild-Magic Sorcerer, and the grant
  halves of Imoti, Quandrix and The First Sliver; the conditional Bloodbraid Marauder;
  Averna's land rider and Aurora Phoenix's recursion. A cascade hit with no free door
  goes to the BOTTOM (what the rule does with a declined hit) — a floor.
- **Magecraft fires on every Zada copy** (cast OR copy) at every copy site — draw, pump
  (one event per copy, whatever the spell's arms), untap, storm, discover — since
  2026-10-11; before it, only storm and discover did, so Storm-Kiln Artist made no
  Treasure off a copied cantrip.
- **Toughness is tracked but nothing reads it yet.** It exists for a line that damages
  your own board and cashes the deaths; that channel is not built.

## Can the AI pilot this seat? The gate before a pod run (2026-10-21)

The pilot: "it has to be able to pilot every single deck that is playing... we cannot
continue this until our forge simulation is working." A run where any seat cannot play its
plan measures a different table, counts and rates alike, so a pod run is gated on a per-seat
audit of OURS AND EVERY OPPONENT.

**The definition** (written into every audit, `seat_audit.DEFINITION`, tighten there):
static — no nonland card in the seat's list is `AI:RemoveDeck:All` after the repo's
overrides, and every card has a script; dynamic, from a run's logs — the commander resolved
in at least 80% of games, no card the pod names as the seat's `engine` (our seat: the deck's
own `engine_casts.engine_set`, since our seat is not in the pod file) was never cast or held
while castable, and for our wheel deck the wheels fired with a commander out at least 90% of
the time with at least one wheel a game. A card named in the seat's hints as a FLOOR is
reported and never fails the seat.

**Held means could have been paid (2026-11-04).** `castable_uncast` counts own turns that ended
with the card in hand and enough lands on the battlefield, whatever those lands had just done:
Windfall read 25 such turns at `olivers-table-3p` (run caeeec41) and 2 once the lands tapped for
mana (a `Mana:` log line each) and its commander gate were subtracted. `held_payable` is that
net figure; the seat audit, `forge-cast-check`'s verdict and `held_while_castable` judge on it.
The raw count stays, because `validate-sim` holds `engine_casts` and `analysis` to exact equality
against the logs and because `net-change`'s post-hoc CAST-LATE read, `try` and
`sim_findings` print it. So `held_payable` is a top-level record block beside `engine_casts`,
validated only where present, and an older record reads raw. Colours and rocks stay ignored.

**The command.** `manamap pilot forge-seat-audit <pod> [--run RUN_ID] [--write]` prints one
row per seat and, with `--write`, `data/pods/<name>.audit.json` under the overrides sha
(`validate-seat-audit`). `simulate <seat> --pod <name>` refuses without a PILOTABLE audit
under the current sha; `--anyway` runs a screen and the record carries `seat_audit`.
`pods <name> --power` shows the verdict per seat. The static half costs seconds; the dynamic
half parses the run's logs (every seat gets its mana values from the corpus now, so
held-while-castable reads for an opponent too).

**What the first audits said.** Oliver's table: Araumi herself flagged, thirteen more across
the three seats; the calibrated `standard-v3` table was not clean either — sythis seven
(Fertile Ground, Wild Growth, Utopia Sprawl, Darksteel Mutation…), jarad four, abaddon two —
so the fleet's null was read on a table whose seats could not cast their own ramp. Both are
unflagged now (`unflag.txt`), with opponent hints where a shipped logic fits
(`data/opponents/<slug>/forge_hints.json`).

**The mechanism for our seat.** There is no "Wheel" AI logic in Forge. `AI:RemoveDeck:All`
drops a card entirely; once unflagged, `DiscardAi` casts a hand-wheel in the first Main 2 it
can afford with no look at hand size; the only hand-size teaching in the card library is a
per-card `NeedsToPlayVar`. The pilot's rule — a wheel is a finisher dropped onto a commander
— is therefore one `SVar:NeedsToPlay:Creature.IsCommander+YouCtrl` per wheel, a hold the
engine honours for any spell or ability; `data/decks/sharknado/forge_hints.json` carries it,
with `PlayMain1` on the rocks the wheel turn needs and `Main1` on Silence. Every hint is a
harness change (`data/forge_overrides/README.md`).

**What `PlayMain1` reaches, and what no hint reaches (2.0.14 bytecode, 2026-11-04).**
`castPermanentInMain1` reads `TRUE` only with a creature of ours in play and `ALWAYS` always;
draw-engine-v1's rocks went from 0 of 13 casts in Main 1 to 7 of 13 under `TRUE`, the rest on an
empty board. `DrawAi` waits for Main 2 unless `PlayMain1:ALWAYS`. `DiscardAi`, every hand-wheel,
never reads `PlayMain1`: it waits for Main 2 unless the ability has `ActivationPhases` or an
`AILogic$ AnyPhase`. `getAIPlayableMana` skips a mana ability with a mana cost, so **the AI casts
a filter Signet and never taps it** (`filter-mana`: 0 `Mana:` lines over 187 casts in the
sharknado and edgar logs). And a creature's own sacrifice cost waits for danger, so Magus of the
Wheel is a 3/3 here (cast 17, activated 0). Unflagged can also be false: **Knollspine Dragon** took
its optional trigger with no target 7 times of 7, discarding 18 cards and drawing none, so it stays
flagged (`unflag.txt` says why) and tannuk-warp fails the static half on it.

## Scenario slices: one board, a few turns (2026-10-08, PRD v2)

A pod run asks "who wins this table", a 400-game question. A **slice** asks "on THIS
board, what happens next": a board is applied at the first priority, every seat is the
Forge AI, and play stops when the turn after the current turn plus `rounds` full rounds
begins. What comes back per seed is the board left behind (life, hand, battlefield,
graveyard, exile, command, library count, per seat), the board it started from, and the
game log.

- **The runner** is `data/forge_driver/ScenarioSlice.java`, built by
  `manamap.sim.slice` into its own `mm-scenario-slice.jar` beside Forge's and put on the
  classpath next to the jar a pod run would use (`telemetry.jar_for_run`, so our log
  formatter and AI patches apply). It is NOT one of `data/forge_patches/`: that set is
  the `-tl<sha8>` fingerprint every pod run records, and a class that never runs in a
  `sim` game must not split them from their history. The jar records the source sha it
  was built from and rebuilds when the source moves.
- **The state** is Forge's puzzle `[state]` block (`p0life=40`, `p0hand=A;B`,
  `p1battlefield=…`, `activeplayer=p0`, `activephase=MAIN1`, `turn=6`), one `pN` per
  seat in deck order. Any seat count works; starting **mid-combat is 1-vs-1 only**
  (Forge's limit).
- **The trap the spike found.** `GameState.applyToGame` queues onto Forge's game-thread
  executor when called from a sim thread, and the state half-applied: zones cleared,
  never filled. The runner calls the protected `applyGameOnThread` inside
  `Match.startGame`'s start hook, which runs on the thread that then runs the game.
- **Cost, measured:** about 12 s of JVM boot, then 0.4–0.8 s of play per two-seat
  replicate and about 4 s for four seats. Every replicate runs in ONE JVM, so 2 arms x 4
  seeds took 12 s end to end; a lifted four-seat board, 4 seeds, 34 s.
- **The converter** (`manamap.sim.slice_state.to_forge_state(scenario, seat_slugs,
  seed)`) turns a `game_state` v2 board into that text: `you` is p0, opponents follow in
  order, each seat played by a named deck. Tapped / summoning-sick / counters / face-down
  carry over; a commander not on the board goes to the command zone. **Hidden cards are
  dealt from the seat's own decklist per seed** (`{"unknown": n}` hands, the rest of the
  list as the library, `library.top` names the override), never a card twice. **One
  board per (arm, seed)**: dealt once and replayed, three seeds of a lifted board played
  the identical game, so the runner takes `--case LABEL:SEED=path`.
- **Nothing is silently dropped.** Forge skips a card name it does not know with one
  stderr line and plays on (measured: a modal DFC given as "A // B" vanished), so every
  name is checked against the corpus first and an unknown one is a refusal; every card
  goes to Forge by its FRONT face, which loads split, transform and modal cards alike.
  A token without a `forge_token` script, a stack, a missing hand: each is a NOTE the
  caller shows, never an omission.
- **The A/B** (`manamap.sim.slice_ab.compare(base, seat_slugs, {A: board, B: board},
  seeds, primary)`) plays both arms on every seed in one JVM and reads the difference
  SEED BY SEED (paired t interval) on ONE primary measure named before the run, the rest
  exploratory and Holm-corrected — the `net-change` contract. The hidden cards are dealt
  by a KEYED shuffle (a card's place depends on the seed, the card and its copy number,
  not on the rest of the pile), so arms that differ by the card under test deal the same
  draws; a plain shuffle of two different piles would deal two unrelated libraries. The
  runner's log starts AT the board (the seats' opening-hand draws come before it and
  would be counted otherwise). Measures: `opp_life_lost`, `your_life_change`,
  `your_board_change`, `your_hand_end`, `commander_out`, `you_lost`, `cards_drawn`, each
  printed with its definition.
- **The misplay flag.** A card the arms differ on that starts in your hand and the AI
  leaves uncast in at least half the replicates puts `DISCOUNT <arm>` in the answer line.
  The first real run (Q004's board, Greaves vs Arcane Signet, 10 paired seeds, 21 s)
  fired it: the AI held the Signet in 9 of 10, so that arm measured a dead card.
- **End to end** (2026-10-08): the `scenario-sim` agent turns Sean's words into a spec
  (`.agent-out/scenario.json`: seats, a v2 board, two arms as EDITS, one primary) and
  returns `manamap pilot scenario-ab --spec FILE --check`, the board per seat as Forge will
  get it, with every guess named. Sean OKs it (every time, his call); Jarvis then runs
  `scenario-ab --spec FILE`. `scenario` is a legal queue method. Trial: a plain-language
  board (Shabraz out, Boots vs Mana Geyser, Swords in the angels' hand) became a correct
  spec in 37 s and played in 20 s; the flag fired again (the AI held Mana Geyser in 9 of
  10), which is the AI-and-rituals limit `forge-cast-check` already knew.

## Table power: is this table evenly matched? (`pods <name> --power`, 2026-10-17)

The pod null above says who WINS at a table. `manamap pilot pods <name> --power` sets
three readings of each seat's POWER side by side and never merges them: the bracket the
pod file **types** (hand-written, and absent on the real `playgroup` table), our
deterministic **floor** (`bracket.assess` — the stamped `bracket_report.json` for one of
our decks, computed from the seat's `decklist.txt` for an opponent stand-in, or from the
friend's real list when the seat carries a `deckcheck` URL), and **DeckCheck's Threat
Index** (`deckcheck.json`'s latest reading for ours, dated and with its history; a
`deckcheck` seat's read live, cached fifteen minutes and kept nowhere) — plus `share_of_fair`
with its interval from `pods.calibration` where Forge has played the table. Flags name
every disagreement (a typed bracket off the floor or the DTI; a DTI below the floor, which
means their copy is probably an older list; a DTI that describes an older list or is past
`DECKCHECK_MAX_AGE_DAYS`). `matched_within` is max − min DTI over the seats that have one,
with the count that do not — the "evenly matched" figure, stated as a spread. The honest
cell is Spearman(DTI, share of fair): reported only from `calibrate.MIN_DECKS` seats with
both readings and `NOT ANSWERABLE at n=…` otherwise, so the view reports and never claims
DTI predicts who dominates. First run (2026-10-17): `standard-v3`'s `jarad-graveyard` is
typed B3 with a computed floor of B1, and no seat had a DTI yet. The floor gates; the DTI
is dated external evidence and never does (`docs/pilot.md`, "DeckCheck").

## The spike: wrap Forge, or build our own?

"Full and complete interaction" is a rules engine, and Magic's rules are not a weekend.
Before writing one, the question was whether **Forge** — the open-source rules engine
with an AI — would run headless on this machine with Commander decks from this repo and
hand back logs we can measure. Three criteria were set in advance:

| criterion | result | evidence |
|---|---|---|
| **(a) parseable per-game events** — damage by turn, tokens made, blocks, casts, life, winner | **YES** | every line carries a stable prefix (`Turn:`, `Phase:`, `Land:`, `Mana:`, `Add To Stack:`, `Resolve Stack:`, `Combat:`, `Damage:`, `Life:`, `Zone Change:`, `Replacement Effect:`, `Game Outcome:`); a 60-line parser produced winner, turns, casts per seat, combat damage per seat, life trajectory, blocks, and token-creating resolutions (incl. doubling replacement effects, with `Activator:`/`Zone Changer:` for attribution) |
| **(b) 3–4 seat Commander** | **YES** | `sim -d radagast edgar-vampires yawgmoth-swarm heliod -f commander -n 2`: two full 4-seat games, 39 and 37 global turns, different winners; a wrath (Supreme Verdict) cast into a 4-seat board; blocks and a stack response (Tyvar's Stand answering Stroke of Midnight, fizzle) in the 2-seat run |
| **(c) reproducible** | **YES with `-s`** (found in Forge's source after the spike; absent from its wiki). Byte-identical logs on two runs of the same seed, including a two-game sequence under one seed. Without `-s` — the first runs — NO: identical runs diverged | `forge.sh sim … -s 42` twice → `diff` empty; the log prints `seed 42`. The harness seeds every job (`seed_base + i`, recorded), so a run is ◆ **seeded** and game g of job j replays as `-n g -s seed_j`. Runs made before this are recorded SAMPLED and stay valid |

Also measured: **throughput** ~6 s per 2-seat game, ~30 s per 4-seat game on this Mac
(8 CPUs, one JVM) — 500 four-seat games ≈ 4 h serial, ≈ 35 min across 8 JVMs.
**Setup**: Java 21 present; Forge 2.0.14 unpacks to ~470 MB at `~/.mana-map/forge/`
(outside the repo); decks must sit in `~/Library/Application Support/Forge/decks/commander/`
— the documented `-D` override did not take effect, and meta names (`-d radagast`) work.
`.dck` format: `[metadata] Name=…` / `[Commander] 1 Name` / `[Main] 1 Name`, generated
from `decklist.txt` through the repo's own `parse_decklist` so it cannot disagree with
`fetch-deck`. 33,617 cards load; no card in the four decks failed to resolve.

## The verdict on the AI, measured rather than quoted (2026-08-26)

Asked directly whether the simulation is legitimate, the logs were read. **The rules
engine is correct and the pilot is poor, and those are separable** — which is why this
subsystem stays and why its win rate is demoted rather than trusted.

**Rules — sound.** `Whenever an artifact you control enters, Reckless Fireweaver deals 1
damage to each opponent. [Zone Changer: Treasure Token (427)]` is a treasure deck's whole
thesis firing correctly. Treasures are sacrificed for mana, combat triggers resolve, and
Revel in Riches won four games outright without anyone piloting toward it.

**Piloting — poor, and NOT TUNABLE.** 0.67 land drops per own turn, 9.2 casts a game,
first attack on turn 17, keystone cast in 27 of 100 games. Forge's four `res/ai/*.ai`
profiles carry ~200 knobs whose land-related entries are all Strip Mine, Scry, Explore and
Momir edge cases — there is no knob for making a land drop or for sequencing, that is Java.
The aggro profiles were already measured (2026-08-19) to make a hold-up deck worse.

**But the weakness is UNIFORM, and that is the finding.** Every run contains its own
control — the other seats, same games, same engine. Our seat came in at **90–97% of the
pod's rate**, and the AI played the champion and a very different branch alike (lands 5.5
vs 6.0, casts 9.9 vs 9.2). A uniform weakness leaves an A/B between two of your own lists
against one pod substantially intact, both played equally badly; it rescues no absolute win
rate.

**So `sim/pilot_quality.py` measures it on every run** rather than repeating a caveat, and
`info.json` carries the reading so **a win rate never appears on any surface without it**.

---

**Forge's own caveat, verbatim from its `docs/AI.md`:** the AI "is *not* trained", is
"best with aggro and midrange decks, poor to ok in control decks, pretty bad for most combo
decks". One run printed an `AI eval thread at timeout` trace (its think-time cap; the game
continued).

### Verdict: Road A — Forge is the engine. We build the harness, the parser, and the bridge.

Building our own rules engine (Road B) would spend the next month reaching a fraction of
what already runs in six seconds with every card in print. What we own instead is
everything *around* the engine, which is where this repo's value has always been:

- the **harness** (`manamap pilot simulate`) — deck conversion, opponent selection, N games
  across JVMs, the run recorded with Forge version, deck shas, N and wall time;
- the **parser** — logs → an event model → per-game facts → aggregates with confidence
  intervals, tier ◆ with *"sampled, not seeded"* stated in the artifact;
- the **bridge** — a board at turn N lifted out of a log into a **`game_state` v2**
  scenario, handed to `resolve-stack` for the ✓ tier on the interactions the sample
  surfaces.

Road B stays on the shelf for one narrow case: a deterministic, seeded, pattern-tiered
model of a *specific* question Forge's AI answers badly (a combo turn, say). The goldfish
already is that model for resource development, and it stays.

## Evidence tiers under simulation

| | tier | why |
|---|---|---|
| a Forge aggregate (win rate vs. a pod, kill-turn distribution, token damage share) | ◆ **sampled** | deterministic *parser* over non-deterministic *games*; the artifact states N, the CI, and that no game is replayable |
| a single Forge game's narrative | ★ at best | one sample; useful as a story, never as a figure |
| a v2 scenario lifted from a game and resolved | ✓ | the citation contract, unchanged |
| a goldfish figure | ◆ seeded | unchanged |

The AI caveat is **stated in every artifact's assumptions**: a control deck's win rate
under Forge's AI is a lower bound on a competent pilot's, and a combo deck's is not a
measurement at all. The harness runs anyway and writes the caveat into the artifact's
assumptions, keyed off `strategic_frame.archetype` — a number with a stated limit beats
a refusal.

## What the LLM does, and does not do

| does | does not |
|---|---|
| author **opponent decks** for your pod from recon (`data/opponents/<slug>/decklist.txt`, fetched like a deck) | play a seat — 500 games is not an agent's job |
| read a run's aggregate and write the **debrief** of a simulated campaign (same agent, `kind: "sim"`, separate file from the captain's log — the log is what *you* played) | invent a figure the parser did not produce |
| turn a surfaced board into a **v2 scenario** and hand it to the resolve loop | resolve anything without the checker |
| in `prescribe`, cite a sim aggregate as evidence with its CI | cite a single game |

## What the first runs say, and do not

**The pod (S3, 20 seeded games):** radagast 0, Giada 11, Vito 9, Baylen 0. Against three
of its own stablemates it dealt the most damage at the table and lost; against an anthem
deck and a drain deck it deals 12.5 a game and is eliminated by turn 30. Both are Forge's
AI flying a flash-creature control plan; the second says more about the *table* — Giada's
79 a game is the clock everyone else is racing, and Vito's drain is invisible to a damage
parser. Both records carry the caveat.


With S2's analysis on the same eight games: radagast deals the **most** combat damage per
game of the four seats (45.6 mean; edgar 22.0) and wins none — it is eliminated latest on
average (global turn 43.5) by edgar twice, yawgmoth once, heliod once, and its token damage
share is 0.12 against edgar's 0.30. Its cumulative damage curve is 6.6 → 21.6 → 38.6 across
rounds 5–9: the deck *does* develop the kill the goldfish measured; what it lacks at an
AI-piloted four-seat table is the last fifteen points before the table closes on it.
Eight games; every interval is wide; `win_rate_ci95` is [0, 0.324].

`radagast` 0 of 8 against three of its own stablemates. Read with the record's assumptions:
every seat is Forge's AI, which it rates "poor to ok" on control and radagast's frame
calls the deck control; the deck's plan is flash bodies held across opponents' turns and
an AI that taps out on its own turn is not flying it. The figure is a lower bound on a
pilot and an upper bound on nothing. What the run *is* good for already: the pod's
clock (mean round 21.8 with three AIs trading), and which seats win by what (edgar by
damage, heliod by Approach) — the shape of the table, before S2 reads the events.

## The chain, run once for real (2026-08-19)

**simulate → parse → lift → pose → resolve → check → ✓**, end to end, on a board no
one authored: game 1 of the first tracked run, global turn 33, the start of declare
attackers — radagast resolves Craterhoof with eleven creatures and swings everything at
yawgmoth at 16 life; yawgmoth blocks with six and sacrifices one of Craterhoof's two
blockers to Ayara before damage. `sim-scenario … --stack` lifted the board into
`stacks/008-sim-g1-t33-declare-attackers.json` (v2); the author added the two Zombie tokens
the log shows blocking (tokens that had not yet acted are invisible to the bridge — the
note said so), the attack/block/sacrifice actions exactly as logged, the continuous effects
in force (Craterhoof X = 11, Saryth's deathtouch), and ONE question in one rules domain:
combat damage assignment with trample and deathtouch, one blocker removed before damage.

**Three iterations, six spawns, ~570k tokens, verdict pass.** The resolver's damage
assignment matched Forge's actual log line for line — Craterhoof 15 through + 1 lethal to
Grave Titan, Saryth 12 through + 2 to her Zombie, 136 total — a ✓ on the engine's play as
well as on the rules. What the loop found that the author had not: the resolver read the
oracle text and corrected the authored scenario twice (Ayara's ability draws and does not
gain life; Saryth grants deathtouch to OTHER tapped creatures, so she assigns 2, which is
exactly what Forge did); the checker found two missed triggers on boards the scenario
carried — seat-4's Scrawling Crawler on Ayara's draw (which is why Forge's log has yawgmoth
at 15, not 16, when damage hit) and seat-2's Bloodthirsty Conqueror on the 136-point loss
(the 136 life edgar gained in the log) — then held the artifact on three one-sentence slips
until they were fixed. Round 3 passed with 62 citations, which re-confirms the repo's
measured rule that an artifact past ~59 citations takes three or four rounds: the cut was
right, the question was one domain, and the board was simply full.

`scenario-facts` files the four Insect tokens under `other_permanents` because the bridge
cannot know a token's type from the log — a nit the checker read past via the attack list;
fix when the bridge learns token types from the creating card's text.

## The controlled experiment (`experiment`, one artifact)

`manamap pilot experiment <slug> --a <ref> --b <ref> --vs <opp>… --games N [--profile P]`
runs two versions of one deck — a version ref (`V4`, a tag, a sha) or `working` — against
the SAME table, N games per arm, and writes one accumulating artifact under
`data/decks/<slug>/experiments/`: each figure for both arms (win rate with intervals,
elimination turn, damage dealt and taken, first attack, the token figures), the delta,
and — on EVERY figure — a `ci95_diff`, an interval on the DIFFERENCE (Newcombe for
proportions, Welch plus a permutation p for means, a bootstrap on skewed ones) with
`excludes_zero` beside it, plus a `power` block giving the design's minimum detectable
difference so an uninformative result says so instead of reading as no effect. It used to
report whether the two arms' MARGINAL intervals overlapped; that key is deleted rather than
deprecated, because non-overlap implies a difference while overlap implies nothing at all.
Arms run under their own Forge meta names and never touch the deck directory; each arm's
decklist text rides IN the artifact, so the gitignored logs are exactly regenerable.
**In Forge, same seeds are not paired games** — a changed list changes every shuffle (the
goldfish pairs; Forge cannot); the control is same table, same N, same profile, same
engine, and the assumptions say so. `--aa` runs one list against itself on purpose: it
measures the noise floor, and no Forge rate is graded without one at the same N.

**Looks (2026-09-29): a group-sequential A/B, so an overnight queue can stop early
honestly.** `experiment … --looks K` (K ≤ 4, O'Brien–Fleming by default, `--boundary
pocock` the alternative) splits N into K equal waves; each look is WHOLE ROTATED JOBS FROM
BOTH ARMS, never a partial job, because a job's early games differ systematically from its
late ones (Forge gives turn 1 to the previous loser) and a look cut inside one would be the
biased slice. Each look tests the primary — wins over DECIDED games — with the Newcombe
interval at that look's own boundary z (`stats.OBF_BOUNDARIES`, K=4: 4.049, 2.863, 2.337,
2.024; pinned like `T975`), so an early stop needs a huge effect and the final look pays
about 3% of half-width over a fixed design. `--until-mde X` adds NON-BINDING futility: stop
when the boundary interval already excludes +X on the favourable side, which is the "large
effect absent" reading formalised and touches nothing of the design's alpha. The record is
rewritten after every wave with `design {looks, boundary, critical, schedule, until_mde}`,
`status` (running / stopped_efficacy / stopped_futility / complete) and `looks[]` (each
with its jobs, seeds, seat orders, counts, boundary z and decision); it is the crash-resume
unit — the same command line with `--resume` re-reads the completed waves' logs and
continues the global job index, so the seeds and rotations are the ones the design
planned. A record with no `design` cannot be resumed: a look added after the fact is
optional stopping. A stopped run's `reading` names the look and its boundary, and calls the
1.96 interval beside it descriptive. `stats.sequential_power` (seeded Monte Carlo) prices a
design; at K=1 it equals the exact grid. `experiment.validate` form-checks a record against
its design and a test sweeps the tracked ones.

**The overnight queue (`campaign`, 2026-09-29).** A powered A/B is ten hours an arm on
this machine, so the loop cannot be a person typing `experiment` at eleven at night; it is
a queue, and a queue written down BEFORE the games is the only kind that counts as
pre-registration. `data/campaigns/<name>.json` is TRACKED (like `data/pods/`) and lists
entries — slug, two arm refs, pod, N, looks, the one registered endpoint (`win_rate`), a
hypothesis, optional `detect` / `until_mde` / `profile_b` / `aa`. `campaign <name> plan`
pins each ref to a sha, computes the experiment id the entry will write (so the entry IS
the run id), preflights every entry against the pod's null and refuses an underpowered
`detect` unless the entry says `anyway`, prepends an A/A for every harness fingerprint
(engine build, override sha, pod, clock) that has none — the standing noise-floor check —
and writes `resolved` back, the one time the command writes the file. `run` goes in order:
DONE and STALE are skipped, RUNNING is resumed, PENDING is run; a harness that changed
since planning is refused (another harness is another measurement); each terminal record
is written to the deck's decision ledger; NOTHING MERGES, and an AST test holds the module
to that. State is DERIVED, never stored — DONE when the record is terminal, RUNNING when it
says so, STALE when a pinned `working` or `@branch` list has moved underneath the plan
(the games would measure a list nobody holds), PENDING otherwise. A gitignored
`<name>.state.json` carries the entry in flight for `sim-progress`. The first campaign,
`2026-10-standard-v3`, ships unplanned: `plan` is the pilot's act, because it pins the
engine's fingerprint at the moment it runs.

**Four instrument fixes shipped with the looks.** The experiment did not rotate seats
(`simulate` had since the seat-bias finding; the A/B kept our seat at index 0 in every job
of every arm) — `_run_wave` rotates per GLOBAL job index with the profiles rotated
alongside, and the label map scores our seat at every index. The id omitted the clock, the
override sha and the AI-profile sha, each empty at its default so every record keeps its
name (`-k{K}`, `-aa` and `-bme{P}` are new). The record had no `pod` block, so
`net_change.forge` could never bucket an experiment with the run records at the same table.
And one list twice was refused outright: `--aa` runs it as the harness's noise floor on a
second seed base for arm B, and `--profile-b P` flies our seat on another AI profile on arm
B only — policy-on against policy-off on one list, the A/B every piloting change needs and
nothing could express. The win-rate interval also divided by every game PLAYED while the
rate beside it divided by decided games; one denominator now.

**The preflight, on both commands (2026-09-29).** `experiment` had printed its power
arithmetic since 2026-09-10; `simulate` — the command that runs most — never did. Both now
print it before a JVM starts: the baseline (the pod's subject null from `pods
<name> --calibration`, with its game count as the other side of the test; for a table with
no null, the deck's last run there), the MDE at this N, and a four-row table of what
+0.05 / +0.10 / +0.15 / +0.20 would need. The hours are per ARM — one for `simulate`, whose
comparison arm is the null and costs nothing to play again. **`--detect X` turns the
preflight into a refusal**: a run whose power for X is under 0.8 exits with the games that
would reach it, and `--anyway` runs it on the record as a screen. Without `--detect`
nothing is refused; a smoke test made no claim. `sim/power.py` is the one home for the
null (`null_rate`), the preflight and the refusal; `net-change` prints, beside an
UNDERPOWERED Forge block, the games per arm that would resolve the observed delta.
`stats.mde_proportion` is exact below `EXACT_MDE_MAX_N` games (1,000; `diagnostic` passes
400) and the normal approximation above, labelled — the grid is O(n²) and overflows a
double near 4,000, which is why `games_for_difference` used to answer ">1000" where it now
answers "1,199".

First real one (2026-08-19, tracked): radagast **V1 vs V5**, 10/arm vs giada + vito —
win 0 → 0 (overlap: noise), but Δ combat damage **+27.6/game**, Δ eliminated turn
**+5.4**, token damage share **0 → 0.19**: the four swap waves measurably improved the
deck's table presence even where the AI cannot convert it.

**AI profiles** (`--profile`, also on `simulate`): Forge ships Default / Cautious /
Reckless / Experimental. Measured on radagast's seat vs a Default edgar, 6 seeded games
each: Default 3/6, Experimental 2/6, Reckless 2/6 — the aggro profiles make a hold-up
deck worse, so Default stays the default **for our seat**; the pod's three seats have
been Experimental since 2026-08-30 (`forge.STANDARD_POD_PROFILE`, and `--vs-profile`
defaults to it), and the AI caveat stands. Also learned: **Forge's raw log** declares a
winner even for a game that hits the `-c` clock. **The harness does not.** A clock-out is
recorded `truncated: true` with NO winner and is excluded from the rate — it used to be
awarded to the last seat, which our deck can never be. Every record carries
`summary.truncated` / `summary.decided`; see the clock section above.

## Every figure carries its median, not just its mean

`mean_ci` reports `{mean, median, min, max, ci95, n}`. The median is there because a
mean over a skewed sample is a true number that describes no game. Measured on the
kianne V1-vs-V2 experiment, arm B's per-game commander damage was
`0 0 0 0 0 0 0 0 0 0 31 178` — **mean 17.42 against V1's 2.25**, which reads as a
sevenfold improvement and was nearly reported as one. The **median is 0 in both arms**:
the entire difference is two games, one of them a 178-damage blowout, and the deck
actually connected in FEWER games after the change (2 of 12 against 4).

The `ci95` of `[-11.64, 46.47]` already spanned zero, so the record was honest and the
repo's interval discipline worked — but it took sorting the per-game values in a
throwaway script to see it. `compact()` had been writing those per-game scalars into
`doc["games"]` all along; the distribution was on disk and merely unsurfaced.

## The board series — an estimate from the log the parser said could not carry one (2026-09-30)

`parse.py` records, correctly, that Forge logs a permanent LEAVING the battlefield and
never one arriving — 0 `to Battlefield` lines in a 100-game run — and concluded that a
board count "would be a series of zeros wearing the name of a measurement". But
`bridge.reconstruct` has been building exactly that board for `sim-scenario` since S4: a
cast permanent enters on its `Resolve Stack` line, a token at the resolution that creates
it, a land on its `Land:` line, and each leaves on its zone change. `sim/board_series.py`
builds what the bridge builds at ONE cut at EVERY cut — the start of each turn's cleanup
step, the PRD's "end of each turn" — one `reconstruct` per global turn (~0.4 ms a cut, a
second and a half per 100-game run), and the record carries it top-level as `board_series`
beside `engine_casts`: validated only where present, so no older record reddens, and
re-derived from the logs by `validate-sim` where they exist. Our seat only, per OWN turn:
`bodies`, `printed_power` with `power_unknown` beside it (a `*/*` is a body, never 0
power), `permanents`, `tokens`, `lands`, `open_lands` (untapped at cleanup — mana left
unused), `rocks_tapped` (a floor on mana sources), and `commander_uptime` (own turns after
the first with the commander on the battlefield, share still there — heliod's open
question, "losing the commander takes the engine with it", has a figure). `limits` names
every floor: a body that entered without being cast is seen only when it first acts, an
X-count token is not on the board, printed power ignores counters and anthems, removal by
name takes the first holder, the hand is never logged. The catalog moves `bodies by turn`
to both engines, `commander uptime` and `creature power distribution` to PUBLISHED (Forge,
as estimates that say so), and `post-wipe recovery` and `threat-to-lethal gap` to
DERIVABLE — the data is in `per_game` and the subtraction is not written. The old policy
test ("everything about a board arrival is off Forge") became "a board figure may claim
Forge only as an estimate that names `board_series` and calls itself one".

## The board finder, and the gate a lifted board never had (2026-09-30)

A board is worth a procedure only if it RECURS; one game is an anecdote, and the two
boards proven so far (goblin-storm 011 "the modal board", 012 "the widest") were chosen by
reading logs. `sim-boards <slug> <run> --criterion C` reads every game of a run through the
board series and names, per criterion, a CUT (game, global turn, CR step) and a SHAPE —
what must be the same for two hits to count as one kind of moment: `widest` (our main with
the most bodies; shape = bodies bucket + commander on the battlefield), `modal` (every own
turn 4–10 at precombat main; shape = the exact bodies/lands/commander tuple, so the most
common one IS the modal board), `death` (our last main before elimination; how, by whom,
turn bucket), `held` (a cleanup of our turn with N+ lands untapped and nothing cast or
activated — a held hand; open-lands and hand-estimate buckets), `pre-wipe` (the start of a
wipe turn), `lethal-missed` (an opponent at or under our untapped PRINTED power and no
attack — a floor on lethal, never a proof, and its row says so) and `first-attack`. The
shortlist is ranked by games reaching the shape with a Wilson interval on the share, and
`--lift` / `--stack` hand the exemplar to `sim-scenario` with `extras.finder` (criterion,
shape, recurrence, rank) — the provenance a handbook proposal will cite instead of "I picked
this game". Measured on the first run: `held` at four lands fires in 24 of 100 goblin-storm
games, a rate worth a procedure and not on every game.

**The gate.** Every lift now stamps `source.lift_sha` (over the canonical board: per seat,
life, commander zone, sorted name/tapped/pt/token) and `source.bridge_sha` (over
`bridge.py`, the `model_version` idea). `validate-lift` re-lifts every committed scenario
from its own cut where the logs are and diffs the canonical boards — FAIL while the
artifact has no checker verdict yet (the board it will be argued from is wrong: re-lift and
supersede), a NOTE once the loop has finished on it, pass or fail (finished work is not
condemned by a later bridge fix, the `unknown_cards` rule), and where the logs are absent, a NOTE when the bridge has moved
since. `validate-stack` carries the same result as a warning on every lifted scenario. That
is the gate CLAUDE.md said was missing; goblin-storm 010 is the case it would have caught.

## One primary, twelve exploratory (`net-change`, 2026-09-29)

`experiment` pre-registers `win_rate` and calls its other ten figures descriptive, because
eleven intervals at α = 0.05 is roughly one that excludes zero by chance every two
experiments. `net-change` had the identical exposure and no such rule: twelve goldfish
rows, each with an independent `better / worse / noise` verdict by MDE threshold, no
interval on any row's difference, and no correction across the family. Now the objective
— declared when the branch was opened, before anything was measured — is the one primary,
graded on its own; the rows are a FAMILY, each carrying the interval on its own difference
(Welch from the cells' `{rate, sd, n}` on a mean, Newcombe on a rate — `stats.
diff_means_summary` is `diff_means` from summary statistics, held equal by a test), and a
row's verdict needs both the MDE and Holm's step-down across the family (`stats.holm`,
`stats.z_two_sided`, no scipy). `noise` keeps its meaning: unresolved, never "no change".
Measured over the 42 tracked reports before shipping: **Holm flips zero of 438 verdicts**
and no recommendation moves — the MDE rule (2.8016·se) was already within 2% of the
Bonferroni-12 threshold (2.865·se) at the top rank. So this changes what a verdict MEANS,
which `design` now states in every report, not which rows carry one today.

**SUPERSEDED 2026-10-04 (`460a1aa1`): a Forge loss is now a `forge_warning` beside the verdict and blocks nothing — the paired goldfish became the arbiter then, and stopped being one on 2026-11-21 when the study did. The record of the rule as it was:** **The real table is in the rule (2026-09-29).** `recommend()` read twelve goldfish rows and
the objective, and appended Forge as a `note` — on copy-burst-v1 the goldfish said MERGE
while 73 real games read −0.061. Two changes. First, a branch may aim at the table:
`forge.win_rate >= 0.25 @standard-v3` is an objective (`candidates.FORGE_OBJECTIVE_AXES`:
win rate, commander resolved rate, combat damage, and the two CONDITIONAL means, first
attack turn and eliminated turn, whose `n` is the games in which the event happened). A
Forge axis is a property of the list AT A TABLE, so it names its pod or is refused, and it
is graded on the branch's pooled reading at that pod — never at whichever table held the
most branch games — with the interval on the champion-to-branch difference and the table's
null carried in the grade. Second, above every other row of the stated rule: **a Forge
win-rate loss whose interval excludes zero at the same pod and harness was the refusal word of the time
whatever the goldfish said**; one that spans zero is "cannot tell" and leaves the goldfish
verdict alone. The Forge block now STORES the null beside the figure it scales (it was
printed and never written) and carries `endpoints`, every axis with both arms, the
interval on the difference (Newcombe / Welch, a bootstrap on the median for combat
damage), the MDE and the run ids. `deck-branch new` on a Forge objective prints the
champion's reading at that pod, the null and the MDE, where the line is chosen. Swept: the
eight tracked reports with a Forge block regenerated; no recommendation moved.

## Commander damage (CR 903.10a), per defender

A player dealt 21 combat damage by the same commander over a game loses — for some decks
it is the *only* win condition, and until 2026-08-21 the parser could not see it.
`combat_damage_dealt_to_players` sums every source and every defender at once, so a
commander that hit three seats for 20 each looked identical to one that hit a single seat
for 60 and killed them. Each seat's analysis now carries a `commander_damage` block:
`dealt_total`, `max_on_one_defender` (**the number the win condition reads**),
`best_single_game_max`, `games_reaching_21` and `games_dealing_any`.

Three decisions worth keeping:

- **Per defender, not per game.** Spreading 60 across three seats wins nothing, and the
  two numbers are reported separately so no reader can confuse them.
- **Combat only.** 903.10a asks for combat damage, so a commander that pings for
  noncombat damage does not count here. A Purphoros deck must not read as closing on
  commander damage it can never deal.
- **The names ride IN the record** (`seats[].commander`), read from the decklists once
  when the run is made. Re-derivation depends on the record and its logs alone: looking
  the commander up from disk at validate time would make a later commander swap read as
  parser drift on a run that was correct when it was made, and would turn every record
  written before the field existed red at once. A record without the field re-derives
  exactly as it always did; `simulate <slug> --analyze <run>` backfills it.

Measured on the first deck that needed it — kianne, whose single win condition is 21
commander damage: over 12 pod games she dealt 12.25 a game, reached 21 on one seat in
**1 of 12**, and in the game she won she finished baylen 24 / giada 34 / vito 22, killing
the whole table through the command zone on round 18. The 1v1 run against the same list
never got there, best 20 in a single game — one short. As a control, Vito (a drain deck)
reads 0.35 commander damage a game across 20 games, which is what a correct measurement
of a deck that does not attack should say.

## The telemetry patch: one method, and what the spike measured (2026-09-30)

The two zone transitions the log carries are not the engine's limit. `javap` on the
shipped jar (2.0.14) put the filter in `forge.game.GameLogFormatter.visit(GameEventCardChangeZone)`,
which returns `null` unless the move is Battlefield → Graveyard or Exile; the engine
fires the event for every move. The spike patched THAT ONE METHOD — drop the filter,
keep the Ante exclusion, same `ZONE_CHANGE` type and caption — compiled it with
`javac --release 21` against the fat jar (no Maven), and put the class into a COPY
named `forge-mm-telemetry.jar`. The pristine jar is untouched and the patch lives in the
session scratchpad until productionised.

**What a patched line looks like.** `Zone Change: Sol Ring (123) was put into Hand from
Library.` — the card NAME and id, in sim mode. `parse.RX["zone"]` already matches it.
Over B's 20 games: 2,157 Library→Hand, 911 Hand→Stack, 906 Stack→Battlefield, 633
Hand→Battlefield, 381 Library→Exile, 252 Library→Graveyard, 139 Hand→Library, 122
Command→Stack, 115 Hand→Graveyard. Draws, tutors, mills, wheels, discards, ramp
landing from the library, and the command zone, every one of them named.

**Measurement 1 — does the patch change a game?** The first design was wrong and
is recorded because the number is useful: one seeded 20-game table (goblin-storm at
standard-v3, seed 990990, 4 JVMs), shipped jar twice (A1, A2) and patched once (B).
**A1 and A2 differed in 18 of 20 games.** Same seed, same jar. The mechanism is the
one this document already names — `AI eval thread at timeout` fired 130, 105 and 140
times in the three runs — so at this table two replays of one seed share the SHUFFLE
and nothing else, and a game-level comparison of patched against pristine cannot
speak. (A1's wall clock was 22,303 s against A2's 1,802 s: A1 ran under the test
suite. Load is not a nuisance variable here; it is the variable.) The aggregate is
consistent with noise and says nothing either way: B 3/13 decided against the pooled
shipped-jar 2/28, difference −0.16 [−0.44, +0.06].

The decisive control is the one this document's reproducibility claim actually
covers: a SHORT game on a QUIET machine. One two-seat game (goblin-storm vs
giada-angels, seed 4242, clock 600), pristine jar twice and patched once, run one at a
time with nothing else on the machine, **zero AI timeouts in any of the three**.
Comparing every line the pristine formatter would have written: pristine-vs-pristine
differs on exactly one line, `Game Result: Game 1 ended in N ms`, and pristine-vs-
patched differs on exactly the same one line. Same winner, same turn, same 349 old
lines; the patched log carries 87 new zone lines beside them. The patch is purely
observational where the control can see, and the control saw everything.

**Measurement 2 — do the old readers survive the new lines?** B's 20 logs parsed in
full, then parsed again with every new zone line stripped (anything `was put into X
from Y` where Y is not Battlefield): the two `analysis` blocks are identical at every
key, and our seat's facts are identical key by key. Nothing that exists today counts
a line it should not.

**Verdict: GO.** Names are visible (not counts), the patch does not move a game, and
the existing parser is blind to the new lines rather than confused by them. What GO
buys, in the catalog's terms: cards drawn per turn, turns with an empty hand, missed
land drops BY NAME, draw-engine uptime, tutors resolved, `engine_casts.held` MEASURED
for every card rather than inferred from expected draws, and a hand the bridge no
longer has to estimate — which is what `line-finder` (Phase D2) needs to reason from a
known hand.

**The owner, added before it shipped.** The zone line names the card and not its
owner, and the parser's owner map is learned from cast and land lines — blind to
exactly the cards that are drawn and never cast. So the patch appends ` owner
Ai(1)-mm-goblin-storm` to every zone line (a suffix; the shipped caption is intact and
`parse.RX["zone"]` takes it as an optional group). The same single-game control was
re-run on that build: the same one differing line, and 87 of 87 zone lines carry an owner.

**Productionised the same day** (`sim/telemetry.py`, `manamap pilot forge-telemetry`).
`data/forge_patches/` tracks the `.java` and a manifest — the Forge version, the pristine
class sha, the source sha, and every registered patched class sha (javac output differs
between JDKs, so a build elsewhere registers its own sha rather than failing against this
one's). `telemetry.installed()` reads the class out of the patched jar beside the
pristine one and answers with the three states card scripts answer with: no jar or
Forge's own class → a plain run; a registered sha → the fingerprint; anything else →
`simulate` and `experiment` REFUSE before a JVM starts. A run under the patched jar
carries `-tl<sha8>` in its id and a `telemetry {sha, class, source_sha, jar, lines}` block
in its record, where `lines` counts the zone lines the shipped formatter would not have
written and `validate_sim` refuses a block whose count is zero. It is NOT a bucket axis
in `net_change.forge` and NOT excluded from a pod's null: the control showed the games
are the same games, and the tag exists so two runs of one configuration under two jars
are two paths and a reader knows whether a record's draw facts are measured or absent.
**The hand, read exactly** (`parse.hand_facts`, same day). A record played under the
patch carries `analysis.seats[*].hand`: `library_to_hand` from turn 1 on (the deal and
the mulligans are before turn 1 and excluded — the control game reads 6 for the seat on
the play and 7 for the draw, one per own turn), `end_of_turn_size` per own turn,
`empty_own_turns`, `own_turns_without_land_drop`, `missed_land_drops_with_land_in_hand`
(a FLOOR: a card in hand is a land only if some seat played it as one in the run), and
`hand_at_end` with the turn each card arrived. With our deck's mana values
(`forge.cmc_map`) every card also gets `castable_uncast` — own turns it ended in hand
with at least that many lands on the battlefield, lands only, a floor — merged into
`engine_casts.by_card` beside `cast`, and `engine_casts.held_while_castable` lists the
cards held on two or more such turns and cast at most once: `engine_casts`'s inferred
"held and never cast" made exact, and printed as HELD WHILE CASTABLE (MEASURED): goblin-storm kept Goblin Bombardment and Great Train
Heist in its opening hand and still held both at turn fourteen. A plain record has no
`hand` key and its `limits` sentence about card advantage is unchanged, so every record
on disk re-analyses to the same bytes; a patched record's `limits` says what the hand
facts are and what the floor is. Still not answered: draw-engine UPTIME, which needs a
predicate for "repeatable draw source" over the arrivals now logged. The spike's scripts and logs are in the session scratchpad (`telemetry/noise_floor.py`,
`telemetry/one_game.py`, `noise_floor.json`).

## Artifacts and where they live

```
data/opponents/<slug>/decklist.txt, cards.json     authored lists for your pod (fetch-deck works)
data/decks/<slug>/sim/<run-id>.json                 TRACKED: the aggregate + meta (forge version,
                                                     deck + opponent shas, N, wall, assumptions)
data/decks/<slug>/sim/logs/<run-id>/*.log           gitignored: the raw games (exactly regenerable when seeded)
data/decks/<slug>/sim/scenarios/*.json               gitignored: lifted boards awaiting a question; `--stack` promotes
~/.mana-map/forge/                                  the engine, outside the repo
```

A run id is
`<opponents>-n<N>-<short sha of all decklists>-s<seed>[-me<profile>]-pod<profile>-c<clock>`,
built by `forge.run_id_for` — a real one on disk:
`giada-angels-vs-baylen-tokens-vs-abaddon-n120-996adb84-s573917060-podExperimental-c600.json`
(`me<profile>` is omitted when our seat is Default, which it normally is).
**The seed, both AI profiles and the clock are in the id on purpose**: each one changes
what the games ARE, so two runs that differ in any of them must not collide. Re-running the
same configuration after a swap is a new run; the old one stays — it is history, like a
prescription.

## Phases

| | | ships |
|---|---|---|
| **S0** | this document + the spike (done) | — |
| **S1** ✅ | `src/manamap/sim/forge.py` — `.dck` conversion, run, N across JVMs, log capture; `manamap pilot simulate <slug> --vs <opp>… --games N [--jobs J] [--clock S] [--list] [--dry-run]` | **done**: the harness, a `forge` pytest marker (opt-in, one real game), and the first tracked run — `data/decks/radagast/sim/edgar-vampires-vs-yawgmoth-swarm-vs-heliod-n8-dfd75e54.json`: 8 four-seat games, 404 s on 4 JVMs (~50 s/game under contention, not the solo 30 s), radagast 0 · edgar 4 · yawgmoth 2 · heliod 2, mean round 21.8 (global turn 43.1). **Two things the first run corrected**: Forge's `Game Outcome: Turn N` is the winner's own turn count (a ROUND), not the global turn — the record carries both; and an alternate win condition prints `has won due to effect of '…'`, not `has won because` — two Approach of the Second Sun wins read as draws until matched. The record carries `won_by` now |
| **S2** ✅ | `src/manamap/sim/parse.py` — events → per-game facts → aggregates with CIs (Wilson for rates, normal for means); the run record gains `analysis` + compact per-game rows; `simulate --analyze <run>` re-derives from kept logs; `validate-sim` re-proves the tracked analysis against the logs where they exist and form-checks where they do not; `deck-info` gets a `simulated` panel | **done.** Token figures are two, each with its limit named in `analysis.limits`: `token_resolutions` (creation abilities that resolved — blind to X and doubling) and `tokens_observed` (distinct ids that attacked/blocked/dealt combat damage — a token that sat is invisible), plus `token_damage_share`, `tokens_chumped`, and our seat's **cumulative combat damage by round** — the shape of the kill. Seat attribution is learned from assignment/land lines, never assumed; `eliminated_by` is the controller of the last damage source before the life line that crossed zero, null when never seen acting. **One bug the fixture caught**: the seat pattern `\S+` swallowed the comma after an `Activator:` tag and mis-attributed every token resolution to the active seat |
| **S3** ✅ | `data/opponents/<slug>/` + `manamap pilot fetch-opponent "<commander>" [--as slug]` (`sim/opponents.py`, EDHREC's average deck through its JSON endpoint, `source.json` for provenance); the harness resolves an opponent before a deck of the same name | **done.** The pod as dictated: **giada-angels** (Giada, Font of Hope — angels + anthems), **abaddon** (read from dictation as "Abigail"; best guess, flagged in its `source.json`), **baylen-tokens** (Baylen, the Haymaker), **vito** (Vito, Thorn of the Dusk Rose). All four load in Forge. First tracked table: `giada-angels-vs-baylen-tokens-vs-vito-n20-…-s1451665738` — 20 seeded games, 487 s on 4 JVMs: **radagast 0 · Giada 11 · Vito 9 · Baylen 0**, `win_rate_ci95` [0, 0.161], mean round 17.6. Giada deals 79 combat damage per game and eliminates radagast 9 of 20; radagast's cumulative curve flatlines at 12.5 by round 9 (45.6 against its own stablemates). **A limit the run exposed**: Vito wins 9 on 7.0 combat damage per game — his kills are life LOSS, which the damage parser cannot see (only `Life:` lines do); `eliminated_by` still attributes through the last damage source and is wrong for a drain kill. Named in `analysis.limits`, fixed in S5 |
| **S4** ✅ (see below) | `sim/bridge.py` + `manamap pilot sim-scenario <slug> <run> --game G --turn T [--step S] [--stack]`; `pilot/game_state.py` (the v2 vocabulary + form check); `validate-stack` and `scenario-facts` take v2; `--seed` in the harness (found after the spike) | **done.** A board lifted at a CR step: life exact, lands exact with tapped-since-last-untap, cast permanents from their resolve lines (creature `X - Creature P / T`, permanent bare `X`, spell `X (id) - …` is not one, a countered cast never enters), removal by id, Morph → the card it was on `has unmorphed`, tokens from first use with `tokens_unobserved_resolutions` sizing the gap, a commander's logged exit read as `command` (Forge prints the exit before the CZ replacement; later casts confirm), hand as `{unknown: n, estimate: true}`; every approximation in `extras.reconstruction_notes`; `question` empty on purpose and the preflight says so until the pilot poses one and a stack/action. Measured on the real game: the AI unmorphed in its upkeep, not its main — the test had the cut wrong, the bridge did not |
| **S5** ✅ | `eliminated_how` (damage vs life loss) and drain attribution in the parser; `sim:runs` cache input on `deck-diagnosis` and `prescription:<id>`; the doctor and skeptic charters read run records with interval, N and the AI caveat | **done, minimal by choice.** A separate prose "sim debrief" was not built: the run record's `analysis` already IS the debrief of a simulated campaign, `deck-info` shows it, and reading it into advice is the doctor's job under `/prescribe` — a fourth agent writing prose about an aggregate would be the magazine coming back. Measured after the fix: radagast eliminated by Vito 5 times (was 2), 6 of 16 attributed eliminations by life loss |

S1 and S2 are one session each. The first real question to put through the whole chain is
the one the log will have raised by then.


## The patch set grows an `ai` class: `SacOutlet` for a sacrifice-cost mill ability (2026-09-30)

The formatter patch was observational. The second patch is not, and the pipeline says so:
`data/forge_patches/` now registers a SET of classes, each with a `kind` — `log` for
`GameLogFormatter.java`, `ai` for `MillAi.java` — the jar is built from all of them, the
run id's `-tl<sha8>` is over the set, the record's `telemetry.classes` lists them with
their kinds, and `net_change.forge` buckets on the set sha, because a set with an `ai`
class changes how the AI plays.

**Why an engine patch rather than a hint.** Altar of Dementia in Edgar is a free outlet:
its job is to turn a doomed body into a Blood Artist trigger, and the mill is incidental.
Forge's `MillAi` has no aristocrat path (only `PumpAi` and `CountersPutAi` do), and its
own targeting gate computes `X` — the sacrificed creature's power — BEFORE any creature is
chosen, reads 0, and refuses every target. Measured on the hinted 20-game replay: **32 of
our own permanents went to the graveyard while the Altar sat on the battlefield across six
games, and it was activated 0 times.** A card hint cannot reach that; a preference alone
measured nothing.

**What `AILogic$ SacOutlet` does.** Fires when a creature of ours other than the source
is marked `SacMe` or is one the engine's own `ComputerUtil.shouldSacrificeThreatenedCard`
says will die this turn and is not dangerous to sacrifice in combat; aims the mill at the
legal opponent with the thinnest library; any phase, because it is reactive. The cost is
paid through the engine's normal `SacCost` path, which prefers the THREATENED creature
before the profile's default fodder — so the Altar hint carries no `AIPreference` on
purpose. Ten lines of Java, compiled beside the formatter.

**Measured** (same seed, twenty games at standard-v3): see the record tagged
`-tlbeb0c66d` and the sacrifice table in `docs/gotchas-bench.md`.


## Two more `ai` classes: `Deflect` and `Protection` (2026-09-30)

The pilot: "Teferi's Protection is a legit amazing card that can save boards and games —
the fact both of these are 0 is a HUGE red flag." The measurement agreed: over Edgar's four
telemetry passes (80 games) Deflecting Swat was held while castable on 59 own turns and
cast 0 times, with **17 opposing spells or abilities aimed at our seat or our permanents**
while it sat in hand; Teferi's Protection 29 turns, cast 0. Neither is a hint problem.

- **Deflecting Swat.** `ChangeTargetsAi` "can't otherwise play this ability" (its only
  logic is the Spellskite magnet), and worse, `PlayerControllerAi.chooseNewTargetsFor`
  returned `null` — "AI currently can't do this" — so a redirect the AI did cast would have
  changed nothing. Two patches: `AILogic$ Deflect` fires when the top of the stack is an
  opponent's targeted spell or ability aimed at us or at something we control and there is
  somewhere else legal to send it; the new-target chooser sends it AWAY from us — the
  caster's best permanent first, then the caster, then another opponent's best, never back
  onto anything of ours — carrying a divided allocation across when the spell has one.
- **Teferi's Protection.** `EffectAi` casts an Effect spell only under a logic it
  implements, and none fit a protection spell (the earlier `Fog` hint covered lethal combat
  only). `AILogic$ Protection`: cast against an opponent's board wipe on the stack
  (`DestroyAll`, `DamageAll`, `ChangeZoneAll`, `SacrificeAll`) when we have two or more
  creatures to lose; against removal on the stack aimed at our commander; against a spell
  that would take our life to zero; or at the opponent's declare-blockers when combat is
  lethal.

`data/forge_patches/` registers five classes now — one `log`, four `ai` — one jar, one
patch-set sha in every run id (`-tl43a8b062`), and `net_change.forge` buckets on it. The
jar carries every class javac emits for a patched source (siblings ride with their
primary), and a two-game smoke under it ran clean before anything was measured.

## The cast preflight: `forge-cast-check` (2026-10-01)

The drain-v1 branch arm (200 games) was the measurement that made this a tool: Toxic
Deluge, unflagged on 2026-09-30 and staged as the deck's one sweeper, was **drawn 28
times and cast 0**, held at game end, never discarded. The scan row carried the AI flag
and "unflagged" was read as "castable". It is not: `AI:RemoveDeck:All` is one filter, and
each API's AI class can refuse a card for reasons of its own. Deluge's script has no
`IsCurse$`, so `PumpAllAi` treats a -X/-X sweep as a pump of OUR creatures, and its X is
`Count$xPaid` — priced at 0 before the life is paid, so even the curse branch would read
"-0/-0 kills nothing". The same two defects Vish Kal had, on a different API, found after
a night of games instead of before.

`forge-cast-check <slug> --card NAME` builds a two-seat shell — the deck's own commander
over `--copies` of the card, the deck's cheapest spells as filler (a sweeper needs
creatures to see, an outlet needs fodder) and basics of the card's colours — and plays
`--games` short games against one named seat under the jar and the pilot profile
`simulate` would use. It counts from the telemetry hand facts: drawn, cast, activated,
discarded, castable-and-uncast own turns, held at game end, and prints one verdict:
PLAYED (with the counts), HELD (castable in N games, cast 0 — a hint or a patch before any
branch), or NOT DRAWN / inconclusive. It measures nothing about the card's value. The rule
it enforces: every add a branch objective depends on being cast or activated runs this
first, and the result goes in the stage `--why`. Every shell's log is kept (2026-11-04) under
`<deck or branch>/sim/logs/cast-check/<stamp>/<card stem>.log`, inside the `sim/logs/` the repo
already gitignores, so a surprising verdict can be re-read rather than replayed.

**The gate (2026-10-01, the same day, after Bastion of Remembrance read CAST-LATE in the
same arm — cast in 10 of 30 games it was drawn, castable on 48 turns).** The pilot: "no
more finding out after hours of running that the cards aren't firing … measure twice cut
once." Four pieces:
- `forge-cast-check <slug> --branch B --adds --write` runs one shell per card the branch
  ADDS (`deck_branch.diff`, copies that rose included), `--jobs` at a time, and writes
  `branches/B/cast_proofs.json`: per card the counts (`triggered` joined them — "cast" is
  not enough for a card whose job is its trigger), one of five verdicts (PLAYED /
  CAST-LATE / HELD / UNPLAYED / NOT DRAWN), the CLASS read off the card's installed script
  (`cast_check.diagnose`: `removedeck-all`, `x-priced-before-cost`, `no-iscurse`,
  `no-ai-logic`, `permanent-cast-priority`, or `unknown` — never a guess; a Java patch the
  installed jar carries is credited, so Vish Kal reads clean under PumpAi) and its remedy.
  The file is stamped with the harness — overrides sha, pilot profile and its content sha,
  patch set, jar — and a row PLAYED under the same tuple is kept rather than re-run. The
  validator (`validate-cast-proofs`) holds it to form; `deck_status.VALIDATED` and the
  fleet sweep gate it.
- `simulate <slug>@B` REFUSES before a JVM starts when any add is HELD, CAST-LATE or
  unproven under the harness the run would stamp — a proof under another tuple is
  unproven, like a goldfish figure under another `model_version` — naming the card, the
  class and the command; `--anyway` runs it and the record's `cast_proofs` block names the
  slots as FLOORS (`validate-sim` refuses a record that ran unproven without it).
- `net-change` prints CAST PROOFS in its preflight and on THE REAL TABLE, reads the
  branch's own arms post hoc too (`_cast_proofs_from_runs`: a record's gate block, else
  an add in hand and never cast in `engine_casts`), marks the objective's RESULT `FLOOR
  (n add(s) held)`, and freezes the reading in `harness.cast_proofs` so `propose` copies
  it into the decision. `deck-info` NEXT names the check ahead of `simulate`; `deck-branch
  stage` warns, never refuses — the gate is at the expensive step.
- The Deluge remedy itself (an `IsCurse$` hint plus a PumpAllAi patch pricing X) and the
  cast-priority hint Bastion / Anointed Procession / Sanguine Bond need are harness
  changes and wait for drain-v1 to decide; each is proven with the same shell first.

## A sixth `ai` class and a third hint kind: Vish Kal's -X/-X (2026-09-30, evening)

`kills_by_ability` read 0.00–0.05 a game on every Edgar record while the sacrifice half
of Vish Kal activated 29–30 times a pass: the AristocratCounters logic fed him counters
and nothing ever spent them. Two causes, read from the 2.0.14 source and both needed:

- **X is priced before it exists.** The ability is `NumAtt$ -X | NumDef$ -X` with
  `SVar:X:SVar$CostCountersRemoved`, and the engine sets `CostCountersRemoved` only when
  the cost is PAID (`CostRemoveCounter.payAsDecided`). `PumpAi.checkApiLogic` evaluates X
  first, reads 0, and refuses any X pump whose amount is zero. `data/forge_patches/
  PumpAi.java` prices X as the counters a `SubCounter<All/…>` (or numeric) cost paid from
  the source would remove right now — the number `AiCostDecision` pays for `All` — and
  leaves the rest of the logic to decide: `getCurseCreatures` keeps only creatures the
  -X/-X would kill, `useRemovalNow` decides now or later.
- **The script never says it is a curse.** `SpellAbility.isCurse()` is `hasParam("IsCurse")`
  and the card author left it off (72 of the 95 -X/-X Pump lines in the corpus carry it),
  so even with X priced the AI would look for one of OUR creatures to "pump". The third
  hint kind, `ability_params` (`forge_pilot.HINT_KEYS`), appends `| IsCurse$ True` to the
  named ability line; one hint per (card, ability), so Vish Kal carries two.

Measured on an eight-game two-seat shell (Vish Kal commanding 62 cheap W/B creatures
against giada-angels, seed 4343, profile mm-edgar-vampires, zero AI timeouts): under the
patched jar the removal fired **3 times, each one killing an Angel** (Resplendent Angel
-7/-7, Emeria Shepherd -5/-5, Archangel of Tithes -6/-6); under the pristine jar with the
same hint, **0**. The patch set is `c22ecaf3328d` and the card overrides `8c347642bcf0`
(Toxic Deluge unflagged in the same pass); every Edgar record before this is a different
bucket, which is the point of the harness pin in the drain-v1 plan.


## The drain axis and the threat axis, measured (2026-09-30)

The pilot's brief for Edgar is two sentences: life gain / life drain as the ENGINE, and big
scary vampires with every way to hurt people. Until today the record measured the cost side
of that plan and none of the identity: a Blood Artist trigger is life LOSS, which no damage
total sees, and a 12/12 lifelinker connecting reads the same in `combat_damage_dealt_to_players`
as twelve 1/1 tokens. Five figures now ride in every seat block, from lines the shipped log
already carries, each with its definition and its floor in `analysis.limits`:

| figure | what it counts | attribution | floor / ceiling |
|---|---|---|---|
| `drain_dealt` | an opponent's life loss that was not damage | the seat whose life-loss ability resolved last this turn — the elimination attribution's own rule | FLOOR: an unread resolve line or a later ability credits nobody |
| `life_gained_by_source` | life gained, split lifelink / trigger / other | the line before the gain: our combat damage → lifelink, our resolve → trigger | attribution by adjacency, the total exact |
| `combat_damage_by_keyword`, `evasive_damage_share` | our combat damage to players by the source's printed evasion keyword | `cards.json` keywords, so OUR seat only; absent elsewhere | printed keywords only — a granted flying reads as ground |
| `biggest_hit` | the largest single-source combat damage event to a player, and its card | exact | one event, one source |
| `kills_by_ability` | opposing permanents that left the battlefield directly after one of our activated abilities resolved | the last resolved activation this turn; any event in between breaks it | CEILING per card: a permanent dying anyway is counted |
| `extra_draw_per_turn` (the draw axis, same day) | Library → Hand moves beyond one natural draw per own turn (none for turn 1 on the play), over own turns | exact, from the telemetry patch's owner-bearing zone lines | TELEMETRY RECORDS ONLY — a plain record has no `hand` and the axis is absent, never zero |
| `empty_hand_turns` | own turns that ended with zero cards in hand | exact, same source | telemetry records only; LOWER is better |

The last two are the pilot's oldest Edgar complaint — "running out of steam post turn 7/8
... trying to rebuild with 1 or 2 cards (or zero) in hand" — read from `hand_facts` per
game: the champion at the pinned harness holds 1–2 cards at the end of its own turns from
turn 5 on. Hand size at a fixed turn is deliberately NOT an axis: only 3–6 of 20 games
reach our eighth own turn, so it would be read over the games the deck already survived.
Every one is a Forge objective axis a branch can be aimed at — `forge.drain_dealt`,
`forge.life_gained`, `forge.biggest_hit`, `forge.evasive_damage_share`,
`forge.kills_by_ability`, `forge.extra_draw_per_turn`, `forge.empty_hand_turns` — with the
interval on the difference and an MDE in `net_change`'s endpoint table, so drain-v1's objective can finally be stated on the axis the pilot means
instead of win rate standing in. Every tracked record with logs on disk was re-derived to
carry them (the catalog marks them PUBLISHED, and the catalog test holds every record to it);
a record whose logs are gone keeps its old block and says nothing about them.
