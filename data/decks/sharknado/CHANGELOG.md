# sharknado — the change log

Rendered by `manamap pilot history sharknado --write` from the branches, their studies and their measurements; one entry per merge, oldest first. Edit nothing here.

## unversioned · budget-v1 · merged 2026-09-14

- **Kind:** not stated · **opened** 2026-09-14 from V2
- **Started from:** THE CART CAME BACK AT $2,464.64 AND FOUR CARDS WERE 77% OF IT: Volcanic Island $725.35, Tundra $475.00, Wheel of Fortune $318.00, Plateau $304.00 — $1,822.35, all Revised-era and moderately played. The pilot's line is under $1,000. Cutting…
- **The change:** 6 swap(s)
  - Volcanic Island → **Thundering Falls**: $725.35 for the only dual that genuinely hurts to lose — U/R is six deep and both colours are load-bearing. Thundering Falls keeps the ISLAND MOUNTAIN types, which is the point: only 7 of 36 lands ca…
  - Tundra → **Irrigated Farmland**: $475.00 for the twelfth source of a SPLASH. Only three cards in the 100 carry a W pip — Shabraz, Astral Drift, Smothering Tithe — and mana_analysis already reads W at 0.962 on-curve against U's 0.804…
  - Plateau → **Glittering Massif**: $304.00 for the seventh source of the same splash. Glittering Massif keeps MOUNTAIN PLAINS and cycles for {2} — again a discard and a draw the dual could not provide. Trap avoided: Prairie Stream and…
  - Wheel of Fortune → **Magmakin Artillerist**: $318.00, and engine.json measures ignition at 94.7% by turn six across 17 cards — it is explicitly NOT the bottleneck. The one declared single point of failure is 'a second per-discard DAMAGE source'…
  - Wheel of Misfortune → **Queen Kayla bin-Kroog**: The only wheel the model does not read as a wheel, and correctly: only the player who bids LOWEST discards and redraws, so it may never wheel you. Queen Kayla is asymmetric, discards, and is REPEATAB…
  - Ceremonial Knife → **Anje's Ravager**: THE BIGGEST SINGLE-CARD RESULT MEASURED ON THIS DECK: +1.739 on damage_8 against an MDE of 0.695, two and a half times the threshold, and it clears that bar in 13 of the 15 slots swept. {2}{R}, attac…
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 3 row(s) better, 12 worse, 1 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)

## v1.0.1 · shelter-v1 · merged 2026-09-21

- **Kind:** not stated · **opened** 2026-09-21 from V3
- **Started from:** Shelter for Astral Drift, a one-card patch on the sleeved v1.0.0. Protection reads 3 copies against a 5-7 target and ALL THREE are permanents that must survive a turn or be equipped first, so the deck has no instant-speed protection at all…
- **The change:** no staged swaps recorded (a whole list, or cardboard first)
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 2 row(s) better, 11 worse, 3 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** Shelter for Astral Drift, a one-card patch on the sleeved v1.0.0. The deck has no instant-speed protection and protection reads 3 against a 5-7 target. Shelter answers targeted removal on a commander at instant speed AND draws, which Shabr…

## unversioned · basic-island-v1 · merged 2026-09-22

- **Kind:** not stated · **opened** 2026-09-22 from V4
- **Started from:** Gleaming Bastion's W/U mode is gated on controlling a basic land; the deck runs zero basics, so it makes coloured mana only on the turn it enters and is a colourless land thereafter. Test a basic Island in its place. EVIDENCE IS mana-analy…
- **The change:** 1 swap(s)
  - Gleaming Bastion → **Island**: Bastion's coloured mode requires a basic land the deck never controls; a basic Island makes U unconditionally every turn and switches on the Island-gated lands.
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 2 row(s) better, 11 worse, 3 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)

## unversioned · swords-v1 · merged 2026-10-01

- **Kind:** not stated · **opened** 2026-10-01 from V5
- **Started from:** A PATCH (one swap): Stromkirk Noble out, Swords to Plowshares in. The Noble is a builder-filled slot (components castability 1.0, curve 1.0, similarity 0.78, synergy 0.33, EDHREC 0.08, combo 0; alternates within 0.004) with no relation to…
- **The change:** 4 swap(s)
  - Stromkirk Noble → **Swords to Plowshares**: Noble: filler by the build plan's own components (no combo, synergy 0.33, EDHREC 0.08), cast 15 times in 120 games, no game decided by it. Swords: the deck's first answer to a resolved permanent (int…
  - Decree of Silence → **Negate**: APPLIED IN PAPER by the pilot, 2026-10-01. Decree is EIGHT mana for three counters and its cycling mode is a six-mana Cancel; over 120 games at standard-v3 Forge cast it 7 times, cycled it 2 and DISC…
  - Gossip's Talent → **Mask of Memory**: APPLIED IN PAPER. Gossip's Talent is a filler slot by the builder's own score — 20% of it came from anything about THIS deck — and all three levels are wrong here: surveil feeds a graveyard plan the…
  - Marketback Walker → **Marauding Mako**: APPLIED IN PAPER. Marketback Walker is a 0-mana X/X that enters with X counters and costs {4} per counter after that, and draws on death for each — a mana sink in a deck that wants its mana for wheel…
- **Research:** no study on this branch
- **Tested:** never measured by the goldfish — the merge records a list
- **Mana tune:** none recorded (before the gate of 2026-12-09)

## v1.2.0 · momentum-v1 · merged 2026-10-06

- **Kind:** not stated · **opened** 2026-10-02 from V6
- **Started from:** wheels-v1 and rituals-v1 combined, by the pilot's call 2026-10-02: the six swaps share no card and one feeds the other. Three slots outside both commander axes (Kefnet, Waterbender, Silent Hallcreeper) become cheap punishers of the opponen…
- **The change:** 6 swap(s)
  - Waterbender Ascension → **Razorkin Needlehead**: draws only on the fourth combat hit (tax-v1: card value +0.000) -> 1 damage to an opponent for every card they draw
  - Kefnet the Mindful → **Scrawling Crawler**: one card per {3}{U}, no discard, a body that acts only at seven cards (Forge: 9 activations in 120 games) -> everyone draws each upkeep and each opponent loses 1 per draw
  - Silent Hallcreeper → **Faerie Mastermind**: at most one draw, ever, on a combat hit -> draws whenever an opponent draws their second card in a turn, which every wheel does
  - Generous Plunderer → **Mana Geyser**: one Treasure an upkeep that also hands an opponent one -> a ritual that reads every opponent's tapped lands
  - Treasure Map → **Jeska's Will**: three Treasure after three turns of {1}-and-tap -> red mana equal to an opponent's hand (a wheel just gave them seven) and impulse three
  - Enduring Curiosity → **Teferi's Protection**: combat-gated draw, cast 4 times in 120 Forge games -> the commanders survive the wrath aimed at them
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 1 row(s) better, 12 worse, 3 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** The pilot's call 2026-10-04: an upgrade. Six swaps that put both commanders' plan in every slot. Forge 200/arm at standard-v3: win 0.097 -> 0.155 (+0.058 [-0.016, +0.130], inconclusive on the rate; MDE 0.115), drain_dealt 0.6 -> 2.9 (+2.28…

## v1.3.0 · torbran-v1 · merged 2026-10-19

- **Kind:** not stated · **opened** 2026-10-11 from V7
- **Started from:** try: trade — partial — the model cannot fully see Collective Defiance, so its rows are silent about it; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Mana Geyser assumes 50% of opponents' lan…
- **The change:** 22 swap(s)
  - Winds of Change → **Collective Defiance**: try: trade — partial — the model cannot fully see Collective Defiance, so its rows are silent about it; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); M…
  - Whirlpool Warrior → **Fateful Showdown**: try: trade — partial — the model cannot fully see Collective Defiance, so its rows are silent about it; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); M…
  - Mindless Automaton → **Torbran, Thane of Red Fell**: try: trade — partial — the model cannot fully see Collective Defiance, so its rows are silent about it; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); M…
  - Vanguard Suppressor → **Lae'zel, Vlaakith's Champion**: try: trade — partial — the model cannot fully see Mask of Memory, so its rows are silent about it; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Mana G…
  - Mask of Memory → **Alhammarret's Archive**: try: trade — partial — the model cannot fully see Mask of Memory, so its rows are silent about it; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Mana G…
  - Exotic Orchard → **Command Beacon**: try: trade — partial — the model cannot fully see Mask of Memory, so its rows are silent about it; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Mana G…
  - Sticky Fingers → **Boros Charm**: try: trade — partial — the model cannot fully see Archangel of Thune, Campfire, Mind's Eye, so its rows are silent about them; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the tim…
  - Currency Converter → **Campfire**: try: trade — partial — the model cannot fully see Archangel of Thune, Campfire, Mind's Eye, so its rows are silent about them; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the tim…
  - Ominous Seas → **Incendiary Command**: try: trade — partial — the model cannot fully see Archangel of Thune, Campfire, Mind's Eye, so its rows are silent about them; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the tim…
  - Mana Geyser → **Big Score**: try: trade — partial — the model cannot fully see Archangel of Thune, Campfire, Mind's Eye, so its rows are silent about them; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the tim…
  - Seachrome Coast → **Stormcarved Coast**: try: trade — partial — the model cannot fully see Archangel of Thune, Campfire, Mind's Eye, so its rows are silent about them; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the tim…
  - Adarkar Wastes → **Training Center**: try: trade — partial — the model cannot fully see Archangel of Thune, Campfire, Mind's Eye, so its rows are silent about them; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the tim…
  - Skycloud Expanse → **Frostboil Snarl**: try: trade — partial — the model cannot fully see Archangel of Thune, Campfire, Mind's Eye, so its rows are silent about them; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the tim…
  - Mystic Gate → **Spectator Seating**: try: trade — partial — the model cannot fully see Archangel of Thune, Campfire, Mind's Eye, so its rows are silent about them; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the tim…
  - Calciform Pools → **Riverglide Pathway // Lavaglide Pathway**: try: trade — partial — the model cannot fully see Fevered Visions, March of Swirling Mist, Silence, Snapback, Teferi's Protection, so its rows are silent about them; Smothering Tithe's Treasure assum…
  - Reliquary Tower → **Mountain**: try: trade — partial — the model cannot fully see Fevered Visions, March of Swirling Mist, Silence, Snapback, Teferi's Protection, so its rows are silent about them; Smothering Tithe's Treasure assum…
  - Nimbus Maze → **Temple of Epiphany**: try: trade — partial — the model cannot fully see Fevered Visions, March of Swirling Mist, Silence, Snapback, Teferi's Protection, so its rows are silent about them; Smothering Tithe's Treasure assum…
  - Teferi's Protection → **March of Swirling Mist**: try: trade — partial — the model cannot fully see Fevered Visions, March of Swirling Mist, Silence, Snapback, Teferi's Protection, so its rows are silent about them; Smothering Tithe's Treasure assum…
  - Shelter → **Silence**: try: trade — partial — the model cannot fully see Fevered Visions, March of Swirling Mist, Silence, Snapback, Teferi's Protection, so its rows are silent about them; Smothering Tithe's Treasure assum…
  - Improbable Alliance → **Snapback**: try: trade — partial — the model cannot fully see Fevered Visions, March of Swirling Mist, Silence, Snapback, Teferi's Protection, so its rows are silent about them; Smothering Tithe's Treasure assum…
  - Containment Construct → **Spider-Man, New Champion**: try: trade — partial — the model cannot fully see Fevered Visions, March of Swirling Mist, Silence, Snapback, Teferi's Protection, so its rows are silent about them; Smothering Tithe's Treasure assum…
  - Drake Haven → **Fevered Visions**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds 4…
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 0 row(s) better, 16 worse, 0 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** the pilot plays it on printed proxies from 2026-10-19 and may order the cards; resilience is the fleet's lowest rating component and this branch carries the answers (Silence, Snapback, March of Swirling Mist) plus Torbran's multiplier

## v2.0.0 · voltron-v1 · merged 2026-10-24

- **Kind:** not stated · **opened** 2026-10-22 from V8
- **Started from:** The pilot, 2026-10-22: the main win con is 21 commander damage from EITHER commander, chosen by the board. Branched off finisher-v1 (which lost to the deck at olivers-table, 33/297 vs 45/299, by cutting the draw/discard/burn engine). Shabr…
- **The change:** 21 swap(s)
  - Yoshimaru, Beloved Companion → **Fiery Emancipation**: Forge 2.0.14 has no script for Yoshimaru; Fiery Emancipation triples damage from any source we control, a backup for both commander lines
  - Temur Battle Rage → **Fireshrieker**: Forge's AI held Temur Battle Rage castable on 8 turns and never cast it; Fireshrieker is double strike the AI equips
  - Bulk Up → **Genji Glove**: Forge's AI held Bulk Up castable on 9 turns and never cast it; Genji Glove is double strike plus an extra combat
  - Duelist's Heritage → **Blade Historian**: both-out pass: double strike for every attacker, so both commanders at once, in place of one target
  - Faerie Mastermind → **Kitsa, Otterball Elite**: both-out pass: a two-mana repeatable loot; each loot is a counter on both commanders and a ping to each opponent
  - Fevered Visions → **Teferi, Master of Time**: both-out pass: an instant-speed loot on every player's turn, in place of symmetric draw that fed only Shabraz and the table
  - Nimble Obstructionist → **Frantic Search**: both-out pass: draw two discard two untap three lands; held and discarded four times in the 40 games
  - Snapback → **Collector's Vault**: both-out pass: a repeatable loot whose Treasure pays the {R} trample or {W/U} flying activation
  - Swiftfoot Boots → **Karlach, Fury of Avernus**: the extra combat as a trigger: whenever you attack, untap the attackers, first strike, another combat; the AI held Relentless Assault castable 22 turns and never cast it (UntapAllAi plays it only aft…
  - Thought Vessel → **Knowledge Is Power**: both-out pass: creatures get +X/+X for cards drawn this turn, a wheel turn makes both commanders lethal; the tenth rock was surplus
  - Island → **Mountain**: try: no call — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds…
  - Irrigated Farmland → **Inspiring Vantage**: try: no call — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds…
  - Glacial Fortress → **Battlefield Forge**: try: no call — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds…
  - Sea of Clouds → **Needleverge Pathway // Pillarverge Pathway**: try: no call — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds…
  - Temple of Epiphany → **Mountain**: try: no call — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds…
  - Ashling's Command → **Tolarian Winds**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds 4…
  - Coldsteel Heart → **Reforge the Soul**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds 4…
  - Commander's Sphere → **Jace's Archivist**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds 4…
  - Shark Typhoon → **Glint-Horn Buccaneer**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds 4…
  - Floodfarm Verge → **Sunbillow Verge**: try: worse — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds 4…
  - Hallowed Fountain → **Clifftop Retreat**: try: worse — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Jeska's Will assumes an opponent holds 4…
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 0 row(s) better, 15 worse, 1 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** The pilot, 2026-10-24: proxies sleeved. Modal voltron — either commander wins on 21 commander damage. At olivers-table 300/arm: win rate a tie (-0.009 [-0.063, +0.048]); max commander damage on one defender 6.60 -> 9.36 (+2.76 [+0.89, +4.6…

## v2.1.0 · answers-v1 · merged 2026-10-26

- **Kind:** not stated · **opened** 2026-10-25 from V9
- **Started from:** The pilot, 2026-10-25: raise DeckCheck's DTI from 41 by fixing the weaknesses found after game 003 and DeckCheck's roast. One clean answer in the 99 (Swords), one counterspell (Negate), nothing for an enchantment, a planeswalker (Narset, P…
- **The change:** 19 swap(s)
  - Iroh's Demonstration → **Get Lost**: Real removal for a creature, enchantment or planeswalker (Narset); Iroh's is sorcery-speed and DeckCheck's weakest slot.
  - Karlach, Fury of Avernus → **Chaos Warp**: Any-permanent answer; the 99 had none.
  - Genji Glove → **Izzet Charm**: Counter, 2 damage or a loot that pays both commanders; Glove cost 3 + equip 3 and no proven stack used it.
  - Campfire → **Deflecting Swat**: Free with a commander out: protect the commander instead of recasting it under tax.
  - Khorvath's Fury → **Wheel of Fortune**: The same discard wheel two mana cheaper; still pays Brallin.
  - Alhammarret's Archive → **Mystic Remora**: A one-mana draw engine; every draw is a Shabraz counter.
  - Thundering Falls → **Otawara, Soaring City**: An untapped land with a bounce channel, for an always-tapped one.
  - Ferrous Lake → **Hallowed Fountain**: Untapped W/U fixing for a land that makes no colour on its own.
  - Key to the City → **Stubborn Denial**: A one-mana counter for noncreature spells, hard with a 4-power creature out (a grown commander); gives the opponent nothing, unlike An Offer You Can't Refuse's two Treasures.
  - Collector's Vault → **Ghostly Pilferer**: Sean: free instant-speed discard outlet, every card a Brallin ping; draws off commander casts
  - Talisman of Conviction → **Robe of Stars**: The pilot, 2026-10-25: one less mana rock. Robe of Stars ({1}{W}, equip 1) phases the equipped commander out with its equipment for {1}{W}, a sweeper answer for a voltron deck. Talisman of Conviction…
  - Silence → **Grand Abolisher**: The pilot, 2026-10-25: Silence does not belong. Grand Abolisher does Silence's job every turn (opponents cast nothing and activate nothing from artifacts, creatures or enchantments during yours) and…
  - Zephyr Boots → **Mary Read and Anne Bonny**: Sean: Boots only loots on connect; Mary Read loots every turn and is a body
  - Mask of Memory → **Jeskai Ascendancy**: Sean: Mask only loots on connect; Ascendancy loots on every noncreature spell (both commanders trigger) and untaps Mary Read
  - Chasm Skulker → **Ledger Shredder**: Sean: Shredder flies and loots (both commanders trigger); Skulker only grows on draws like Shabraz
  - Fireshrieker → **Shu Yun, the Silent Tempest**: Sean: instant-speed double strike every turn for {R/W}{R/W} off a noncreature spell, no equip
  - Lizard Blades → **Faerie Mastermind**: Sean: draws off each opponent's second card, three a wheel; Shu Yun covers double strike; Sorcerer Class kept for its mana
  - Champion's Helm → **Consecrated Sphinx**: Sean: two cards per opponent draw, ~42 on an all-player wheel with Shabraz out; Helm's protection is covered by Greaves, Regalia, Robe
  - Jeska's Will → **Magmakin Artillerist**: Jeska's Will is a 4th Game Changer (floor 4 with Consecrated Sphinx); Artillerist scales every wheel discard into damage to each opponent, doubling Brallin
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 1 row(s) better, 15 worse, 0 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** answers-v1: interaction and standing draw for the voltron shell — counters, removal, protection and card engines in for slow equipment and filler; Jeska's Will out for Magmakin Artillerist to hold three Game Changers (bracket 3); 19 swaps

## unversioned · powertune-v1 · merged 2026-10-27

- **Kind:** not stated · **opened** 2026-10-26 from V10
- **Started from:** Jarvis's pick from DeckCheck's PowerTune (2026-10-26): Razorkin Needlehead (per-opponent-draw damage, multiplies every all-player wheel), Change of Fortune (a finisher wheel that draws for every card discarded this turn), Currency Converte…
- **The change:** 2 swap(s)
  - Mystic Monastery → **Sea of Clouds**
  - Opal Palace → **Adarkar Wastes**
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 0 row(s) better, 15 worse, 1 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)

## v2.2.0 · sharks-v1 · merged 2026-10-27

- **Kind:** not stated · **opened** 2026-10-27 from V11
- **Started from:** The pilot, 2026-10-27: lift the pause to explore — inventory the deck, find the weakest slots, fit Shark Typhoon and Razorkin Needlehead, and fix the red mana distribution. Objective: the win route by T8 (51% on v2.1.1) up, without red on…
- **The change:** 4 swap(s)
  - Ghostly Pilferer → **Razorkin Needlehead**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Rhystic Study assumes each opponent casts…
  - Boros Charm → **Shark Typhoon**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Rhystic Study assumes each opponent casts…
  - Talon Gates of Madara → **Thundering Falls**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Rhystic Study assumes each opponent casts…
  - Cascade Bluffs → **Sundown Pass**: try: trade — high — every swapped card is visible to the model; Smothering Tithe's Treasure assumes opponents pay its tax 50% of the time (an authored rate); Rhystic Study assumes each opponent casts…
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 0 row(s) better, 14 worse, 2 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** The pilot, 2026-10-27: Razorkin Needlehead (Wheel + Needlehead + Torbran is 21 per opponent, rules-checked CR 121.2/603.2c/614.5) and Shark Typhoon (instant cycling that pays Brallin, Mako and Shabraz and leaves an X/X flying Shark), plus…

## v2.3.0 · draw-engine-v1 · merged 2026-11-05

- **Kind:** not stated · **opened** 2026-11-04 from V12
- **Started from:** Pilot, 2026-11-04: the deck spends cards faster than it replaces them. A place to experiment with steady card draw, wheel tutors and mana-to-cards sinks while the list stays high bracket three; he will play it before anything is merged.
- **The change:** 22 swap(s)
  - Embercleave → **Rush of Knowledge**: Pilot's approved package 2026-11-04: steady draw; a slow six-drop he has seen discarded becomes five cards, ten doubled, with Shabraz out.
  - Sorcerer Class → **Psychosis Crawler**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - Frantic Search → **Cathartic Reunion**: Pilot, 2026-11-04: version X. Cheap draw on turn three instead of a four-drop, so the early turns have a play.
  - Robe of Stars → **Mind Stone**: Pilot, 2026-11-04: version X. Early mana for the commanders; Robe is protection the goldfish cannot price, so this cut is his judgment.
  - Magmakin Artillerist → **Talisman of Progress**: Sean 2026-11-05: 'tighten and optimize that mana curve across colors, we need to be able to cast on curve to what we draw'
  - Ledger Shredder → **Thought Vessel**: Pilot, 2026-11-04: cheap mana test. A rock that also says no maximum hand size, so the hand limit stops costing cards.
  - Izzet Charm → **Shattered Perception**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - Stoneforge Mystic → **Heartwarming Redemption**: Pilot, 2026-11-04: an instant one-sided wheel that nets a card; Stoneforge lost Embercleave and Robe.
  - Inti, Seneschal of the Sun → **Mind Spring**: Pilot, 2026-11-04: agrees, having played her: 'just kind of middling'. Mind Spring turns any spare mana into cards.
  - Artist's Talent → **Xorn**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - Jeskai Ascendancy → **Gleaming Splendor**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - Knowledge Is Power → **Mirrormade**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - March of Swirling Mist → **Prosperity**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - Mary Read and Anne Bonny → **Zirda, the Dawnwaker**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - Mystic Remora → **Magus of the Wheel**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - Shu Yun, the Silent Tempest → **Borrowed Knowledge**: Pilot, 2026-11-04: 'this is the contender'. The combo package: three-card Tithe loops, mana sinks and one-sided wheels. Cuts proposed from a card-by-card reading on the corrected goldfish.
  - Mountain → **Scalding Tarn**: Sean 2026-11-05: 'tighten and optimize that mana curve across colors, we need to be able to cast on curve to what we draw'
  - Mountain → **Exotic Orchard**: Sean 2026-11-05: 'tighten and optimize that mana curve across colors, we need to be able to cast on curve to what we draw'
  - Spectator Seating → **Flooded Strand**: Sean 2026-11-05: 'tighten and optimize that mana curve across colors, we need to be able to cast on curve to what we draw'
  - Glittering Massif → **Arid Mesa**: Sean 2026-11-05: 'tighten and optimize that mana curve across colors, we need to be able to cast on curve to what we draw'
  - Sundown Pass → **Ferrous Lake**: Sean 2026-11-05: 'tighten and optimize that mana curve across colors, we need to be able to cast on curve to what we draw'
  - Command Beacon → **Polluted Delta**: Sean 2026-11-05: 'tighten and optimize that mana curve across colors, we need to be able to cast on curve to what we draw'
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 3 row(s) better, 11 worse, 2 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** The pilot, 2026-11-05: going in; proxies printed and sleeved today; merge only after he places the card order

## v3.0.0 · shabraz-v1 · merged 2026-11-10

- **Kind:** not stated · **opened** 2026-11-06 from V13
- **Started from:** The pilot, 2026-11-06, after log 007 (v2.3.0 felt clunky, slow, brittle, convoluted): Sharknado becomes a Shabraz-first theme deck. Roughly 80% of lines go through Shabraz. Pure card draw grows him, and he is protected the moment he lands…
- **The change:** 24 swap(s)
  - Borrowed Knowledge → **Jace's Archivist**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Cathartic Reunion → **Brainstorm**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Fateful Showdown → **Island**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Heartwarming Redemption → **Talisman of Conviction**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Incendiary Command → **Esper Sentinel**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Jace's Archivist → **Enduring Curiosity**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Shattered Perception → **Shang-Chi and the Ten Rings**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Tolarian Winds → **Sokka, Lateral Strategist**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Prosperity → **Willie Lumpkin, Postman**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Gleaming Splendor → **Boros Signet**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Lightning Greaves → **Swiftfoot Boots**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Thought Vessel → **Slip Out the Back**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Mirrormade → **Mask of Memory**: try: trade — partial — the model cannot fully see Brainsurge, Champion's Helm, Embercleave, Mask of Memory, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent…
  - Xorn → **Fellwar Stone**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Psychosis Crawler → **Island**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Razorkin Needlehead → **Time Reversal**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Faithless Looting → **Echo of Eons**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Zirda, the Dawnwaker → **Winds of Change**: try: trade — partial — the model cannot fully see Champion's Helm, Embercleave, Narset's Reversal, Sword of Feast and Famine, Sword of Fire and Ice, so its rows are silent about them; Smothering Tith…
  - Glint-Horn Buccaneer → **Shelter**
  - Idyllic Tutor → **Archmage Emeritus**
  - Mind Spring → **Valeria Richards, Precocious**
  - Marauding Mako → **Lizard Blades**
  - Rielle, the Everwise → **Fireshrieker**
  - Rush of Knowledge → **Will of the Jeskai**
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 12 row(s) better, 3 worse, 1 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** Shabraz-first: one axis — card draw grows the flying shark, protected the moment he lands, made big and evasive; the wheel-and-burn engine traded away (pilot, 2026-11-06 after log 007; sleeved 2026-11-10)

## v3.1.0 · jaws-v1 · merged 2026-12-01

- **Kind:** not stated · **opened** 2026-11-14 from V14
- **Started from:** Sharks, Humans and Blood (pilot, 2026-11-14): more Sharks and Humans for Shabraz's flying and Brallin's trample, and a Blood-token line — a Blood activation discards (Brallin: counter, ping) and draws (Shabraz: counter, life), and Jaws pin…
- **The change:** 22 swap(s)
  - Gratuitous Violence → **Jaws, Relentless Predator**: swap Gratuitous Violence for Fiery Emancipation! seems like a no-brainer!!! (study 032)
  - Lae'zel, Vlaakith's Champion → **Fellwar Stone**: pilot 2026-11-14: a rock back for the slow start (ramp back to eleven), any colour to cover blue and red; the Seedshark's Incubators cost mana the deck needs early
  - Mind Stone → **Conspiracy Theorist**: pilot 2026-11-25 (study 013): 'I favor Conspiracy Theorist over Irencrag and would rather swap that for Voracious Greatshark than Irencrag' -- the Greatshark slot goes to Theorist; Pyromancer waits f…
  - Boros Signet → **Library of Leng**: Card 1 (2026-11-20, pilot approved; doctor + analyst, strategist dissented for Mariner): the branch ran zero no-maximum-hand-size effects beside five draw-sevens; Leng lets each wheel discard go on t…
  - Gemstone Caverns → **Delayed Blast Fireball**: pilot 2026-11-25 (study 017, the A-table pool): 'approve the smaller five' -- Delayed Blast Fireball for Kozilek's Return: an answer the A table needs
  - Fellwar Stone → **The Queen of Dale**: pilot 2026-11-25 (study 010): 'approve' -- the same two-mana Human token job, and every recruit is a draw for Shabraz and a discard for Brallin
  - Brotherhood Regalia → **Inti, Seneschal of the Sun**: pilot 2026-11-14: a Human: attacking discards a card (Brallin: counter and a ping) and gives an attacker a counter and trample; Regalia's evasion is redundant on a flying Shabraz
  - Hengegate Pathway → **Cascade Bluffs**: pilot 2026-11-14: land pass: white was three over, blue and red two short — a white-blue land for a blue-red one
  - Sunbillow Verge → **Temple of Epiphany**: pilot 2026-11-14: land pass: a white-red land for a blue-red one
  - Fireshrieker → **Unsettled Mariner**: Card 2 (2026-11-20, pilot approved; doctor + analyst; strategist wanted Mask of Memory cut, rejected as draw on the axis): a turn-two Human+Shark body for the raced-from-an-empty-board loss shape (00…
  - Torbran, Thane of Red Fell → **Big Score**: pilot 2026-11-25 (study 007): 'approve, Big Score for Torbran' -- draw two and two Treasure at instant speed for the artifact-token pillar; Torbran adds nothing to Shabraz
  - Esper Sentinel → **Monument to Endurance**: pilot 2026-11-25 (study 012): 'Monument for Esper Sentinel' -- on each discard a draw, a Treasure or 3 from each opponent; the Queen of Dale took Sentinel's trigger
  - Time Reversal → **Irencrag Pyromancer**: pilot 2026-11-25 (study 015): 'approve Pyromancer for Time Reversal' -- too many wheels, not enough permanents; Time Reversal's shuffle undoes Conspiracy Theorist
  - Reforge the Soul → **Longshot, Rebel Bowman**: pilot 2026-11-25 (study 016): 'I agree, it's an expensive wheel, I'm ok to cut it' -- noncreature spells cost one less (Typhoon earlier) and two to each opponent per noncreature spell
  - Negate → **Counterspell**: pilot 2026-11-25 (study 017, the A-table pool): 'approve the smaller five' -- Counterspell for Negate: an answer the A table needs
  - Stubborn Denial → **Mana Drain**: pilot 2026-11-25 (study 017, the A-table pool): 'approve the smaller five' -- Mana Drain for Stubborn Denial: an answer the A table needs
  - Winds of Change → **Venser, Shaper Savant**: pilot 2026-11-25 (study 017, the A-table pool): 'approve the smaller five' -- Venser, Shaper Savant for Winds of Change: an answer the A table needs
  - Echo of Eons → **Banishing Light**: pilot 2026-11-25 (study 017, the A-table pool): 'approve the smaller five' -- Banishing Light for Echo of Eons: an answer the A table needs
  - Valeria Richards, Precocious → **Ragavan, Nimble Pilferer**: yes, swap Valeria for Magus and push it
  - Archmage Emeritus → **Krang, the All-Powerful**: pilot 2026-11-25 (study 023): 'approve Krang for Archmage Emeritus' -- our draw-caused triggers fire twice; Inti stays
  - Talisman of Progress → **Generous Plunderer**: stage it for Talisman, next card coming...
  - Azorius Signet → **Ocelot Pride**: stage it for Azorius Signet, next card coming
- **Research:** study 001 — The pool for jaws-v1: which of the pasted cards goes in first, and what comes out — Library of Leng for Ceremonial Knife? → APPROVE (pilot, deck-doctor, data-analyst, rules-question): “approve!”
- **Research:** study 002 — Card two on jaws-v1: the one cut for Unsettled Mariner, or no change? → APPROVE (pilot, deck-doctor, data-analyst, rules-question): “approve! stage it and go to card three”
- **Research:** study 003 — Card three on jaws-v1: Narset, Jeskai Waymaster for Mask of Memory, or no change? → NO-CHANGE (pilot, strategist, rules-question, deck-doctor): “continue”
- **Research:** study 004 — Card four on jaws-v1: a ninth interaction card — Path to Exile for Talisman of Creativity? → DECLINE (pilot): “no change”
- **Research:** study 005 — Is jaws-v1 a better deck? The swap that decides it: Fiery Emancipation (triples all our damage, RRR) out for Jaws, Relentless Predator (Blo… → NO-CHANGE (pilot, strategist, deck-doctor): “but Jaws can ping off of Treasure too... not only blood, that's the value with Jaws.. Sharknado is a bit of a theme/gaga deck, so I like Jaws for the aesthetic…”
- **Research:** study 006 — Audit: things seem sideways. The strategy, in the pilot's words: land the shark, make it big through card draw, give humans flying (evasive… → OPEN
- **Research:** study 007 — Card one of the vision on jaws-v1: Big Score (instant, discard a card: draw two and make two Treasure) in for Gratuitous Violence (the old… → APPROVE (pilot, deck-doctor, strategist): “approve, Big Score for Torbran”
- **Research:** study 008 — Card two of the vision on jaws-v1: Tataru Taru (a tapped Treasure when an opponent draws off their turn, once a turn; draws on entry) in --… → DECLINE (pilot, deck-doctor): “no, I don't approve”
- **Research:** study 009 — Card three of the vision on jaws-v1: Leitmotif Composer (a Human Bard that draws on combat damage to a player; copies itself on a 5+ mana v… → NO-CHANGE (pilot, deck-doctor): “no change on Composer”
- **Research:** study 010 — Card four of the vision on jaws-v1: The Queen of Dale (a 2-mana Human; recruits -- loot, and a 1/1 Human Soldier on a nonland discard -- wh… → APPROVE (pilot, deck-doctor): “approve”
- **Research:** study 011 — Card five of the vision on jaws-v1: Pip-Boy 3000 (equipment; on attack: loot, a +1/+1 counter, or untap two lands) in -- and for what? → NO-CHANGE (pilot, deck-doctor): “no change on Pip-Boy”
- **Research:** study 012 — Card six of the vision on jaws-v1: Monument to Endurance (on each discard, a mode not chosen this turn: draw, a Treasure, or each opponent… → APPROVE (pilot, deck-doctor): “Monument for Esper Sentinel”
- **Research:** study 013 — Card seven of the vision on jaws-v1: Conspiracy Theorist (Human; on attack pay {1} and discard to draw; whenever you discard nonland cards,… → APPROVE (pilot, deck-doctor): “no, shark typhoon stays! it's 6 mana, the hope is that I can get it in earlier with Treasure... I favor Conspiracy Theorist over Irencrag and would rather swap…”
- **Research:** study 014 — Card eight of the vision on jaws-v1: Irencrag Pyromancer (0/4 Human; 3 damage to any target whenever you draw your second card each turn, o… → APPROVE (pilot, deck-doctor): “a counter target spell on a 5 CMC 5/5 body... it's bad... the only reason it's in is because it's a shark”
- **Research:** study 015 — Irencrag Pyromancer back in on jaws-v1 -- the pilot: 'consider something else for Irencrag' -- for what? (Not Shark Typhoon, the deck's nam… → APPROVE (pilot, deck-doctor): “approve Pyromancer for Time Reversal”
- **Research:** study 016 — Longshot, Rebel Bowman (Human; noncreature spells cost one less; two damage to each opponent on every noncreature spell) in -- to cast Shar… → APPROVE (pilot, deck-doctor): “I agree, it's an expensive wheel, I'm ok to cut it”
- **Research:** study 017 — The A-table pool (beyond single swaps): fill the interaction gaps the audit found -- a counter that hits creature spells, exile for any non… → APPROVE (pilot, deck-doctor, strategist, data-analyst): “approve the smaller five, then work card by card after that”
- **Research:** study 018 — Thraben Inspector (a W 1/1 Human; investigate on entry -- the Clue is a draw for Shabraz and a sacrificed artifact for Jaws) in -- the deck… → NO-CHANGE (pilot, deck-doctor): “no change, keep Bard; keep exploring”
- **Research:** study 019 — Ragavan, Nimble Pilferer (a 1-drop: Treasure and an impulse card on combat damage; dash) in for Magus of the Wheel (a 3-drop creature wheel… → APPROVE (pilot, deck-doctor): “approve Ragavan for Magus”
- **Research:** study 020 — Council's Judgment in for Teferi's Ageless Insight -- from the ranked list of the weakest cards left? → NO-CHANGE (pilot, deck-doctor): “no--as fun as Council's Judgement is, Teferi's Ageless Insight is doing WORK!!!! for shabraz!!!”
- **Research:** study 021 — Violent Eruption in for Windfall -- from the ranked list of the weakest cards left? → NO-CHANGE (pilot, deck-doctor): “no, no windfall is an amazing card in this deck jfc”
- **Research:** study 022 — Killmonger, Ruthless Usurper (a 3-mana Human with trample; on each hit the player sacrifices an artifact -- a Jaws ping -- and we make a Tr… → NO-CHANGE (pilot, deck-doctor): “you are right.. sokka is probably better than killmonger lolol”
- **Research:** study 023 — Krang, the All-Powerful (a draw-caused trigger of ours triggers an additional time: Shabraz two counters and two life per card, Smothering… → APPROVE (pilot, deck-doctor): “approve Krang for Archmage Emeritus”
- **Research:** study 024 — A tutor that finds Krang (an artifact creature) or Smothering Tithe (an enchantment) inside bracket 3 -- Enlightened Tutor is a Game Change… → NO-CHANGE (pilot, deck-doctor): “yeah I'm not sure long term plans for enduring curiosity is worth it”
- **Research:** study 025 — Zndrsplt, Eye of Wisdom (flip coins at combat until you lose; any player's won flip draws us a card -- each a Shabraz counter, doubled by K… → NO-CHANGE (pilot, deck-doctor): “ok... pass on these three cards :)”
- **Research:** study 026 — Fiery Confluence (choose three, repeats allowed: 1 to each creature, 2 to each opponent, or destroy an artifact) in -- goblin and zombie to… → NO-CHANGE (pilot, deck-doctor): “ok... pass on these three cards :)”
- **Research:** study 027 — Violent Eruption (instant, 4 damage divided; madness {1}{R}{R} off the deck's discards) in -- and for what? → NO-CHANGE (pilot, deck-doctor): “ok... pass on these three cards :)”
- **Research:** study 028 — Smuggler's Share (each end step: draw a card for each opponent who drew two or more cards this turn; a Treasure for each who had two or mor… → NO-CHANGE (pilot, deck-doctor): “ok, no change on these then that's fine... keep em on a shortlist and noted somewhere”
- **Research:** study 029 — Qala, Ajani's Pridemate (a counter for every life gained -- every Shabraz draw is a life gain -- and when she attacks the other attackers g… → NO-CHANGE (pilot, deck-doctor): “ok, no change on these then that's fine... keep em on a shortlist and noted somewhere”
- **Research:** study 030 — Flare of Duplication (copy target instant or sorcery; free by sacrificing a nontoken red creature) in -- a copied wheel doubles our payoffs… → OPEN
- **Research:** study 031 — Torbran, Thane of Red Fell back in (+2 to every red source's damage to each opponent: Brallin's pings, Jaws, Longshot, Irencrag, combat) --… → NO-CHANGE (pilot, deck-doctor): “no change on Torbran, then swap Gratuitoous Violence for Fiery Emancipation! seems like a no-brainer!!!”
- **Research:** study 032 — Fiery Emancipation back in (red sources deal triple damage) -- the pilot: layer in red damage if it accelerates us -- and for what? → APPROVE (pilot, deck-doctor): “no change on Torbran, then swap Gratuitoous Violence for Fiery Emancipation! seems like a no-brainer!!!”
- **Research:** study 033 — Rain of Riches (two Treasure on entry; the first spell each turn paid with Treasure mana has cascade) in -- a free spell every turn off the… → NO-CHANGE (pilot, deck-doctor): “that makes sense, free spell is often a dud is right!”
- **Research:** study 034 — Iron Man, Armored Avenger ({3}{U} flying Human: whenever you draw a card, a +1/+1 counter on target creature -- aimed at Shabraz, every dra… → NO-CHANGE (pilot, deck-doctor): “damn ok... no Iron Man.. looks much better than it is, that's why we have a framework for evals.”
- **Research:** study 035 — Seize the Spoils ({2}{R} sorcery: discard a card as a cost, draw two, make a Treasure -- Big Score's three-mana sorcery twin) in -- and for… → NO-CHANGE (pilot, deck-doctor): “makes sense. no on seize the spoils”
- **Research:** study 036 — Living Laser ({4}{R} legendary 4/4 haste: on attack, a hasty token copy per card discarded this turn, tapped and attacking, exiled at end s… → NO-CHANGE (pilot, deck-doctor): “no change... makes sense”
- **Research:** study 037 — Thor, God of Thunder ({3}{R}{R} legendary 5/5 flier: on entry, play an instant or sorcery from the graveyard until next turn's end -- a whe… → NO-CHANGE (pilot, deck-doctor): “no change on both, push it; update the reports, etc...”
- **Research:** study 038 — Scarlet Witch, Chaotic Avenger ({2}{U}{R} legendary 3/3 flier: on combat damage to a player, exile the top two and cast a Hero or noncreatu… → NO-CHANGE (pilot, deck-doctor): “no change on both, push it; update the reports, etc...”
- **Research:** study 039 — magus is a goated wheel on legs... probably should make room for that one in here, yeah!? → APPROVE (pilot, deck-doctor): “yes, swap Valeria for Magus and push it”
- **Research:** study 040 — this one looks good... 2/2 human with card draw on it.. but copying an instant or sorcery for the cost of it plus one red is :chefs kiss:!!… → NO-CHANGE (pilot, deck-doctor): “hold these cards for later consideration.”
- **Research:** study 041 — jfc.. this mfer too → NO-CHANGE (pilot, deck-doctor): “hold these cards for later consideration.”
- **Research:** study 042 — and this 2 drop human is dope!!! → NO-CHANGE (pilot, deck-doctor): “hold these cards for later consideration.”
- **Research:** study 043 — a big piece of this deck is builyt around treasures, blood tokens, and a big piece of that is Jaws... ways to find and cast Jaws sooner!?!?… → NO-CHANGE (pilot, deck-doctor): “hold search for glory, keep jaws-first, push it...”
- **Research:** study 044 — whirlpool warrior 2/2 merfolk... asymmetric card draw that can buff shabraz if I have a lot of cards in hand, then I can sac the creature a… → NO-CHANGE (pilot, deck-doctor): “hold it with the others”
- **Research:** study 045 — Cephalid Broker for Shabraz/Brallin; tap to draw two, discard two. untapping this thing would make this broken → NO-CHANGE (pilot, deck-doctor): “hold it, next card coming.”
- **Research:** study 046 — i have no idea which deck would benefit most from this, Shabraz or Heliod... but Clever Impoersonator enters as a copy of ANY PERMANENT on… → NO-CHANGE (pilot, deck-doctor): “stage it for mirrormade in heliod, next card coming.”
- **Research:** study 047 — I have a generous plunderer, is he in any open branch? sharknado possibly? ... it feels good in sharknado → APPROVE (pilot, deck-doctor): “stage it for Talisman, next card coming...”
- **Research:** study 048 — ocelet pride for sharknado.. double the blood and treasure tokens :) → APPROVE (pilot, deck-doctor): “stage it for Azorius Signet, next card coming”
- **Research:** study 049 — ominous seas in sharnado.. a 2 drop enchantment, draw 8 cards to put 8 foreshadow counters on it, remove 8 counters and create an 8/8 blue… → NO-CHANGE (pilot, deck-doctor): “hold both, next card coming”
- **Research:** study 050 — nimble obstructionist a 3 drop bird crearture, flash and flying... cycling... counter target activated or triggered ability... it's protect… → NO-CHANGE (pilot, strategist): “hold it, next card coming”
- **Research:** study 051 — how about Mikaeus, the Lunarch for Shabraz... bring him in with some +1/+1 counters 4 or 5 easily with treasure's going... and then remove… → NO-CHANGE (pilot, strategist, deck-doctor): “no change on sharknado”
- **Research:** study 052 — I have a spare swan song on hand :) would that improve/upgrade either shabraz or heliod!??! → NO-CHANGE (pilot, strategist, deck-doctor): “cool, no change.”
- **Research:** study 053 — ok... chandra's ignition in sharknado!??!? → NO-CHANGE (pilot, strategist, deck-doctor): “no change on sharknado”
- **Research:** study 054 — ok alhammerret's archive in sharknado.. doubles life, doubles card draw, which also doubles life.. .this one feels NASTY!!!! → NO-CHANGE (pilot, strategist, deck-doctor): “cool, no change.”
- **Research:** study 055 — monologue tax in Shabraz!?!??! → NO-CHANGE (pilot, strategist, deck-doctor): “cool, no change.”
- **Research:** study 056 — is jaws-v1 good to go as the next version? the pilot: good to go, propose it → APPROVE (pilot, strategist, deck-doctor): “hell yes!!!! bro, sharknado and edgar are good to go, mfer!!! propose those too... we about to pimp out these decks sonnn!!!!”
- **Research:** study 057 — I just came up on a card "Trouble in Pairs" that looks possibly amazing in Shabraz → NO-CHANGE (pilot, strategist, deck-doctor): “no change on sharknado, keep it”
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 6 row(s) better, 9 worse, 3 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
