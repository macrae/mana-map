# heliod — the change log

Rendered by `manamap pilot history heliod --write` from the branches, their studies and their measurements; one entry per merge, oldest first. Edit nothing here.

## unversioned · archangel-v1 · merged 2026-09-08

- **Kind:** not stated · **opened** 2026-09-08 from V9
- **Started from:** ONE CARD, ONE SWAP, AND THE PIP LOAD IS UNCHANGED. Archangel of Tithes is {1}{W}{W}{W} and White Sun's Zenith is {X}{W}{W}{W} — the same three white pips, so this tests the CARD and not the mana, which is why it was held out of skies-v1 ra…
- **The change:** no staged swaps recorded (a whole list, or cardboard first)
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 0 row(s) better, 6 worse, 4 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)

## v1.3.0 · artifacts-v1 · merged 2026-09-16

- **Kind:** not stated · **opened** 2026-09-16 from V10
- **Started from:** the artifact half of the 2026-09-16 audit: Heliod's discount makes a generic-cost artifact a free cast, and three owned ones fit the plan. Isochron Scepter (thirteen instants at two or less to imprint), Horn of Greed (a gift that pays on t…
- **The change:** 3 swap(s)
  - Mikaeus, the Lunarch → **Isochron Scepter**: thirteen instants at two mana or less are imprint targets — Counterspell, Swan Song, Dovin's Veto, Arcane Denial, An Offer You Can't Refuse, Cyclonic Rift, Swords, Path, Disenchant, both Tutors, Kara…
  - Forced Fruition → **Horn of Greed**: a swap inside the gift group, so its 0.92 assembly by T10 does not move. Horn draws each player a card on a land drop: one discount for you on each opponent's turn, where the flash deck casts, and a…
  - Angelic Wall → **Mind Stone**: ramp is 11 of a 10-12 band, so one more rock stays in band; Mind Stone is a free cast on turn two under the discount and a card when mana stops mattering, which here is early. Angelic Wall is the doc…
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 0 row(s) better, 4 worse, 6 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** three owned generic-cost artifacts that the flipped Heliod casts for free, for three cards the doctor had already named as cuts: Isochron Scepter for Mikaeus (thirteen imprint targets), Horn of Greed for Forced Fruition (a gift that pays o…

## v1.4.0 · splendor-v2 · merged 2026-09-20

- **Kind:** not stated · **opened** 2026-09-20 from V11
- **Started from:** splendor-v1 and blue-v1 rebased onto V11. Both were authored against V10 and neither is mergeable as written: diffed against the sleeved list they read as cutting Horn of Greed, Isochron Scepter and Mind Stone, which is not a decision eith…
- **The change:** 3 swap(s)
  - Alhammarret's Archive → **Gleaming Splendor**: splendor-v1's original one-card patch. The Archive is {5} and doubles your own draw; Gleaming Splendor is {1}{W} and taxes the table's. Heliod's whole engine is making EVERY player draw, so 'whenever…
  - Lightning Greaves → **Greater Auramancy**: splendor-v1's second swap. Greaves protects one creature from targeting; Greater Auramancy gives hexproof to EVERY enchantment you control and shroud to other creatures. This 99 is enchantment-dense…
  - Plains → **Island**: The 2026-09-16 colour audit, and the whole of what blue-v1 actually changed. Blue is 62.9% of the deck's pips on 26 sources against a Karsten target of 36; white is 37.1% of pips on 25. Moving one ba…
- **Research:** no study on this branch
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: no resolvable change on any row — a null result, recorded
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** The real content of splendor-v1 and blue-v1, rebased onto the sleeved V11 so neither reverts the artifact package merged as v1.3.0. Gleaming Splendor for Alhammarret's Archive: three mana cheaper, and it turns the deck's own symmetry into…

## v2.0.0 · b3-v1 · merged 2026-12-01

- **Kind:** not stated · **opened** 2026-11-12 from V12
- **Started from:** HELIOD TO BRACKET 3 (the pilot, 2026-11-12): v1.4.0 read B4 only for eight Game Changers; keep Rhystic Study, Smothering Tithe, Mystical Tutor. A group-hug deck with a light pillow fort and kills that overlap, so drawing into one draws int…
- **The change:** 37 swap(s)
  - Consecrated Sphinx → **Teferi, Time Raveler**: try: blind — none — the goldfish does not read Consecrated Sphinx, Cyclonic Rift, Fierce Guardianship, Flawless Maneuver, Mana Drain, Teferi's Protection, Teferi, Time Raveler: judge it (the strategi…
  - Enlightened Tutor → **Solve the Equation**: try: blind — none — the goldfish does not read Consecrated Sphinx, Cyclonic Rift, Fierce Guardianship, Flawless Maneuver, Mana Drain, Teferi's Protection, Teferi, Time Raveler: judge it (the strategi…
  - Teferi's Protection → **Dawn's Truce**: Card 1 (2026-11-21, pilot approved; doctor + analyst; strategist wanted Teferi's Protection, refused as a 4th Game Changer): Heliod was removed before protection landed in 001 and 003 and the branch'…
  - Fierce Guardianship → **Sensei's Divining Top**: try: blind — none — the goldfish does not read Consecrated Sphinx, Cyclonic Rift, Fierce Guardianship, Flawless Maneuver, Mana Drain, Teferi's Protection, Teferi, Time Raveler: judge it (the strategi…
  - Cyclonic Rift → **Venser, Shaper Savant**: try: blind — none — the goldfish does not read Consecrated Sphinx, Cyclonic Rift, Fierce Guardianship, Flawless Maneuver, Mana Drain, Teferi's Protection, Teferi, Time Raveler: judge it (the strategi…
  - Day of Judgment → **Winds of Abandon**
  - Disenchant → **Personal Tutor**
  - Cathar Commando → **Silence**
  - Horn of Greed → **Fellwar Stone**
  - Skyscribing → **Austere Command**: pilot 2026-11-13: a wipe whose modes choose what dies (spares Heliod and Bard)
  - Archangel of Tithes → **Spellskite**
  - Secure the Wastes → **Fascination**: pilot 2026-11-13: each player draws X: the discount scales with mana; Cut a Deal is one card each
  - Kefnet the Mindful → **The Second Doctor**: pilot 2026-11-13: pillow fort: opponents who take his card cannot attack you; no maximum hand size
  - Kwain, Itinerant Meddler → **Vision Skeins**: pilot 2026-11-13: forced instant-speed table draw (Kwain is a may): starts the discount turn and digs for Approach
  - The Second Doctor → **Scroll Rack**: pilot 2026-11-13: fetches the second Approach from seventh from the top in one activation
  - Braingeyser → **Blue Sun's Zenith**: pilot 2026-11-13: instant, reusable, can deck an opponent; X is discounted by Heliod
  - Hangarback Walker → **Pact of Negation**: pilot 2026-11-13: zero-mana counter for the winning cast; Hangarback fed none of the three kills
  - Island → **Mystic Sanctuary**: pilot 2026-11-13: puts a countered Approach (or Zenith, Stroke) back on top; replaces Archaeomancer at no spell slot; ten Islands, so it enters untapped
  - Mind Stone → **Sea of Clouds**: pilot 2026-11-13: land pass to 35: blue short by seven sources, white over by four; a colourless rock out, an untapped W/U land in (two or more opponents)
  - Thought Vessel → **Floodfarm Verge**: pilot 2026-11-13: land pass to 35: a colourless rock out (Decanter keeps no maximum hand size), an untapped W/U land in
  - Reliquary Tower → **Island**: pilot 2026-11-13: land pass: a colourless land out for a blue source; Decanter of Endless Water covers hand size
  - Plains → **Island**: pilot 2026-11-13: land pass: white is over target, blue under
  - Plains → **Island**: pilot 2026-11-13: land pass: white still over target, blue short
  - Plains → **Island**: pilot 2026-11-13: land pass: white still over target, blue short
  - Mystic Remora → **Bard, King of Dale**: pilot 2026-11-13: doubles every draw outside the draw step (with Ageless Insight, each becomes four) and completes the three-card Bard + Gleaming Splendor + Smothering Tithe infinite; Remora fades by…
  - Swan Song → **Clever Impersonator**: stage it for mirrormade in heliod, next card coming.
  - Decanter of Endless Water → **Folio of Fancies**: pilot 2026-11-13: every player draws X each turn at instant speed, plus no maximum hand size
  - Temple Bell → **Triskaidekaphile**: study 006, card 3 — the pilot: I like the trisk line a lot! I can do with one less fort piece! A third win, drawing to exactly thirteen on their turn for the win at our upkeep
  - Pearl Medallion → **Soul-Guide Lantern**: pilot 2026-11-13: the deck's only graveyard answer
  - Kami of the Crescent Moon → **Forced Fruition**: pilot 2026-11-13 ('if forced fruition makes sense and makes it better add it'): every opponent spell makes them draw seven: discount, Tithe Treasures, Scrawling Crawler life; Kami is the creature How…
  - Drift of Phantasms → **Clever Concealment**: Card 2 (2026-11-21, pilot approved; doctor + strategist agreed): the non-GC whole-board answer to the non-targeted loss Dawn's Truce cannot stop (exile wipe, bounce wipe, edict, -X/-X, uncounterable…
  - Sapphire Medallion → **Windfall**: study 005, card 1 — the pilot: approve! Windfall feeds both lines (their draws: discount, Treasure, Rhystic; ours: Psychosis Crawler) and does not shuffle Approach out of its slot
  - Isochron Scepter → **Remand**: study 006, card 1 — the pilot: approve, make the swap. Remand on our own Approach puts it back in hand (the first cast counted) for the second cast, the win, for {U} once Heliod's discount covers it
  - Island → **Exotic Orchard**: study 004, the land pass — the pilot: sure. Three Islands for untapped duals that do not shuffle Approach out of its slot: white on curve 67% -> 74%, blue 87% held, 35 lands
  - Island → **Port Town**: study 004, the land pass — the pilot: sure. An Island for an untapped dual that does not shuffle Approach out of its slot (white on curve up, blue held, 35 lands)
  - Island → **City of Brass**: study 004, the land pass — the pilot: sure. An Island for an untapped dual that does not shuffle Approach out of its slot (white on curve up, blue held, 35 lands)
  - An Offer You Can't Refuse → **Displacer Kitten**: Loran back in, kitten for An Offer, next card coming
- **Research:** study 001 — Card one on b3-v1: the one card in and one card out that most improves the branch on its thesis, or no change → APPROVE (pilot, deck-doctor, data-analyst, log): “ohhhh... I got you! yes, you are correct, I see now... yes, Dawn's Truce in for Flawless Maneuver :)”
- **Research:** study 002 — Card two on b3-v1: the non-GC whole-board answer to non-targeted loss — Clever Concealment for Drift of Phantasms? → APPROVE (pilot, deck-doctor, strategist, rules-question): “approved! it's a nice card in the pillow fort strategy but I think we should stage it and go to card three”
- **Research:** study 003 — Card three on b3-v1: Words of Wisdom, Archive, Narset or another draw piece — or no change? → NO-CHANGE (pilot, strategist, rules-question, data-analyst): “yup... and a last pass to tighten up the mana please”
- **Research:** study 004 — The land pass on b3-v1: Island to Prismatic Vista, Island to Plains, or a 36th land for Stroke of Genius? → APPROVE (pilot, goldfish): “run b3-v1's land pass / sure [three Islands for Port Town, City of Brass and Exotic Orchard]”
- **Research:** study 005 — what if we went all in on drain on my draws... when they draw, I get discounts that help me draw, tutor, and cast appraoch of the second su… → APPROVE (pilot, strategist, card-scout): “approve! [Windfall for Sapphire Medallion] / ok.. no monument, it's not a fit; also, this is not a wheels deck, per se / greater auramancy is protection on hel…”
- **Research:** study 006 — heliod is an approach deck... my card draw is for finding approach and quickly casting it a 2nd time... the next line is making opponents d… → APPROVE (pilot, strategist, card-scout, goldfish): “approve, make the swap; next please [Remand for Isochron Scepter] / no change, keep the lantern; but I like the artifact tutor, that helps bring things togethe…”
- **Research:** study 007 — torrential gearhulk in heliod!?!? → NO-CHANGE (pilot, deck-doctor): “hold both, next card coming.”
- **Research:** study 008 — i have no idea which deck would benefit most from this, Shabraz or Heliod... but Clever Impoersonator enters as a copy of ANY PERMANENT on… → APPROVE (pilot, deck-doctor): “stage it for mirrormade in heliod, next card coming.”
- **Research:** study 009 — the infinite card draw to find approach of the second sun is legit kind of dope! but I just don't want to move this to a hard bracket 4...… → APPROVE (pilot, deck-doctor): “stage kitten for loran, next card coming”
- **Research:** study 010 — if we kept Loran then she becomes reuabel artifact/enchantment removal with displacer kitten :) → APPROVE (pilot): “Loran back in, kitten for An Offer, next card coming”
- **Research:** study 011 — Live Long and Prosper a 7 drop for Heliod that doubles life, no maximum hand size... extra life is a big benefit of this card; it's a star… → APPROVE (pilot): “stage it for Scrawling Crawler, next card coming”
- **Tested:** the goldfish (no opponent, no interaction), 10000 paired games: 9 row(s) better, 6 worse, 2 no call
- **Mana tune:** none recorded (before the gate of 2026-12-09)
- **Proposed:** the pilot, 2026-11-23: 'do steps 1 — 3 please' — Heliod down to bracket three as an Approach deck with game-winning discounts: Approach found and cast twice (Venser, Remand), Heliod's flash window forcing big table draws into huge discount…
