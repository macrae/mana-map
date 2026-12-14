# The Commander update of 2026-12-14: what the bench has to change

*Status: PARTLY BUILT, 2026-12-14. Built: E-CMD-2, E-CMD-3, E-CMD-4, E-CMD-7 and the re-check of every live deck (d6ba9f52, 8df26969). Waiting on the pilot's go: the corpus refresh (E-CMD-1), the fleet re-rating (E-CMD-6), and the history labels (E-CMD-5, which still needs a display).*

**Sources.** Two Wizards pages by Gavin Verhey, both dated 2026-12-14 and both read in full:
- the [Commander Banned and Restricted Announcement](https://magic.wizards.com/en/news/announcements/commander-banned-and-restricted-december-14-2026)
- the [Commander Brackets Beta Update](https://magic.wizards.com/en/news/announcements/commander-brackets-beta-update-december-14-2026)

The search summary the pilot pasted agrees with both pages on every card and every limit.

## 1. What changed

### Ban list
- **Unbanned:** Griselbrand and Sylvan Primordial, effective 2026-12-14. Both go straight onto the Game Changers list.
- **New bans:** none.
- **Discussed, unchanged:**
  - Rhystic Study stays legal.
  - Jeweled Lotus stays banned and won't be discussed again until 2027-10-04.
  - Iona and Sundering Titan stay banned.
  - Dack Fayden, Helping Hand is being watched as a possible Game Changer.

### Game Changers: 53 → 59 cards, now sorted into five categories
- **Added (10):**
  - Griselbrand
  - Sylvan Primordial
  - Entomb
  - Demonic Consultation
  - Tainted Pact
  - Displacer Kitten
  - Mana Drain
  - Mox Opal
  - Mox Amber
  - Gemstone Caverns
- **Removed (4):**
  - Biorhythm
  - Coalition Victory
  - Consecrated Sphinx
  - Panoptic Mirror

| Category | Cards |
|---|---|
| **Permanent Fast Mana** (12) | Ancient Tomb, Chrome Mox, Gaea's Cradle, Gemstone Caverns, Grim Monolith, Lion's Eye Diamond, Mana Vault, Mishra's Workshop, Mox Amber, Mox Diamond, Mox Opal, Serra's Sanctum |
| **Tutors** (15) | Crop Rotation, Demonic Consultation, Demonic Tutor, Enlightened Tutor, Entomb, Gamble, Gifts Ungiven, Imperial Seal, Intuition, Mystical Tutor, Natural Order, Survival of the Fittest, Tainted Pact, Vampiric Tutor, Worldly Tutor |
| **Disruption** (17) | Aura Shards, Braids, Cabal Minion, Cyclonic Rift, Drannith Magistrate, Farewell, Fierce Guardianship, Force of Will, Glacial Chasm, Grand Arbiter Augustin IV, Humility, Narset, Parter of Veils, Notion Thief, Opposition Agent, Orcish Bowmasters, Teferi's Protection, Tergrid, God of Fright, The Tabernacle at Pendrell Vale |
| **Resource Advantage** (11) | Bolas's Citadel, Field of the Dead, Griselbrand, Jeska's Will, Mana Drain, Necropotence, Rhystic Study, Seedborn Muse, Smothering Tithe, Sylvan Primordial, The One Ring |
| **Combo Pieces** (4) | Ad Nauseam, Displacer Kitten, Thassa's Oracle, Underworld Breach |

Wizards notes that Tainted Pact also counts as a combo piece. Sol Ring is explicitly *not* a Game Changer: "Every Commander deck gets a Sol Ring."

### The bracket ladder
The old Brackets 4 (Optimized) and 5 (cEDH) **merge into a new Bracket 5**. A new **Bracket 4** sits between that and Bracket 3.

| # | Old name | New name | Turns | Game Changers | Two-card combos | Extra turns | Mass land denial |
|---|---|---|---|---|---|---|---|
| 1 | Exhibition | Exhibition | 9+ | 0 | no | not more than one | no |
| 2 | Core | **Battlecruiser** | 8+ | 0 | no | not more than one | no |
| 3 | Upgraded | **Clash** | **7+** (was 6+) | ≤ 3, **no Permanent Fast Mana** | **no, at any turn** (the "before turn six" wording is gone) | not more than one | no |
| 4 | Optimized | **High-Power** (new) | 5+ | **≤ 6, at most 3 Permanent Fast Mana** | yes | yes | **no** |
| 5 | cEDH | **Unlimited** (old 4 + old 5) | — | any | yes | yes | yes |

**Extra turns now has a test:** "do you intend to take more than one additional turn?" Wizards' rule of thumb is that more than one extra-turn card in the deck counts, and so does one extra-turn card with heavy recursion.

**Next check-ins:**
- 2027-03-08
- 2027-06-21
- 2027-10-04
- 2027-12-13

## 2. What it does to the decks (measured 2026-12-14, from each `decklist.txt`)

| Deck | State | Game Changers before → after | What moved |
|---|---|---|---|
| **heliod** | sleeved, B3 | 3 → **4** | **Displacer Kitten** is now a Game Changer. Heliod already runs Mystical Tutor, Rhystic Study and Smothering Tithe. **At four, the sleeved list no longer fits Clash: its floor becomes High-Power (B4).** |
| meren-recursion | sleeved | 2 → **3** | Entomb. It sits at the Clash cap, so the "third slot open" is gone. |
| sharknado | sleeved, B3 | 3 → 3 | Mana Drain in, Consecrated Sphinx out. Still at the cap. |
| edgar-vampires, gishath, ur-dragon | sleeved, B3 | 3 → 3 | none |
| goblin-storm, keen-engineering | sleeved | 0 → 0 | none. Both now read as Exhibition/Battlecruiser floors under the new names. |
| emiel-blink | bench | 1 → 2 | Gemstone Caverns, which is **Permanent Fast Mana**, so its floor is B4 at any count |
| zur-enchantress, hapatra, sisay, yawgmoth-swarm | apart or retired | — | Fast mana and higher Game Changer counts. These are historical lists, so they're only re-stamped, never re-judged. |

- **Two-card combos:** no live deck has one, so the stricter Clash rule changes no floor today.
- **Mass land denial:** none on any live deck.
- **Extra turns:** not yet checked (see E-CMD-4).

**The one decision this forces: Heliod.** Either it stays Clash and cuts a Game Changer, or it is declared High-Power and is rated against that group. Kitten is the obvious candidate to cut. It came in on 2026-11-27 (study 010) to blink Loran. That is the pilot's call, as a study; the bench only reports the new floor.

## 3. Engineering requirements

### E-CMD-1: the corpus carries the new flags
- The bench reads `game_changer` and `legal_commander` per card from Scryfall (`ingest/extract.py` → `cards.csv` → `card_pool`), so a corpus refresh brings in the list and the unbans.
- **Run `/refresh-corpus`** once Scryfall reflects 2026-12-14. Before the refresh, check that Scryfall shows Griselbrand as `legal` and Mox Opal as a Game Changer.
- **The refresh is a retrain-scale job. Say so and get the pilot's go first.** The memory "corpus refresh deferred" says it also unlocks staging Live Long and Prosper on Heliod.
- **Guard:** add `config.GAME_CHANGERS_PUBLISHED`. It holds the 59 names with `as_of` 2026-12-14 and the source URL, and is used to cross-check the corpus.
- **Test:** when the corpus flag and the published list disagree, `bracket-check` names the cards that differ. It doesn't silently trust either source.
- **Viewer:** `data/card_flags.json` (`as_of` 2026-10-10, 53 Game Changers, Griselbrand banned) is regenerated by the same refresh.

### E-CMD-2: Game Changer categories
- Add `config.GAME_CHANGER_CATEGORIES`: category name → frozenset of names. It is authored, cites the brackets page and is dated. Scryfall has no categories.
- Only **Permanent Fast Mana** changes a floor. The other four categories are reported as information.
- **Test:** each of the 59 names sits in at least one category. Tainted Pact sits in two.

### E-CMD-3: the ladder in `config.BRACKETS` and `bracket.assess`
- **Names and turns:** Exhibition 9+, Battlecruiser 8+, Clash 7+, High-Power 5+, Unlimited (any).
- **New fields:**
  - `fast_mana_game_changers` (Clash 0, High-Power 3, Unlimited None)
  - `extra_turn_cards` (1 / 1 / 1 / None / None)
- **The Game Changer floor:**
  - ≤ 3 and no fast mana → Clash
  - ≤ 6 and ≤ 3 fast mana → High-Power
  - otherwise → Unlimited
- **Two-card infinites:** any one forces High-Power. The early-mana distinction goes away as a rule. `BRACKET_EARLY_COMBO_MANA` stays as reported information.
- **Mass land denial:** now forces **Unlimited** (it was B4).
- **A new driver, `extra_turns`:** more than one extra-turn card forces High-Power.
- **`COMBO_BRACKET_TAGS`** (Commander Spellbook's letters): keep R → 4. Re-check it after Spellbook re-tags against the new ladder, and say in the config comment that the mapping is ours.
- **`offending_cards`:** learn the fast-mana limit, so the builder can cut toward Clash correctly.
- **Tests:** proven red against today's code, one each for:
  - a deck with 4 Game Changers
  - a Clash deck holding one fast-mana card
  - a two-card infinite that assembles late
  - a deck with mass land denial
  - a deck with two Time Warps

### E-CMD-4: an extra-turn reader
- Add a role or matcher for "take an extra turn" (including "an additional turn"), with a corpus sweep in the same commit: newly matched cards and the extreme tail read card by card.
- It is reported per deck in `bracket_report.json`.

### E-CMD-5: the ladder is versioned and history is not rewritten
- `bracket_report.json` gains `ladder: "2026-12-14"`. A report without it was read on the 2025-10 ladder, and the deck page and `deck-status` say so rather than showing old numbers under new names.
- Captain's-log entries, studies and memories that say "B4" mean the old Optimized bracket. A display-time label maps old to new. Nothing already written is edited.
- `validate_captains_log` and every test that pins a bracket name move to reading names from `config.BRACKETS`.

### E-CMD-6: everything downstream of the ladder
- Re-run `bracket-check` on every live deck, deck by deck. It is cheap, with no regen.
- `rating.py`:
  - The speed anchor's bracket turns move from 6/8/10. Clash is now 7+, and High-Power 5+ is new.
  - Bracket groups are re-keyed.
  - Every sleeved deck's rating is marked "written for the old ladder" until `/rate-fleet` runs on the pilot's word. That run spends agent tokens.
- `data/fleet/analytics.json` bands are regrouped (`fleet-analytics --write`).
- The builder's `DECK_BUILD_EDHREC_BY_BRACKET` gains no new meaning; it keeps its five keys.
- Docs:
  - the strategy companion's power-level section, through `/research-strategy` on the pilot's word
  - `docs/pilot.md`
  - the brackets lines in CLAUDE.md
  - the `bracket-calls-are-mine` and `no-mass-land-denial-in-b3` memories, which hold under the new ladder

### E-CMD-7: the next check-in is on the calendar
- Record 2027-03-08 (and the rest of 2027) in `config` beside `GAME_CHANGERS_PUBLISHED`.
- `manamap pilot findings` raises "a Commander update is due" on and after each date, until the published list is re-checked.

### Order
1. E-CMD-2, then E-CMD-3, then E-CMD-4, with tests. Code only; the published list is authored.
2. E-CMD-1, the corpus refresh, on the pilot's go.
3. E-CMD-5 and E-CMD-6.
4. Heliod's study.

About a day of work, not counting the refresh's runtime.
