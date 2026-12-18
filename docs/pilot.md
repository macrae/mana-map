# Pilot Subsystem — the bench, the evidence, and the loops

The deck side of Mana Map: everything under `manamap pilot`, the agents it spawns, and
the artifacts under `data/decks/<slug>/`. **Read `docs/vision.md` first** — it says who
this is for and what the bench does end to end; this document is the reference for how
each piece works and why it is shaped the way it is.

It turns a 100-card Commander decklist into a deck the pilot can **experiment on**
(`experiment`, the controlled A/B of two versions on one table), **measure** (a seeded
Forge run against the pod, a Monte Carlo goldfish against nobody), **prove** (rules-cited,
machine-checked stack resolutions), **understand** (the engine model, the 16-axis audit,
the diagnosis), **research** (dated `deck-recon`, `card-search` over the corpus),
**remember** (the captain's log and its debrief), **version** (from git, joined to the
games played), and **ask** (prescriptions).

**The experiment is the shape everything else serves.** A question becomes an arm, an arm
becomes a figure, and the figure travels with its interval, its N and its limits or it does
not travel. `viz/deck.html?deck=<slug>` is where the results are read; the magazine it used
to publish is a legacy renderer, described in the last section.

## The three-tier evidence contract

Every artifact and every figure carries its epistemic status, and the rest of the repo
exists to keep that honest:

| Tier | Badge | Content | Enforcement |
|---|---|---|---|
| Rules-verified | ✓ | Stack resolutions (v1 boards and v2 game states) | Citation contract + adversarial `rules-checker`; only a `pass` is a fact |
| Data-derived | ◆ | goldfish, Forge runs, the audit, mana analysis, versions, `deck-info` | Deterministic Python over committed artifacts; **seeded** where randomness exists, **sampled** said out loud where it cannot be |
| Coaching | ★ | the debrief, prescriptions' readings, decisions, the notes | Labelled judgment grounded in ✓/◆ artifacts; never wears a badge it was not granted |

## The citation contract

> The resolver is not allowed to make an uncited claim. Every effect it reports carries a Comprehensive Rules number pulled from the rules DB, and the checker's only job is verifying the cited rule text actually supports the claim.

Enforcement is layered:
1. **Form (code)** — `manamap pilot validate-stack`: every step has ≥1 citation; every rule ID matches `RULE_ID_RE` and exists in the index; every quote is a whitespace-normalized substring of real rule text. A resolution that fails form never reaches the checker.
2. **Meaning (agent)** — the `rules-checker` agent exact-fetches every cited rule and judges the *full* rule text against the claim (guards out-of-context quoting), and audits for missing steps (state-based actions, priority, triggers).
3. **Publication** — only stacks with `checker.verdict == "pass"` are facts anywhere downstream: the engine's solid lines, the doctor's `verified` claims, the deck page.

## Commands

**`manamap pilot deck-info <slug>` first** — the workbench view, with a derived *next*;
`deck-status` is its lifecycle half, and `/publish-deck` sequences the phases.

```bash
manamap pilot deck-status <slug> [--json]  # lifecycle completeness + STALENESS. Start here.
manamap pilot download-rules            # CR txt (idempotent; sha256 sidecar)
manamap pilot build-rules-db            # ~3.9K chunks → embeddings + index
manamap pilot query-rules "…" --json    # semantic top-k (resolver's discovery path)
manamap pilot lookup-rule 702.40a --json  # exact fetch (checker's verification path)
manamap pilot download-rulings          # Scryfall's card-rulings dump (5 MB; idempotent on content)
manamap pilot card-rulings "<name>" […] [--json]  # official WotC rulings for a card — INPUT, never a citation
manamap pilot build-deck <slug> [--write-decklist] [--overwrite]  # brief.json → build_plan.json (no agents)
                                        #   --write-decklist on a slug that already has cards.json is
                                        #   REFUSED before anything is written; --overwrite rebuilds a
                                        #   bench deck's list (old one kept as decklist.txt.bak) and is
                                        #   still refused for a sleeved or archived deck
manamap pilot validate-build <slug>     # form gate over a build plan
manamap pilot validate-brief <slug> [--themes]  # the gate brief.json never had: commander real and
                                        #   legal, every named card in the corpus and in identity,
                                        #   pools on disk. Inert keys REPORTED, never failed
manamap pilot bracket-check <slug> [--target N] [--json]  # bracket floor → bracket_report.json
                                        #   on WotC's 2026-12-14 ladder (`config.BRACKETS`): Exhibition,
                                        #   Battlecruiser, Clash (≤3 Game Changers, no fast mana, no
                                        #   two-card combo), High-Power (≤6, ≤3 fast mana), Unlimited;
                                        #   the PUBLISHED Game Changers list (`config.GAME_CHANGER_CATEGORIES`)
                                        #   is the authority, the corpus flag is cross-checked;
                                        #   more than one extra-turn card reads as High-Power.
                                        #   A report with no `ladder` was read on the old one.
                                        #   A build plan or diagnosis last committed before the ladder
                                        #   (`bracket.written_on_older_ladder`) is OLDER LADDER: its bracket
                                        #   figures are reported stale, not checked; re-run it to read it anew.
manamap pilot deck-combos <slug> [--branch N] [--json] [--write]  # the Spellbook lines IN the list and the
                                        #   one-card near misses (legal, in identity, not banned;
                                        #   capped, with the uncapped total) → combos.json
manamap pilot validate-deck-combos <slug> [--branch N]  # its gate: sha current, lines inside the list,
                                        #   near misses real/legal/in identity, summary recomputed
manamap pilot deck-facts <slug> [--out F]  # the deterministic brief agents read first
manamap pilot proxies <slug>@<branch>… [--have NAME]… [--have-file F] [--card NAME]… [--paper letter|a4] [--dest PDF] [--no-open] [--dry-run]
                                        # a PRINT-READY PROXY SHEET (63x88 mm, 3x3, crop marks) of a branch's adds minus
                                        #   the ones you say you have (--have is your word, not an inventory); both faces
                                        #   of a DFC; PNG renders cached in data/cache/proxies/;
                                        #   lands on ~/Desktop and opens. Print at 100%. Skill: /print-proxies
manamap pilot art <slug> [--set "NAME=SET CN [*F*]"]… [--split "NAME=SET CN:N,SET CN:N"]… [--pin-shown] [--unpin NAME]… [--branch B] [--dry-run] [--note "…"] [--no-chain] [--json] | undo | redo
                                        #   which physical card each line is, on any live deck, sleeved included: not a
                                        #   version, not a swap, journalled, a paper lock holds. No flags: the table
manamap pilot order <slug> [<slug>…] [--check] [--plain] [--out F] [--json]  # one or more decks' pinned lists as ONE paste
                                        #   for Mana Pool's mass entry; --check reads the public feed: price, stock, what cannot be filled
manamap pilot deck-export <slug> [--version V] [--branch B] [--format moxfield|arena|plain] [--out F]  # the list as import
                                        #   text: moxfield = decklist.txt's form (paste into Moxfield), arena, or plain `N Name`
manamap pilot deck-link <slug> moxfield|deckcheck <url> [--note "…"] | <service> --remove | list  # record by hand where
                                        #   the deck lives -> links.json, STAMPED with the list as pasted (sha + version);
                                        #   form-checked, never fetched; the manifest carries it; `drift` reads the stamp
manamap pilot validate-links <slug>                      # links.json: known service, https on its hosts, id = url's, as_of a date, stamp well-formed
manamap pilot deckcheck <slug> [--url U] [--text] [--write] [--near K] [--history] [--json]  # read the DeckCheck copy
                                        #   back (public API, cached 15 min): is it the sleeved list, which cards differ, its Threat
                                        #   Index beside our floor; --write records the DTI as a dated reading -> deckcheck.json;
                                        #   `--text | check-in <slug> --from -` is the pull path; --near/--history read the file only
manamap pilot validate-deckcheck <slug>                  # deckcheck.json: the twelve grades, score 0-96, bracket 1-5, dates, hosts,
                                        #   readings in order and deduped, omni re-adds; WARN when it describes an older list
manamap pilot card-search [--deck <slug>] [--identity GU] [--oracle REGEX]…  # mine the corpus for candidates
                                        #   2026-12-09: every row tagged [popular]/[off-path] (the commander's
                                        #   cached EDHREC page, 20%+ inclusion; else global rank <= 1500); a
                                        #   CAPPED result holds half its slots off-path (--explore-share 0 =
                                        #   pure EDHREC order); --seed CARD adds function-space neighbours;
                                        #   --log appends the hunt to the deck's gitignored search_log.jsonl
manamap pilot similar-cards <card…> [--deck <slug>] [--identity URW] [--limit N]  # cards that DO what this does (ability space)
                                        # --space interaction (2026-11-22): rank by the typed events cards consume and
                                        #   produce; --feeds: what the ONE seed feeds and what feeds it (directed)
manamap pilot scenario-ab --spec FILE [--check] [--json]  # a Forge scenario-slice A/B (docs/simulation.md); --check = the board, unplayed
manamap pilot lane <slug> --out A --in B … | --branch B [--overhaul] [--json]  # SIZE THE CHANGE, PICK ITS TEST, before any simulation (2026-12-09, roadmap 2.1): small -> JUDGMENT (card-judge, rules of thumb, no sim); a package of 2-9 -> GOLDFISH-PACKAGE (one unit, KPI rows first) unless the goldfish is blind to most of it or no KPI row could resolve the CEILING lift (authored FLIP_CEILING, unpaired) in GOLDFISH_ITERATIONS games; an overhaul -> FORGE-DEFERRED. A study keeps it as its `lane` fact; validate-study refuses a decided call on a change without one (studies opened from 2026-12-10)
manamap pilot study <slug> template NNN   # THE SYNTHESIS (roadmap 2.5): lane, KPIs first (directional), what no instrument sees, the pod check, the package, the call — filled from the record
manamap pilot hunt <slug> [--hunt NAME] [--json]  # THE HUNT SCORED ON BREADTH (2026-12-09): card-scout's card-searches logged with --log --hunt NAME — phrasings, type-only queries, the off-path share, the quota -> BROAD or NARROW with reasons. Never ranks a card
manamap pilot validate-judgment <slug> --file J.json  # card-judge's verdicts, form-checked: better/worse/situational, a rule that exists in docs/rules-of-thumb.md, incumbent in the deck, candidate a real card not in it, no keep beaten
manamap pilot route "<his words>" [--json] [--render|--write]  # JARVIS'S ROUTING TABLE as code (src/manamap/jarvis/routes.py, 2026-12-09): the route, the plan in steps, the agents, the size target, what it must never do; --write re-renders the skill's table
manamap pilot page-state [--json] [--clear-ask]  # what Sean has open in the browser, focused tab first (Jarvis resolves "this card"); a pending page ASK first; --clear-ask marks it taken
manamap pilot commander-search <cards…> | --from FILE | --deck <slug>  # cards in, commanders out
manamap pilot archetypes "<commander>" [--theme SLUG]   # how it is actually built, and that style's role template
manamap pilot brew <slug> --commander "<name>" [--theme SLUG] [--from FILE] [--build]  # the cards you kept -> a deck on the bench
manamap pilot build <slug> [--brief "…"] [--commander "<name>"] [--theme SLUG] [--from FILE] [--bracket N] [--overwrite]
                                        #   an existing deck (cards.json) is refused unless --overwrite,
                                        #   and never rebuilt when sleeved or archived (`build_deck.guard_overwrite`)
                                        #   THE ONE COMMAND: brief -> a legal, measured 99 on the bench.
                                        #   Six stages — intent, anchor, build, resolve, measure, land —
                                        #   in ~10s. Omit --commander and it proposes three and halts.
                                        #   MEASURED BY THE GOLDFISH, not Forge: a dev-budget Forge batch
                                        #   is ~20 games, whose MDE is 42 points. `simulate` is the pod.
manamap pilot validate-recon <slug>                 # form-check deck_recon.json: cards real, legal, in identity
manamap pilot deck-history <slug> [--json]  # applied swaps (from git) + the pending ten
manamap pilot deck-notes <slug> add "…" [--result win|loss|draw] [--opponents N] [--tag T] [--feel KEY=1-5 …] [--mark KEY=N …]
                                        #   the captain's log: AUTHORED, append-only, sha-stamped; --feel is the
                                        #   pilot's own 1-5 survey (power, resilience, consistency, fun, interaction)
manamap pilot deck-notes <slug> list [--since D] | show <id>
manamap pilot validate-log <slug>                   # log.jsonl on FORM: ids in order, result/opponents/tags, the survey's vocabulary and range
manamap pilot model-coverage <slug> [--json]    # WHAT THE GOLDFISH CANNOT SEE in this deck: seen / DARK (a channel it feeds is off) / invisible
manamap pilot model-coverage <slug> --history  # the blind spots OVER TIME, read from the studies' coverage stamps: per study,
                                                # then the REGISTER — every card dark/invisible/unknown in a study, most often first
manamap pilot resource-scan <slug> [--resource NAME] [--json]   # the deck's ENGINE RESOURCE (brief.json `resources`: name, kind, makes, spends):
                                                # every card in its identity that MAKES or MULTIPLIES it, from card text — never from what
                                                # the goldfish reads — non-lands then lands, each READ or BLIND, in-deck marked. `kind`
                                                # (player_counter, permanent_counter, token, trigger, land_drop) fixes the multipliers:
                                                # proliferate for a player counter. `try` WITHHOLDS its rows (`==> BLIND`) when a swapped
                                                # card is not `seen` or its resource text is unread; `--blind-ok` prints them as a ceiling/floor.
manamap pilot regen --slug S | --fleet [--only STAGE] [--jobs N] [--dry-run]   # LAZY since 2026-10-21: --slug re-reads the deck you are iterating (and its OPEN branches; a merged or rejected one is never re-measured), --fleet is the explicit fleet-wide rebuild at a release or on the pilot's word, a bare regen refuses; dependency order, parallel across targets
manamap pilot deck-info <slug> [--json] [--write]            # THE WORKBENCH VIEW: version · record · status · figures · what to do next
manamap pilot context <slug> [--slice SECTION…|--check|--scaffold|--refresh [--all]|--install DRAFT --note "…"]
                                                              # THE DECK CONTEXT (CONTEXT.md, PRD v2): the document /jarvis reads first
manamap pilot validate-context <slug>                         # its gate: blocks current, cards in the 99, stamp, sections
manamap pilot sla-report                                      # sub-agents against their response-time targets (the band's log)
manamap pilot queue [list [--all] [--deck S]|waiting [--deck S]|show Q###|add --deck S --claim … --expect … --method M --how …|apply DRAFT|rank Q…|kill Q### --reason|decide Q### stage|drop|watch|more]
                                                              # THE HYPOTHESIS QUEUE (data/queue.jsonl, docs/queue.md), state derived from its lines
manamap pilot validate-queue                                  # its gate: every line replayed through the transition check
manamap pilot fleet-analytics [--write] [--json]              # THE FLEET COMPARED: data/fleet/analytics.json — profiles, bands, placements, comparisons; never a score
manamap pilot validate-fleet-analytics                        # its gate: form, every number a fig or an absent, bands re-add, no composite key
manamap pilot rating <slug> [--write] [--json]                # THE RATING (★ over ◆): the scorecard within its bracket; --write rating.json (the skeleton)
manamap pilot rating --all | --calibrate                      # the leaderboard by bracket; Spearman against outcomes with calibrate's refusal
manamap pilot merge-rating <slug> [--verifier]                # the deck-rater's judgment (or the rating-skeptic's verdict) into rating.json, validated first
manamap pilot validate-rating <slug>                          # its gate: code components recompute, tier ★, judgment bounded and cited; STALE reported
manamap pilot watch <slug> [list|mark SET "Card" watching|pass|unreviewed [--note …]|note SET "Card" "…"]
                                                              # CANDIDATE WATCH LISTS (watchlist.json), reviewed in the Atlas's Build mode
manamap pilot validate-watchlist <slug>                       # its gate: real, legal, in-identity cards; closed vocabularies
manamap pilot simulate <slug> --vs A [--vs B…] [--games N] [--jobs J] [--detect X] [--anyway]
                                        #   N seeded Commander games in Forge, headless; a ◆ run record.
                                        #   The POWER PREFLIGHT prints first (the pod's null, the MDE at N);
                                        #   `--detect X` refuses a run that cannot see X unless `--anyway`
manamap pilot simulate <slug> --list | --dry-run | --analyze <run-id>   # `--list` names each run's VERSION
manamap pilot forge-install [--verify] [--revert] [--generate]   # THE HARNESS, INSTALLED
manamap pilot forge-telemetry [--build]                           # THE LOG FORMATTER: declared vs carried; build the patched jar
manamap pilot forge-seat-audit <pod> [--run RUN_ID] [--write]   # CAN THE AI PILOT EVERY SEAT (2026-10-21): per seat, ours and the
                                        #   opponents', the cards it will not cast after overrides, the unfound
                                        #   scripts, the NeedsToPlay gates; with a run's logs, the commander
                                        #   resolved rate and held/never-cast per seat, our wheel timing. Writes
                                        #   data/pods/<name>.audit.json under the overrides sha; `simulate --pod`
                                        #   REFUSES without a PILOTABLE audit under the current harness (--anyway =
                                        #   a screen the record stamps)
manamap pilot validate-seat-audit <pod>  # form-check the audit: the harness stamp, a verdict per seat with a reason where it fails
manamap pilot forge-cast-check <slug> --card "<name>" | --branch <b> --adds [--write] [--jobs N]
                                        # PROVE THE AI PLAYS A CARD BEFORE A NIGHT IS SPENT ON IT.
                                        #   A two-seat shell — the deck's commander, N copies of the
                                        #   card, the deck's own cheap spells as filler, basics —
                                        #   counted from the telemetry hand facts: drawn / cast /
                                        #   activated / triggered / HELD while castable. Verdicts
                                        #   PLAYED / CAST-LATE / HELD / UNPLAYED / NOT DRAWN, each
                                        #   with the CLASS derived from the card's own script and the
                                        #   remedy named. `--branch B --adds --write` proves EVERY add
                                        #   and writes the branch's cast_proofs.json; a proof is a
                                        #   measurement under one harness tuple and a changed tuple
                                        #   voids it. `simulate <slug>@<branch>` REFUSES an add that is
                                        #   not PLAYED under the current harness (`--anyway` runs it
                                        #   with the slot recorded as a FLOOR). THE SHELL'S LIMITS ARE
                                        #   IN THE FILE: it cannot prove a combat-gated trigger (our
                                        #   seat does not attack in a two-seat shell) and it
                                        #   UNDERSTATES lateness, because fewer competing spells in
                                        #   hand means a cheap permanent gets cast
manamap pilot validate-cast-proofs <slug> --branch <b>   # cast_proofs.json: form, names in the branch's
                                        #   IN set, the harness stamp present, every verdict in the
                                        #   vocabulary
manamap pilot validate-edhrec-cards <slug>               # edhrec_cards.json: the ★ page figures, dated
                                        #   by their own as_of; cards newer than the corpus are listed
                                        #   apart rather than failed
manamap pilot prices <slug> [--branch B] [--source auto|manapool|scryfall] [--write] [--json]
                                        #   2026-12-09: each row also carries `markets` — TCGplayer (USD) and
                                        #   Cardmarket (EUR) from Scryfall, beside the source, never summed
                                        # THE LIST'S PRICES AS DATED EVIDENCE: Mana Pool's singles feed
                                        #   with a token, else Scryfall's prices.usd; `--write` -> prices.json
manamap pilot validate-prices <slug> [--branch B]        # prices.json: FORM only — names in the list, cents
                                        #   non-negative ints or null, totals re-add, URLs on an allowed host
manamap pilot validate-forge-hints <slug>                          # forge_hints.json: per-card AILogic / AIPreference hints, gated
                                        #   AND VERIFIED. `data/forge_overrides/` narrows
                                        #   what the AI may TARGET (`AITgts$`); a per-deck
                                        #   `res/ai/mm-<slug>.ai` carries the AiProps knobs
                                        #   a pilot_policy declares. `--verify` reads the
                                        #   ENGINE back, because the first cut of this
                                        #   fingerprinted the repo and called it provenance
                                        #   — restore cardsfolder.zip.orig and every run
                                        #   still stamped the same sha. A run now REFUSES
                                        #   to start when the engine carries neither
                                        #   Forge's own scripts nor the ones declared
manamap pilot query-docs "<question>" [--k N] [--full] [--json]   # semantic search over THIS REPO'S DOCS —
                                        #   the "why did we do it this way" corpus. `build-docs-db` first
manamap pilot lookup-doc <chunk-id>     # exact fetch, e.g.
                                        #   docs/vision.md#the-evidence-contract-the-part-that-never-moves
manamap pilot query-code "<question>" [--k N]    # same over src/; weaker than docs (see below)
manamap pilot build-docs-db             # (re)index docs/ — gitignored, regenerable, ~30s
manamap pilot build-code-db             # same over src/; a stale code index answers about code that is gone
manamap pilot sim-progress <slug> [--experiment NAME]   # a RUNNING batch: bar, rate, ETA, and the running
                                        #   estimate with its Wilson interval + a convergence trace. Read-only
                                        #   (`simulate`, `regen` and every pytest run also write .progress/ for
                                        #   the Claude Code job band: games done, ETA, a heartbeat — manamap.progress)
manamap pilot validate-sim <slug>                 # form + re-derive the analysis from logs where they exist
manamap pilot fetch-opponent "<commander>" [--as slug] [--note …] | --list   # a pod seat under data/opponents/ from EDHREC's average deck
manamap pilot experiment <slug> --a V4 --b working --pod <name> --games N [--looks K] [--until-mde X]
                                        #   [--detect X] [--anyway] [--aa] [--profile-b P] [--resume]
                                        #   A/B same table; one artifact with the delta. The preflight prints
                                        #   before the JVMs start; `--detect X` REFUSES a run that cannot see X
                                        #   at 80% power unless `--anyway` (same two flags on `simulate`).
                                        #   `--looks K` is a GROUP-SEQUENTIAL design (O'Brien-Fleming, K<=4):
                                        #   each look is whole rotated jobs from both arms at its own boundary
                                        #   z, the record is rewritten after every look and `--resume`
                                        #   continues it; `--until-mde X` is non-binding futility. `--aa` is one
                                        #   list twice (the noise floor); `--profile-b P` flies our seat on
                                        #   another AI profile on arm B only (policy-on vs policy-off)
manamap pilot campaign [<name> [plan|run|status]] [--only ID] [--dry-run] [--json]
                                        #   THE OVERNIGHT QUEUE, pre-registered: data/campaigns/<name>.json
                                        #   (tracked) lists A/Bs with their arms, pod, N, looks, endpoint and
                                        #   hypothesis. `plan` pins refs to shas, preflights, prepends an A/A
                                        #   per harness and writes `resolved`; `run` goes in order, skips DONE
                                        #   and STALE, resumes RUNNING and NEVER merges; `status` derives
                                        #   each entry's state from its record — nothing is stored
manamap pilot sim-findings <slug> [--run R] [--boards] [--write] [--json]
                                        #   THE SIM DEBRIEF'S SKELETON: per run, findings with ids,
                                        #   intervals and sources (rate vs the null, piloting, how we
                                        #   lost, what was held, first attack, wipes, targeting; --boards
                                        #   adds recurring shapes where the logs are). Prose is the
                                        #   sim-debrief agent's and may cite only finding ids
manamap pilot validate-sim-findings <slug>   # every citation a finding of that run, every number the record's
manamap pilot merge-sim-findings <slug>      # recompute the skeleton, take the prose, refuse what does not hold
manamap pilot study <slug> [list|new "<question>"|show NNN [--facts]|facts NNN [--write]|add NNN --agent A --from F|call NNN --decision D --decided-by S --pilot-words "…"|install NNN]
                                        #   THE STUDY (2026-11-21): one question about one deck — the facts from
                                        #   every source (log, debrief, stacks, engine, context, recon, queue,
                                        #   ledger, DeckCheck, prices, in-deck neighbours, coverage, the
                                        #   goldfish LAST and labelled), each agent's answer kept with its model
                                        #   and timing, the call, who decided, the pilot's words. The artifact a
                                        #   decision rests on; `install` validates, stamps and freezes it
manamap pilot card-dossier <slug> "<card>" [--branch B] [--json]
                                        #   everything the bench knows about one card in one deck, one fact a
                                        #   line with its tier (✓ ◆ ★) and source; what `try` and `net-change`
                                        #   print before any instrument's row
manamap pilot validate-study <slug> [NNN]    # decided_by required; the goldfish never the sole decider, never a
                                        #   decider on a card it cannot read; every citation resolves
manamap pilot sim-boards <slug> <run> --criterion C [--n N] [--top K] [--lift|--stack] [--json]
                                        #   WHICH MOMENTS ARE WORTH LIFTING, and how often they RECUR:
                                        #   widest / modal / death / held / pre-wipe / lethal-missed /
                                        #   first-attack each name a cut and a SHAPE; the shortlist is
                                        #   ranked by games reaching the shape (Wilson interval), and the
                                        #   exemplar lifts through sim-scenario with `extras.finder`
manamap pilot validate-lift <slug> [--stack NNN]   # a committed lifted board against a fresh lift of its
                                        #   cut: FAIL while it has no verdict yet, NOTE once the loop finished
manamap pilot sim-scenario <slug> <run> --game G --turn T [--step "declare blockers"] [--stack]
                                        #   lift one board into a game_state v2 scenario (question left to you)
manamap pilot deck-version <slug> [list] [--json]   # every list this deck has been, from git; games per version
manamap pilot deck-version <slug> show V4 [--full] | tag <name> [--at V4] [--note …] | restore V4 [--write] [--no-chain]
                                        #   restore --write goes through check_in.apply (the
                                        #   version's own bytes, .txt.bak, the chain). Refused:
                                        #   a keep-list card on the cut side, an archived deck,
                                        #   and a SLEEVED deck unless V4 IS its paper version
                                        #   (that re-syncs with cardboard; anything else is a branch)
manamap pilot promote <slug> [--to bench|sleeved] [--show] [--force --reason "…"]
manamap pilot demote  <slug> [--to dev|bench]
                                        #   THE ENVIRONMENT LADDER (PRD §3): dev / bench /
                                        #   sleeved. SLEEVED **is** the paper lock and is never
                                        #   stored; BENCH is the default and stores nothing; only
                                        #   `dev` is written, by `build`. The gate reports PER
                                        #   REQUIREMENT with the command that clears each one
manamap pilot deck-state <slug>                     # is this still a deck, or a pile of cards
manamap pilot deck-state <slug> archive|retire|supersede|revive --reason "…"
manamap pilot deck-delete <slug>                    # never sleeved, never played, never published
manamap pilot validate-deck-versions <slug>         # the lifecycle, the lock, and the contradiction
manamap pilot deck-notes <slug> cause <id> --cause <code>   # how one logged game ended
manamap pilot deck-notes <slug> mark <id> --mark KEY=N …   # THE PILOT'S COUNTS for one logged game (2026-10-21):
                                        #   config.PILOT_MARK_KEYS — commander_turn, both_turn,
                                        #   first_wheel_turn (0 = never), wheel_with_commander (1/0),
                                        #   kept_wheels, kept_bodies, commander_removed, game_turns,
                                        #   and (2026-12-13, the goldfish against the table)
                                        #   gate_cleared (1/0: the gate the goldfish page names),
                                        #   wiped_turn and commander_removed_turn (0 = never). The
                                        #   goldfish page's "At the table" sets them beside the
                                        #   goldfish's own split, n on every figure, nothing tested.
                                        #   A sidecar (log_marks.json) like the cause; later marks
                                        #   merge over earlier ones; summarised in info.json's
                                        #   record.marks with n/min/max/never beside each mean and
                                        #   two rates (wheel_with_commander, kept_hand_passes_rule).
                                        #   AUTHORED — the instrument the pilot trusts where the
                                        #   goldfish is blind; an agent may quote a mark, never write one
manamap pilot validate-log-causes <slug>            # the cause vocabulary, its ids, and result clashes
manamap pilot deck-branch <slug> [list] | new <name> --from <file> [--why …] [--kind overhaul|package|upgrade|mana-tune] [--intent "…"] [--from-log ID]
                              # (2026-12-09, roadmap 4.4, 4.5, 4.7) a branch is ONE PACKAGE with a kind and an intent; with
                              # no card changes, --intent opens an investigation study on it. `new` and every `stage` print
                              # the BUILD CARD (size, identity, legality, lands, bracket floor vs target, Game Changers);
                              # a Game Changer past the target's allowance is REFUSED at stage. `build-card <name>` alone.
manamap pilot deck-branch <slug> new <name> --hypothesis "…" [--cut "<card>" …]
manamap pilot deck-branch <slug> hypothesis|cut|pile|override <name> …
                              # THE BRANCH RECORD (2026-12-14, E-BR-1/4): a HYPOTHESIS (absent reads the null:
                              # no card in the pile moves the gate or outcome), a STAGE (dev = open work; stage =
                              # the accepted change set, frozen; prod is the merged list), a PILE of cards to test
                              # (`pile <name> --card X --source S`, or `--csv <file>`: the map's "Download CSV" or
                              # any CSV with a `name` column; names the corpus lacks are left out; or `--pile-json`:
                              # a hunt's result from /build-pile, each card with its angle, reason, incumbent and
                              # verdict, which also land in the branch's `verdicts`), and OPEN SLOTS: `--cut` names a card the
                              # hypothesis takes out before its replacement is known. The card stays in the list
                              # (a legal, measurable 100) until a `stage --out <it>` fills the slot; `propose`
                              # refuses while one is open. `override <name> --card X --accept|--decline --why "…"`
                              # is the pilot's call on a pile card: the words are REQUIRED; an accept stages the card
                              # for `--out` or the one open slot. Edits refuse a branch that is not dev.
manamap pilot deck-branch <slug> mana-tune <name> [--why "why a shortfall stands"]
                              # mana-fit on the FINAL list, recorded against its sha: `propose` refuses a branch whose
                              # colours are short without one (no version ships without tuned mana, 4.4)
manamap pilot history <slug> [--write]   # THE CHANGE LOG (4.10): CHANGELOG.md (NOT the legacy hand-written HISTORY.md), one entry per merge — start, swaps
                              # with their whys, studies, what was tested (nulls too), the mana tune. Rendered from
                              # tracked files; merge re-renders it; validate-history compares
manamap pilot validate-history <slug>   # CHANGELOG.md equals a fresh render of the merged branches
manamap pilot outclassed [status|next|record|export|show|pin]   # OUTCLASSED BY, VALIDATED (Epic 5):
                              # the index nominates, the outclassed-checker decides against
                              # docs/outclassed-rubric.md; records.jsonl keeps pass AND fail;
                              # the card viewer shows only passes (validated.json)
manamap pilot validate-outclassed   # every record sound and unique; validated.json = the render
manamap pilot nightly [--notify] [--dry-run] [--catch-up]   # THE NIGHTLY RUN (Epic 7): new sets since the corpus,
                              # un-debriefed games, queue items waiting, outclassed pairs on decks
                              # under construction, pre-registered studies due (studies_planned.json)
                              # -> data/findings.json. No LLM call. --catch-up (2026-12-14) first re-reads
                              # each live profiled deck on an older model or list, ONE AT A TIME: regen
                              # --slug, stress, experiments --snapshot, then a commit of that deck's paths
                              # (never a push). A deck with uncommitted changes is skipped, another heavy
                              # job stands it down, and it starts no deck after 5 hours; each deck is a
                              # finding. While iterating, re-read only the deck in hand; the fleet catches
                              # up here. `make nightly-install` schedules it at 01:00 (launchd), on Sean's word
manamap pilot findings [list|ack <key>]   # the feed: each finding with the command that acts on it
manamap pilot refresher <slug> [--json]   # NEW SINCE YOU LAST PLAYED IT (Epic 10): the last logged
                              # game's list vs today's, in copies, lands last, + the combo lines the
                              # new cards opened; in info.json `refresher`, first panel of "Play it"
manamap pilot deck-branch <slug> round <name> [-m "what was staged"] | rounds <name> [--json]
                              # THE LOOP'S RECORD (4.2, 4.3, 4.8): after a re-measure, the KPI rows of the CURRENT
                              # net_change.json -> FIX (a KPI fell) / CLEAR WIN / FLAT, and the STOPPING RULE: six
                              # rounds, or the KPIs unmoved by their MDE for two -> "needs a larger overhaul" or
                              # "not achievable in this style". /branch-loop drives it; it never merges
manamap pilot deck-branch <slug> show <name> | diff <name>
manamap pilot deck-branch <slug> merge <name> [--write]
                                        #   a candidate 99 not yet in the sleeves: diff it,
                                        #   MEASURE it
                                        #   (`--branch` on fetch-deck / bracket-check / deck-combos /
                                        #   mana-analysis / goldfish / deck-facts /
                                        #   deck-audit / deck-map), and merge on your word
                                        #   that the list is in the sleeves
                                        #   ONLY A PROPOSED BRANCH MERGES (2026-12-15): merge
                                        #   refuses OPEN, STALE and OUTRUN; propose (study,
                                        #   version, mana tune) comes first
manamap pilot diagnose <slug> [--branch N] [--vs main] [--iterations N] [--json] [--write]
                                        #   the vitals: engine online against what the deck
                                        #   DECLARES, stall risk, mana — every rate with its
                                        #   interval; `--vs` adds the interval on the DIFFERENCE
manamap pilot validate-diagnostic <slug> [--branch N]
                                        #   the vitals' form: every rate carries its
                                        #   interval, and an unavailable block is ABSENT
                                        #   rather than zeroed
manamap pilot try <slug> --out A --in B [--out C --in D …] [--branch N] [--each] [--stage NAME] [--json]
                                                               # THE SWAP LOOP: one screen, nothing written; --stage after
                                        #   also --add N / --cut N / --set N=Q [--side]: the
                                        #   same validator `edit` uses (`deck_edit.plan`)
manamap pilot edit <slug> [--add N]… [--cut N]… [--swap OUT=IN]… [--set N=Q]… [--side] [--note …]
                          [--dry-run] [--no-chain] [--rebuild] [--json]
                                        #   a BENCH or BREWING deck edited IN PLACE, rebuilt
manamap pilot edit <slug> undo|redo|history [--json]           # the journal, replayed
manamap pilot save-version <slug> --note "…" [--json]          # the edits -> a git version, then its version list
manamap pilot validate-protected <slug>                        # protected.json: the pilot's keep list, gated
manamap pilot net-change <slug> --branch N [--write] [--full] [--json]
                                        #   THE REPORT A PURCHASE RESTS ON, opening on
                                        #   THE PROFILE: rows grouped by what they mean,
                                        #   each with now -> branch, change and 95% range,
                                        #   then the guard GRADED when one was named and
                                        #   the rule's word, what it cannot see, the
                                        #   deterministic mana half, the cost, Forge, the
                                        #   cards (non-lands then lands, alphabetical) and
                                        #   a line on what each row measures. `--full` adds
                                        #   the long definitions, `try`'s automatic notes,
                                        #   reward and risk, and where each card sits.
                                        #   `--json` is only JSON on stdout.
                                        #   ONE GUARD, TWELVE EXPLORATORY (2026-09-29;
                                        #   the guard OPTIONAL since 2026-10-28): the
                                        #   objective, when named, is one row written down
                                        #   before the run and shown among the others; the
                                        #   branch is judged on the whole profile. The
                                        #   rows are a FAMILY, each with the interval on
                                        #   its difference, and a verdict needs the MDE
                                        #   AND Holm across the family. Swept before it
                                        #   shipped: 0 of 438 tracked verdicts moved
manamap pilot validate-net-change <slug> --branch N
                                        #   nothing under the MDE may be ranked, nothing
                                        #   over it may be called noise unless Holm refused
                                        #   it, an interval must agree with its own flag,
                                        #   `design.primary` is the objective's axis, and an
                                        #   unavailable block owes a reason
manamap pilot validate-branch <slug> --branch N
                                        #   an objective, when there is one, is falsifiable
                                        #   and names an axis the deck PRODUCES (none is
                                        #   allowed since 2026-10-28); a proposal says what
                                        #   it means to become and freezes both shas
manamap pilot calibrate [--iterations N] [--json]
                                        #   DOES THE MODEL PREDICT ANYTHING? Correlates every
                                        #   deck's goldfish figures against its real Forge win
                                        #   rate. REFUSES a coefficient below 10 decks with
                                        #   20+ games each and says what would close the gap —
                                        #   a Spearman on five points is a null wearing a
                                        #   finding's clothes
manamap pilot decisions <slug> [list|show ID|outcome|backfill|adopt-policy] [--dry-run] [--json]
                                        #   THE DECISION LEDGER (decisions.jsonl, append-only): every
                                        #   propose / withdraw / reject / merge with the prediction frozen
                                        #   at that moment; `outcome` joins the merged list's own runs to
                                        #   the merge it closes (predicted beside realised, inside or not)
manamap pilot validate-decisions <slug> #   sequential ids, the closed kind vocabulary, a reason on every
                                        #   withdraw and reject, an outcome that names a merge
manamap pilot deck-branch <slug> [list|new|show|diff|stage|unstage|commit|log|propose|withdraw|reject|merge|delete|summary|objective|build-card|mana-tune]
                                        #   `summary <name> --title "…" --blurb "…"` (2026-10-20): the branch
                                        #   in plain words, written by Jarvis, no digits — the pages' headline
                                        #   `objective <name> --objective "<axis> <op> <n>[ @pod]" --why "…"`
                                        #   (2026-10-21): RE-AIM an OPEN branch; the old line stays dated in
                                        #   branch.json's objective_history; refused once proposed or merged;
                                        #   `net-change --write` re-grades. Written for finisher-v1, whose
                                        #   first line (finisher wheel by T8) fell BY CONSTRUCTION when the
                                        #   wheels it counted were cut
                                        #   `withdraw --reason` and `reject --reason` write the ledger;
                                        #   REJECTED is a derived branch state, stored nowhere
                                        #   MEASURE TWICE (2026-10-01): after `commit`,
                                        #   `forge-cast-check <slug> --branch B --adds --write`
                                        #   proves every add in a shell; `simulate <slug>@B`
                                        #   REFUSES an add not PLAYED under the harness.
                                        #   THE GIT WORKFLOW FOR A DECK. `new` takes an
                                        #   OPTIONAL --objective — a GUARD (2026-10-28, the
                                        #   pilot; it was required): `<measure> <op> <number>`,
                                        #   or the real table: `forge.win_rate >= 0.25
                                        #   @standard-v3` — a Forge axis is a property of
                                        #   the list AT A TABLE, so it names its pod or is
                                        #   refused; `candidates.FORGE_OBJECTIVE_AXES`. Given,
                                        #   it is still parsed by `parse_objective` alone and
                                        #   shown among the rows; absent, net-change's state
                                        #   is `no objective` and the sixteen rows are the
                                        #   whole read. Serve's `branch/new` and Build's
                                        #   branch form follow the same rule. `commit` freezes a
                                        #   list with a message; `merge` is the pilot's word
                                        #   that the list is in the sleeves. Merge backs up,
                                        #   runs the chain, records that it landed, and NAMES
                                        #   what is now stale. `stage --out X --in Y` is
                                        #   THE STAGING AREA: one card out, one in, ONE
                                        #   FOR ONE so the list is never briefly a 98,
                                        #   written through check-in's own refusals and
                                        #   recorded with its provenance so a report can
                                        #   name WHICH swaps bought the delta
manamap pilot close <slug> [--branch N] [--component SUBSTRING] [--write]
                                        #   the bottleneck becomes a POOL. Seeds from the
                                        #   component the diagnostic named and mines the
                                        #   corpus two ways — the centroid of its members in
                                        #   the FUNCTION space, and the rarest role two or
                                        #   more of them share. Reported separately because
                                        #   they disagree, and the disagreement is the
                                        #   information; `--write` fills pool.txt
manamap pilot assess <slug> [--branch N] --pool <file|library|->
                                        #   TRIAGE FIRST, before spending: is it legal, what
                                        #   does it cost, what is it GATED on, does it feed a
                                        #   declared component, and can any model here even
                                        #   SEE it. Names what is worth measuring
# The browser can now do the whole loop: the Atlas library's "Treat a deck…"
# opens a branch from a pile (`branch/new`), the deck doctor turns a sentence
# into a falsifiable objective (`branch/objective`, MODE objective, proposes
# only), `branch/upgrades` ranks the swaps, `branch/stage` accepts one, and
# `branch/net-change` measures the whole branch. MERGE AND DELETE STAY HERE —
# a merge rewrites decklist.txt and runs the regeneration chain.
manamap pilot deck-branch <slug> propose <name> --as v1.0.2 --study NNN [--why "…"]
                              [--anyway --reason "…"]
                                        #   THE MERGE REQUEST: accept this branch as the
                                        #   deck's next version (PROPOSED: accepted, not
                                        #   merged) on a study. Freezes the DECISION (which
                                        #   list, which report, which grade, which study).
                                        #   Refuses an unmeasured branch, a report that
                                        #   measured a different list, and a taken version
                                        #   tag. The branch's states are OPEN, PROPOSED,
                                        #   PROPOSED · STALE, PROPOSED · OUTRUN, MERGED and
                                        #   REJECTED — all derived, none stored.
                                        #   SAME `--as` AMENDS (2026-09-12, #46): it keeps
                                        #   the version, appends the new `--why` to the old
                                        #   and pushes the acceptance it replaces onto
                                        #   `proposal.history`. A DIFFERENT `--as` still
                                        #   refuses — that is a change of mind about what
                                        #   the list becomes — and goes through `withdraw`.
                                        #   Before this, one `stage` and one `commit` made
                                        #   a proposal STALE and the only way back was
                                        #   `withdraw` + retyping the whole reason, which
                                        #   DISCARDED `accepted_on` — the objective, its
                                        #   grade and its reading at the moment you said
                                        #   yes. `stage` and `commit` now print one line
                                        #   saying the branch is proposed and what the edit
                                        #   costs. `--reason` without `--anyway` is
                                        #   REFUSED: it parsed, proposed, and wrote an
                                        #   empty `why` (#48).
manamap pilot deck-branch <slug> withdraw <name>
                                        #   take the proposal back; the branch stays open,
                                        #   measured and measurable
manamap pilot mana-fit <slug> [--branch N]
                                        #   RIGHT-SIZE THE MANA TO THE SPELLS THAT ARE
                                        #   ACTUALLY IN THE LIST. `mana-analysis` measures
                                        #   the gap and stops; this prices it per colour and
                                        #   proposes the lands, rocks and dorks that close
                                        #   it, ranked by how many SHORT colours each one
                                        #   covers at once. Run it whenever the nonland half
                                        #   moves — the shortfall changes the moment a spell
                                        #   does. Composes `mana-analysis`, never recomputes;
                                        #   names a SPLASH whose target is driven by one card.
                                        #   THIS AND `mana-analysis` ARE THE WHOLE OF THE
                                        #   EVIDENCE FOR A LAND SWAP: the goldfish plays the
                                        #   first land in hand and credits its colours the
                                        #   same turn, so LANDS have no tapped state and it
                                        #   cannot rank two that make the same colours — a
                                        #   twelve-land `candidates` sweep returned two
                                        #   distinct readings, with an always-tapped land
                                        #   tying one that never enters tapped
manamap pilot upgrades <slug> [--branch N] [--pool <file|library|->]
                                        #   WHAT IN THIS LIST HAS A CHEAPER CARD DOING ITS
                                        #   JOB. The obsolescence index read deck-aware:
                                        #   ranked by its own 0-1 strength, filtered to the
                                        #   identity and what you already run.
                                        #   Every row carries what the card COSTS you as
                                        #   well as what it gains, and two measured flags —
                                        #   the two cards share no job (the SEARCH failed,
                                        #   5.68% of strong pairs) and the replacement is
                                        #   newly combat-gated (7.62%). It PROPOSES;
                                        #   `candidates` measures
manamap pilot candidates <slug> --pool <file|library|-> [--axis A] [--cut CARD] [--limit N]
                                        #   rank a pool by what each card MEASURABLY does:
                                        #   substitute, re-run, report the delta. Anything
                                        #   under the MDE is marked as noise, not ranked.
                                        #   `--pool library` reads pool.txt, written by
                                        #   the Atlas's "consider these" on a pile
manamap pilot merge-debrief <slug>      # the debrief agent's annotations in, by entry id
manamap pilot validate-debrief <slug>   # the annotation held to the log and the 99
manamap pilot validate-poh-procedures <slug>     # the procedures the deck page shows; the JSON had no gate at
                                        #   all: the closed condition vocabulary (mirrored
                                        #   from deck_notes.CAUSES so the dossier can COUNT
                                        #   how games end), the five normal phases, ordered
                                        #   steps as LISTS because the renderer emits <ol>,
                                        #   and every non-empty `grounded_in` resolving
                                        #   against log.jsonl. An EMPTY grounded_in is
                                        #   honest and never an error
manamap pilot validate-pilot-policy <slug>       # the declared piloting rules: every rule
                                        #   named, reasoned, keyed on a channel the
                                        #   simulator computes (`spell_token_copy`, `wheel`, `partner`)
                                        #   and a counter that channel's gate reads, and —
                                        #   for a `forge` section — on an AiProps key Forge
                                        #   reads whose MASTER TOGGLE is on. A `keep` rule
                                        #   (2026-10-21) is REPORTED, never enforced.
                                        #   edgar-vampires holds a `forge` rule; sharknado
                                        #   holds the wheel hold and a keep rule
manamap pilot install-agent <slug> --routine R   # an agent's whole-file handoff becomes
                                        #   the tracked artifact, STAMPED with the decklist
                                        #   sha. THE ONE PLACE that happens: a `cp` cannot
                                        #   stamp, and for months nothing stamped engine.json
                                        #   or tutor_guide.json at all, so `deck-status`'s
                                        #   staleness check could never fire
manamap pilot captains-log <slug>       # which nights this deck flew, and which are rendered
manamap pilot merge-captains-log <slug> # the captains-log agent's prose in, by night
manamap pilot validate-captains-log <slug>  # the log held to the nights it renders
manamap pilot prescribe <slug> "<question>"   # open ONE question to the doctor (accumulates under prescriptions/)
manamap pilot prescribe <slug> --list | --merge <id>
manamap pilot validate-prescription <slug> [--id ID]  # the diagnosis contract, scoped; stale = form only
manamap pilot deck-audit <slug> [--archetype A] [--json] [--out D/]  # cited axis targets + engine activation
manamap pilot card-value <slug> [--metric M] [--iterations N] [--json] [--out D/]
                                        # what each card is WORTH: swap it for a blank, measure the loss
                                        # needs `model_combat`; invisible cards are EXCLUDED, not ranked last
manamap pilot validate-pending <slug> [--json]   # the queue: decided, not yet applied
manamap pilot deck-status --all         # THE FLEET VIEW: every deck, stale count, queued count
manamap pilot validate-diagnosis <slug>    # diagnosis form; axes re-derived, cuts checked against verified stacks
manamap pilot deck-map <slug>           # the constellation: local layout + cities/neighbourhoods
manamap pilot merge-deck-map <slug>     # cartographer's names in — `label`/`gloss` ONLY
manamap pilot validate-deck-map <slug>  # names distinct, membership untouched
manamap pilot engine-facts <slug> [--json] [--out D/]  # the deterministic engine brief
manamap pilot engine-graph <slug> [--branch B] [--json] [--write] [--abilities [CARD …]]
                                        # THE ENGINE, COMPUTED (2026-11-22): typed events between cards from
                                        #   their Forge scripts — stages, components with odds, lines as shapes,
                                        #   single points of failure; --write builds engine.json v2, the reading kept
manamap pilot validate-engine <slug>    # stages, completeness, verified_by re-checked
manamap pilot cache-rebless <slug>             # re-record every STALE_OK routine, zero spawns
manamap pilot impact <slug> [--json]           # card/figure/target/zone staleness report (free)
manamap pilot validate-strategic-frame <slug>  # frame form + candidate-line flags
manamap pilot check-in <slug> --from F  # a PAPER list → decklist.txt: diff, refuse, apply
manamap pilot check-in <slug> --set-printing "Name" "(SET) CN" [--foil] [--no-chain] [--branch B]
                                        # ONE line → the exact card sleeved; chain, no version, no agents
manamap pilot targeting <slug>          # who the pod attacks, measured from sim logs
manamap pilot fetch-deck <slug>         # decklist.txt → cards.json (Scryfall)
manamap pilot validate-deck <slug> [--format F]  # cards.json against the DECK'S format: size, copies
                                        #   (main + side, CR 100.4a), commander, identity, legality,
                                        #   sideboard (≤15 constructed, none in Commander, no commander in it)
manamap pilot validate-stack <slug> [--stack NNN]   # citation contract (stacks + decisions)
manamap pilot validate-stack <slug> --scenario-only # preflight BEFORE spawning a resolver
manamap pilot scaffold-targets <slug>   # a DRAFT goldfish_targets.json to EDIT — derived from
                                        #   contained combo lines and role axes, marked
                                        #   "scaffolded": true until a person rewrites it
manamap pilot goldfish <slug>           # seeded Monte Carlo metrics → goldfish_metrics.json
manamap pilot pods [<name>] [--calibration] [--power] [--json]   # THE NAMED TABLES. `simulate <slug> --pod standard-v3`
                                        #   expands to the same --vs flags and the SAME RUN ID,
                                        #   and carries each seat's archetype, bracket and AI
                                        #   profile. `vito-era` is kept so a pre-2026-09-02
                                        #   record stays reproducible rather than only readable
                                        #   `--calibration` pools every tracked run that faced a
                                        #   table and says what the NULL is. standard-v3 (THE
                                        #   DEFAULT, 8 runs / 350 decided games): sythis 0.406,
                                        #   SUBJECT 0.257, abaddon 0.231, jarad 0.106 — the null
                                        #   is 0.257, not the 0.25 a four-player rate reads
                                        #   against. `standard` is worse still: giada 0.539
                                        #   DOMINATES and the subject chair is 0.181
manamap pilot metrics [--group G] [--status S] [--verbose] [--problems]
                                        #   THE CATALOG (PRD §14): one definition per figure,
                                        #   which ENGINE answers it, and what is UNAVAILABLE
                                        #   and why. 13 published, 2 opt-in, 2 derivable,
                                        #   10 unavailable. `--problems` puts today's answer
                                        #   beside each of PRD §2's six pod-night problems:
                                        #   2 of 6 fully answerable, 2 partly, 2 not at all
manamap pilot benchmark [<slug>|--all]  # THE STANDARD BENCHMARK (PRD-v1 §9): four measures
                                        #   under ONE frozen configuration — fixed seed,
                                        #   fixed iterations, UNIFORM model flags that
                                        #   override each deck's own opt-in, because
                                        #   comparability is the whole requirement.
                                        #   Reads the 99, never the declaration. Emits NO
                                        #   aggregate score: §14.1 is open and the fleet
                                        #   spread says speed is not archetype-neutral.
manamap pilot validate-goldfish-targets <slug>  # the DECLARATION itself: cards still in the 99,
                                        #   and any card in 2+ passing stacks with no component
                                        #   + THE DECK'S KPIs (2026-12-09): `kpis` is 1-4 of
                                        #   {name, why, row}; row is a net-change ROWS label the
                                        #   deck's diagnostic.json reads, or null + `gap` (a DECLARED
                                        #   blind spot). Every run says which KPIs are read and
                                        #   which are BLIND, or that none are declared.
                                        #   + THE PROFILE (2026-12-12): one KPI is `"tier": "primary"`
                                        #   (the thing the deck wins by; with no tier written, the
                                        #   first), the rest secondary; `guardrails` is up to four
                                        #   {row, why} a change must not make worse (never a KPI's
                                        #   row); `stress` is up to three scripted hits {kind, why}
                                        #   with a `turn` (wipe, commander_removal, graveyard_exile)
                                        #   or a `target` (counterspell, permanent_removal).
                                        #   THE PRIMARY IS THE GATE (the pilot, 2026-12-12: "there is
                                        #   a gate that we need to clear by T4 or T5 ... that sets up
                                        #   the T8 -- T10 WIN"): a KPI row may be one of
                                        #   `net_change.GATE_ROWS` (commander out by T4/T5, 4+ power
                                        #   on board by T4/T5, a mana ahead on T4/T5, killed by T8,
                                        #   commander lethal by T8), read beside the sixteen-row
                                        #   family and never in it (`gates` in net_change.json).
                                        #   `net-change` leads with PRIMARY, secondary, then which
                                        #   GUARDRAILS fell; `deck-branch round` reads a fallen
                                        #   guardrail as FIX. Reported, never refused.
manamap pilot stress <slug> [--branch B] [--kind K] [--iterations N] [--sweep 4-8] [--unanswered] [--json]
                                        # THE STRESS TESTS, RUN (2026-12-12): each declared hit
                                        #   played on the same seeds as the clean games; its paired
                                        #   cost on the primary, secondary and guardrail rows, and
                                        #   what the hit actually took (mean, median, min, max, the
                                        #   share of games it found nothing). The hit is AUTHORED:
                                        #   how the deck takes it, never how often a table deals it.
                                        #   RUNNABLE today: graveyard_exile, commander_removal (the
                                        #   recast pays two more), wipe (every creature and what it
                                        #   was doing; nothing cast in response), permanent_removal
                                        #   (one NAMED permanent, exiled once it has been out a turn,
                                        #   with everything it set up) and counterspell (one NAMED
                                        #   spell's first cast: it counts and does not resolve).
                                        #   The two that name a card are runnable CARD BY CARD: a
                                        #   target the model cannot hit faithfully (today, any
                                        #   counterspell target but Approach of the Second Sun) is
                                        #   named NOT RUNNABLE with the reason, never run as
                                        #   something smaller. `turn` is optional on both.
                                        #   Each hit is also read on the kill split by route at
                                        #   the win's turn (tier `route`, 2026-12-13). `--sweep
                                        #   4-8` runs each hit at every one of those turns instead
                                        #   of its declared one, one paired run a turn; the page
                                        #   draws the cost on the gate and the win by turn.
                                        #   BLOCKERS (2026-12-13): one chump a turn on the biggest
                                        #   attacker from turn five, asked of EVERY profiled deck
                                        #   (`stress.STANDARD`; a deck may declare its own turn, and
                                        #   it does not count against the three). The attack
                                        #   triggers fire; its damage and commander damage do not;
                                        #   its own printed trample carries the damage over a 1/1.
                                        #   ANSWERED (2026-12-13): each wipe, commander removal and
                                        #   permanent removal is also run answered, from what the
                                        #   turn left untapped and when held up (all its mana, the
                                        #   held mana not charged: a ceiling). An answer is an
                                        #   instant or flash spell in hand (`answer_profile`): the
                                        #   board made indestructible or phased out, the spell
                                        #   countered, or one target protected or the spell
                                        #   redirected. A list with no answer says so. Battlefield
                                        #   answers (Selfless Spirit, Boots, Greaves) are not read.
                                        #   `--unanswered` skips them; a sweep never runs them.
                                        #   Each run is logged (goldfish_log.jsonl) unless --no-log.
manamap pilot experiments <slug> [--json] [--rows]
                                        # THE GOLDFISH EXPERIMENT LOG (2026-12-12): the pinned
                                        #   list's figure on each profile row (absent with the
                                        #   reason when the reading on disk does not hold it),
                                        #   then every logged run under its thesis and group:
                                        #   lift, interval, what the run could resolve. Reads
                                        #   `goldfish_log.jsonl` (append-only; `stress` writes a
                                        #   run per hit unless `--no-log`; `try` and `net-change
                                        #   --write` write one only with `--thesis ID` or `--log`,
                                        #   so a bare try stays silent and a regen appends
                                        #   nothing; `validate-experiments` gates its form).
                                        #   `try` prints the gate rows under the family's.
                                        #   Separate runs' lifts do not add.
manamap pilot experiments <slug> --snapshot
                                        # append the pinned list's profile figures as a `baseline`
                                        #   line, once per list and model: the only record of these
                                        #   figures across versions (the goldfish page draws it)
manamap pilot goldfish-read <slug> [--write] [--json]
                                        # THE GOLDFISH READ (2026-12-12): the goldfish page as
                                        #   FINDINGS with ids (`G-<sha8>-NN`: each KPI, gate
                                        #   condition, gate-to-win split, curve, guardrail and
                                        #   logged hit or swap, with its figures), then the
                                        #   agent-written read over them and its state:
                                        #   reviewed / not reviewed / written for an older
                                        #   reading. `goldfish_read.json` is tracked; the
                                        #   findings are recomputed on every write and only
                                        #   whitelisted prose is kept. `/goldfish-read` runs the
                                        #   loop (reader, then skeptic), on the pilot's word.
manamap pilot merge-goldfish-read <slug> [--verifier]
                                        # take the reader's prose, or the skeptic's verdict on
                                        #   the prose already merged. Refused before the write:
                                        #   a number that is not in a finding the sentence cites,
                                        #   a citation that is not a finding, an id inside a sentence,
                                        #   more figures than the budget (2 in the headline, 3 a
                                        #   section: an argument, not a recital), fewer than two
                                        #   or more than four sections, anything over its words.
                                        #   New prose drops the old verdict.
manamap pilot validate-goldfish-read <slug>
                                        # the same contract on the tracked file. Freshness is a
                                        #   state the page shows, never a failure.
manamap pilot branch-read <slug> --branch B [--write] [--json]
                                        # THE BRANCH READ (2026-12-14): a branch's net-change as
                                        #   FINDINGS with ids (`N-<sha8>-NN`): each hypothesis
                                        #   CLAIM read off its row (as expected / against / no
                                        #   call — the instrument's reading, never a ruling), the
                                        #   deck's KPIs and guardrails, the other rows that moved,
                                        #   the gate-to-win split on both lists, coverage and
                                        #   blind spots, the bracket, the swaps and the pile; then
                                        #   the agent read and its state. `branch_read.json` is
                                        #   tracked, rewritten by every `net-change --write`; the
                                        #   branch page draws it as the scorecard. `/branch-read`
                                        #   runs the loop (branch-reader, branch-read-skeptic).
manamap pilot merge-branch-read <slug> --branch B [--verifier]
                                        # the goldfish read's contract on a branch. Prose kept
                                        #   for an older measurement is held to the findings it
                                        #   was written for (`prose_findings`): older, not wrong.
manamap pilot validate-branch-read <slug> --branch B
                                        # the contract, the stored state, and the findings are
                                        #   the measurement's as it stands.
manamap pilot deck-branch <slug> hypothesis <b> --claim "NAME=ROW:better|hold|cost"
                                        # what the hypothesis says should happen, each on one
                                        #   net-change row (repeatable; replaces the claims whole)
manamap pilot thesis <slug> open "<question>" [--name ID] [--row "<goldfish row>"]
manamap pilot thesis <slug> close <id> --state kept|dropped --why "<the pilot's reason>"
                                        # A THESIS is an idea about how the deck is built or
                                        #   operates ("what if Call the Spirit Dragons was a
                                        #   wincon"), never a better card for the plan it has.
                                        #   `--row` is the row it expects to move; a run made
                                        #   with `--thesis ID [--group NAME]` is read on it too.
manamap pilot mana-analysis <slug>      # the mana audit, deterministic — run AFTER goldfish (embeds its figures)
manamap pilot scenario-facts <slug> [--stack NNN]  # the deterministic brief for ONE scenario
manamap pilot validate-tutor-guide <slug>   # every fetch target is in this deck
manamap pilot diagnosis-report <slug>   # render diagnosis.json as readable markdown
manamap pilot build-index               # → data/decks/index.json (the deck manifest the viz reads)
manamap pilot restamp [--check]         # every COMPOSED status file at once — each live deck's versions.json + info.json,
                                        # the fleet file, the manifest; --check writes nothing, exits 1 if
                                        # any is behind (the prepush preflight runs it first, 2026-11-12)
manamap pilot cache-status <slug>       # have an agent routine's inputs changed?
manamap pilot cache-record <slug> --routine R   # record what produced an artifact
manamap pilot cache-clear <slug>        # drop cache records
manamap pilot cache-snapshot <slug>     # every routine's status BEFORE a cache-format change
manamap pilot cache-rerecord <slug>     # re-fingerprint what a FORMAT change invalidated (gated
                                        #   on a snapshot; never a way to make a red board green)
manamap pilot merge-prose <slug> --routine R  # an agent's .agent-out prose in, keys it owns ONLY
manamap pilot validate-strategy         # form-check strategy.md + CHANGELOG
manamap pilot build-strategy-db         # chunk + embed strategy.md
manamap pilot query-strategy "…" --json # semantic top-k strategy search
manamap pilot lookup-strategy <id> --json  # exact section fetch (strategy:tempo)
```

## Data layout

```
data/rules/                    gitignored (regenerable): comprehensive_rules.txt,
                               rules_index.json, rules_embeddings.npy, sidecars
data/strategy/                 strategy.md + CHANGELOG.md tracked;
                               strategy_index.json / strategy_embeddings.npy /
                               .strategy-db-meta.json gitignored (regenerable)
data/decks/<slug>/             all tracked:
                               brief.json            authored (build side only)
                               candidate_pool.json   deck-analyst
                               build_plan.json       build-deck (deterministic) + deck-architect ⇄ deck-critic merge
                               bracket_report.json   bracket-check (◆)
                               combos.json           deck-combos --write (◆): known lines + near misses
                               decklist.txt          authored, OR build-deck --write-decklist
                               cards.json            fetch-deck
                               goldfish_targets.json authored
                               goldfish_metrics.json goldfish
                               stacks/NNN-*.json     authored scenario + resolve loop
                               decisions/NNN-*.json  pilot-notes
                               strategic_frame.json  strategy-researcher (consult)
                               manual_prose.json     pilot-notes (five keys; card_roles/mana_base/upgrades/
                                                     editors_letter/pilots_log are FROZEN legacy, unowned)
                               pilot_feedback.md     authored, OPTIONAL (free-text pilot notes; the log supersedes it)
                               log.jsonl             AUTHORED, append-only — `deck-notes add` (the captain's log)
                               log_annotations.json  debrief agent, by entry id — `merge-debrief` / `validate-debrief`
                               log_causes.json       AUTHORED — how each game ended, closed vocabulary, by entry id
                               captains_log.json     THE READ over the log: what the games taught + a summary per night
                                                     (Situation / Narrative / Assessment / Orders / Coda), the
                                                     pilot's own note preserved verbatim behind every entry.
                                                     A RENDERING, never a replacement — the doctor reads the
                                                     debrief. The one artifact that does NOT go stale when the
                                                     deck changes: a log records a night that happened, so a
                                                     swap on Tuesday does not make Saturday's log wrong
                               deck_versions.json    AUTHORED tags on git-derived versions — `deck-version tag`
                               diagnostic.json       the VITALS — engine online against what the
                                                     deck declares, stall, mana. `diagnose --write`
                               pool.txt              CANDIDATES to consider, not a promise: written
                                                     by the Atlas's "consider these" on a library
                                                     pile, read by `candidates --pool library`
                               branches/<name>/      A CANDIDATE 99 not yet in the sleeves —
                                 decklist.txt          the candidate list
                                 branch.json           v3: the OBJECTIVE the branch must meet,
                                                       the commit trail, the PROPOSAL (the
                                                       version it means to become, the report
                                                       and the study it was accepted on; an
                                                       older file may still carry `proxy` /
                                                       `procurement` keys, which validators
                                                       ignore), `merged` once it lands, and
                                                       `base_sha256` — the deck's list when it
                                                       was cut, read by `base_moved`.
                                                       Gated by `validate-branch` — it was the
                                                       last tracked pilot artifact with none
                                 net_change.json       THE REPORT A STUDY READS — the branch
                                                       against the deck, every row with its MDE and
                                                       its DEFINITION, the objective GRADED, the
                                                       mana half and Forge (an older file may
                                                       still carry a `bill` key; ignored).
                                                       `net-change --write`, gated by
                                                       `validate-net-change`; rendered by
                                                       `viz/branch.html`
                                 cards.json            `fetch-deck --branch`
                                 <measurements>.json   bracket / mana / goldfish / map,
                                                       run with `--branch`, written here
                                                       so they can never overwrite the
                                                       deck's own
                               mana_analysis.json    mana-analysis (deterministic, no agent)
                               tutor_guide.json      pilot-notes (one wish per tutor)
                               considering.json      FROZEN legacy (The Short List; its rule lives in prescriptions now)
                               prescriptions/<id>-*.json  AUTHORED question + deck-doctor ⇄ deck-skeptic answer — `prescribe`
                               diagnosis.json        deck-doctor ⇄ deck-skeptic (the improvement loop)
                               deck_recon.json       deck-doctor MODE recon (dated; perishable)
                               issue.json            authored (never generated)
                               issue_plan.json       LEGACY, frozen — the retired magazine-editor's packaging
                               .agent-cache.json     cache-record
data/opponents/<slug>/         tracked: the pod — decklist.txt + source.json (`fetch-opponent`)
manuals/<slug>.html            tracked; the LEGACY magazine render per deck + manuals/index.html
```

**Exact printings**: `fetch-deck` resolves a Moxfield export's `(SET) COLLECTOR [*F*]`
annotations against Scryfall's `/cards/collection` by set + collector number **first**,
falling back to name lookup only for unannotated lines. `cards.json` therefore carries
the physical card the pilot owns — artist, set, collector number, border, frame
effects, finishes, foil, plus `art_crop` for full-bleed art. Image URLs have
Scryfall's cache-busting query string stripped so re-fetches stay byte-stable, and the
run short-circuits entirely when the decklist hash is unchanged (`--force` to override
after an oracle update).

Deck slugs are kebab-case. Scenario files are `NNN-<kebab>.json`, zero-padded, authoring order. Card names use the full `" // "` form, matching the combo/synergy/obsolescence graph keys.

## Deck status — is this deck finished? (`deck-status`, tier ◆)

**Run this first on any deck.** The lifecycle is dozens of skills and subcommands and until
2026-08 nothing said what a COMPLETE deck looks like: each phase knew its own inputs, none
knew the sequence. So a capability added in one development cycle was reachable only by
somebody who remembered it existed, and a deck built the following month silently inherited
the old pipeline. Capabilities added in August (`ADDED_2026_08` — the map, the engine, the log) are named so a
deck built before them reports them MISSING rather than complete-by-omission.

`pilot/deck_status.py:STAGES` is the single machine-readable statement of what a deck can
have and in what order; `/publish-deck` sequences the work and reads the same list rather
than restating it. **When you add a phase to the lifecycle, add it to `STAGES`** or the next
person will not find it. That rule has been broken once already and by the file that states
it: two legacy stages shipped on all nine decks while `deck-status` reported nine complete
decks without them.

**A stage whose artifact exists for another reason cannot be checked by file presence.**
The retired `panel` stage wrote its keys INTO `manual_prose.json`, which the writer had
already created, so it was checked by KEY rather than by file; the stage and the keyed
mechanism left `STAGES` together when the magazine agents were retired (2026-08-19). The
lesson stands: bring the mechanism back with the first stage that needs it, not before.
The `log` stage is the current example of the same care — the authored log has no gate,
so the row runs the debrief's validator on the annotation beside it.

**A Forge run is not an artifact of the list; it is a record of the list it played.** The
`sim` row therefore counts two things — `N run(s), M on the current list` — by comparing
each record's stamped `seats[].decklist_sha256` to `cards.json`'s (`deck_status.
sim_run_describes`), and prints a warning when M is zero. Measured 2026-09-21: five of six
sleeved decks were at M = 0 and every simulated figure quoted for them described a
superseded list. The state stays `present` — an older run is older evidence, not a stale
artifact, and `promote.GATES` reads this row. The same join reaches `deck-info`
(`simulation.ran_on_version` / `current_version`, printed as "measured on V10; deck is
V12"), `simulate --list` (a `V<n>` and `NOT the current list` beside each run) and
`net-change`'s mismatch block ("those runs describe V4; the deck is V5"). A sha git does
not know is left unlabelled, never called V0.

It separates two things that look alike. **INCOMPLETE is a state** — a half-built deck is
work in progress. **STALE is an error**: most artifacts stamp the `decklist_sha256` they were
derived from, and one whose stamp no longer matches `cards.json` is not incomplete but
CONFIDENT AND WRONG, which is worse and looks finished from every angle except this one.

## The workbench view (`deck-info`, tier ◆, computed on demand)

One deck, one screen: commander and identity, the current version and its tags, the
lifecycle status (with STALE/INVALID named), the bracket floor against target, the
record from the captain's log (games, W/L, last played, un-debriefed), the goldfish
headline figures, the engine's verified-line count and critic verdict, the audit's
under/over axes, the diagnosis verdict and skeptic, the prescriptions asked and
answered, and every open question across engine/diagnosis/debrief with its route. It
computes nothing new — every figure is read from the module or artifact that owns it —
so it cannot disagree with `deck-status`, `deck-version`, `deck-notes`, `prescribe` or
`deck-audit`. **The `next` block is the point**: each suggestion is derived from a
condition true right now (un-debriefed games → `/debrief`; an uncommitted working list →
commit it; a stale stage → regenerate; no games → play it; open prescriptions → run the
loop) and names the command. No judgment about the deck lives there. `--json` is the
shape a future UI reads.

**`--write` puts the same shape on disk as `info.json`, and that one IS committed.**
It is what `viz/deck.html` fetches — the only committed artifact composed from every
other one, which is exactly why it is staleness-gated by recomputation
(`tests/test_pilot_artifact_freshness.py`) rather than by a stamp: it goes stale when
ANY input moves and it stamps nothing. It **omits the version block** by construction
(`deck_info.fetchable`), because versions come from a git walk and the commit that
changes `decklist.txt` gets its sha after anything written in the same commit — a
committed version number is one commit behind forever, and a wrong version is worse
than an absent one when the captain's log stamps games against it. The page reads
`versions.json` instead — **a tracked artifact**, regenerated by `make artifacts`
(`Makefile:102`) and covered by CI's byte-diff gate. It can be built where `info.json`
cannot because `deck_versions` needs only git, while `deck_audit` needs the gitignored
corpus. (A deploy-time build was the original design and was never written; see the
paragraph at the end of this section.)

**A deck that no longer exists says so, and is not told to go and play itself.** The
`lifecycle` key in **`deck_versions.json`** (`broken-down` / `retired` / `superseded`,
absent = live) is the deck's authored *existence*, distinct from the stage lifecycle
above. ONE HOME, NO FALLBACK: `common.deck_lifecycle()` is the only reader,
`deck-state` the only writer, and a leftover `issue.json` status is REPORTED rather than
honoured. It renders
as a banner under the header, and for the two statuses that mean there is no cardboard
to shuffle — `broken-down`, `retired` — the suggestions that end in "play it", "simulate"
or "run an experiment" are **withheld and said to be withheld**, because a silently
shorter list reads as "nothing to do here". `superseded` is deliberately not in that set:
that list is still sleeved. Everything a published record can still do — fix a failing
gate, regenerate a stale artifact, settle an open rules question — survives.

The vocabulary lives in `pilot/common.py` (`DECK_STATUSES`, `UNPLAYABLE_STATUSES`,
`deck_lifecycle`), not in `issue_spec`, where it started: the workbench has to read it and
`issue_spec` is the frozen renderer that gets deleted with the magazine. `issue_spec`
re-exports it under the old names so the legacy banner is unchanged.

## The swap loop and the keep list (2026-10-04)

**Since 2026-11-21 a swap is DECIDED in a study** (`study <slug> new "…" --out A --in B`, then
the agents' answers, the call with who decided, the pilot's words; `docs/study.md`), and `try`
is the goldfish's read of it — one input, printed after what the instrument could see of the
cards and what the bench knows about each.
`manamap pilot try <slug> --out A --in B [...]` takes a swap idea to the goldfish's read in about
ten seconds and writes nothing. One screen: every card in and out with its roles, whether
a declared target names it, what the goldfish can see of it (`model_coverage.card_state`:
seen / DARK / invisible) and what Forge's AI did with it in runs on disk — labelled AI
behaviour, never a reason to cut; the keep list and `stage`'s own refusals
(`deck_branch.swap_entries`); colour sources before and after (`mana_fit.shortfall(...,
deck_doc=)`); the `net-change` rows through the shared `net_change.compare_readings`, each
with a paired interval (`goldfish` seeds every game and `diagnostic.align` keeps the lists
in the same slots); and one line — better / worse / trade / no call, how far to trust it,
and the cheapest thing that would raise it. New cards are shaped by `fetch_deck.shape_card`
from the local Scryfall dump, so `try` measures exactly what a staged, fetched branch
measures (tested). `--stage NAME` writes a branch only after the screen.

`data/decks/<slug>/protected.json` — `{"cards": [{"name", "why", "at"}]}` — is the pilot's
keep list, written by hand only. `deck-branch stage / new / propose / merge`, `try`, the
build's must-include set, the `candidates` auto-cut and the diagnosis/prescription cut
gates all refuse to cut a card it names; `merge` folds the refusal into `blocking`, so
`--force` cannot reach it. `validate-protected <slug>` is the gate: every card in the 99,
not the commander, with a why. Born of edgar-vampires/draw-v1 cutting Vish Kal unread.

`try` also takes `--add N`, `--cut N` and `--set NAME=COPIES` (`--side` for a 60-card
sideboard) beside its swap pairs. All of them go through `deck_edit.plan`, so `try`, the
preview and `edit` refuse exactly the same things; `--stage` still writes swaps only.
`try_swap.preview(slug, ops)` is the JSON form the Build tray reads: an instant tier
(blocking, warnings, keep-list hits, size and curve before and after, colour sources
from `mana_fit.shortfall`, combos gained and lost, role counts that moved, the price
delta from the deck's dated `prices.json` with its `as_of`, never a live lookup) and, on
a Commander deck only, the goldfish tier: the paired rows with `ci95_diff` and Holm, the
trust line and the board-quality caveat. A 60-card deck reads `{"absent": "not modelled
for Modern"}`. The candidate's rows are cached in `data/cache/try/` on the champion's
key (cards.json bytes, the targets' bytes, `goldfish.model_version()`, the harness,
iterations, seed), the edit's copy diff and the Scryfall dump's size and mtime.

## Editing a bench deck in place (`edit`, `save-version`, 2026-10-10)

Bench and brewing decks are where the pilot experiments, so an edit lands STRAIGHT ON
THE DECK: `manamap pilot edit <slug> --swap "A=B" --add C --cut D --set "Forest=12"`.

- **The guard** is `promote.stage`: `dev` and `bench` pass. A SLEEVED deck is refused
  with the branch path (`deck-branch <slug> new`, or `try … --stage`) — its list is
  cardboard. An archived deck (broken down, retired, superseded) is refused with
  `deck-state <slug> revive`.
- **One validator.** `deck_edit.plan` folds every op into one change and judges the FINAL
  list, so two cuts and two adds are one legal edit. Names resolve through `deck_branch`
  (either DFC face, any case, to the corpus spelling); the commander cannot be cut;
  size, copies, sideboard and unknown names are `check_in.analyze` per the deck's
  `FormatSpec`; the keep list reads the COPY diff (a `set X=0` is a cut); identity and
  legality are `validate_deck.validate` — blocking for a card the edit adds, a warning
  for one already in the list. `--side` exists only where `sideboard_size > 0`.
  Changing the commander is not an edit: that is a new deck.
- **One writer.** `deck_edit.write_list` is the only code that writes a deck's main
  `decklist.txt`: an fcntl lock on `.edits.lock`, an atomic temp-then-replace, the
  `.txt.bak` `deck_context.list_change` reads, and a journal line. `check-in`,
  `--set-printing` (main list), `deck-version restore`, `deck-branch merge` and
  `build --overwrite` all write through it with their own guards — so each can be undone.
- **The journal** is `data/decks/<slug>/edits.jsonl` (gitignored; git holds the
  versions): `{v, id, kind: edit|undo|redo|external|save, at, source, note, ops, diff,
  before_sha, after_sha, before, after, of?, commit?, version?}`. Undo and redo REPLAY the
  file under the lock on every call, so the CLI, `serve` and Jarvis agree. A new edit
  clears redo; undo may go past a save. A list that moved outside the editor gets an
  `external` barrier that undo stops at ("history before that is in git"); an
  `expect_sha` that no longer matches is refused ("the list moved since this page
  loaded — reload"). At 500 lines the journal is compacted to the same stacks (undo
  capped at 250), the old file kept as `edits.jsonl.1`.
- **The rebuild** (`deck_edit.rebuild`, skipped by `--no-chain`, re-run alone by
  `--rebuild`), in four steps:
  1. `fetch-deck`, alone and INCREMENTAL: each identifier's raw Scryfall answer is
     kept a day under `data/cache/scryfall-cards/` and only the misses are POSTed;
     shaping runs on the same objects, so `cards.json` is the full fetch's byte for
     byte. Opt-in (the CLI `fetch-deck`, `check-in` and `merge` still fetch all);
     `--force` always fetches all. Then `prices.prune`, offline: an existing
     `prices.json` keeps only the rows still in `cards.json`, refreshes quantities and
     re-adds its totals, keeping `as_of`, `source` and `decklist_sha256` — it never
     prices, so an add is named as unpriced rather than counted as zero.
  2. In a spawn pool of `REBUILD_JOBS` (4): the `goldfish` → `mana-analysis` chain
     (`check_in.chain_plan`; a 60-card deck skips the goldfish and says why), the
     deck's existing `deck-combos`, `diagnose` and `benchmark` (`PARALLEL_STAGES`
     names what each reads — none reads another's output), and `try`'s champion
     warm. Results come back in job order; a pool that cannot start runs them in
     order and says so on stderr. Meanwhile the parent prewarms the corpus views
     the tail composes from.
  3. `deck_context.list_change(before_text=<the last save, else git HEAD>)`, which
     refreshes the context's generated blocks and returns the Keeper line without
     running it;
  4. `deck-info` ONCE, after the refresh, because `info.json` validates the context
     (the refresh reads `compose`, never `info.json`, so the info the rebuild used
     to write before it was overwritten unread).

  It holds `.rebuild.lock`, and runs again if an edit landed while it ran. Offline,
  the edit stays written and the result says `cards.json is behind the list —
  manamap pilot edit <slug> --rebuild when online` (an edit among cached cards needs
  no network). `deck-branch merge` passes `skip=("goldfish", "mana-analysis",
  "context")`, so it no longer runs the goldfish twice.

  **Measured** (2026-10-10, meren-recursion copied to a tmp data dir, one swap, the
  M-series Mac, each row after the change above it; every file in the deck and the
  `try` cache byte-identical to the first row's):

  | change | rebuild |
  |---|---|
  | before (fetch 2.0, goldfish 7.4, combos 0.5, benchmark 7.9, deck-info 8.6, try warm 8.0, context 2.5, deck-info 7.4) | 44.4 s |
  | Forge jar fingerprints read once per process (`deck-info` opened the jar 45 times) | 32.9 s |
  | goldfish chain, combos, benchmark, try warm in a pool of 4 (10.1 s wall) | 18.6 s |
  | `deck-info` once, after the context refresh | 16.9 s |
  | incremental `fetch-deck` (2.4 s → 0.1 s; 15.2 s on a cold cache) | 14.3 s |
  | prewarmed tail, memoized first-printing rows and deck holders (tail 4.4 → 2.4 s) | 12.9 s |

  The floor is one 10,000-game goldfish in a cold worker (~9.5 s): the pool is as slow
  as its slowest task, so the ≤7 s target would need a faster goldfish, which moves
  bytes and is not a speed change.
- **`save-version <slug> --note "…"`** refuses while `.rebuild.lock` is held or git is
  mid-merge/rebase/cherry-pick; prunes `prices.json` (above); runs merge's consistency tail without the decisions
  ledger (regen with branches, `deck-map` and `build-poh` where they exist,
  `build-index`, the post-merge validators); refreshes `net_change.json` and `info.json`
  on other decks whose branches want a card that moved; then commits exactly
  `git ls-files -m -o -d` of the deck's directory, `index.json`, its handbook and those
  decks — `git add -A -- <paths>` and `git commit --only -- <paths>`, so anything else
  staged stays staged and out. The message is `<deck name>: <note>` with `+in … / −out …`
  against HEAD, and carries no attribution trailer. It returns the version
  (`deck_versions.report`), the paths and the Keeper line, and journals a `save`.
  **Two commits, complete in one step (2026-10-11).** Commit 1 never carries the deck's
  `versions.json` (a version's sha is not knowable inside the commit that makes it —
  `tests/test_pilot_commit_protocol.py`). When the deck tracks one, `deck-version
  <slug> list --write` then re-derives it, `build-poh` re-renders the handbook where it
  exists (it reads versions.json), and both are committed `--only` as `<deck name>:
  V<n> version list`. `commit` and the journal keep commit 1's sha; `versions_commit`
  is the second. If the dated prices miss an add, the output names it and
  `manamap pilot prices <slug> --write`.
- **Edits between saves are visible elsewhere.** `deck-notes <slug> add` warns (one
  line, never a block) when the working list differs from the last save — the game is
  stamped with a list no version names yet. A branch records the deck's list when it is
  cut (`branch.json` `base_sha256`); `deck_branch.base_moved` — derived on every read,
  like `branch_state`, and None once a branch is merged or rejected — says `base moved
  since <sha12>` when the deck has been edited under it, on `deck-branch <slug> list`,
  in the branch row of `info.json`, and as one line on the branch page. A branch cut
  before 2026-10-10 has no recorded base and says nothing.

## Moxfield (`deck-export`, `deck-link`, `validate-links`, 2026-10-09)

Moxfield has no public API and no write API, and its Cloudflare front 403s every
server-side request, so nothing in this package talks to it (`docs/integrations.md`).
Publishing is a paste: `manamap pilot deck-export <slug> --format moxfield` prints
`check_in.render_decklist`'s form — `Commander:` / `Deck:` / `Sideboard:`, `N Name (SET)
CN`, `*F*` — which Moxfield's import box takes without edits and which `check-in --from -`
reads back to the same entries. `--format arena` is MTG Arena's import (`N Name (SET) CN`,
no headers, the commander first, a blank line before the sideboard, no foil markers);
`--format plain` is `N Name` with the sections kept, for a message or an importer that
rejects printings. `--version V` exports a past version out of git (`deck_versions.blob_at`),
`--branch B` a branch's list, never both; `--out` is slug-scoped. Once the deck is saved on
Moxfield the pilot records its URL by hand: `deck-link <slug> moxfield <url> [--note]`
writes `links.json` (`{moxfield: {url, id, as_of, note?}}`, keyed by service), `deck-link
<slug> list` shows it, `--remove` drops it and the file goes with the last link.
`validate-links` checks form only — https on `moxfield.com`, the id parsed from the URL,
`as_of` an ISO date — because reachability cannot be checked from here. Optional and
hand-written, so not a lifecycle stage: absent means the deck is published nowhere, and
`build-index` adds `links` to the deck's manifest entry only when the file exists. The other
direction is the same paste: `check-in --from <url>` is refused with the sentence that says
to export on Moxfield and paste into `--from -`.

## Finding a branch (`deck-info`'s BRANCHES block; `deck_branch.review`) — 2026-10-19

The pilot could not find a branch from the workbench, and the deck page listed every branch
alike. `deck_branch.one()` now carries what a reader chooses a branch by, read off the
branch's own files and never recomputed: `objective` (axis, op, value), `objective_grade`
(from `net_change.json`), `verdict` (the recommendation's state with how many rows rose,
fell and returned no call), `measured` (the report describes the branch's current list;
`measured_why` when it does not), `blind_spots` (the cards the goldfish cannot see),
`cast_proofs` (PLAYED / HELD / UNPLAYED counts from `cast_proofs.json`, with the harness),
and `stacks` (the stacks whose scenario names a card only the branch brings, with their
checker verdict). `info.json`'s rows are newest first. `deck-info <slug>` prints a BRANCHES
block before NEXT — one line per branch with all of the above — and names the page:
`viz/branch.html?deck=<slug>&branch=<name>`. The manifest (`data/decks/index.json`) carries
a `branches` summary per deck (name, state, opened, copies, verdict, grade, `as_version`,
`measured`) and `branches_open`, so the landing page can show the live branch and link it.

## The rating (`rating`, ★ over ◆; `merge-rating`; `validate-rating`) — 2026-10-18, spec 2 on 2026-10-19

`rating.json` is a sleeved deck's 0–100 score, letter grade and rank **within its bracket**
(the fleet is the sleeved decks; `rating` refuses a bench or brewing deck), and it
is **★ coaching**: `tier: "★"`, the one-sentence `RATING_LABEL` on the artifact ("…ranks
within a bracket of N decks and claims no significance"), and a score that never gates
anything. The bench has refused a composite score at the ◆ tier three times (`benchmark.py`'s
`score: None`, `diagnostic.py`'s refusal to rank decks against each other, `calibrate.py`'s
`MIN_DECKS`), and the rating does not overturn that: it is a labelled judgment OVER the ◆
figures, every one of which is traced to its file with its interval and n.

**Spec 2 (2026-10-19) — why.** The first fleet pass printed heliod as D 49.9 with an interval
of [49.9, 49.9] while DeckCheck's Threat Index read it the fleet's highest. The pilot called
that an anti-signal between instruments that the rating should measure, and asked for the
goldfish's weight to move. Three things had hidden in the number: the weights were one
vector nobody had estimated; a placement within a group of three was a 0/50/100 scale given
half of every component; the printed interval summed the inputs' interval ends and so saw
neither. Spec 2 makes the weights a declared prior with uncertainty, draws every input from
its posterior, scores the DTI as a component, halves speed's weight for a win the goldfish
cannot see, and publishes disagreement between instruments as a figure with a display rule.

**The scorecard** (`rating.py`, deterministic given the seed). Each component maps a ◆ figure
to 0–100 by its **placement** within the bracket group (a percentile over the members, ties
averaged, withheld below `RATING_MIN_GROUP` = 3) and by an **absolute anchor** quoted from
the strategy companion or read from the instrument; the sub-score is `λ·placement +
(1−λ)·anchor` with `λ(n) = (n−1)/(n−1+PLACEMENT_SHRINK_K)` — a placement is a proportion
estimated from n−1 pairwise comparisons, shrunk toward the anchor with K = 4
pseudo-comparisons (the Beta-binomial posterior-mean form): one third at n = 3, one half
at n = 5, two thirds at n = 9. The anchor is `band_score`: 100 inside the cited band,
falling linearly outside it.

| component | prior weight | ◆ inputs | placement | anchor | validity |
|---|---|---|---|---|---|
| speed | 0.12 | benchmark `kill_by_turn_8` (Beta posterior at the harness's n) | within bracket, higher better | `kill_by_turn_T` / 0.5 for the bracket's clock (B4–5 → T6, B3 → T8, B1–2 → T10; `strategy:deckbuilding.power-level`) | × `SPEED_VALIDITY_ALT_WIN` = 0.5 when `alt_win_cards` finds a card in the engine's `wincon` stage whose oracle text wins the game without damage (heliod's Approach); a `limits` line names it |
| mana | 0.08 | benchmark `missed_land_drop_rate`; the audit's `consistency` axis | lower better | band(turn-3 land drop, ≥ 0.74; `strategy:deckbuilding.mana-base`) | — |
| resilience | 0.12 | benchmark `answer_cards`; the audit's `interaction-breadth` classes | `answer_cards` | mean of band(answer_cards, 15–20) and classes/5 — CAPACITY, not performance | — |
| construction | 0.13 | the audit axes with a cited band: mana-base, ramp, card-advantage, interaction, sweepers, protection, threat-density | none (an authored target is not a sample) | mean band_score; dropped axes named in `method` | — |
| dti | 0.15 | DeckCheck's latest reading on this list (`deckcheck.json`) | on their headline score | the mean of their twelve rubric grades, S 100 / A 75 / B 50 / C 25 / F 0 (100·score/96 would drag every bracket-3 and -4 deck toward F: their scale tops out for cEDH); withheld when the reading describes another list | — |
| table_record | 0.12 | `log.jsonl`: wins / games, any version, Beta posterior; par = mean 1/(opponents+1) | on win rate − par | 50 + 100·(win − par); withheld below 5 games | — |
| pilot_feel | 0.08 | the survey means of power, resilience, consistency (authored) | within bracket | (mean − 1)/4 · 100; withheld below 3 surveyed games | — |
| forge | **0.00** | Forge win rate on the CURRENT list at the standard table | none | 50 + 100·(win − 0.25); weight zero by the pilot's rule (2026-10-18), a rule not a prior, so outside the draw | — |
| judgment | 0.20 | the `deck-rater` agent's 0–100 | — | a weighted component, not a ±adder: bounded by construction, visible beside the rest; its neutral point is `code_score`, not 50 — equal leaves the composite where the components put it, above says they undersell, below oversell | — |

**The weights are a prior; the score is drawn** (`rating_mc.py`). `WEIGHTS` is the mean of a
Dirichlet with concentration `WEIGHT_CONCENTRATION` κ = 20. `simulate` draws K = 2000
weight vectors per bracket group (`random.Random(RATING_MC_SEED)`, one generator per group,
a fixed draw order), SHARED across the group's members within a draw so the ranks are
joint, and renormalises each member's draw over the components it can measure — a Dirichlet
renormalised over a subset is the Dirichlet over that subset's alphas, so one prior serves
every withheld pattern, and a deck with more withheld has a flatter prior. Each draw also
draws the inputs: a rate anchor from `Beta(k+1, n−k+1)`, a placement uniform over its
percentile bin (±50/(n−1): a rank is interval-censored to its step, ±25 at n = 3), the DTI
`Normal(anchor, sd)` with the sd from the readings on this list when there are two or
`DTI_PRIOR_READ_SD` = 4 otherwise, the judgment `Normal(sub, JUDGMENT_SD = 5)`; bands and
counts are fixed. Out of it: `score` = the median, `score_ci` = the 90% interval
(`RATING_MC_LEVEL`), `grade_probabilities`, `grade_range` = the grades at the interval's
ends, `rank.acceptability` = the probability of each position, each component's `sub_ci`,
and `uncertainty` naming method, K, seed, κ, level and every sd. `score_point` is the
deterministic weighted mean (spec 1's score) and `code_score` the same without the
judgment — the judgment's neutral point, kept deterministic because the charters depend on
it. **Every sd above is a declared prior, not an estimate** (known-issues §27).

**Sensitivity, closed form.** The point score is linear in each component's share u with the
rest renormalised, `S(u) = u·s_i + (1−u)·S_rest`, so the share at which it meets a grade
boundary B is `u* = (B − S_rest)/(s_i − S_rest)` — exact. `sensitivity.flips` carries one
flip per component (the nearest in-range boundary: share now, share at the flip, the grade
it becomes, raise or lower) and `leave_one_out` the score and grade without each component.
"Without speed 58.1 C; the grade flips to B at speed share 0.057."

**Concordance — the anti-signal as a figure.** Every instrument carried by at least three
members ranks the group's members (1 best; speed, mana, resilience, construction, dti,
table_record and judgment when present). For the deck: `instruments` (its rank under each),
`spread = (max − min)/(n − 1)`, `level` (concordant below 0.34, divergent from 0.67, mixed
between), `outliers[]` (the instruments on the smaller side of its median rank, both sides
on a tie), and `group` — Kendall's W over the instruments, tie-corrected, with a
permutation p enumerated EXACTLY when `(n!)^(m−1)` fits `KENDALL_EXACT_MAX` (n = 3, m = 6
is 7776 relabellings) and sampled with the Phipson–Smyth +1 otherwise (`p_method` says
which). **The display rule:** a divergent deck's `grade_display` is the range from
`grade_range` ("D–C"), never a letter, and its judgment must address every outlier
instrument by name — the validator refuses otherwise. Heliod on the first spec-2 skeleton:
dti and resilience rank 1, speed, mana and construction rank 3, spread 1.0, C–B.

**Absent means withheld.** A component with no usable input is listed in `withheld[]` with its
reason, never scored zero, and the weights are renormalised over what is present
(`weight_effective`, after `weight_validity`). The skeleton withholds `judgment` ("no
deck-rater pass yet") so a skeleton-only file is honest on its own. Five grade bands — A ≥
80, B ≥ 65, C ≥ 50, D ≥ 35, F — no plus or minus and no S: the inputs' resolution is a
handful of points, and DeckCheck's S–F scale is a different, unpublished formula. The grade
is always printed with its group: "C–B in Bracket 4 (1 of 3), P(1st) 72%". `rank` orders
the group by each member's simulated median; a member's judgment enters the simulation when
its tracked `rating.json` describes the current list and spec (`rank.basis`).

**The judgment is carried, never re-derived.** `rating <slug> --write` rebuilds every code
component and keeps an existing judgment, verifier and open questions only when
`judgment.against` names this list's sha and this spec's sha (`model_version` is the
scorecard's constants hashed — a weight, a prior or κ changes it); otherwise the judgment is
dropped into `withheld[]` with the sha reason. `merge-rating <slug>` takes the `deck-rater`'s
hand-off (`.agent-out/deck-rater.json`: `judgment{sub_score, argument, citations}`,
`open_questions`), `--verifier` the `rating-skeptic`'s (`verifier{verdict, findings}`); both
recompute the skeleton and run `validate-rating` before the write, so a hand-off that
invents a figure lands nothing. `install-agent` refuses the routine by name.

**The gate** (`validate-rating`, `deck_status.VALIDATED`): tier and label; every code component,
the withheld list, the code and point scores, the bracket, the limits, the context, the
uncertainty and the sensitivity equal a fresh computation byte for byte; the score, its
interval, the grade keys, the rank and the concordance match the group's current simulation
("the group moved" otherwise — `rating <slug> --write`); `uncertainty` names the scorecard's
seed, K, κ and level; weights are the scorecard's, `weight_validity` is 1.0 or
`SPEED_VALIDITY_ALT_WIN`, and the effective weights sum to 1; the judgment's sub-score is a
whole number in [0, 100] and `against` names this list and spec; at least two citations of
two kinds, each resolvable — `log:<id>` in the log with its quote in the text, `strategy:<id>`
verbatim through the stack validator's contract, `stack:<NNN>` passed its checker,
`engine:<stage>` and `context:<section>` exist and carry the quote (an engine quote comes
from a current reading or a computed stage, never the frozen `reading.v1_stages`), `skeleton:<component>`
present; every number in the argument appears in cited material or the skeleton; a
divergent deck's argument names every outlier instrument; `grade_display` follows the
display rule; the argument within 250 words; the verifier's statuses from the closed set,
every finding with `where`, `pass` only beside all-`supported` findings. STALE (the list
moved, the fleet artifact rebuilt, the spec changed) is reported and form-checked, never
failed.

`rating --all` prints the leaderboard by bracket — the grade or its range, the score, the 90%
interval, P(1st), the concordance level — every row labelled skeleton or judged with its
withheld list. `rating --calibrate` is the check against outcomes: Spearman of the score
against the pilot's win rate and the survey's power mean, and of the score WITHOUT the dti
component against the DTI (it is an input now), each computed only at `calibrate.MIN_DECKS`
and otherwise the `NOT ANSWERABLE` refusal with today's n.

## Fleet analytics (`fleet-analytics`, ◆ profiles; `validate-fleet-analytics`, form) — 2026-10-18

`data/fleet/analytics.json` is the fleet side by side: one row per live deck (`cards.json`
present; a broken-down deck stays, flagged `apart`; a 60-card deck stays with its Commander
figures absent "not modelled for Modern"), then the bracket GROUPS, then the comparisons a
page draws. Built by `manamap pilot fleet-analytics --write`, by `make artifacts` (last, after
`build-index`) and by `regen`'s last stage, and byte-diffed by CI with `data/decks/`.

**Every number is a `fig` or an `absent`.** A `fig` is `{value, source, decklist_sha256,
stale, n, ci95, as_of, basis}` with only what is known; an `absent` is `{absent_because,
source}`. Benchmark rates get a Wilson interval from `k = rate·n` at the harness's n and
say so in `basis`. A deck with no file has the absence, never a zero.

**The fleet is the SLEEVED decks** (the pilot's rule, 2026-10-19): a row carries `member:
true` only when the deck is sleeved (a paper lock), Commander, not apart and bracketed; a
brewing or bench deck keeps its row and its figures but joins no group, takes no placement,
and is not drawn on the fleet page. **The group key is the pilot's declared target**
(`bracket_report.target`), the floor when no target is declared, `unbracketed` otherwise;
`group_basis` records which. A group's **bands** are `{min, median, max, n}` per measure
over the members that carry it, computed
only at `FLEET_MIN_GROUP` (3) or more — below that the band is absent and every member's
placement reads `no band (n=2)`. Placements use `diagnostic.place_in`, the dossier's own
four words, with `higher_is_better` per measure and the median named by scope ("bracket"
or "fleet"). The band measures are the benchmark's uniform figures, the diagnostic vitals
and the DTI score; nothing authored is ever a band member.

**The comparisons**: floor against DTI per deck (`dti.compare_floor`), the DTI readings
over time with `current_list` per reading, the twelve DeckCheck grades as rows and a
per-benchmark distribution, the kill / mana / land curves from `benchmark.json`'s own
`series` (never the deck's `goldfish_metrics.json`, which is measured under its own opt-in
channels), prices, and Spearman(DTI, kill by 8) and Spearman(DTI, Forge win rate) — each
computed only at `calibrate.MIN_DECKS` and otherwise published as the `table_power`
refusal, `{"verdict": "NOT ANSWERABLE", n, why, what_it_would_take}`. The refusal is the
finding.

**No composite number, by construction and by gate.** `benchmark.py` keeps `score: None`
("a formula picked before the distribution is a guess wearing a number"), `diagnostic.py`
refuses to rank decks against each other, and `calibrate.py` refuses a verdict below ten
decks; this file carries `meta.no_composite` saying so and a `rating: null` slot per row.
`validate-fleet-analytics` fails on a bare numeric `score`, `rating`, `index`, `power`,
`grade` or `rank` on any row or group, on a band that does not re-add from the rows, on a
rate outside its interval, and on an absent without a reason; it WARNs, never fails, when a
deck's list has moved since the build. The rating that does exist is ★ coaching, per deck,
in `rating.json`, and the page reads it from there.

The survey block (`log.jsonl`'s `feel`) is carried `tier: "authored"` with n, min and max
beside each mean, and `record.by_version` joins the log to `versions.json` by sha so the
record and the survey read per version.

## DeckCheck (`deck-link … deckcheck`, `deckcheck`, 2026-10-17)

DeckCheck (deckcheck.co) takes the same paste — its import box accepts `deck-export
--format moxfield`'s text — and the pilot records the URL the same way, `deck-link <slug>
deckcheck <url>`, so `links.json` carries both services. What DeckCheck adds is a public,
**read-only** API (`docs/integrations.md`, "DeckCheck"), and `manamap pilot deckcheck
<slug>` is the one command that uses it: it reads the copy back, renders it through
`check_in.render_decklist`, and says whether it is the sleeved list — naming the cards to
`pull` and `add` in copies — dated by the cache record the answer came from. Since
2026-10-17 every link entry is also STAMPED with the list as pasted (`decklist_sha256`
and the committed `version` it is), and `deck_link.drift` reads the stamp back offline:
`check-in`, `save-version`, `merge`, `deck-version paper` and `deck-info`'s `next` each say
"DeckCheck copy is V3, sleeved is V5 — export, paste, re-link" when the list moves, by
VERSION, so a re-render or a printing swap is never drift, and a link with no stamp asks
for a re-link rather than a paste. The pull path is a pipe, so nothing fetches inside
`check-in`: `deckcheck <slug> --text | check-in <slug> --from -`; a DeckCheck URL handed
to `check-in --from` is refused with that pipe named. Offline, private (403) and missing
(404) each print one line and exit 1, writing nothing.

**The Threat Index as evidence.** `deckcheck <slug> --write` records DeckCheck's DTI —
the 0–96 score, the 1–5 bracket and the twelve S–F benchmark grades — as a dated reading
in `deckcheck.json` (`docs/data-artifacts.md`), after a scan the pilot ran on DeckCheck
(the bench cannot run one; the API is read-only). Readings are never edited or deleted:
the read is an LLM's and moves between scans, so a rescan is a new reading and `omni` is
the median over readings of the same list, labelled ours because DeckCheck's formula is
unpublished. `floor_vs_dti` sets our stamped floor against their bracket; `dti_lower`
reads "their copy is probably an older list", never a lowered floor. `--near K` lists the
fleet's decks within ±K DTI points (file-only); `--history` prints every reading.
`validate-deckcheck` gates the form and WARNs when the newest reading describes an older
list; `deck-info`'s `next` says so from the files, and says "N days old" only on the read
path (`--write` never reads the clock). The Deck Context's summary line, the deck page's
panel and the workbench's `Floor · DTI` column quote it with its date. **The floor gates;
the DTI never does.** `pods <name> --power` reads it per seat for a table
(`docs/simulation.md`, "Table power").

## Mining the corpus (`card-search`, tier ◆, computed on demand)

Every other command on the bench measures a deck; this is the only one that answers the
question those measurements end in — **which cards would fix it**. `deck-audit` names an
under-filled axis, `goldfish` prices a thin component, `prescribe` asks the doctor for
adds, and until now all three needed a human or an agent to *think of* candidates. An
agent asked to think of candidates invents them; this hands it a list it did not author,
and a validator can then check membership.

```bash
manamap pilot card-search --deck zur-enchantress --oracle "additional combat phase"
manamap pilot card-search --identity GU --role ramp:rock --cmc-max 2 --no-game-changers
manamap pilot card-search --deck heliod --name "^Sword of " --include-in-deck
```

Filters: `--identity` / `--deck`, `--oracle` (regex, repeatable, ANY unless `--all`),
`--name`, `--type`, `--role`, `--cmc-min/max`, `--no-game-changers`, `--set CODE`,
`--released-after` / `--released-before DATE`, `--limit`.
`--set` matches the CORPUS printing, so `--set fra` includes Reality Fracture's reprints.
The date bounds are inclusive, on the card's FIRST printing (`first_released_at`, never
the corpus printing's date — Sol Ring's is 2026), and a partial date pads toward the
edge it faces: `--released-before 2024` keeps all of 2024. Three rules it enforces so a caller cannot get them wrong:

- **Identity is DERIVED, never authored.** `--deck` takes it from that deck's commander,
  the same rule `build_deck.load_brief` follows, and passing `--identity` alongside is a
  hard error rather than an override.
- **A candidate is a card the deck does not already run.** `--deck` excludes the deck's
  own 99 (`--include-in-deck`, renamed from `--include-owned` on 2026-11-22, keeps it) —
  a search that hands your own list back is the
  commonest way a tool like this wastes a reader's time.
- **Truncation is stated.** A silently cut list reads as "that is all of them".

**`--identity` takes letters, and the compact form was broken.** `parse_identity_arg`
accepts `GU`, `gu`, `G,U` or `G, U`; a non-colour letter is an error, never a silent
narrowing. It exists because `analysis.common.parse_color_identity` splits on commas —
correct for `cards.csv`'s `"G, U"` — and returned `{"GU"}` for the compact form, one
two-character token that no coloured card's identity can be a subset of. `--identity GU`
therefore returned only *colourless* cards while printing "identity GU" in its header.
Same shape as the bug recorded in `card_pool._build_pool`.

`--oracle` searches rules text and `--name` searches names, deliberately separately:
`--oracle "Sol Ring"` looks like it should find Sol Ring and instead finds every card
whose rules text mentions one, which is a confusing empty result rather than an error.

It does **not** score fit. The repo has one scorer (`build_deck`) and one retrieval aid
(the synergy graph, whose own docstring says it "is a retrieval aid and not a scoring
function"); a second opinion here would be a third answer to "is this card good" that
nothing reconciles. Results rank by EDHREC rank, unranked last — a card with no rank is
usually just new, and a new set's answer to a problem is exactly what this should surface.

## Cards like this one (`similar-cards`, tier ◆, computed on demand) — 2026-10-07

`card-search` needs the question phrased as a regex; a pilot holding a card they like
has the card. `similar-cards` ranks the corpus by cosine to it in the **ability space**
(`embeddings_ability.npy`, FUNCTION — never the layout space, which would return cards of
the same colour and type). Several seeds rank against their centroid.

```bash
manamap pilot similar-cards "Windfall" --deck sharknado
manamap pilot similar-cards "Windfall" "Counterspell" --identity URW --limit 10
```

The same three rules as `card-search`: identity DERIVED from `--deck` (or stated with
`--identity`), the deck's own list excluded (`--include-deck` keeps it), and a card
illegal in the deck's FORMAT never ranked (Commander without `--deck`; `--deck elves`
reads Modern, and the meta says `format` and `illegal_skipped`). A seed resolves by exact name, a DFC face, or a prefix that names
exactly one card; anything else is a refusal listing the candidates. Every row carries
its score, its roles (`shares …` when it holds a seed's role), what the goldfish can
price (`model:`), its text and an Atlas link. Read-only, so it runs warm under `serve`.
**Proximity is a discovery aid, not a verdict** — the score says the text reads alike.

## What is open in the browser (`page-state`, never a result) — 2026-10-08

"Is this card any good here?" names neither the card nor the deck; the page Sean is
looking at does. Every page loads `viz/js/page-state.js` and registers one function that
describes itself (page, deck, branch, Atlas mode, the focused card, the selection, the
library, active filters — and in Build the side panel's tab as `panel`, change /
candidates / deck / numbers, since 2026-10-28). The module polls it and POSTs to `serve`'s `page/state` only
when the snapshot changes or the tab gains or loses focus; `pilot/page_state.py` keeps
the LATEST per tab in `.progress/page/state.json` (a subdirectory, so the job band never
reads it as a job) and drops a tab not heard from in six hours.

```bash
manamap pilot page-state
# FOCUSED  atlas · mode build · deck sharknado · view graph · tab change · focus Windfall · library 3 cards  (12s ago)
#   also   deck · deck edgar-vampires  (4m ago)
```

`/jarvis` reads it when a request names no deck or says "this". Local only: the deployed
site has no `/api` and a plain static server has no `page/state`, so neither reports
anything, and "nothing open" is an answer. A tab older than 15 minutes prints STALE (a
snapshot is re-sent only when it changes). Fields outside `page_state.FIELDS` are dropped
and lists are capped, so a page cannot grow it into a second store. Nothing measured or
tracked reads it.

**A pending ASK — "Send to Jarvis" (2026-10-28).** A page's **Ask Jarvis** button (the
card panel, the swap in Build's Change tab, a branch row; `docs/viz.md`, "Send to Jarvis")
copies `/jarvis <text>` to the clipboard and posts its snapshot with an `ask` —
`{text, page, deck, cards, branch}`, stamped `at` by `record` — which prints first, on its
own line:

```bash
manamap pilot page-state
# ASK      "Should I swap Opt for Windfall in Sharknado?"
#          from atlas · deck sharknado · cards Opt, Windfall  (40s ago) — answer it, then `manamap pilot page-state --clear-ask`
# FOCUSED  atlas · mode build · deck sharknado · view graph · tab change  (12s ago)
manamap pilot page-state --clear-ask   # cleared the pending ask: "…"  (or: no pending ask)
```

There is **one** pending ask: a newer one from any tab replaces it, and a later snapshot
without one carries it over, so an ordinary repaint cannot erase an unanswered question.
It keeps the record's staleness rules — STALE past 15 minutes, gone with its tab after six
hours. `--clear-ask` WRITES (the gitignored file only), so `clear_ask` is in serve's
`_CLI_WRITE_ATTRS`: the warm daemon refuses it and the CLI runs it locally, under a file
lock (`fcntl`) that serve's writes take too, so a snapshot in flight cannot put a cleared
question back. `--json` carries it as `ask`. The page never calls an LLM, and serve's
`ask` endpoint stays callerless.

## `serve`'s local API — the origin gate and the new-deck guard (2026-10-09)

`manamap serve` answers `/api/<command>` on 127.0.0.1 with no authentication, so the
browser's same-origin policy is the only wall between a web page and `deck/delete`. A
`text/plain` POST crosses origins without a preflight, and `do_POST` used to parse any
body as JSON — so any page the pilot had open could reach the write endpoints.
`Handler._foreign` now refuses, on every `/api` request (GET and POST):

- **403** when an `Origin` header is present and is not `http://127.0.0.1:<port>` or
  `http://localhost:<port>`;
- **403** when `Host` is not `127.0.0.1:<port>` / `localhost:<port>` — the DNS-rebinding
  case, where a hostile name re-pointed at loopback is same-origin to the browser;
- **415** for a POST whose `Content-Type` is not `application/json` (a charset suffix is
  fine). JSON is not a CORS-safelisted type, so a foreign page cannot send it unpreflighted.

Every in-repo client already passes: `viz/js/api.js` (`Api.call`, which `page-state.js`
also uses) and the CLI's warm-worker routing (`cli._daemon_run` — JSON, no `Origin`;
`mm ask`'s stream went with it on 2026-12-09). `tests/test_serve_origin.py` holds all of it
against a real server on an ephemeral port.

**Build never overwrites a deck.** `build/save` and `build/run` refuse a slug that already
has `cards.json` — "`<slug>` is already a deck (<rung>) — open it in Build to edit it, or
give the new deck another name." A decklist with no `cards.json` is an unfinished draft
and stays writable. The page never sends `--overwrite`; the new-deck form warns as soon as
the typed slug matches a deck in the manifest. **Branch writes refresh the dossier**:
`branch/new` and `branch/stage` (and its undo) call `deck_branch.refresh_dossier`, which
rewrites `info.json` wherever it exists and the deck is not retired — `regen.targets`'
rule — and report the outcome as `dossier` in the result.

## Scanning along the deck's dimensions (`scan-candidates`, ◆; `fetch-edhrec`, ★) — 2026-09-30

`card-search` answers one question at a time and reaches each of a deck's goals through a
different door — `--role wincon:drain` here, an oracle regex there, and never the
mechanical tags or the printed keywords and power that decide "big and scary".
`scan-candidates` is ONE pass over the corpus along named DIMENSIONS — `drain`, `gain`,
`threat`, `outlet`, `sweeper`, `draw` — built for edgar-vampires/drain-v1, where the
pilot's brief was exactly that list. Per dimension a named predicate set admits a card
(`candidate_scan.ADMIT`: oracle predicate ids, roles, mechanical tags, printed keywords;
`threat` is printed power ≥ 4 plus a flying/trample/menace/deathtouch/lifelink/double-
strike keyword or an activated ability that hurts people), and every row records WHICH
one fired, so a staging `--why` can point at a row and the row says why it is there.

```bash
manamap pilot fetch-edhrec edgar-vampires --theme aristocrats --theme lifedrain   # the dated ★ page figures
manamap pilot scan-candidates edgar-vampires --dimension draw                     # one dimension, to read
manamap pilot scan-candidates edgar-vampires --against-branch drain-v1 --write    # the whole scan, tracked
manamap pilot validate-candidate-scan edgar-vampires && manamap pilot validate-edhrec-cards edgar-vampires
```

Three rules, each a lesson this bench has already paid for:

- **It retrieves and labels; it does not score fit** — the `close` contract. Rows sort by
  EDHREC rank (unranked last) and every signal is stated per row: synergy edges into the
  99 with their rule names, the EDHREC page's `synergy` and `num_decks` when
  `edhrec_cards.json` exists (absent otherwise, never zero), the Forge AI flag.
- **A converter is admitted, FLAGGED and sorted last — never ranked away, never dropped.**
  Exquisite Blood names no drain itself and is the one card every published drain list
  runs that bracket 3 forbids beside Vito or Sanguine Bond; it appears with
  `converter: converter_loss_to_gain` and `infinite_with: [Sanguine Bond, Vito…]`, after
  every unflagged row. `--against-branch` checks infinites against the STAGED list, so
  Cliffhaven Vampire is flagged with Bloodthirsty Conqueror on the deck and clean on a
  branch that cut him. Game Changers are dropped and counted.
- **Death-triggered draw splits on one word.** `nontoken` (Midnight Reaper, Grim
  Haruspex) misses every eminence token; Species Specialist and Liliana's Standard
  Bearer do not. No source makes the distinction, so `flags.nontoken` does.

Both artifacts are DATED evidence like `deck_recon.json`, gated by their validators and by
`deck_status.VALIDATED`. `validate-candidate-scan` holds every candidate to real, legal,
in identity, not a Game Changer, every `infinite_with` a real two-card line, and the
flagged rows last; a candidate that has since joined the 99 or a moved decklist sha is a
WARN, because the list moves under a dated file. `fetch-edhrec` partitions cards newer
than the corpus into `not_in_corpus` (three on 2026-09-30) rather than failing on them.
Keywords and power come from `card_pool.card_keywords()`, the first on-demand view of
those columns, so `card_pool` stays the only reader of cards.csv.

## Prices (`prices`, ★ dated evidence; `validate-prices`, form) — 2026-10-09

A price is the one figure on the bench nobody measures and everybody quotes. An agent
that says "about $4" is remembering, and a live lookup in the middle of an answer is a
number with no date on it. So prices live in ONE artifact beside the list —
`data/decks/<slug>/prices.json`, or `branches/<name>/prices.json` with `--branch` —
written only by `prices --write`, stamped `as_of` and `source`, and every reader
quotes that file with its date or says there is none: the deck page's cover, the Build
card panel's price row, the card-scout and Jarvis. A price is never written into a
measurement — `net_change.json` carries none, because a measurement does not carry the
day's prices, and embedding them made five tracked reports stale on the first refresh.
It prices a LIST (the deck's, or a branch's with `--branch`), never a purchase. Absent
means absent, never zero.

```bash
manamap pilot prices sharknado                       # read it: top 10 by NM price, totals, what has no listing
manamap pilot prices sharknado --branch wheels-v2 --write    # the branch's own file, beside its list
manamap pilot validate-prices sharknado --branch wheels-v2
```

Two sources, one shape. By default the source is **Mana Pool**'s public singles feed
(no token — `docs/integrations.md`; its own stamp kept as `feed_as_of`), joined on
`scryfall_id` — NM, LP+ and foil cents, a listing URL, `out of stock` noted, and a card
whose exact printing is not listed priced at the cheapest listing of its name with the
note saying so. On a 400/404 from the feed, or `--source scryfall`, the source is **Scryfall**: the same `/cards/collection`
POST `fetch-deck` makes, read for `prices.usd` / `prices.usd_foil`, which is also what
resolves a `scryfall_id` for a cards.json written before `fetch-deck` carried one
(2026-10-09; the fleet is NOT re-fetched for it). The feed is cached six hours and the
collection a day under `data/cache/`; the unit tier runs offline. Per card:
`scryfall_id`, `printing` (`(SET) CN`), `nm_cents` / `lp_cents` / `foil_cents` (ints or
null), `url`, `quantity` (from the deck entry) and `note`; `total_cents` is Σ nm_cents ×
quantity (every copy) and `total_nm_cents` one copy of each; `missing` lists the names
with no listing.

The gate is FORM ONLY, never freshness: `validate-prices` holds every name to the list's
cards.json, every cents figure to a non-negative int or null, both totals to their sums,
`missing` disjoint from `cards`, `source` to the closed vocabulary, and every `url` to
`manapool.com` / `scryfall.com` hosts with no query string — so a token can never be
written into a tracked file. `deck_status.VALIDATED` names it; there is deliberately NO
`STAGES` row and NO `regen` stage, because the command needs the network and "a gate
that fails when the network is down is a gate that gets switched off". `net.Offline`
prints one line and exits 1 without writing. The two Mana Pool paths are
`config.MANAPOOL_PRICES_PATH` / `MANAPOOL_CARD_INFO_PATH`, reconstructed from community
clients because the official docs are login-gated; a 400/404 on the feed prints one line
and falls through to Scryfall, and the comment in `config.py` says they are the one thing
to edit once the docs are read.

## Deck versions (`deck-version`, derived from git; `deck_versions.json`, authored tags)

Every change to the 99 is a commit (`decklist.txt` is tracked), so the list of lists
this deck has been is already on disk. `manamap pilot deck-version <slug>` numbers them
— `V1` the first tracked list, `V2` the first content change — reusing `deck-history`'s
git walk and parser, so a comment-only edit adds a byte-sha to the version it belongs
to and never a new version. The captain's log stamps each entry with the byte-sha of
`decklist.txt` as it stood, so the join is exact: each version reports its games and
W/L, and an entry played on an uncommitted working copy is reported **unmatched** rather
than guessed (commit the list and it resolves). `show V4` diffs a version against the
working list; `tag <name> [--at V4] [--note]` writes the authored `deck_versions.json`
(the one version datum a browser can read without git); `restore V4` is a **dry run**
unless `--write`, after which `fetch-deck` → `goldfish` → `mana-analysis` and a commit.
`deck-status` prints the current version in its header.

### The paper lock — three states, not two

`deck-version <slug> paper [--at V4] [--note …] [--clear]` asserts that one exact list is
the one **sleeved**. It is authored and it is the only claim in the repo about cardboard;
nothing derives it, because nothing can. Locking a version is also what makes **drift** free
— `report()` already knows the current version, so locked / in_sync / versions_behind falls
out, and the two sides are named `pull` and `add` because that is the physical instruction.

**The lifecycle sits in the same file, and that is the point.** `deck-state <slug>
archive` writes `deck_versions.json`'s `lifecycle` block — the deck is in a pile —
and it lived on `issue.json` until 2026-09-01, where two things were wrong with it.
`issue.json` belongs to the frozen magazine renderer and requires a positive-integer
`volume`, so archiving one of the four decks that never went to press meant inventing
a publication record for a magazine that is dead. And it put the two facts about one
piece of cardboard in two files, where they could contradict each other — which they
did: **yawgmoth-swarm was broken down for parts and rendered under SLEEVED for weeks**,
because the workbench filtered the lock before the status.

They cannot contradict each other now, in either direction and at three levels:
archiving WITHDRAWS the lock and prints the version it withdrew; `set_paper` REFUSES a
deck that is in a pile (found by tripping it — `deck-version <slug> paper` with no ref
is a write that reads like a report, and running it to *check* the lock had gone
silently re-locked an archived deck); and `validate-deck-versions` fails the file if
both are ever set by hand. `superseded` is deliberately exempt from all three — a
superseded list is still sleeved and still playable, it is just no longer the best
version of itself, which is the same distinction `UNPLAYABLE_STATUSES` draws.

**`deck-delete` is the only destructive fleet verb**, and it refuses a deck that was
**ever sleeved, ever played or ever published** — those are records, and the honest
move on a record is to archive it. The rule is deliberately not keyed on `published`
alone: that means *the frozen renderer ran*, and the Pilot's Operating Handbook
retired that renderer on 2026-09-02 (and was itself retired on 2026-11-22), so a gate keyed only on it would
silently invert. What it is for is the
never-built baseline: `kianne`, `kinnan` and `blar` were deterministic whole-format
builds that never existed in paper (when the bench still tracked ownership, 2026-09,
they were counted as holders of cards they never physically had, and Edgar's
`bloodline-v4` was blocked on *"unsleeve The Ozolith from kianne"* — the gate is gone,
the lesson stands). It stages with `git rm` and does not commit.

The state that had to be added is the third one:

| state | meaning | what the front door says |
|---|---|---|
| **locked** | the pilot says this exact list is sleeved | play it, log it, simulate it |
| dead (`broken-down` / `retired`) | it demonstrably is not | the play/measure loop is closed, **and says what it withheld** |
| **absent** | nobody has said either way | *not marked as built in paper* — with the command that settles it |

`deck-info` had two of the three and treated **absent as locked**, telling the pilot to go
and play a deck that may never have been built. That is the quiet half of the defect that
once had this same command recommending `hapatra` while hapatra's cards sat in yawgmoth's
sleeves: the loud half was caught because the cards were provably elsewhere, this one just
does not know and said nothing, which reads identically to knowing.

It **informs rather than withholds** — an unbuilt deck is not a closed deck, so the
play/measure suggestions stay and a line above them names the command. Withholding is
reserved for a deck we know is gone.

Only the **authored** half of the lock reaches `info.json` (version, date, note).
`paper_state`'s drift needs a git walk, and `info.json` is committed and omits everything
git-derived because the commit that changes `decklist.txt` receives its sha after anything
written alongside it — a stored drift would be one swap behind forever. `paper()` is a plain
file read, so it is on the safe side of that split, and a test asserts `in_sync` and `drift`
never appear there.

**A lock nobody checked is worse than no lock.** Three decks carried placeholder locks
written to exercise the drift display during a demo; two asserted "in sync" and one asserted
a two-card drift, and all three rendered identically to evidence on the surface whose job is
saying what you can play tonight. They were withdrawn rather than corrected — the note on a
lock should say who checked and when.

### What a version bump means

`deck-version` NUMBERS every list from git (V1, V2, V3…) and that numbering is
mechanical: it counts content changes and says nothing about their size. A **tag** is
where the pilot says how big a change was, and the vocabulary is semantic versioning
with this deck's own meanings:

| bump | what changed | examples |
|---|---|---|
| **PATCH** — `v1.0.1` | mana only. The deck does the same things; it does them more reliably. | a tapland for an untapped one, +1 land / −1 spell, a Signet for a dork, fixing a colour the audit says is short |
| **MINOR** — `v1.1.0` | the deck can now do something it could not do before. | a new engine component, a new combo line, a single card that adds a capability (Gleaming Splendor) |
| **MAJOR** — `v2.0.0` | it is a different deck wearing the same commander, or a different commander. | voltron → stax, a new commander, a large fraction of the 99 moving at once |

The line between patch and minor is **capability, not card count**: twelve land swaps
are a patch and one enchantment can be a minor. That is not a stylistic preference —
it matches what the bench can actually measure. A mana change moves `mana-analysis`
and `goldfish`'s resource curve and leaves `engine.json` alone; a capability change is
one that ought to move the engine model or add a line worth resolving. If a proposed
bump does not move the artifact its tier implies, the bump is probably the wrong tier.

Keep it beside the measured finding in CLAUDE.md that **lowering a deck's curve does
not make it faster; its mana base does** — twelve spells three mana cheaper moved
ur-dragon's turn-five mana by 0.02, while three lands and four accelerants moved it
+0.27. A patch is the tier that most often buys the most.

**Every slug starts at `v1.0.0`.** Zask → Blech → Hapatra is a lineage of *cardboard*,
not versions of one deck: each has its own slug, its own artifacts, its own captain's
log, and every key in the repo is the slug. A rebuild that takes a new commander takes
a new slug and starts again at 1.0.0; the old deck is marked `broken-down` or
`superseded` (see `DECK_STATUSES`) and keeps its own history intact.

Tags are authored — `manamap pilot deck-version <slug> tag v1.1.0 --at V4 --note "…"`.
A name that is nothing but digits and dots must be a well-formed release, so `v1.2` is
**refused** rather than filed as a nickname: a nickname sorts alphabetically and would
sit in the wrong place forever while looking exactly like a version. Releases sort
numerically and nicknames alphabetically after them, because plain lexical order puts
**`v1.10.0` before `v1.9.0`** — and a deck reaches its tenth minor bump in an ordinary
year. Re-tagging an existing name at a different version is refused without `--force`:
a tag is a claim about one exact list, and moving it silently re-points every artifact
that ever quoted it.

**Not yet automated, deliberately.** The tool should propose a tier and the pilot
confirm it, and that needs three things the repo does not have: a diff between two
*arbitrary* versions (every diff today is consecutive or against the working tree),
`quantity_changes` carried into `versions()` (`history()` computes it and `versions()`
drops it, so 36→37 Forests reads as no change at all), and a classifier that reports
**evidence and never intent** — `deck_history` is explicit that *why* a card moved is
not knowable from a commit. Until then the tier is the pilot's call, which is the
honest arrangement rather than a stopgap.

### check-in — a paper deck arrives

`manamap pilot check-in <slug> --from <file>` (or `-` for stdin) is how a rebuilt
paper deck enters the repo. It parses the pasted list with `fetch_deck.parse_decklist`
— the same parser the browser importer is fixture-locked to — diffs it against
`decklist.txt` at **copy** level, and reports **PULL** (leaves the sleeves) and **ADD**
(goes in). A dry run by default; `--write` applies it and then runs `fetch-deck` →
`goldfish` → `mana-analysis`, because those two artifacts stamp the decklist sha and
leaving them behind makes the deck read as stale forever.

**It refuses rather than guesses**, and that is the whole point. A paper list is typed
by a human reading sleeves, so it arrives with a card written twice, a name
misremembered, or ninety-nine cards where there should be a hundred — every one of
which `fetch-deck` would survive silently, leaving a repo list that is not the deck on
the table. Every refusal is **per the deck's format** (`formats.for_deck`, or `--format`
on the command for a deck that has no brief yet). Blocking: a non-basic card over the
format's copy limit — more than once under singleton, more than four in a 60-card
format, counted main and sideboard together (CR 100.4a); a mainboard the format's size
rule rejects (exactly 100 for Commander, at least 60 for constructed); a name matching
nothing in the corpus; no commander, where the format has one; a sideboard over the
format's fifteen. Warning-only: a changed commander (that is a different deck, and
probably wants a new slug), an absent corpus, which cannot check names but must not stop
a fresh clone accepting a deck, and — on a Commander list — cards under a `Sideboard:`
or `Maybeboard` header, which are **dropped with a warning** rather than refused, because
a Moxfield export routinely carries the cards a pilot was only thinking about. `--force`
overrides; you want it approximately never.

**Two refusals `--force` does not reach** (2026-10-09, `check_in.hard_refusals`): a card
on the **PULL** side that the deck's keep list (`protected.json`) names — the same rule
`deck-branch merge` applies, released only by editing the file — and an **archived** deck
(broken down or retired), refused with `manamap pilot deck-state <slug> revive`. A
**sleeved** deck still checks in, because a check-in records what is physically in the
sleeves; after the write it prints one line saying the paper lock is now behind until
`deck-version <slug> paper`. The chain `--write` runs is the format's
too: a 60-card deck gets `fetch-deck` → `mana-analysis`, and the report says
`skipped goldfish: not modelled for Standard — the goldfish is Commander-only`.

The written file is **canonical**, not verbatim — `Commander:` block when there is one,
then `Deck:` sorted by name, then `Sideboard:` when there is one, printings and foil
markers carried through. Reformatting cannot manufacture a version, because
`deck-history` and `deck-version` compare parsed mainboard entries; a sideboard edit is
reported ("only the sideboard moved") and is never a version.

The last step is a commit, and it is not optional bookkeeping: `decklist.txt` is tracked,
so the commit is what `deck-version` numbers and what the captain's log stamps games
against. Check a deck in without committing and tonight's games attach to no version at
all. Then `deck-version <slug> paper` marks it as sleeved.

**Printings.** `check-in <slug> --set-printing "Sol Ring" "(SLD) 1234" [--foil]` is the
other way in: it points ONE line of `decklist.txt` at the exact card the pilot sleeves
(`check_in.set_printing`, the one writer; the deck page's **change** button posts to it
through serve's `printing/set`). What changes is that line's `(SET) CN` annotation and
its `*F*` marker, found through the shared parser — by full name or a DFC's front face —
and every other byte of the file is left alone, so the diff that lands in git is one
line. A `*CMDR*` marker on the line stays. It refuses a name the list does not hold and
a name on two lines (basics split across printings). Idempotent: the printing already on
the line is `changed: false` and runs nothing. Then the same chain `--write` runs —
`fetch-deck` (which resolves the printing into `cards.json`: image, artist, finishes,
`foil`), `goldfish`, `mana-analysis` — because those two measurements stamp the decklist
sha; `--no-chain` skips it, `--branch` scopes everything to a branch's own list. **It is
not a version**: `deck_versions` keys a version on `(name, copies, commander)`, never on
the printing, so the commit joins the version it belongs to as a second byte-sha, exactly
as a comment edit does. **It re-runs no agent**: `agent_cache.CARD_SEMANTIC_FIELDS`
excludes set, collector number, finishes and image (docs/agent-cost.md — enriching 82 cards
with Secret Lair printings cost 0 tokens), so the prose about the card is as true after
the swap as before. `serve`'s `printings` (GETTABLE, `?name=`) lists every printing
Scryfall knows for a name through `net.get_json` under the `scryfall` cache for a week,
digital-only printings dropped unless `digital=true`.

**Pinning a whole deck (`art`, `order`; 2026-11-03).** `manamap pilot art` is the same
idea for a deck at once, and the reason an order can arrive with the art the pilot chose.
It shows every line (printing, artist, foil, pinned or only shown), and writes through
`deck_edit.replace_list`, so it journals and `art <slug> undo` restores the exact bytes.
`--pin-shown` pins every unpinned card to what `cards.json` shows, skipping and naming a
digital-only row and leaving basic lands alone (the pilot: "basic lands are basic lands"; one
pinned on purpose stays, `--unpin` frees it, and neither `order` nor the gallery warns about a loose one); `--split` gives one card several arts, copies summing to its count
(`cards.json` then carries a `printings` list on that card, and only that card). It refuses
a printing that does not exist, is another card, was never on paper, or a foil pin on a
printing never foiled; a foil-only printing is marked `*F*` and said so. A sleeved deck may
do all of this: nothing about the 99 changes, so `deck_versions.same_list` keeps every stamp
current across a change of art, and cards moving still reads stale. The refresh covers what
a list's sha reaches: the deck's measurements, prices, its handbook, the manifest and the
fleet file. `edit --swap "A=A (SET) CN"` routes here; `try` says there is nothing to measure,
and `deck-branch stage` points at `art --branch`.

`prices.py` keeps a pin honest: a pinned printing the feed does not list keeps its own
`printing`, reads `pinned_unavailable: true` with the cheapest other listing as
`cheapest_other`, and stays out of the totals. A foil pin costs `foil_cents` (a foil-only
printing has no NM price, so these once counted for nothing). Split art prices each printing.

`order` merges any number of decks: the same printing adds up, different printings stay
separate lines, non-lands then lands, each alphabetical. A line with no pin is said out loud.
`--check` reads the public feed, which carries a price and a stock count per printing. It
does not know shipping, fees or packages: `POST /buyer/optimizer` needs a key despite what its
spec implies (401 anonymously, 2026-11-03), and the bench holds no token and places no order.
Stock covers a printing across finishes, so a foil line can read in stock on non-foil copies.

**Teaching decks (`brief.json` `"purpose": "teaching"`; 2026-11-03).** The five teach decks are
cardboard the pilot still tunes, and they are not the fleet. The key (validated: `PURPOSES`, one
value) puts a deck on the workbench's Teaching rack and takes it out of every other rack and the
Fleet table, and `deck-info` stops asking for a paper lock, because a lock would send each tweak
through a branch. They stay on their rung, edited in place with `edit` / `undo` / `save-version`;
`regen` bootstraps nothing for them. No rating, DeckCheck or handbook until the pilot says.

### 60-card formats — what runs, what is skipped, and why (2026-10-09)

A deck is Commander unless it says otherwise. `formats.for_deck(slug)` is THE resolver —
`cards.json["format"]` first, then `brief.json["format"]`, then the default — and
`--format {standard,modern,pioneer,pauper}` on `fetch-deck` or `check-in` is how a deck says
so (it writes `brief.json` first, so the next command resolves the same answer). A 60-card
`cards.json` carries `format` and, when the list has one, `sideboard` (the entries under a
`Sideboard:` header, CR 100.4a, at most fifteen; `cards` is the mainboard and licenses the
identity). A Commander file carries neither key — absent is the default, which is what keeps
the fourteen tracked decks byte-identical. The first such deck is `elves` (Modern, mono-green).

**What runs.** The format-agnostic chain, with the deck's own `FormatSpec` threaded through
it: `fetch-deck` → `validate-deck` (size as a minimum, four-ofs, the sideboard) →
`mana-analysis` (a 60-card library, identity as the union of the main cards, 1v1 taplands)
→ `deck-combos --write` (Spellbook's lines are still Commander's; the NEAR MISSES are
filtered on the deck's own legality column, so an Ashaya is one card short of a Modern
Elves deck and a Commander-only card is not) → `deck-audit --write` (its own target table;
the axes it cannot cite for the format sit in `not_measured`) → `deck-info --write` →
`build-index` → `context --refresh`.

**What is skipped, and it is SAID.** The goldfish seats a commander in the command zone,
deals against a table at 40 life and reads authored rates for that table (docs/simulation.md);
the bracket engine reads the Commander Bracket system; Forge's pods are four-seat Commander
tables; the benchmark is a goldfish run under a frozen harness; `diagnose`, `net-change` and
`try` are readings of a goldfish run. None of those means anything for a Modern deck, so:

- `regen` drops the commander-only stages (`regen.COMMANDER_ONLY_STAGES` — goldfish,
  net-change, diagnose, benchmark) for a deck whose format seats no commander and echoes
  `SKIPPED goldfish elves — not modelled for Modern`; `mana-analysis`, `deck-combos`,
  `deck-info` and the Deck Context still run.
- `deck-status` reads those lifecycle rows (`deck_status.COMMANDER_ONLY_STAGES` — bracket,
  targets, goldfish, sim, benchmark) as `n/a · not measured for Modern`, and they leave the
  denominator: elves reads `6/14`, not `6/19` with five stages it can never have.
  `deck_status.applies(stage, spec)` is the one predicate; `deck-info` reads the rows.
- `deck-info` carries `format` only when it is not the default, `commander: []`, the identity
  the document licenses, the goldfish block as the same ABSENT shape with the format as its
  reason, a header reading `ELVES — Modern · G · 60 cards (16 lands)`, and a NEXT that
  withholds `try`, the Forge probe and the `sim` todo with the reason said.
- `check-in --write` and the chain it runs report `skipped goldfish: not modelled for
  Modern — the goldfish is Commander-only` rather than leaving a reader to infer it from a
  missing file.
- `index.json` carries `format` on EVERY entry (`"commander"` for the fleet — a generated
  file writes the default out), `commander: null` and the most-copied nonland's art for a
  deck with none; a brief with a format and no commander is a draft.
- The Deck Context's summary block opens `**Format:** Modern · G · 60 cards` where the
  fleet's opens `**Commander:**`; its numbers block says the goldfish is Commander-only.
  Seeding the prose is the Context Keeper's pass, as for any deck.

**Untouched, deliberately:** `build` (`buildable=False` refuses — the builder is anchored on
a commander at every step), `goldfish*`, `bracket-check`, `benchmark`, `try` / `net-change`,
`sim/`.

### The handbook — RETIRED 2026-11-22 (`build-poh`; `build-page` before it)

**The rendered handbook is gone.** The pilot reads decks on the deck page alone; on
2026-11-22 the renderer, `validate-poh`, `manuals/p/` and the CI page gate were removed and
`make artifacts` became `make artifacts` (version lists, manifest, fleet artifact). The data it
rendered — `manual_prose.json`, `poh_procedures.json`, `tutor_guide.json`, the captain's
log — stays, and the deck page reads it through `deck-info`. What follows is the record.
The renderer was `build-poh` (the Pilot's Operating Handbook, 2026-09-02 to 2026-11-22),
and it owned `manuals/p/<slug>.html`. **Ten sections render since
2026-09-30**; §8 and §9 had never appeared on any deck. The handbook's simulated figures now
come from ONE selection rule, `poh._sim_runs`: `forge.list_runs` (date order — `_latest_sim`
had taken the lexicographically last file, the bug the dossier fixed and this never
adopted), filtered to `config.SIM_DEFAULT_POD` and to records whose seat sha is
`cards.json`'s, bucketed by harness as `net_change.forge` keys, the plain harness
headlining; a deck with runs on no current list says so with the command. **§8 Matchups is
DATA** (it was declared authored and never rendered; the authored `manual_prose.matchups`
stays where it is and is not rendered, because a section is one or the other): per opponent
seat, their win rate, how often and how they eliminated us, what they won by — every rate
with its interval and N — and the tracked `threat/targeting.json` hypotheses. **§9
Appendices**: the simulation record grouped by the version each run played (rate against
the null, the piloting reading and the never-cast list read from `sim_findings.json`, never
recomputed), the decision ledger with predicted beside realised, the checker-passed lines
and the revision log. §7.5 grows the loss decomposition and the held cards from the same
findings file. Everything is read from tracked artifacts, so `make artifacts && git diff
--exit-code` holds. `build-page` was the compact page
that replaced the magazine (`docs/history/manual-v5-spec.md`); the handbook replaced it in
turn, and the subcommand went with the magazine renderer on 2026-09-13 (`443cf6b7`).

The section is kept because **what it measured is the argument for the page that exists
now**, and none of it is recorded anywhere else. `pilot/page_spec.py` survives: its
`DOSSIER_SECTIONS` is what `viz/deck.html` renders, and a test locks the JS to it.

**Measured, not estimated.** Radagast 71.3 screens → **15.5**; yawgmoth-swarm 88.4 →
**21.9**; edgar 16.1; goblin-storm 12.8. Visible words on radagast fall 34,653 → ~5,900,
because the folds do most of the work.

Two measurements changed the design mid-build, and both are worth knowing:

- **A page whose stylesheet is missing measures three times its real height.** The first
  render came in at 83.4 screens — *worse than the magazine* — because it was written to a
  scratch directory where the relatively-linked magazine stylesheet 404s, so every hover-preview
  image rendered inline at full size. `build-page --out` was taught to copy both sheets
  beside the page, and `build-poh` inherited the rule. Nothing about the renderer was wrong.
- **THE LINES folds the board WITH the theatre.** With the board open the section was 8.2
  screens against the spec's ~4, while every other section matched or beat its estimate —
  so ~4 was only ever reachable with the board folded. The argument stays open (question,
  intro, result); the evidence folds. The result is the authored `final_state.summary`
  rather than a second board block: that block is 266px, the same height as the board it
  followed, and `judges_desk_files` already renders it inside every case in THE RECORD, so
  the page was drawing the same board twice.

**Every section degrades to absent**, never to `[TODO]` — that was a magazine convention,
needed because the contents page indexed every department whether or not it had copy. The
nav rail here is generated from what actually rendered. Measured: of the nine, `kinnan` (a bare build
plan) renders two, `kianne` four and `radagast` eight — and none of them raise.
(Spelled out on purpose. `test_no_surface_states_a_wrong_section_count` cannot tell a sentence counting how many rendered from one stating how many the registry holds — no regex can — and a doc is cheaper to reword than a check is to make smarter and wronger.)

Rebuilds are byte-identical: no build date anywhere, and the authored `issue_date` is
printed only when there is one.

### targeting — who the pod actually attacks

`manamap pilot targeting <slug>` is the one measurement here about the OPPONENTS'
choices rather than our deck's development. It walks every sim run and experiment arm's
logs and asks, at each declare-attackers step with **at least two living opponents**,
which seat the attacker chose — then scores that against three rankings: the seat that
has dealt the most combat damage, the lowest-life seat, and the highest-life seat.

**The unit is a decision, not a game.** That is what makes the question answerable:
twelve games is nothing, but twelve games hold hundreds of targeting decisions. A forced
choice is not a choice, so a one-on-one run contributes zero by construction rather than
being filtered out by hand. It is not per attacking creature either — five creatures
almost always go at the same player, which would multiply the sample without adding one
independent choice.

**Ties count the whole tied set**, and the null expectation for that decision is the tied
set over the choice set. Early on every seat is at forty life; a rule that broke that tie
arbitrarily would manufacture signal out of nothing. Inference is a **seeded permutation
test** over each decision's own eligible set — the null is a sum of Bernoullis with
different probabilities, not one binomial, which is why it is simulated rather than looked
up. The pooled Wilson interval and a **game-clustered** mean are both reported, because
decisions cluster inside games and the pooled one is optimistic.

Measured on both decks that have logs, and they agree: the pod attacks the
biggest revealed threat **0.685** (radagast, 444 decisions) and **0.675** (kianne, 335)
against uniform baselines of 0.54 and 0.52, p = 0.0001. But on the 196 radagast decisions
where "biggest threat" and "easiest kill" name **different** seats, it is 0.541 against
0.403 with overlapping intervals — **not enough to say which it follows.** Both halves
ship in the artifact.

**Strength is REVEALED cumulative combat damage, not board power.** Forge prints printed
P/T on resolution and `bridge.py` parses it, but counters, anthems, auras, equipment and
token counts are invisible in a log — so a board-power ranking would be biased against
token, counter and anthem decks, which is most of this pod.

**What it can and cannot claim.** This is empirical **opponent modelling**: the input half
of a game-theoretic argument, and the first thing here about opponents' choices. It is not
an equilibrium, a solution concept, or human politics — no deals, no grudges, no table
talk, no player who remembers last turn. The artifact key is `forge_ai_targeting_policy`
rather than anything shorter precisely so the caveat cannot be trimmed off, and
`limits[]` carries `FORGE_AI_CAVEAT` as the imported constant.

**The version list IS a tracked file (since 2026-09-02), and the argument against it
was half right.** A version row carries the sha and date of the commit that created it,
and those are unknowable inside that commit — so a `versions.json` written in the SAME
commit as a decklist change is one version behind. True, and it missed two things.

*Nothing reads `sha`, `first_sha` or `subject`.* Not the rap sheet, not Python, not a
test. The dossier reads `version`, `first_date`, `in[]`, `out[]`, `record` and `tags` —
all derivable from content or from PAST commits. And `deck_versions.json`, tracked since
it shipped, already stores `paper.sha` and `tags[…].sha`: commit shas written in a LATER
commit than the one they name. The constraint is a workflow rule the repo already
follows, not a physical one.

*The deploy-time step it deferred to was never built.* So the file 404'd in production
and the deck page's rap sheet — the spine of the dossier — rendered "No committed
versions yet" to every reader, about a deck with three versions and a v1.0.2 release.

**The rule, and it is enforced:** a commit may not contain both a decklist and its own
`versions.json`. Change the list in one commit; run `make artifacts` and commit the derived
artifacts in the next. This works because `deck_history.revisions()` only sees commits
that touch `decklist.txt` — so a version list written in any other commit is a FIXED
POINT, byte-identical on every later regeneration. `tests/test_pilot_commit_protocol.py`
checks the staged changeset and names the two-commit dance; `make artifacts` regenerates
it and CI compares the bytes.

## Version numbers: what earns which digit

`vMAJOR.MINOR.PATCH`, every slug starting at `v1.0.0`.

| digit | earns it |
|---|---|
| **patch** | a mana fix, or a **single-card swap** |
| **minor** | a sizable change — several cards, or a new capability |
| **major** | the strategy or the commander changed |

**Patch grew a second clause on 2026-09-08**, because the original wording —
"patch = mana only" — could not describe most of what actually happens to a
deck. Three tags had already fallen through the gap:

```
  ur-dragon      V2  +5  -5    tagged v1.0.1   ->  v1.1.0
  ur-dragon      V3  +18 -17   tagged v1.0.2   ->  v1.2.0
  edgar-vampires V2  +12 -12   tagged v1.0.1   ->  v1.1.0
```

An eighteen-card rebuild reading as a mana patch is not a cosmetic problem: the
version is what the captain's log stamps a game against, and it is the first
thing a reader uses to judge how much of a deck's record still applies.

`heliod` v1.2.1 is the case that surfaced it — Archangel of Tithes in for White
Sun's Zenith, one card for one card at identical pip cost. It was tagged a patch
with a note saying the scheme did not quite cover it. Under the corrected rule
it simply is one.

**RENAMES ARE ADDITIVE.** The old name is kept as an alias on the same version
rather than deleted, because prose cites tags BY NAME and that prose is
authored: `ur-dragon/engine.json` names v1.0.2 four times and the pilot's own
`log.jsonl` — append-only — narrates "v1.0.1 added lands and fixing; v1.0.2
swapped the mana density". Retiring those names would leave the pilot's own
record pointing at nothing, to tidy a number.

## The captain's log (`log.jsonl`, authored) and the debrief (`log_annotations.json`, ★)

What happened when the deck was PLAYED — the one thing no other artifact records.
`manamap pilot deck-notes <slug> add "…" [--result win|loss|draw] [--opponents N]
[--tag T]` appends one JSON line (`id`, `at`, `decklist_sha256` of `decklist.txt` as it
stood, `result`, `opponents`, `tags`, `text`) and nothing ever rewrites it; `list
[--since]` and `show <id>` read it back, marking which entries the debrief has read.
When the deck has edits no saved version holds (`deck_edit.unsaved`: the working list
against the last `save-version`, else git HEAD), `add` prints one warning line — the
game attaches to the WORKING list, which is not a version yet; `save-version <slug>
--note …` first ties it to one. It never blocks.
Light structure on purpose: the point is that a note costs one sentence.

The `debrief` agent (`/debrief`, cheapest agent in the set) reads the un-debriefed ids
and writes, per entry: `summary`, `opponents[]` (each with a verbatim `evidence` phrase
of the note), `cards[]` (`read` ∈ over/under/as-expected/missed), `decisions[]`
(`worth_a_spread` → `/author-decision`), `takeaways[]`, `engine_stages[]` (names from
`engine.json`), `lines[]` (`verified` only with a checker-passed `stack_artifact`, else
`needs a stack scenario`) and `open_questions[]` routed to
`resolve-stack|goldfish|research-strategy|diagnose`. `merge-debrief` writes by id,
rejects ids the log lacks and carries earlier annotations; `validate-debrief` fails the
annotation on any of those contracts. The one rule is that the debrief may name nothing
the pilot and the 99 did not — it is a reader, not a witness.

## The sim debrief (`sim_findings.json`, computed skeleton + agent prose; 2026-09-30)

THE CAPTAIN'S LOG STAYS HUMAN. `debrief`'s rule — "you may name nothing the pilot and the
deck did not" — is what makes the doctor trust a log entry, and a Forge run has no pilot;
so simulated games never enter `log.jsonl`. They get their own record under the same
discipline the captain's log uses: `sim-findings` computes the deterministic skeleton — per
run, findings with ids (`F-<run8>-NN`), each one figure with its interval, its N, a `source`
naming where in the record it came from and a `basis` when it rests on an inference:
`rate_vs_null`, `pilot_quality`, `loss_decomposition`, `held` (measured against modelled),
`first_attack`, `wipe_recovery`, `targeting` (the tracked `threat/targeting.json`),
`board_shape` (from `sim-boards`, only with `--boards` and only where the logs are) and
`piloting_delta` (a checker-passed lifted line whose proposed play differed from the AI's).
A finding never says what to do. The `sim-debrief` agent writes PROSE only — a reading,
`so_what` items and open questions routed to a closed set of loops — and every citation
must be a finding id of that run and every number in it a figure, interval or N of a cited
finding; `merge-sim-findings` recomputes the skeleton unconditionally and takes the prose,
refusing before the write when it does not hold. Card names are deliberately not checked:
a heuristic that guessed them would fire on correct prose. `validate-sim-findings` is the
gate (a GATE row in `deck-status`), and a freshness test holds every tracked file's skeleton
to a fresh one. The handbook's data sections read this file, never the logs.

## The decision ledger (`decisions.jsonl`, authored + derived; 2026-09-29)

`deck_branch.propose` froze what the pilot accepted (`accepted_on`) and that was the whole
record: nothing captured a rejection, nothing re-measured a merged list, and nothing put a
prediction beside its outcome. Forty-two branches, nine merges, and not one line saying
whether a merge delivered what its report promised — which is why `calibrate.py`'s
headline is that nothing here is validated.

`data/decks/<slug>/decisions.jsonl` is APPEND-ONLY, one object per line, the captain's
log's discipline: a malformed line is an error, nothing rewrites, ids are sequential.
`branch.json` keeps `accepted_on` (it is what `branch_state` reads); the ledger is the
HISTORY. Kinds: `propose` / `amend` / `withdraw` / `reject` / `merge` (the branch verbs,
each written by `deck-branch`), `experiment` (a campaign entry finishing), `adopt-policy`
(a piloting rule accepted), `outcome` (computed, never authored). A `propose` or `merge`
carries `prediction` — the report's objective, grade, recommendation, harness and, where
the real table was measured, the Forge block's delta, interval, MDE, null and run ids.
`withdraw` and `reject` need `--reason`, and it goes HERE and nowhere else: the branch
directory gains no `withdrawn` key (a graveyard of withdrawn intentions in the branch file
is the `HISTORY.md` failure again), and `branch_state` derives REJECTED from the ledger's
last word on a branch until a later `propose` reopens it.

`decisions <slug> outcome` closes a merge: it finds every deck-level run of the MERGED list
at the predicted pod under the same harness (override sha, profile), pools it, and records
the realised rate with its Wilson interval, the realised difference against the champion
runs the prediction was scaled from, whether that landed INSIDE the predicted interval, and
the paper record joined by sha (shown beside, never pooled in). Idempotent by run id; not a
`regen` stage, because an append-only file cannot satisfy recompute-and-compare.
`deck-info` composes it (`decisions.awaiting_outcome`, the latest lines with predicted
beside realised) and the derived NEXT says `decisions <slug> outcome` when a merge can be
closed, or `simulate` on the merged list when it cannot. `validate-decisions` is the gate
(a GATE row in `deck-status`, like the captain's log). `backfill` seeded fifteen lines on
five decks from `branch.json` so the registry names an artifact that exists; those lines
say `backfilled` and carry what `accepted_on` had, which was never a Forge block.

## Prescriptions (`prescriptions/<id>-*.json`, the diagnosis scoped to a question)

`diagnosis.json` is deterministic over the deck and takes no prompt. The workbench asks
the doctor *questions* — "I keep getting wrathed on five", "make it faster", "should I
run Sol Ring" — so a question is an ARTIFACT, deterministic over (deck, question).
`manamap pilot prescribe <slug> "…"` writes the authored half (`prompt`, `id` = hash of
the normalized prompt, `as_of_decklist_sha256`); `deck-doctor` MODE prescribe writes the
answered half (`reading`, `log_entries_read`, optional `axes_engaged`, `cut_candidates`,
`add_candidates` RANKED and capped at ten — The Short List's rule, relocated —
`open_questions`, `gaps`); `deck-skeptic` reviews it like a diagnosis; `prescribe --merge
<id>` folds both in, answer keys only. The cache routine `prescription:<id>` digests only
the prompt (`prompt:self`), so merging never self-invalidates; `cache-record` refuses a
file without a passing skeptic. Prescriptions ACCUMULATE and are never overwritten: a
later decklist makes one stale (MISS; `validate-prescription` checks form only), never
wrong. Both doctor modes read `log_annotations.json`.

## Forge: the probe (`forge-cast-check`, `simulate`, tier ◆ seeded)

**Since 2026-10-04 Forge answers narrow questions and never gates a merge.** The
first is `forge-cast-check <slug> --card X` — does the AI play this card at all, in a
two-seat shell — and every add a branch needs cast is proven that way before an arm
(`--branch B --adds --write`). **It is live, not blind (2026-10-18):** every shell
streams its Forge log to a temp dir the job band counts finished games from (one bar,
`games`, an ETA), and each card's row prints the moment its shell finishes with the
elapsed time, in completion order — never a silent wait for the last shell. **A land is
not proven here:** Forge plays a land and never casts it, so the shell's `cast` count
cannot fire for one and every land drop goes to an untapped basic (torbran-v1's five
land adds all read HELD, 2026-10-18); land adds are named, left out of the file and out
of the gate, and `mana-analysis` is the evidence for a land. A pod run is
optional; in `net-change` its loss is a `forge_warning`. Forge is the rules engine; this
repo owns the harness, the parser and the bridge.
`manamap pilot simulate <slug> --vs <opponent>… --games N` runs N seeded Commander games
headless against seats from `data/opponents/` (your pod, via `fetch-opponent`) or your
other decks, and writes one tracked run record — win rate with a Wilson interval, who
eliminated whom and how (damage or life loss), combat damage by round, the token figures
counted two honest ways — with Forge's own AI caveat in its assumptions. `validate-sim`
re-derives the analysis from the logs where they exist; `sim-scenario` lifts one board at
a CR step into a **game state v2** scenario for `/resolve-stack`. The design, the spike
and the measured limits are in **`docs/simulation.md`**; the v2 schema is below.

## Per-deck Forge hints and the sacrifice knob (2026-09-30)

`data/decks/<slug>/forge_hints.json` — `{"hints": [{"card", "ability", "ai_logic",
"ai_preference": {kind: selector}, "why", "cites"}]}` — declares, per card, the two hint
kinds Forge's own aristocrat scripts carry: an `AILogic$` on one named ability line and an
`SVar:AIPreference:<kind>$<selector>` line. `validate-forge-hints <slug>` is the gate;
`forge-install --generate` derives each override onto the shipped script (or its unflag
override), idempotently, and the fingerprint moves with it. A `pilot_policy.json` rule may
now be a **`forge` rule** — `{"id", "why", "forge": {KEY: value}}` — which explains AiProps
keys the document's `forge` section sets and needs no goldfish channel; `forge-install`
compiles the section into `res/ai/mm-<slug>.ai` and `simulate` flies our seat on it.

Why both exist: under the unflagged engine (`data/forge_overrides/unflag.txt`) Edgar's
Vish Kal, Viscera Seer and Altar of Dementia were finally CAST and then sat 9, 5 and 17
own turns on the battlefield with zero activations, because the shipped scripts give the
AI no logic and no preference for a sacrifice cost and `Default.ai` has
`SACRIFICE_DEFAULT_PREF_ENABLE` off. `engine_casts.by_card[*].turns_on_battlefield` and
`idle_on_battlefield` are the measurement; the hint and the knob are the two levers, and
a replay of the same seed under them is the test.

## Goldfish metrics (`goldfish_metrics.json`, tier ◆)

### Every channel is opt-in per deck

**`docs/simulation.md` holds the channel-by-channel reference** — which flag switches on what,
what a copied spell does per effect, storm and magecraft and per-cast damage, why creatures
tap and lands do not, and the named gaps. Read it before trusting a figure; this section holds
the reasoning behind the shape.

A deck's `goldfish_targets.json` declares what the model may read: draw, combat, Treasure,
sacrifice and deaths and drain, discard, the spell count, and four commander abilities that one
corpus card each possesses. Everything else is off, and **a card feeding an off channel
measures as exactly nothing while looking identical to a card that does not help** — the
single most expensive confusion in this repo's history, and the reason `model-coverage` exists
as a preflight rather than a report.

Opt-in is the architecture, not a migration state. It used to be framed as one — the Treasure
note below still says "remove the flag once every deck has been re-baselined" — and that was
wrong twice over: a channel on for every deck has to be *right* for every deck, and a model
that changes every deck's numbers at once cannot be landed on one deck first. Two standing
rules follow, both with tests behind them: **a flag the model sets is a claim the model must
act on** (`treasure_doubler` shipped set-and-never-read and fifteen candidates came back
byte-identical), and **teach the casting predicate in the same commit as the ability** (every
casting loop selects on a channel, so a card matching none of them sits in hand for ten turns
while its profile says precisely what it would have done).

### The Treasure model (opt-in per deck) — the first one, and the pattern for the rest

A Treasure is **not** a mana rock and modelling it as one is the trap: a rock
produces every turn forever, a Treasure produces once and is gone. `simulate_once`
keeps a **stockpile** spent only when lands and rocks fall short, which is both how
it is played and what makes a hoard-counting payoff measurable.

**Only triggers a goldfish can see are modelled** — upkeep, landfall, cast, Saga
chapters (recurring) and enters-the-battlefield (once). When this was written the
simulation had no combat at all, so `whenever this creature deals combat damage`
and `whenever an opponent draws` produced **nothing**; combat is a declared channel
now, but the Treasure reader has not been revisited against it, so those sources
still report zero and are still named. That is a finding, not a
shortcoming: measured across the nine decks then in the fleet, **16 of 19 Treasure
sources are combat- or opponent-gated**, and a naive `create a Treasure token` match would have
handed eight decks free mana they never get — turning a deliberately conservative
model optimistic. Unmodelled sources are NAMED in
`meta.treasure_sources_not_modelled`, so a hoard of zero is legible rather than
mysterious. Ur-dragon's four Treasure Dragons are all combat-gated and all report
zero, which is the single most useful thing the model says about that deck.

**It is opt-in**, via `"model_treasures": true` in `goldfish_targets.json`, and for
the same reason `OPTIONAL_DEPARTMENTS` existed: a model that changes every deck's
numbers at once cannot be landed on one deck first. Turning it on fleet-wide moves
three decks (gishath, goblin-storm, radagast) and **gishath's `mean_cast_turn`
alone — 7.969 → 7.912 — is quoted sixteen times across seven tracked artifacts**,
including agent-authored prose and an `engine.json` carrying a critic verdict.
With the flag off the treasure keys and the two extra `model_assumptions` lines are
**absent rather than zeroed**, so a non-opted deck's artifact is byte-identical to
before the model existed. `goldfish` prints a WARNING naming the sources it is
ignoring, so a deck cannot sit un-opted by accident. (The original note here said to
remove the flag once every deck had been re-baselined, on the grounds that a
permanently optional model is one nobody committed to. **That was superseded**: ten
more channels followed the same pattern and per-deck declaration is now the contract
— see the section head above.)

What it reports when on: `treasure.mean_treasures_in_hoard_by_turn` and
`treasure.engine_online_rate_by_turn`. The second is the consistency figure, and it
is unforgiving — a six-card Treasure package in a 99 measured **28.7% online by
turn six**.



`pilot/goldfish.py`, with the model split across `goldfish_profiles.py` (what a card says),
`goldfish_library.py` and `goldfish_turn.py` (what a turn does): seeded Monte Carlo (seed 42,
10K iterations) simulating **resource development, not full games** — the 24 model assumptions
are embedded in the artifact and rendered in every handbook. Metrics: opening-hand/mulligan
stats, land-drop and mana curves, commander-cast turn distribution, per-deck target-set
assembly (`goldfish_targets.json`, `any_of` groups, drawn-by-turn semantics), bodies-by-turn
(labeled crude), plus whatever the declared channels add. `meta.model_version` is a sha over
all four model files, so a change to any of them makes every derived figure in the fleet
report as stale rather than quietly reporting the old number. Deterministic: the data-gated
test regenerates and compares byte-for-byte.

## Goldfish: two opening-hand distributions

`goldfish_metrics.json` reports **both** `first_seven_land_histogram` and
`kept_hand_land_histogram`, and they answer different questions. The first is the deck's
real land distribution and moves when you change the mana base. The second is that
distribution *after* the keep rule has filtered it, so it sits near 100% inside the 2–5
window for every deck — informative about the mulligan rule, useless as a fitness signal.

They replace a single `land_histogram` key that carried the second while being read as the
first, which made the metric nearly invariant to deck composition. `keep_first_seven_rate`
is unaffected, and by construction it equals the in-window share of the *first-seven*
histogram — if those two ever diverge, one of them is wrong.

## Scenario schema (`stacks/NNN-<kebab>.json`)

```
id, slug, deck, title, rules_version
scenario:   board, hand, mana_available, stack[] (pos 0 = bottom), extras, question
resolution: steps[] {n, action, effect, citations[] {rule, quote}}, final_state
checker:    verdict (pass|fail), iterations, findings[] {step, rule,
            status ∈ supported|unsupported|irrelevant|misquoted, note}
```

**Scenario format.** The keys above are the shape; the conventions are in
`.claude/skills/resolve-stack/SKILL.md` step 1 and enforced as far as they can be
by `validate-stack --scenario-only`. The four that cost real rounds when unwritten:
`hand` is a list and `[]` when empty (never prose — a placeholder sentence was
once read as a card name and shipped into the deck manifest); a permanent already
sacrificed to pay a cost stays LISTED with the `— already sacrificed to pay the
cost of the ability now on the stack` annotation and is NOT on the battlefield;
`mana_available` leads with symbols (`"{0}"` for none, never `""`); and every card
named must resolve against `cards.json` apart from tokens and opponents' permanents.
A scenario about a BRANCH sets a top-level `"branch": "<name>"` (2026-11-12, edgar 013):
`scenario-facts` and the gate then read that branch's `cards.json`, so its cards count as
bodies and are not warned about as outside the 99.
`extras` is non-normative scaffolding. Run `manamap pilot scenario-facts <slug>`
before authoring — it derives the board split, the per-opponent vs pod-total
arithmetic, deck membership, and which siblings are comparable.

Verdict `pass` requires all findings `supported` **and** the mechanical validator passing. Failed artifacts are saved (they document open questions) but never published.

## Game state v2 — seats that can act (consumed since S4, 2026-08-19)

**Status: consumed since S4 (2026-08-19).** `pilot/game_state.py` holds the vocabulary and
the form check; `validate-stack` runs it on any `version: 2` scenario (preflight and the
loop), `scenario-facts` reads `seats[]` and board objects, and `manamap pilot sim-scenario`
(the bridge, `sim/bridge.py`) WRITES v2 scenarios lifted from Forge games. The resolver and
checker charters carry a paragraph each. It was written down first because three things
already wanted to name a seat the same way (the resolver's
board, `debrief`'s `opponents[]`, `prescribe`'s pod) and the simulation branch will
need a state an *actor* can act on. The audit's finding was that the combat /
interaction gap is a **schema** gap before it is a prompt gap: v1's opponents are
`{life, board}` — furniture that cannot hold priority, cannot block, has no hand.

**Design rules.** (1) **Additive.** A v1 scenario is valid forever; v2 is opted into
per artifact with `"version": 2` inside `scenario`, and every v1 string form is still
accepted wherever v2 allows an object, so a board can be upgraded one entry at a
time. (2) **One `seat` object**, used for you and for every opponent — what differs
between seats is what is *known*, not what fields exist. (3) **CR names, verbatim.**
Phases and steps are the Comprehensive Rules' own words (CR 500.1), so a resolver
citing `506.1` and a state saying `"step": "declare blockers"` are talking about the
same thing. (4) **Hidden information is a count, never a guess.** A seat's hand is
either a list of names (known) or `{"unknown": n}`; an actor only sees what it
should. (5) **Actions are the unit of resolution.** A v1 scenario asks "what happens
when this stack resolves"; a v2 scenario may also ask "what happens when these
actions are taken in order" — and that is the whole difference between resolving a
stack and resolving a turn.

### The shape

```
scenario:
  version: 2
  turn: 4                          # game turn number, 1-based
  active_seat: "you"               # whose turn it is — a seat id
  phase: "combat"                  # CR 500.1: beginning | precombat main | combat |
                                   #           postcombat main | ending
  step: "declare blockers"         # the step within the phase (CR 500.1), or null
                                   #   beginning: untap | upkeep | draw
                                   #   combat: beginning of combat | declare attackers |
                                   #           declare blockers | combat damage | end of combat
                                   #   ending: end | cleanup
  priority: "seat-2"               # the seat that currently holds priority, or null
  seats:                           # ordered in turn order, starting from the active seat
    - seat: "you"                  # id; "you" is the pilot, opponents are "seat-2".."seat-N"
      archetype: null              # free text for opponents ("Dimir control"); the debrief
                                   #   and prescribe use the same field and the same words
      commander: {name, zone: "battlefield|command|library|graveyard|exile",
                  casts: 1}        # casts so far → the tax is derived, never stated
      life: 40
      poison: 0
      hand: ["Craterhoof Behemoth"]          # known — a list of names
      # or   {"unknown": 4}                   # hidden — a count, never a guess
      # or   {"known": ["Counterspell"], "unknown": 3}   # partially revealed
      library: {"count": 61}                  # a count; "known_top": [...] when revealed
      graveyard: []                           # names; v1 already carries this for "you"
      exile: []
      mana:
        available: "{G}{G}{G}{G}{G}{G}"       # v1's mana_available string, per seat
        open: 6                               # untapped sources — the number an opponent
                                              #   actually reads across the table
        pool: "{0}"                           # floating mana, if any
      board: [ <board entry>, ... ]
  stack: [ {pos: 0, item: "…"} | <stack entry> ]   # pos 0 = bottom, unchanged
  actions: [ <action>, ... ]       # OPTIONAL; absent = "resolve the stack" (v1 semantics)
  extras: {…}                      # non-normative scaffolding, unchanged
  question: "…"
```

**Board entry.** A string (v1, still fully accepted — including the house annotation
`— already sacrificed to pay the cost of the ability now on the stack`, which means
LISTED and NOT on the battlefield) **or** an object:

```
{name: "Scute Swarm", controller: "you",
 tapped: false, summoning_sick: false, pt: "1/1", token: false,
 counters: {"+1/+1": 2}, attached_to: null, face_down: false,
 annotations: ["already sacrificed to pay the cost of the ability now on the stack"]}
```

`annotations` is where v1's prose qualifiers go, verbatim, so `scenario-facts`'
reading of "already paid" survives the upgrade unchanged. A v2 `board_bodies` reads
`pt`/`token` from the object instead of regexing the string; the split it reports is
the same split.

**Stack entry.** `{pos, item}` (v1) **or** `{pos, object, controller, source, targets:
[...], kind: "spell|ability|triggered"}` — `item` may be kept alongside as the
human-readable line.

**Action** — what an actor does, in order. Each carries `seat` and one `kind`:

```
{seat: "you",    kind: "cast",      card: "Craterhoof Behemoth", paying: "{3}{G}{G}{G}"}
{seat: "you",    kind: "activate",  source: "Castle Garenbrig", ability: "…", paying: "…"}
{seat: "you",    kind: "play_land", card: "Forest"}
{seat: "you",    kind: "attack",    attackers: [{attacker: "Scute Swarm", defending: "seat-2"}]}
{seat: "seat-2", kind: "block",     blocks: [{blocker: "Wall of Omens", blocking: "Scute Swarm"}]}
{seat: "seat-2", kind: "pass"}                    # passes priority
{seat: "seat-2", kind: "cast", card: "Counterspell", targets: ["Craterhoof Behemoth"]}
{seat: "you",    kind: "special",   text: "turn Hidden Face up"}   # anything else, in words
```

Triggers are never actions — they are consequences the resolver puts on the stack,
which is exactly what the checker's missing-steps audit (triggers, SBA, priority)
already looks for. An `actions` list is resolved left to right, each action followed
by the priority round it implies; the resolver narrates, the checker audits the
steps it skipped, and nothing about the citation contract changes.

### Who reads what

| consumer | reads | today | under v2 |
|---|---|---|---|
| `stack-resolver` / `rules-checker` | board, hand, mana, stack, question | prose board, static opponents | **now**: `seats[]`, `actions[]`; the checker's missing-steps list names combat steps (506–511) by the `step` vocabulary |
| `scenario-facts` | `board_bodies`, `opponents_of` | regex over strings | **now**: the object fields (`pt`, `token`, `annotations`, `type`), falling back to the string regex per entry |
| `sim-scenario` (the bridge) | a Forge game's events up to a cut | — | **now**: writes a v2 scenario — life exact, lands exact (tapped since the controller's last untap), cast permanents from resolve lines, tokens from first use, commander exit read as `command`, hand as `{unknown: n, estimate: true}`; every approximation in `extras.reconstruction_notes`; `question` empty on purpose |
| `goldfish` (`model_combat`) | one seat at 40 life for damage, doing nothing; three seats only for what we gain off their draws | internal | could emit a v2 `seats[]` snapshot at turn N |
| `debrief` | `opponents[].seat / archetype / commander` | free text | the same three words; `seat` ids are the vocabulary for "the Dimir player" |
| `prescribe` | pod description in the prompt | free text | may carry `seats[]` with `archetype` only — the doctor reasons about a pod, not a board |
| `opponent` (post-MVP) | everything its seat may see | — | the actor: given a state with its own hand known and others `{unknown: n}`, emits the next `action` |

### What it deliberately does not do

- **No rules engine.** The state is a description; the rules are in the CR and the
  checker. A v2 scenario is resolved by the same loop with the same citation contract,
  and the checker's verdict is still atomic over the artifact — so **one rules domain
  per scenario** still governs, and a five-action turn across combat, triggers and
  layers is still five chances to fail in one file. Split it.
- **No probabilities.** A v2 state is one board. What happens *on average* is the
  goldfish's job; what happens *here* is the resolver's.
- **No migration of the 49 passing stacks.** They are evidence; their scenario blocks
  are cache fingerprint inputs; touching them would MISS every stack routine to change
  nothing a reader can see (the same argument that left `object`/`item` both accepted).
- **The first writer was the bridge, not a hand.** The consumers (`validate-stack`,
  `scenario-facts`) landed the same commit as `sim-scenario`, tested against a board lifted
  from a real Forge game rather than a fixture nobody authored for a reason. The opponent
  actor is still last.

## Scenario scope, and why it is the loop's main cost lever

The checker's verdict is atomic over the whole artifact, so every citation is another
chance for all of it to fail. Measured across three published decks: every artifact at
**≤32 citations passed in 1–2 rounds**; every one at **≥59 needed 4 rounds or failed**.
goblin-storm's five narrow scenarios produced 5 verified lines in 6 rounds; sisay's three
broad ones produced 1 in 9, and sisay 003's answers (a)–(d) were verified correct three
times before being discarded with the file.

`RESOLVE_SCOPE_BUDGET` (config.py, and actually imported) warns above 12 steps, 40
citations, or 3 lettered sub-questions. `validate-stack --scenario-only` runs the
sub-question check **before** a resolver spawn, for free. The rule: **one rules domain per
scenario**; split multi-part questions into separate artifacts so they fail independently.

## The resolve loop (agents)

Run via the `resolve-stack` skill: `stack-resolver` agent drafts → `validate-stack` (mechanical gate, short-circuits on form errors) → `rules-checker` agent verdict → re-spawn resolver with findings while iterations < `RESOLVE_MAX_ITERATIONS` (3). Agents are read-only; the orchestrating session writes files. Batch scale-out (many scenarios in parallel) is a Workflow-tool upgrade path.

**Definition of done**: run `/resolve-stack` on a scenario; confirm the saved artifact passes `manamap pilot validate-stack` and the golden-artifact test (`tests/test_pilot_validate_stack.py::test_all_committed_stacks_validate_and_pass`) unskips and passes.

## Rules DB

One chunk per numbered CR rule — **chunk ID = rule number = citation ID** — plus `glossary:<term>` chunks. `Example:` and continuation lines attach to the owning rule, so quotes from examples satisfy the contract. Embedded text is prefixed with `id + section title` (helps MiniLM find "storm" for 702.40a, whose text never says storm); stored text is verbatim CR. Embeddings are L2-normalized MiniLM (reuses `compute_text_embeddings`); row i ↔ `order[i]`.

**CR refresh** (each set release): get the current TXT link from https://magic.wizards.com/en/rules, update `CR_RULES_URL` in `src/manamap/config.py`, run `download-rules` + `build-rules-db`. Artifacts record their `rules_version`.

## Rulings (`data/rulings/`, INPUT ONLY)

The official WotC / Gatherer rulings for every card, as Scryfall's bulk `rulings` file: gzipped JSONL keyed by `oracle_id`, ~79k rulings on ~20k cards, `download-rulings` (5 MB, seconds; gitignored beside `data/rules/`). `card-rulings "<name>"` prints them for any card, and `scenario-facts --stack NNN` embeds them under `rulings` for every card the scenario names — which is how they reach the stack-resolver and the rules-checker, since both run that command first.

**A ruling is never a citation.** It tells an agent which CR rule to look for: the resolver reads the rulings FIRST, starts `query-rules` from the mechanic the ruling names, and cites the CR rule that states the outcome; the checker holds every step against the named cards' rulings and reports a contradiction as `unsupported`, quoting the ruling in the finding's `note`. `citations[].rule` stays a CR id or `glossary:` term, `validate-stack` is unchanged, and no ruling earns a ✓. Names resolve through the corpus (`card_pool.corpus_oracle_ids`; a legal printing wins the 38 names with several oracle_ids) because `cards.json` carries no oracle_id on purpose.

Three shapes, because absent is never zero: the dump missing (`{"absent", "run"}` — nothing fails), a name not in the corpus (`not-in-corpus`), a card with no WotC rulings (`rulings: []` plus `note`). WotC-only by default; Scryfall's 69 editorial notes are counted, not shown (`--all-sources`). The stack routine's cache token is `rulings:scenario`, a digest over the named cards' rulings only, so Scryfall's DAILY re-stamp of the bulk file MISSes nothing and a ruling that changes on a card the scenario names MISSes exactly that scenario. The ~54 stacks committed before 2026-09-15 were resolved without rulings.

## Strategy DB (`data/strategy/`, tier ★ grounding)

The strategic counterpart to the rules DB: `strategy.md` is a tracked, sourced
companion doc of expert theory (resource pillars, role assignment, information
play, combat math, Commander multiplayer dynamics, schools of thought), chunked
and embedded exactly like the CR — **section ID = citation ID**
(`strategy:<slug>[.<child>]`, `STRATEGY_ID_RE` in `common.py`). Heading format
`## strategy:<id> — Title`; every section ends with a `Sources:` block
(`- Author, "Title" — URL`, URL verified or `(print)`). `CHANGELOG.md` logs every
amendment (`added|amended|renamed|deprecated strategy:<id>` bullets, mechanically
checked). Enforcement mirrors the citation contract: `validate-strategy` enforces
form in code; substance is founder-reviewed via `git diff data/strategy/`. The
index records the doc's sha256 — `load_strategy_db` refuses a stale DB, so
rebuild after any doc edit. Derived index/embeddings are gitignored; the doc and
changelog are tracked.

Strategy content is **curated grounding for tier ★**, not a fourth tier: coach
and writer prose may reference `strategy:<id>` sections, and decision-branch
citations may cite them under the same verbatim-quote contract (`validate-stack`
dispatches on the `strategy:` prefix), but a strategy citation never makes a
claim rules-verified.

**The strategy-researcher agent** (two modes, stated in its prompt):
- `MODE: research` — the only write-scoped pilot agent (strictly
  `data/strategy/` only). Searches online sources (articles, reddit,
  transcripts — video only via transcript), verifies every URL it cites,
  amends the doc, appends one changelog entry per pass. Run via the
  `research-strategy` skill: spawn → scope guard (`git status --porcelain`,
  revert strays) → `validate-strategy` (≤3 iterations) → `build-strategy-db`
  → founder reviews the diff.
- `MODE: consult` — read-only strategic feedback on board states, cards,
  combos, and decks; must RAG-query before answering and cite `strategy:<id>`
  for every framework claim. Produces the **strategic frame**
  (`data/decks/<slug>/strategic_frame.json`, tracked): archetype, schools,
  role assignment, engine map, candidate missing lines (flagged "needs a stack
  scenario", feeding the resolve-stack queue), matchup frames, gaps (feeding
  the next research pass). The write-manual pipeline generates it after the
  evidence pull; pilot-notes and the engineer consume it.

## Deck facts — the brief agents read instead of re-deriving

`manamap pilot deck-facts <slug>` composes existing primitives (`extract.get_colors`,
`manabase.count_pips`/`land_colors`, `bracket.combos_in_deck`, `card_roles.json`) into
one deterministic answer. Computed on demand and printed to stdout, **never committed** —
same rule as `artist-credits`: a second copy of facts already in `cards.json` could only
desync.

It reports counts (entries *and* copies), the mana-value curve, per-card colours resolved
correctly for multi-face cards (both the card's union and the face-up permanent's),
per-colour pip load and source targets, role coverage plus the cards the taxonomy has no
pattern for, every combo line fully contained in the deck — and a `notes[]` block that
pre-answers the traps agents kept rediscovering:

- how many synergy edges actually fall **inside** this deck (0 on sisay, 213 on
  edgar-vampires — it is a global top-10 shortlist, so report the number rather than
  assuming either way)
- which cards have no `card_roles.json` entry, with the standing caveat that absence of
  a role is not absence of the function
- **restricted mana, classified precisely.** "Spend this mana only" means three different
  things: `spells_only` (Delighted Halfling, Unclaimed Territory — cannot pay an
  activated ability, because an ability is not a spell), `pays_abilities` (Secluded
  Courtyard, whose clause says "or activate an ability"), and
  `has_unrestricted_coloured_mode` (Plaza of Heroes). An unrestricted `{T}: Add {C}`
  does **not** count — colourless pays no coloured pip. Getting this wrong is worse than
  saying nothing: sisay's strategic frame asserted Secluded Courtyard was dead to its own
  commander, and it isn't.

**The baseline builds a curve, and finishes a combo line it half-holds.** `fill_slots`
fills a per-ROLE quota (`DECK_ROLE_BUDGET`) crossed with a per-MANA-VALUE quota derived
from `DECK_AXIS_TARGETS["curve"]` — the cited target `deck_audit` already measured
against. Without the second quota the builder scored every card independently and took
the top N, and since `curve_fit` penalises every point above mana value 3 the top N were
always cheap: kinnan's first baseline had **nothing above 3** across 64 nonland cards,
29 of them mana producers, and `validate_build` passed it because form is not substance.
A role whose shape-fitting candidates run out still gets its slots — a legal deck of the
right size beats a perfect curve.

`complete_combos` then swaps in the ONE missing card of a combo line the deck already
half-holds, bounded by `DECK_BUILD_COMBO_COMPLETIONS`. It reads real lines from
`combo_details`, never the flat `combo_partners` map: that map is co-occurrence, so
"partners with something present" is true of a hundred cards once the commander is on
the list and cannot tell a completion from a coincidence. A completion is allowed to
score *lower* than what it replaces, because the one-shot score is exactly the thing
that cannot see a pair — kinnan's baseline held 23 Kinnan partners and zero completions.
The swaps are surfaced in `build_plan.json` under `combo_completions`, like
`cut_for_bracket`, because a swap made for a reason the score does not show must be
readable.

## Pool files — a constraint, not an inventory

A brief may still name a **pool file** — a plain list of card names — and `build` then
draws its 99 from that pool alone (`validate-brief` checks the pools are on disk). It is a
constraint on a build, the same as a colour identity or a bracket, and it says nothing
about what anybody holds; the bench has no notion of ownership (2026-11-22), and
`pool_facts.py` keeps only its file readers. Two of its rules outlive the command that
learned them: count coloured sources with `manabase.land_colors` (a hand-rolled count put
one 764-card pool at **1** blue source where the real figure was **10**, because bulk
fixing is overwhelmingly generic and names no colour), and dedupe combo containment on
`frozenset(cards)`, since `combo_details.json` carries several records per interaction
(33 lines counted where the pool held 31). Containment is not verification: a line only
becomes evidence after a resolve-stack run.

## Deck audit — is this deck any good? (`deck-audit`, tier ◆)

Five commands measure a deck and nothing joined them. `deck-facts` reports composition,
`mana-analysis` castability, `goldfish` speed, `bracket-check` power
what is better out there. Ask "is my card draw enough" and nothing answered.

`deck-audit` is the join. It prints on demand and **`--write` commits `audit.json`** —
which the handbook needed (it read the artifact rather than computing at render time),
and which the deck page's audit panel reads now. The artifact
embeds goldfish and bracket figures, so it is a second source of truth by construction:
it stamps `decklist_sha256` and `deck-status` flags it STALE the moment the decklist
moves. Flags: `--write`, `--branch <name>`, `--json`. Two blocks:

**Sixteen axes**, each `{measured, target, verdict, gap}`. The point is not the arithmetic
— every figure already existed somewhere — but that each target carries the **verbatim
quote** from `strategy.md` that supports it, so an agent cites a number instead of
inventing one. `DECK_AXIS_TARGETS` in `config.py` holds them, and
`tests/test_pilot_deck_audit.py` fails if any quote drifts out of the doc. That is the
gap `DECK_ROLE_BUDGET` was built to have: one flat uncited budget handed to every deck,
its own comment calling it "PROVISIONAL", `upgrade_facts` printing its shortfalls as
"Context, not evidence". `DECK_ARCHETYPE_BUDGETS` varies the targets per archetype from
`strategy:deckbuilding.archetype-selection`'s own spread, and the archetype is taken from
`strategic_frame.json` or `--archetype` — **never guessed from the cards**, because a
budget silently attributed to the wrong archetype is worse than no budget.

Three details that cost a fleet survey to find:

- **Burgess's land formula budgets *sources*, not lands.** Applied to the land count
  alone it asks a five-colour deck with a nine-mana commander for 45 lands. So
  `mana-base` takes the conventional 36–38 band and `mana-sources` takes Burgess,
  counting lands plus persistent producers (rocks, dorks, land ramp — rituals and
  Treasures are one-shot and are not sources).
- **Aggro's "26-32" is a creature count**, not a finisher count. Overriding
  `threat-density` with it told edgar-vampires it was thirteen finishers short.
- **An axis count is a floor, and the audit says which cards make it one.** Oracle-text
  probes name cards showing an axis's function that the taxonomy filed elsewhere —
  `card_roles.json` calls Yawgmoth, Thran Physician `removal:debuff` and his ability
  draws a card per activation. The probes never change a count; they stop an agent
  reading UNDER as a finding when it is a question.

**Engine activation.** `goldfish_targets.json` is already a machine-readable declaration
of what the deck is trying to assemble and nothing had ever read it as one. Its
`need: [{any_of: […]}]` groups ARE the engine's components, and a group's size IS that
component's redundancy — priced through `manabase.hypergeometric_at_least` (which
reproduces `strategy:deckbuilding.redundancy-vs-tutors`'s cited 31% / 41% / 54%, asserted
by test), set beside the rate the simulation measured. The thinnest group is where the
deck fails first, and "what would activate the engine" becomes "which pool cards would
join that group": by shared role signature, or — when the component is a named combo half
with no shared role — through `combo_details.by_card`. **The role route needs a SHARED
role, not a modal one**: run off one card's roles, a component holding only Blowfly
Infestation returns Massacre Wurm and Dismember, because the roles describe the card
rather than the group's job.

Reported honestly and never papered over: each target is an AND of ORs, so the schema
cannot express the UNION of several independent kills. A deck with four kills has no
single assembled rate, and averaging them would invent a number the simulation never
measured.

## The diagnosis (`diagnosis.json`, tiers ◆ + ★)

`deck-doctor` ⇄ `deck-skeptic`, bounded at `DIAGNOSE_MAX_ITERATIONS = 3` like the other
two loops, driven by the `/diagnose-deck` skill. The doctor is adversarial toward the
deck; the skeptic is adversarial toward the doctor. Output: an axis-by-axis reading, the
engine's single points of failure, `lean_into`, a ranked `add_candidates`, an argued
`cut_candidates`, and `open_questions` carrying a `settled_by` that routes each one back
into `/resolve-stack`, `/research-strategy` or a goldfish-target edit. **Analysis-only** —
nothing in the loop edits a decklist.

`deck-doctor` has two modes. **MODE recon** is the only place in this subsystem that
touches the web: it fills a hole `docs/history/deck-builder-v2.md` names outright — there are no
per-commander inclusion rates in any bulk data we have, and inclusion rate is the real
staples signal. Its `deck_recon.json` is dated (`as_of`) and deliberately kept **out of
`strategy.md`**: durable theory and perishable meta claims must invalidate differently,
the lesson recorded when `meta-analyst` was traded away. Its cache routine `deck-recon`
is therefore the one routine in the registry whose staleness is **time**, not inputs —
its declared input is the brief, and `RECON_MAX_AGE_DAYS` is judged by the skill, because
`deck_audit` is deterministic and never reads the clock. **MODE diagnose** is strictly
read-only and artifact-grounded; recon is evidence there, never authority.

`validate_diagnosis.py` recomputes rather than trusts: every `axes[].measured.value` is
re-derived from `deck-audit`, every citation goes through the shared verbatim gate, every
`bracket_delta` is recomputed through `bracket.assess()`, and — the check nothing else in
the repo performs — **`orphans_stack` is computed**. If a proposed cut names a card that
appears in a checker-passed stack's scenario, the entry must list those stack ids. That is
the Ophiomancer / South Wind Avatar class of finding made mechanical: a cut list will
otherwise propose the one card a verified line rests on, in a confident sentence. The
probe reads the **scenario block only** — a checker note may discuss a card the board
never held, and a discussion is not a dependency.

No L10 rule applies, deliberately: the diagnosis is a working artifact and is never
rendered into an issue. It may name a weakness plainly, which is the one thing
every-issue-is-the-reader's-first would forbid.

## The engine (`engine.json`, tiers ✓ ◆ ★)

The constellation's own limit, found by the cartographers and then measured: **a card is
clustered by what it SAYS, and an engine is what cards DO TO EACH OTHER.** On radagast only
**4 of 10** declared components sit in a single city — the metronome class and the flash
traps span five each — so a city name is the wrong address for a component.

`manamap pilot engine-facts <slug>` is the deterministic brief: `deck_audit.engine_activation`
(components already priced hypergeometrically), the verified pairings from checker-passed
stacks via `build_index.line_cards`, the contained combo lines deduped on `frozenset`, and a
**scatter table** so the agent starts from the disagreement rather than discovering it.
Computed on demand, never committed.

`/analyze-engine` (RETIRED 2026-11-22; the loop is `/engine-reading`, below) ran `deck-engineer` ⇄
`engine-critic`, gated by `validate-engine`, into an eight-stage model: `mana · ignition · fuel · fodder · conversion · output · protection ·
wincon`. Not every deck has all eight — radagast has no `fodder` because nothing in the 99
sacrifices, and saying so is a finding.

**The evidence ladder is the whole job.** A checker-passed stack is the only fact. A contained
combo line is a candidate stamped "needs a stack scenario". A role is a property, not an
interaction. The synergy graph is retrieval only and is deliberately absent from the brief.
`lines[].verified_by` is nullable for exactly this reason, and the renderer draws a null one
**dashed**.

**The figure is a schematic, not a block diagram.** Every arrow is labelled with what it
carries — the line's own `carries` when the engineer authored one, and otherwise DERIVED from
the source stage (`design.STAGE_CARRIES`). Deriving costs no schema change and no respawn of
this loop; derived labels render italic and the caption counts them, because an inference
wearing an authored label is exactly what the dashed line exists to prevent. A forward arrow
arcs above the rail and a backward one arcs below as a feedback loop, which is what makes an
engine an engine rather than a list of steps. Each stage also carries a plain-language job
(`STAGE_ROLE`), and each card in The 99 wears its stage as a chip inked from the same
`ENGINE_STAGE_INK` — the chip annotates the grid and never regroups it, because the engine is
measurably not the clusters.

**The path, a strategist's reading (2026-12-09, roadmap 10.4).** The pilot called the cluster
"engine" a failed concept: it says where cards sit, not how the deck works, and what he needs
before a game is the likely path from an opening hand to a running engine. So the reading may
carry `path` — 2-7 steps in the order the engine turns on, each `{step, cards (1-3, the best for
that job), backups (≤ 8, the redundancy)}` — and `keep`, one sentence on what a hand must hold.
Both are optional (every earlier reading passes; measured on the fleet: zero new errors) and, when
written, `validate-engine` holds every card to the 99, once per step. `deck-engineer` writes it
(the Meren example is in its charter), `engine-critic` checks the order, the jobs and that the
best cards are really the best the list holds, and the deck page leads the engine panel with it.
The constellation stays, relabelled a VIEW (not the engine) with a link to the whole deck on
the card map (10.5).

**What the gate cannot see, stated because it matters:** `validate-engine` checks that a
cited stack NAMES a line's cards; it can never check that the stack SUPPORTS the line. Two
real radagast lines passed every mechanical check while citing a stack that showed the
opposite — one claimed Castle Garenbrig paid for Craterhoof, citing a stack that leaves
Garenbrig untapped. Both rendered as solid green, the mark for proof. A passing stack is
evidence a BOARD resolved a certain way; reading it as causation is inference, and inference
is the critic's job. Do not close it with string matching — the same wrong line survives a
rephrase.

### The engine, computed (`engine-graph`, `engine.json` v2) — 2026-11-22

**One model (Phase 2).** `goldfish_targets.json` keeps every `model_*` flag authored and gains an
opt-in: `"targets_from": "engine.json"` plus a `components` block — `required` component ids,
`routes`, `overrides` (`{component, add, drop, why}`) and `authored_targets` (the pilot's own groups,
kept verbatim). `engine-graph --write` then regenerates `targets[]` from the components
(`scaffold_targets.derive_from_engine`: one target per consumed event outside the substrate, a
producer leg and a deck-fed consumer leg; a consumer leg that was only the commander becomes
`commander: true`), followed by the authored ones; `validate-goldfish-targets` refuses a generated
target that differs from a fresh derivation. `deck-audit`'s engine rows carry the `component` id;
`engine_casts.engine_set` is the components' producers and deck-fed consumers. `scan-candidates <slug>
--dimension feeds[:EVENT]` (2026-11-22) admits every pool card whose Forge script PRODUCES the
event — the deck's thinnest consumed event when none is named — read by the same parser, each
row saying how it produces it, whether it was read whole, and which events it consumes that the
deck already produces (`fits_back`, sorted first); a view, never written to `candidate_scan.json`. A deck without
`targets_from` is byte-identical — switching one is the pilot's call, deck by deck (`regen --slug`).

`docs/research/engine-model.md` is the argument; `manamap pilot engine-graph <slug> [--branch B]
[--json] [--write] [--abilities [CARD …]]` is the code. **An engine is a graph of typed events
between cards, computed from what the cards say they do.** Every card's abilities are read from
its Forge script by `ability_graph` into the closed vocabulary `config.ENGINE_EVENTS` (36 kinds;
each names the Forge trigger Modes that consume it, the effect APIs that produce it, the
replacement events that scale it and the goldfish channel that reads it — the goldfish's
channels and the graph's events are ONE vocabulary, a test holds them together). A card Forge
has no script for falls back to the goldfish's readers and is labelled `reader: goldfish`; a
Mode or API outside the registry is listed under `coverage.unmapped_forge_names` and makes no
event; a filter property outside `ENGINE_FILTER_PROPERTIES` leaves the edge it would make
`proven: false` rather than silently kept or dropped. The whole fleet parses in about four
seconds, every card read; a deck builds in about a second.

**The record.** `graph.nodes` (the 99, the commanders in zone `command`, the tokens they make
from `res/tokenscripts` in zone `token`, each with its parsed abilities and a `coverage`
block); `graph.edges` — `feeds` (a producer's event accepted by a consumer's filter, with
`via` naming the token or body it travels on), `supplies` (a body → the BODIES stock → an
outlet whose cost accepts it), `fills` (an event adding to HAND / BODIES / MANA / LIFE /
GRAVEYARD), `makes` (a maker → its token), `ends` (a terminal event aimed at an opponent);
`graph.scales` and `graph.protects` (replacements, statics and protective pumps — modifiers,
never edges: a doubler is a property of an event, not a card that feeds one); `components`,
one per consumed event, with producers, consumers, the ones the deck itself feeds, the
unproven producers, the modifiers, and `activation` through `deck_audit._component` (the same
hypergeometric odds `deck-audit` prints); `stages` by `config.ENGINE_STAGE_RULES` (first match
is the stage, `placed[card].also` keeps the rest; a LIST, one block per populated stage with a
computed `what_it_does`, so every reader of the v1 shape keeps reading; every card placed or
`unassigned` with a why);
`lines` as SHAPES — distinct event sequences from an ignition to the terminal with the cards at
every hop (Edgar's `CAST › BODIES › DIES › LIFE_LOSS` is one line with ten starts, nine
outlets and five drains, not a hundred and eighty pairs), an implicit cast allowed only as the
first hop, a bare body's combat never the end, ranked ✓ first then by hop availability;
`spof` (cut vertices of the engine subgraph with stocks passing through, single producers and
single deck-fed consumers, an unprotected commander); `coverage`; `stamps`; `_meta` with the
list's sha, the archive's content digest (`forge_cards.cardsfolder_digest`), the parser
version and the goldfish's `model_version`. The decklist sha is also at the top level, where
`deck-status` reads it.

**The three tiers, never blended.** ◆ everything above, byte-identical on every run.
✓ a line whose cards a checker-passed stack names (`engine_facts.verified_pairings`; the
documented gap stands — a stack that NAMES a line's cards does not thereby SUPPORT it, and
that reading stays the critic's). ★ `reading`: thesis, named lines, stage overrides with a
why, open questions, the critic's verdict, `written_for` the list it was written for and
`stale` when that is not the current one. `--write` copies the reading forward untouched; a
v1 file's `thesis`, `lines[].note` (keyed to the nearest computed line by card overlap, else
kept under `unmatched_v1_lines`), `open_questions` and `critic` become the first reading
(`engine_graph.migrate_reading`). The stage rules are literal and the reading overrides them
one card at a time: a land is mana first whatever else it does; a card whose only out-edge is
its own cast is a member of the CAST component's class, never ignition; the commander in the
command zone is ignition when the deck consumes what it makes or fills a stock an outlet
draws on; a multiplier of a terminal is output; a card fed by the engine that fills HAND is
conversion. The sharknado and edgar readings the memo worked by hand come out of the code:
wheels into Shabraz and Brallin stamped by stacks 006, 007 and 009, Edgar the single
consumer of CAST and the loop above.

## The constellation (`deck_map.json`, tier ◆ + ★ names)

`manamap pilot deck-map <slug>` re-lays-out ONE deck's cards from `embeddings_ability.npy` —
the FUNCTION space; the layout space knows only colour and type, so a mono-green deck
clusters there into a green blob and a land pile — and cuts two levels of cities and
neighbourhoods. It is `viz/js/drill.js` (removed 2026-12-10)'s argument applied to a decklist: a hundred cards
scattered across the 34,890-card atlas are dust, because the structure that matters is
exactly what a global projection compressed out.

**Tracked**, because the embeddings are gitignored and a fresh clone must still render
manuals — the same argument the projections are committed under. **Positions are LOCAL** and
are not atlas positions; everything that draws it says so.

Three parameters were measured rather than assumed:

- **Ward, not average linkage.** Average linkage on cosine distance chains: on radagast it
  put 37 of 71 cards in one city and 1 in another.
- **The city count is chosen by BALANCE**, not by a cards-per-city divisor — that divisor
  still put 54% in one city. Grow k until the largest holds under 35%, stop at seven, because
  past seven regions a reader consults a key instead of seeing a shape. (Ward on radagast:
  k=4 54%, k=6 42%, k=7 32%, k=9 14%.)
- **Territories draw per NEIGHBOURHOOD.** A spread-out city's convex hull covered every other
  city and the map read as one continent with labels floating on it.

`deck-cartographer` then names each region for the job its cards do, and `merge-deck-map`
writes **`label` and `gloss` and nothing else** — positions and membership are a measurement,
and a whole-file copy from `.agent-out/` would let a model's paraphrase silently replace the
map. `validate-deck-map` checks names are distinct within a level and that membership still
totals.

## Decision scenarios (`decisions/NNN-<kebab>.json`, tier ★)

`kind: "decision"` artifacts: archetypal board + table state, a decision question, 2–4 branches each with `choice`, `line`, `signals`, `coalition_risk`, `coaching`, optional `citations` (same verbatim-quote contract), and a `recommendation` matching a branch. Mechanically form-checked by `validate-stack`; substantively reviewed by humans — the tracked JSON is the red-line surface. Authored via the `pilot-notes` agent (`author-decision` skill) — `pilot-coach` was
retired on 2026-08-19 and its charter folded into `pilot-notes`.

## The tutor guide (`tutor_guide.json`, tier ★)

One wish per tutor. `pilot-notes` authors an entry for every maindeck library-search
tutor — scenario → the exact card to fetch → why — and `validate-tutor-guide` holds each
one to the deck and to that tutor's own search constraint, **per clause**: a DFC or
chapter card can carry several search clauses (Huatli's front face fetches a basic land;
Roar III fetches Dinosaurs), so a fetch is legal if any clause permits it. Pure land ramp
(Cultivate, Nature's Lore) is excluded — that is the mana analysis's business. A deck with
no tutors reports `N/A` and the legacy page prints standing copy.

## The mana analysis (`mana_analysis.json`, tier ◆)

The mana audit — rendered as *Sources Say* by the legacy page — and the one with **no agent at all**: `manamap pilot
mana-analysis <slug>` computes it deterministically, reusing the deck-builder's own
hypergeometric kit (`manabase.py`). Land classes, per-colour land and nonland sources,
pip share vs source share, on-curve probability with and without rocks, the ramp census,
and a stated-assumptions block. (The legacy `mana_base` prose key that narrated it is retired and frozen.)

**Count copies, not decklist entries.** `cards.json` stores basics as one entry with
`quantity: N`, and counting entries once published "18 lands" for a 33-land deck and
understated every colour's sources fleet-wide. `common.expand_copies()` is the shared
primitive; `lands.total` is copies and `lands.entries` is distinct cards, both reported so
they can never be confused again. Two guards: a unit fixture (11 Islands = 11 blue
sources) and a staleness test recomputing every tracked artifact. A third — a
`validate-issue` lint rejecting reader-facing copy that quoted the entry count as a land
count — went with the magazine renderer on 2026-09-13, so no gate reads the PROSE for this
any more.

**The trap this exists to catch.** Sazacap's Brew is tagged `buff:pump` because its text
contains "+2/+0", and Vol. 001 shipped advice to test it in the Witch's Mark slot. Both are wrong: the Brew's first target is a *player*, so
Zada — which copies instants targeting **only** Zada — never copies it, while Witch's Mark
targets a creature and is copyable. Reading the card rather than its role tag inverted the
recommendation, and the published prose was corrected to match. That is the whole value of
the pass.

## Agent invocation cache

Subagent spawns are the only real cost here (the renderer is free and deterministic —
**no pilot command calls a model**; `serve.py`'s `ask` bridge (and, until its retirement on 2026-12-09, `mm ask`) is the
two opt-in exceptions, and neither is a pilot command). A full manual regeneration is ~330k
tokens across four serially-dependent agents, so every skill that spawns one checks
first:

```
check → (miss) spawn → write → validate → record
```

`manamap pilot cache-status <slug>` reports per routine — `HIT`/`EDITED` exit 0 (don't
spawn), `MISS` exits 1 (spawn), a missing required input exits 2 (stop). Records live
in `data/decks/<slug>/.agent-cache.json` (**tracked**, so a `git pull` transfers
someone else's regeneration as a cache hit, and `git log` answers "which inputs
produced this prose?"). `record()` refuses artifacts that are missing, lack their
routine's keys, or have no checker block — a failed run can't poison the cache.

Routines (12 static): `candidate-pool`, `deck-build`, `deck-diagnosis`, `deck-recon`,
`deck-engine`, `deck-map-names`, `debrief` (N/A until something is logged),
`captains-log` (N/A until something is logged), `poh-procedures` (the handbook's authored
sections 3, 4 and 7), `strategic-frame`, `pilot-notes` (five keys of `manual_prose.json`),
`tutor-guide`
(the tutor guide — `N/A` for a deck with no library-search tutors, via the applicability
gate in agent_cache), plus `prescription:<id>` (one question to the doctor; `prompt:self` digests only the authored question) and `stack:<NNN>` and `decision:<NNN>` discovered
from disk. Declared in `config.AGENT_ROUTINES`.

The two build routines take **no `cards:semantic`** — it digests a `cards.json`
that by definition doesn't exist before a build, so the authored `brief.json` is
their root input instead. Conversely a hand-built deck has no `brief.json`, so
those routines report **`N/A`** in the all-routines scan rather than aborting it;
an explicit `--routine` still exits 2, because there you asked about that routine
specifically and a missing input means fix it, don't spawn.

`validate-build` checks the role budget **per role**, not just in total — a budget that
sums correctly while every line is wrong is not a budget — and cross-checks the plan's
self-reported bracket floor against `bracket_report.json`, the `lands` array against
`land_counts`, and the mana base's `spell_slots` stamp against the current slot count so
diagnostics computed for a deck you no longer run are rejected.

Four semantics worth knowing: agent prompts are inputs (editing
`.claude/agents/*.md` invalidates that agent's routines by design); `issue-plan`
hashes prose *structure* not wording, so a typo fix is free but a new section
re-plans; `strategy:doc` hashes `strategy.md` bytes so `build-strategy-db` never
invalidates anything; and `stack:<NNN>` hashes only its own scenario slice so the
resolver/checker loop can't self-invalidate. Full sizing and rationale:
`docs/agent-cost.md`.

`build-manual` is deliberately **uncached** — already $0 and deterministic.

## Agent handoff

Deck agents write their JSON to `data/decks/<slug>/.agent-out/<agent>.json` (gitignored)
and return only that path plus a short summary. The orchestrator reads, validates, and
merges into the tracked artifact. `candidate_pool.json` reaches 133 KB — returning it
inline costs ~35k tokens of orchestrator context for nothing, and the agent's tools are
unchanged either way.
## Tests

`tests/test_pilot_*.py` — the largest group in the suite. **The inventory lives
in `docs/testing.md`** (what each file covers) and so do the counts, which that file
declares itself the only home for.

This section used to restate both, and ignoring that rule is exactly how it drifted: it
claimed 42 cases for `test_pilot_build_manual` (91), 29 for `test_pilot_validate_issue`
(51) and 57 for `test_pilot_agent_cache` (83), while omitting twenty-odd files entirely.
A number restated in two places is a number that will disagree with itself.

Data-gated tests use the skip markers in `tests/conftest.py`; `docs/testing.md` lists
all eight with the command that satisfies each.

## LEGACY — the magazine renderer (DELETED 2026-09-13; replaced by the handbook on 2026-09-02)

Until 2026-08-19 each deck was published as an **issue** of a magazine, *Pilot's Manual*.

**None of the code described below exists.** `build_manual.py`, `issue_spec.py`,
`design.py`, `validate_issue.py` and eight more modules, with the subcommands
`build-manual`, `build-page`, `validate-issue`, `issue-length`, `short-list-art`,
`artist-credits` and `validate-considering`, were deleted on 2026-09-13 (`443cf6b7`) —
eleven modules, nine pages, nine test files, 14,064 lines — eleven days after the Pilot's
Operating Handbook took over `manuals/p/<slug>.html` (itself retired 2026-11-22). Its constitution
`STYLEv3.md` went on 2026-08-25 and lives in git (`git show 23e8cec:STYLEv3.md`); the
agents that fed it (`magazine-editor`, `pilot-panel`, `manual-writer`, `pilot-coach`,
`short-list-analyst`) are retired; the artifacts it read (`issue_plan.json`, the panel
keys and `card_roles` / `mana_base` / `upgrades` in `manual_prose.json`,
`considering.json` + its art sidecar) are frozen where they sit in already-published
decks and no agent regenerates them.

Everything below is kept because it is an accurate account of that code and of the lessons
it cost to learn — the length measurements, the theatre, the voice lint — not because any
of it is the product. **Read it in the past tense.** The operational record is
`docs/gotchas-magazine-legacy.md`.

### The magazine layer (STYLEv3)

Each deck is a complete **issue** of *Pilot's Manual* — a fixed set of sections in a
fixed order (see `issue_spec.DEPARTMENTS`; never transcribe the list or its count into
a prompt), grouped into five acts that ramp from what to do, through tactics and the
long game, into the numbers and the proof. Readers learn the publication once and
navigate it forever. Every section is signed by one of three columnists — `"Ledger"
Lin Marginal` (◆), `Counselor Vera Dictum` (✓), `Coach Sunny Brightside` (★) — and
STYLEv3 L10 holds that every issue is the reader's first: no version numbers, no
changelog voice, enforced by `validate_issue.validate_self_containment()`. The design
authority was `STYLEv3.md` (editorial laws, the Commander Mandate, section specs, voice,
component library), with `STYLE-v1-visual-research.md` and `-v2-editorial-method.md` as
its sources. All three were deleted on 2026-08-25 — `git show 23e8cec:STYLEv3.md` and
`git show 23e8cec:docs/history/<file>`. The `STYLEv3 §N` citations left in the renderer's
own comments still say which clause each piece implements; they simply resolve through git
now, which is the right place for the constitution of something nobody is allowed to
extend.

- **the magazine's section registry (deleted)** — the canonical department system: ids, order,
  promises, evidence tiers, rhythm tags, component library. Changing it changes every
  issue; treat it like `config.py`.
- **`issue.json`** (tracked, **authored by a human**) — volume, issue_date, cover_price,
  deck_name, commander, cover_tagline, next_issue. Never generated: a generated date
  would break byte-identical rebuilds.
  - Optional **`status`** — one of `issue_spec.ISSUE_STATUSES` (`broken-down`,
    `superseded`, `retired`). An issue is a **published record**: when the deck it
    describes stops existing, it is MARKED, never edited or deleted. §5.1's rule
    against editing a passing artifact post-hoc applies to a whole magazine as much
    as to a stack, and every figure in a retired issue was true when it shipped.
    Set, it renders a banner above the cover and mutes-but-keeps the newsstand card;
    absent (the default) it renders **nothing**, so live issues stay byte-identical.
    An unknown value renders nothing and is reported by `validate-issue` — a typo
    must not be able to take a magazine offline, nor silently read as live.
    First use: `hapatra` (Vol. 002), broken down for parts so its aristocrats shell
    could be sleeved into `yawgmoth-swarm`; the two lists share **27** nonbasics.
- **`pending.json`** (tracked, **hand-authored**, optional) — the queue of changes
  DECIDED but not yet applied. The repo had two homes for a swap and neither could
  hold an intention: applied swaps are derived from git, and `considering.json` is
  fixed at exactly ten entries, forbids a pick already in the deck, and is
  regenerated wholesale on any decklist edit. A three-land swap decided in
  conversation fell through that gap and was lost, which is why this exists.
  - Entries carry `id` / `decided` / `why` plus **list-valued `in` and `out`**, so a
    three-for-three swap is one decision rather than three picks that each look
    wrong alone. `settled_by` names the routine that closes it, reusing
    `open_questions`' routing vocabulary.
  - **Closure is DERIVED, never declared** — there is no `applied: true` field,
    because a hand-set flag is exactly how `HISTORY.md` became append-only and
    append-forgotten. `state_of()` reads the deck: **the cuts decide it, not the
    additions**, since a card the deck already runs cannot prove it just arrived.
    An APPLIED entry is deleted rather than ticked; git owns it from then on.
  - **PARTIAL is a signal, not an error.** A cut no longer in the deck means either
    "applied" or "left for another reason" and nothing separates them, so the
    validator declines to guess. There is deliberately no stranded-cut check.
  - **Not a cache input.** Declaring it would MISS agent routines for a decision
    nobody has acted on; intent must not invalidate content.
  - Report-only, and never read by the renderer — a queue of unmade changes is the
    "previous build" framing STYLEv3 L10 bans from print.
- **`issue_plan.json`** (tracked, human-editable) — the packaging layer from the
  `magazine-editor` agent: the issue's angle, cover lines, per-department
  kicker/headline/dek, captions, PILOT TIPs, callouts, pull quotes, roster grouping,
  threat boxes, sample hands. `manual_prose.json` remains the body-copy layer; the
  renderer merges them.
- **`validate-issue`** — the mechanical gate: identity block complete (including a
  `decklist_sha256` that must match `cards.json`), every section present in canonical
  order, copy completeness, components from the fixed library, **tier costume never
  overridden**, every PILOT TIP / caption / roster card name real, no two dense
  sections adjacent unless a breather is declared (`BREATHER_AFTER`), no changelog
  voice (L10), and no reader-facing copy quoting `lands.entries` as a land count.
- **`magazine-editor` agent and `design-issue` skill** — RETIRED 2026-08-19; the nine
  `issue_plan.json` files are frozen inputs the renderer still reads.

The Kill renders feature spreads with dossier pointers; **Judge's Desk** carries the
complete resolutions with every citation verbatim (the renderer may not summarize proof)
as a **case index** — one scannable row per case, expanding to the unchanged record. The
proof is printed in exactly ONE place: the theatre prints a citation COUNT and points at
the case, because shipping it with the quotes inline put the identical 120 citations into
both departments.

**`the-kill.features` decides which lines get a theatre.** An ordered list of stack ids;
everything else prints under *Also on the record*, keeping its whole authored intro and
its result and losing only the staging. Omit the key and every presentable stack features,
which is right up to about seven and wrong past it — yawgmoth-swarm has eleven and its
Kill reached **44,119 words, 42% of the issue**, since its loops run 11–14 steps and each
was staged. Featuring four took it to 19,104 words and 20.4% of scroll, the same share The
Kill takes on a seven-stack issue.

Two measurements set that design. A rendered stack is ~4,000 words and its authored intro
is **77–144**, so the intro costs nothing and an index that dropped it would keep the
department's title while cutting the thing it names. And **word count is a bad proxy for
scroll here**: −25,015 words bought only −8.1 screens, because the theatre stacks its
plates in Z and is word-heavy, pixel-light.

`validate-issue` fails a `features` entry naming a non-presentable stack, a repeat, and a
list naming every presentable stack (that is what omitting the key does, and it rots the
first time a stack is added). The renderer instead **skips** an unknown id, because a crash
there turns a copy mistake into a missing magazine. An indexed row carries the `line-<id>`
anchor Judge's Desk links back to, or every case's *↩ Back to this line in The Kill*
becomes a dead jump.

#### Length is measured (`issue-length`, `PROSE_BUDGET`)

`manamap pilot issue-length <slug> [--rendered]` reports words and visible words per
section — visible excludes anything inside a collapsed `<details>`. The gap is the
point: Judge's Desk was 21% of Vol. 009's words and 2.4% of its scroll, so a single
number sends you to cut the wrong department half the time.

`issue_spec.PROSE_BUDGET` caps each prose key at a length at least one deck already
achieves. `validate-issue` reports breaches; **`--strict` fails on them**, so the gate
is real for new work without turning eight pre-budget artifacts red. The two
deliberate exceptions — `threat_assessment` and `matchups` at 2,500 where the fleet's
shortest are 3,821 and 4,129 — take their number from
`validate_engine.MAX_WHAT_IT_DOES` instead, and are the debt the Act III merge left when
it combined three departments' headers without touching their prose. That merge is now
complete on all nine decks and the three ids are deleted, so the debt is the prose and
nothing else.

**The Kill's stack theatre** (`design.stack_theatre`) renders a resolution as a
receding stack of plates on a vanishing-point grid — one plate per step, hover to
lift, a tab to bring one forward with its action, effect and citations. It is
**CSS-only**: an issue is a standalone printable file with no scripts, so the
mechanism is radio inputs and `:checked ~` selectors, the depth is
`transform-style: preserve-3d`, and step 1 is `checked` in the markup so CSS-off,
print and screen-reader readers open on a valid view rather than a blank stage.
Per-index rules are generated into the stylesheet (`_theatre_rules`, bounded by
`THEATRE_MAX_STEPS`), because per-instance CSS would put a `<style>` block inside
every case. It does not replace Judge's Desk and must not: the theatre is a way
*through* the proof, and §5.1 forbids the renderer summarising proof. The Command Zone department is mandatory and format-specific — the
tax ladder, color identity, the 21-damage clock — and is what makes this a Commander
magazine rather than a Magic one.

### The legacy render pipeline

The `write-manual` skill still drives it — goldfish → `deck-analyst` evidence pull → **strategic frame** (`strategy-researcher` MODE consult → `strategic_frame.json`; its `candidate_missing_lines` feed the resolve-stack queue, its `gaps` feed the next research pass) → `pilot-notes` (the five prose keys + decisions + the tutor guide, receives the frame and `engine.json`; since 2026-08-19 one agent in one voice replaces the coach + writer pair) (zero-guessing: combo lines only from verified stacks, claims trace to graphs/oracle text; receives the frame) → `manual_prose.json` (tracked, human-editable) → `manamap pilot build-manual <slug>` + `build-index` (deterministic, byte-identical rebuilds, `[TODO]` placeholders for missing prose, only checker-passed stacks render).

### The front of the book (`editors_letter`, `pilots_log`, tiers — and ★)

Two departments bracket Act I — the Editor's Letter opens it and the Pilot's Log closes
it, behind The 99. Both arrived through `issue_spec.OPTIONAL_DEPARTMENTS`, piloted on
radagast and then rolled to the fleet; **all nine now carry them and that set is empty
again**, which is the state it should be found in. See CLAUDE.md for why the concept
exists and why an id should not stay in it.

**The Editor's Letter** is signed by Editor-in-Chief Margot Stet, the masthead's
only unbadged name. Each columnist owns exactly one evidence tier, so a fourth
badge would make four tiers out of three and a shared one would put two names on
one. She therefore may not make a claim that needs a badge — `validate-issue`
fails a bare percentage in her copy — and names the columnist who established a
figure instead, which is how a real editor's letter reads anyway.

**The Pilot's Log** was a three-way conversation written by `pilot-panel` (retired 2026-08-19; the nine keys are frozen). Its
`pilots_log` key is a LIST of turns, not prose: a turn carries the voice that
speaks it, so the renderer can label and colour it and a reader can follow who is
answering whom. Handed a string it renders TODO — an unlabelled panel is prose
with quotation marks.

**Its tier is `("coach",)` and not all three.** A department's tier is what it
GRANTS, not what its speakers mention: Vera cites a ruling and Ledger a rate, but
both earned those badges in The Kill and By the Numbers. Give the panel all three
and a conversation becomes a place where a new verified claim can arrive wearing
three voices at once.

**The panel opens on a HOT TAKE and runs behind The 99.** Turn 0 carries
`"kind": "hot-take"` and Sunny's voice; a later turn carries
`"responds_to": "hot-take"`. `validate-issue` checks those three things and no
semantic ones — whether a take is genuinely counter-intuitive, correct and
insightful is the charter's problem and an editor's, not a regex's. The department
moved to the end of Act I because the panel is the densest thing in the issue and
every move it makes refers to material the reader must already have met.

**The rule that outranks the rest: a line `engine.json` draws DASHED is a line the
panel may not assert — and that includes the hot take.** A `lines[]` entry with a `verified_by` rests on a
checker-passed stack and Vera may state it flatly; a null is the analyst's reading
and the panel may discuss it, argue about it, or say nobody has checked. That is
the evidence contract reaching past the picture into the copy.

**The per-byline voice lint** covers the panel (each turn carries its voice) and
every other prose key, whose voice is derived from its department's byline via
`issue_spec.voices_for`. A shared department flags only what both voices are
barred from. The bans were cut twice by measuring against the fleet — see
CLAUDE.md — and what remains is six evaluative adjectives with no hedging reading
plus Sunny's consulting vocabulary.

### The Short List (`considering.json`) — RETIRED 2026-08-19, frozen on the nine decks

**Exactly ten cards**, ranked, that the pilot should be thinking about — one artifact and
one routine (`the-ten`, retired with the `short-list-analyst` agent; its rule — ten ranked
adds, ownership not a criterion — now lives in `/prescribe`'s `add_candidates`) for every deck, replacing the retired `sideboard_analysis.json` /
`upgrade_watch.json` pair — and, once the sideboard itself was retired, the last artifact
standing on the question "what else could this deck play".

**Ownership is not a criterion.** Picks are scouted from the whole card pool and the list
carries no `source`. Ranking owned cards first turns an inventory question into a
selection rule: a card is on the list because it is worth knowing about, or it is not on
the list. **Analysis-only** — `cards.json` is never
rewritten by this routine.

its validator (deleted) enforces the count and every claim: no pick may already be in
the deck, no duplicate picks or duplicate `natural_cut`s, a cut
that is a real maindeck card and never the commander, combo-line status vocabulary
(`needs a stack scenario` unless a checker-passed artifact is named), obsolescence claims
re-checked against `obsolescence_index.json`, synergy partners re-checked against the
pick's own graph shortlist **and** the deck, and every claimed bracket delta recomputed
through `bracket.assess()`. `deck-facts` and `deck-audit` are its deterministic pre-agent
briefs.

Rendered as **The Short List**, straight from the artifact with no prose key — a new key
would change `prose:shape` and invalidate both prose routines for no gain. The writer's
`upgrades` key is the section's opening copy and is cached separately. Tiers are marked
inline: computed evidence ◆, every ranking and verdict ★.
