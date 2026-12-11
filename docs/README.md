# The documentation, sorted

About 15,760 lines, of which 2,090 sit in `docs/history/` — nine files: design records, a
brief and a decklist, kept because live things cite them. It used to be roughly two thirds
history; the magazine era was deleted on 2026-08-25 and lives in git. This page says which
doc is which, so you do not read a design record as a description of the code. **Start with
the vision; everything else is written against it.** The line counts in the tables below are
approximate (nothing asserts them since 2026-12-10).

## Start here

| | | |
|---|---:|---|
| **[roadmap-2026-12.md](roadmap-2026-12.md)** | 294 | **The December sprint (2026-12-09 → 12-31)** — the Next-Quarter Backlog (kept whole in `history/backlog-2026-12-01.md`) phased by dependency: what exists per epic and the real gap, the decisions with their defaults, five phases to a Dec 31 demo, the cut line, and what waits for the backlog's later horizons. `PLAN.md` points here until the sprint closes. |
| [rules-of-thumb.md](rules-of-thumb.md) | 63 | **What the card judge cites (2026-12-09)** — the pilot's own dated rules (`rot:<name>`), each one a verdict can rest on; `validate-judgment` refuses any other id. Added only when he states a new one. |
| [demo-2026-12-31.md](demo-2026-12-31.md) | 89 | **The Dec 31 demo script** — Jarvis, three branches through the loop, the map, the diagnostics board, the public site; each step marked ready or not, and what waits on the pilot. Run it on Dec 23 (the dry run) and Dec 30. |
| [writeups-2026-01.md](writeups-2026-01.md) | 81 | **Outlines for the Jan 1 write-ups** — the card embedding, outclassed-by checked by the rules, adversarial stack resolution: the claim, the arc in numbers, the honest limits, and the docs each draws on. |
| [outclassed-rubric.md](outclassed-rubric.md) | 92 | **What the outclassed-checker applies (2026-12-09, Epic 5)** — the four kinds (same for less, similar for less, more for the cost, more for the same cost), what fails a pair, the impact sizes. The embedding nominates; this page decides what a pass means. |
| **[audit-2026-12-09.md](audit-2026-12-09.md)** | 356 | **The Jarvis audit (roadmap Story 3.1)** — how Sean enters Jarvis today, the 30 charters with their context and response targets, `sla-report`'s figures, 17 failure cases each with a routing-test fixture, Sven's overlap, and ten ranked gaps Phase 2's routing spec must close. A dated audit: the tree as it stood that day. |
| **[hosting.md](hosting.md)** | 123 | **The public site (2026-12-09)** — the card viewer and its five data files, built for seanmacrae.com/manamap/ by `make site`; what the audit refuses; where the domain stands; what the deploy step still has to settle. Static, LLM-free, nothing kept in the visitor's browser. |
| **[prd.md](prd.md)** | 651 | **The product requirements (Sept 2026)** — the three environments, the five epics, the metrics catalog, and the four blocking decisions resolved in its **Intake notes**. Says what is being BUILT; `vision.md` says what the bench IS. Where they disagree on the present tense, `vision.md` wins; on the future tense, this does. |
| **[deck-context.md](deck-context.md)** | 124 | **The Deck Context (PRD v2, 2026-10-07)** — `CONTEXT.md` per deck: the prose the Context Keeper writes, the generated blocks code renders, the gate that will not let a cut card hide, the commands, the Keeper's three modes and the response-time targets. What `/jarvis` reads first. |
| **[study.md](study.md)** | 103 | **The Study (2026-11-21)** — the artifact a decision rests on: one question, the facts from every source with tier and stamp, each agent's answer kept, the call and who decided, the pilot's words; the verbs, the gate (`validate-study`: the goldfish is never the sole decider), who reads it, and how `/jarvis` runs one card at a time through it. |
| **[jarvis-background.md](jarvis-background.md)** | 186 | **Jarvis in the background (a DESIGN, approved 2026-12-11, built from January 2027)** — four research threads on a rented Linux box, one runner and an append-only run log, Sean's hand-written allowance, results back on a branch, and the board's new panels. Nothing in it exists yet. |
| **[queue.md](queue.md)** | 81 | **The hypothesis queue (PRD v2 Phase 2)** — `data/queue.jsonl`: the incubation pod proposes, the challenger argues once, survivors are tested with the lightest method and handed to Sean; states derived from the lines, never stored. |
| **[vision.md](vision.md)** | 190 | Who this is for (a deck scientist and pilot), what the bench does end to end, the evidence contract, what is live / legacy / next, and the vocabulary. If a doc disagrees with this page, this page wins. |
| **[pilot.md](pilot.md)** |     3007 | The bench reference: the evidence and citation contracts, every `manamap pilot` command, the per-deck artifacts, then each piece — status, `deck-info`, versions (incl. **the paper lock's three states and what a version bump means**), the captain's log and debrief, prescriptions, simulation, goldfish, scenarios and game state v2, the resolve loop, the rules and strategy DBs, facts, audit, diagnosis, engine (and the computed engine graph, 2026-11-22), constellation — and a LEGACY block on the magazine renderer last. |
| **[simulation.md](simulation.md)** | 1573 | **Both engines.** Forge: the spike and its three criteria, the verdict, S1–S5 (harness, parser, the pod, the v2 bridge, the doctor reading the table), the tiers under seeding, the first runs and what they say, and the chain run once for real. And the goldfish **channel by channel** (2026-09-26) — which flag switches on what, what a copied spell does per effect, storm/magecraft/per-cast damage, why creatures tap and lands do not, and the named gaps. Read the channel table before trusting any goldfish figure. |
| **[pipeline.md](pipeline.md)** | 52 | The 15 card-pipeline steps: command, inputs, outputs, runtime, when to re-run what. |
| **[data-artifacts.md](data-artifacts.md)** | 137 | Every file in `data/`: producer, size, tracked or not, who reads it — including the per-deck bench artifacts, the pod, and what is frozen legacy. Read before touching anything under `data/`. |
| **[known-issues.md](known-issues.md)** | 1892 | **THE INVENTORY OF WHAT NO TEST FAILS ON.** `make full` is GREEN, so the page is no longer a red board: it is the list of things that are wrong and that nothing will tell you about. Undecidable staleness on 26 artifacts, 60 undispatched open questions, and **five of six sleeved decks with no Forge run describing the list in their sleeves**. Four archived decks fail their own `diagnosis.json` validator. §12 lists what is already FIXED so it is not re-investigated, and a closing part tracks DEBT and OPPORTUNITIES. Audited 2026-09-21 — read the section headers, not this summary. |
| **[testing.md](testing.md)** | 408 | The three tiers — unit (`make test`, ~1 min, proven by an empty-data-dir run), regression, integration — the measured report (`make test-report`), the markers and skip conditions, the `unchanged` cache and its helpers, and the rules for writing a test. **The only place that states test counts and runtimes.** Rewritten 2026-10-05; the dated record is `history/testing-log.md`. |

## The gotchas — every measurement this project has paid for

Extracted from `CLAUDE.md` verbatim in two compactions. On 2026-08-27 it went
**239 KB to 25 KB** because it loads into every session, and 218 of its bullets
were the full record of a defect rather than the rule a session needs before it
touches code; by 2026-10-05 it had grown back to 74 KB and went to 23 KB, its
digest and command commentary appended whole to the end of `gotchas-bench.md`.
Nothing was reworded and no number was lost, but no test asserts that — it was
done by moving blocks, not by rewriting them. `CLAUDE.md` keeps one line per rule;
these hold the evidence.

| | | |
|---|---:|---|
| [gotchas-viz.md](gotchas-viz.md) | 170 | The canvas renderer, the force graph, the three modes, the library and its piles, the shell, the atlas drift. Read before touching `viz/`. |
| [gotchas-bench.md](gotchas-bench.md) | 3951 | Agents and the invocation cache, Forge and the goldfish model, branches, the diagnostic layer, `deck-audit`, versions, the captain's log. Read before touching `src/manamap/pilot/` or `src/manamap/sim/`. |
| [gotchas-analysis.md](gotchas-analysis.md) | 26 | Synergy, the obsolescence index and its audit, card roles, region clustering. Read before touching `src/manamap/analysis/`. |
| [gotchas-evidence.md](gotchas-evidence.md) | 50 | Stacks, citations, `engine.json`, the deck map, and every validator's reasoning — **including the checks prototyped and REJECTED for firing on correct data**. Read before adding a validator or a claim. |
| [gotchas-magazine-legacy.md](gotchas-magazine-legacy.md) | 30 | The frozen renderer. Its code is not extended; the layout and prose lessons outlive it. |

## Reference, by subsystem

| | | |
|---|---:|---|
| [architecture.md](architecture.md) | 790 | The two embedding models, how a card is decomposed, tag and role taxonomies, synergy rules, power-creep criteria, region clustering. |
| [viz.md](viz.md) | 2624 | The frontend: the six PAGES (workbench, atlas, dossier, branch, Curate, spaces), the three modes, the `window.MM` contract, the canvas renderer, seeding a walk from named cards, and what an open verified line prints. Read before any `viz/` change. |
| [agent-cost.md](agent-cost.md) | 309 | Where LLM spend lives, per-routine token sizing (current first, legacy measurements after), and how the invocation cache decides what to re-run. |
| [integrations.md](integrations.md) | 177 | **The one HTTP client** (`manamap.net`, 2026-10-09): the retry loop every outside call shares, the JSON cache under `data/cache/<service>/`, `MANAMAP_NET_OFFLINE=1` (the unit tier sets it), tokens via the environment and the Keychain recipe, and the rule that nothing on the network is a gate. |
| [studio.md](studio.md) | 102 | **The custom-card studio** (`manamap studio`, 2026-11-29): a SANDBOX for a private custom card set in the gitignored `private/<set>/`. Its cards never enter the corpus, the embeddings, training or any page; the studio reads the corpus one way (to verify a reskin and to place a card in CardBERT space). Commands, **the nine-stage card pipeline** (photos to the designer's sign-off: style card, art at 626:457, the house frame, a masked frame polish with protected pixels pasted back, QA and the print file) and its guarantees, the set folder, the one CSV writer, the card template, and the print export and card back (`studio export`, `studio back`). |
| [agent-inventory.md](agent-inventory.md) | 153 | **The harness as it stands** — every agent and skill with its path, what it owns, which skill spawns it and how a five-specialist consolidation would re-home it, plus the front-end surfaces that depend on each. PRD §8 D-1 asks for this as a CHECKED-IN artifact rather than a report. Read before touching a charter. |
| [engine-model.md](research/engine-model.md) | 535 | **RESEARCH MEMO (2026-11-22), for the pilot's review before code:** the engine as a computed graph of typed events between cards, derived from Forge's card scripts — what the bench's four engine models and the CardBERT map get wrong (measured), how decks are modelled elsewhere and what each lens cannot see (sourced), the event vocabulary, the fifteen derivation rules, the evidence tiers, two worked examples (sharknado, edgar) and the validation plan. |
| [agent-audit-2026-08-19.md](history/agent-audit-2026-08-19.md) | 400 | The pivot's audit of the agents (18 then; 17 now): four fates, per-agent strengths and enrichment, the Sprint 0 order of work — all since executed. Read before touching a charter. |
| [manual-v5-spec.md](history/manual-v5-spec.md) | 139 | DRAFT: the compact deck page that replaces the magazine — what survives section by section, the section order, what the renderer and its gates lose, the phases. Waiting on the pilot's strikes. |

The LEGACY magazine renderer's constitution, `STYLEv3.md`, was **deleted 2026-08-25**
(`git show 23e8cec:STYLEv3.md`). It governed `build_manual.py`, `design.py`, `issue_spec.py`
and `validate_issue.py`, which rendered the nine frozen pages — **all of it deleted
2026-09-13** (`443cf6b7`), pages included. Nothing in it ever applied to the bench, and the
live renderer, the Pilot's Operating Handbook (`poh.py`), was never written against it.

## History — records, not description

Seven files. They document decisions and reasoning of their era, parts of them describe code
that was never written or has since been deleted, and they are **excluded from the docs
guards** for exactly that reason: a design record deliberately quotes the numbers of its
own time, and rewriting it would destroy the thing it is kept for.

| | | |
|---|---:|---|
| [history/deck-builder-v2.md](history/deck-builder-v2.md) | 461 | The deck builder's design: bracket engine, role taxonomy, the architect ⇄ critic loop, and where the implementation departed from the plan. **Load-bearing**: `deck-doctor`'s charter cites it for the hole recon exists to fill (no per-commander inclusion rates in any bulk data), and for why perishable meta claims stay out of `strategy.md`. |
| [history/frontend-v2.md](history/frontend-v2.md) | 330 | A proposed deck-building surface, superseded first by the dossier and then by the bench. Cited by the `refresh-corpus` skill. |
| [history/naya-treasure-shell.md](history/naya-treasure-shell.md) | 159 | A Naya treasure shell costed against the Ur-Dragon fork, 2026-08-26. Opens by correcting the fork memo. **Nothing in it was applied.** Archived 2026-09-12. |
| [history/ur-dragon-fork.md](history/ur-dragon-fork.md) | 156 | The proposal to fork Ur-Dragon into two decks, 2026-08-26. Not applied; the deck was instead patched and is now sleeved at v1.2.1. Archived 2026-09-12. |
| [history/ur-dragon-refactor.md](history/ur-dragon-refactor.md) | 306 | The twenty-swap two-engine rebuild, 2026-08-26. Not applied. Archived 2026-09-12. |
| [history/prd-2026-08.md](history/prd-2026-08.md) | 404 | The superseded PRD, kept verbatim: the `PRD-v1 §N` citations in source resolve here. Archived 2026-10-05. |
| [history/audit-2026-09-12.md](history/audit-2026-09-12.md) | 482 | The read-only audit at `bccca716` that became the paydown plan: the fleet, the red board, 42 issues in nine themes, the debt by area. A finished audit; the live list is `known-issues.md`. Archived 2026-10-05. |
| [history/paydown-plan.md](history/paydown-plan.md) | 1442 | The six-phase paydown and its tracker, FINISHED (44 of 45 done, 1 dropped): what it deleted, and the ground rules it ran under. Archived 2026-10-05. |
| [history/plan-to-2026-11-23.md](history/plan-to-2026-11-23.md) | 267 | PLAN.md as it stood until the 2026-11-23 rewrite: the October fleet ratings, Sharknado's finisher-v1 and voltron-v1 Forge A/Bs, the PRD v2 context reviews and deletions, the 2026-10-19 pilot's calls. |
| [history/plan-to-2026-10-05.md](history/plan-to-2026-10-05.md) | 1212 | PLAN.md as it stood until the 2026-10-05 rewrite: every dated state block, the 2026-09-16 PUNCHLIST (the pilot's own to-dos), the build-out record and the decisions with their reasons. |
| [history/testing-log.md](history/testing-log.md) | 934 | The test suite's dated record to 2026-10-05: every runtime measured along the way, each testing lesson in full (flakes, mutation, the cache key), and the 2026-09-21 adversarial audit's 29 findings. `testing.md` is the live page. |
| history/ur-dragon-treasure.decklist.txt · history/ur-dragon-treasure-brief.json | — | The list and brief the two Ur-Dragon memos cost out. Archived 2026-09-12. |

**Deleted 2026-08-25** — the magazine era, ~428 KB: `STYLEv3.md` (the constitution),
`STYLE-v1-visual-research.md`, `STYLE-v2-editorial-method.md`, both
`magazine-feedback-*.md`, `PLAN-2026-08-magazine-era.md` and an older `PLAN.md`. The
magazine is not the product and has not been since the pivot; keeping its constitution and
its editorial theory in the tree made a frozen renderer look like a live subsystem to
anyone reading the docs.

Nothing is lost — git holds all of it. `git show 23e8cec:STYLEv3.md` reads the
constitution, and `git show 23e8cec:docs/history/<file>` any of the rest. **The code that
carried `STYLEv3 §N` citations was itself deleted on 2026-09-13** with the rest of the
magazine renderer; the citations went with it, and both halves now read out of git.

## The files at the root that are not obviously docs

**[../CLAUDE.md](../CLAUDE.md)** is an instruction file for Claude Code, and also the
densest engineering knowledge here: paragraph-length post-mortems of real defects, each
with the measurement that settled it. If you want to know *why* something is the way it
is, look here first.

**[../PLAN.md](../PLAN.md)** is the resume-here doc: current state, open work, decisions
that bind, invariants that must not erode. It is candid about what is broken — that is
deliberate, and it is the fastest way to find something worth doing.
