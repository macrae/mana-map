# Roadmap — the December sprint, Dec 9 → Dec 31, 2026

*The phased plan for the Next-Quarter Backlog (Sean's, captured 2026-12-01, kept whole at
[`history/backlog-2026-12-01.md`](history/backlog-2026-12-01.md)). The backlog says what
the user needs; this page says in what order it gets built and what "done by Dec 31" means
for each epic. Writing starts Jan 1, 2027. `PLAN.md` points here until the sprint closes.*

**The deadline holds for everything (Sean, 2026-12-09).** That is 22 calendar days with
Christmas inside them. An audit of the repo found that most epics already have a
foundation, so the work is mostly wiring, gating and surfacing. Each epic ships as a
**working first slice**. The items the backlog itself puts in later horizons stay out.

## What exists, and the real gap

| Epic | Already there | Real gap |
|---|---|---|
| 1 Search | `card_search.py` (oracle regex, roles, EDHREC sort), `similar_cards.py` (function space), `edhrec_rank` in cards.csv, per-commander inclusion from `ingest/edhrec.py` | no query log; card-scout is one pass with no judge and no quota; corpus last refreshed 2026-08-12 |
| 2 Testing | net-change's rows and definitions, branch objective and its grading, coverage printed before a run, `sim/stats.py` (games for a difference, MDE), net-change's games-to-resolve, the "no opponent" caveat | no per-deck KPI list (the objective is per branch); coverage never blocks and is never kept; no step that sizes a change before it is run |
| 3 Jarvis | the jarvis SKILL.md (an eight-intent table in prose), 30 charters, `sla_s` and `sla-report` | routing exists only as prose; no routing tests; no entry that stays in Jarvis; Sven (`mm ask`) is a second front door |
| 4 Branch loop | `deck_branch.py` (why, objective, commits, ledger), the study and `propose --study`, `mana_fit.py`, `bracket.py`, `check_in.py` | no branch kind; no mana-tune gate; no bracket or Game Changer check at open or stage; no readable changelog at merge; no loop and no stopping rule |
| 5 Outclassed | `power_creep.py` → `obsolescence_index.json` (20,827 pairs, regex-gated); the card panel's "Outclassed by" | no rules-level check; no queue; no validated-only store |
| 6 Publish | GitHub Pages at manamap.seanmacrae.com (CNAME; a push to main deploys); the research notes in `architecture.md` | no Cloudflare; **`combo_details.json` (41.8 MB) and `synergy_graph.json` (28.9 MB) are over Cloudflare Pages' 25 MiB-per-file cap**; about 200 MB is served |
| 7 Background | `/incubate`, `data/queue.jsonl` and `queue waiting`, `deck_recon`, the `.progress/` job tree | no scheduler, no feed, no notifications, no new-set detection |
| 8 Local Jarvis home | `serve.py` (a local /api; `claude -p` jobs), the job band | no chat page; no diagnostics board; the orchestration is not an object |
| 9 Map | d3 v7 and the canvas renderer already; the swirl in `render/canvas.js`; the nav in `shell.js` | keyword-only search; busy motion; Explore and Discover separate; a dated skin |
| 10 Deck docs | the deck page's five chapters; `engine.json` v2 (a computed graph and its reading); `deck_map.py` clusters; version diffs in `deck_versions.py`; log entries stamped by sha | no "new since last played"; the deck map's clusters still read as the engine |
| 11 Digital only | ownership removed 2026-11-22; `prices.py` (Mana Pool and Scryfall); `art` pins | leftovers in `workbench.js` (the pull/add chip), `deck_delete.py`'s pull-list text and `build_deck.py`; pins are not gated; no scanner import; one marketplace shown |

## How the work runs

- **One heavy job at a time.** A retrain, the corpus refresh, a fleet regen, a prepush and Forge never overlap, subagents included. The front-end and docs tracks run alongside; compute runs one job after another.
- **Every heavy job's cost is said first.** That covers the corpus refresh (an hour or more with both retrains) and any `config.py` edit (a full prepush).
- **Regen stays lazy.** It is deck-scoped while iterating. One fleet regen at the release, on Sean's word.
- **Each phase ends in a commit batch**, pushed on Sean's word.
- **The public site stays LLM-free.** Agents and chat are local only.

## The dependency spine

```
P0 decisions ─┬─ P1 Hosting (6.1, 6.2) ────────────────────────────────────────┐
              ├─ P1 Jarvis audit (3.1) ── P2 Routing as code (3.2, 3.4, 8.3) ──┤
              ├─ P1 Corpus refresh ── P1 Search (1.1, 1.4) ── P2 Hunter/judge (1.2, 1.3)
              ├─ P1 KPIs + coverage (2.6) ── P2 Lanes (2.1–2.3, 2.5) ──────────┤
              └─ P1 Digital only (11.1, 11.2, 11.4)                             │
                             P3 Branch loop (4.1–4.8, 4.10) ◄──────────────────┘  = THE DEMO
                             P4 Outclassed (5) · Background + feed (7, 6.5) · Map (9)
                                · Deck refresher (10) · Diagnostics board (8)
                             P5 Dec 30–31: demo + public cutover
```

**One routing table serves three stories.** Story 3.2 needs a spec, 3.4 needs tests and 8.3
needs a DAG object. They are one file (a routes module under src/manamap/jarvis/):
- the jarvis SKILL.md's intent table is generated from it;
- the routing tests run against it;
- the diagnostics board draws it.

## Progress

- **2026-12-09, Phase 1, day one.**
  - **A. Hosting:** `make site` / `deploy` / `site-check` are built (`hosting.md`). seanmacrae.com is off Bluehost: DNS is on Cloudflare, the personal site is a Worker, and the registrar transfer is in flight. Mana Map's own cutover is Phase 5.
  - **B. Jarvis audit:** done (`audit-2026-12-09.md`).
  - **C. Corpus refresh:** the heavy half is scripted for tonight (`tools/refresh_overnight.sh`).
  - **D. KPIs:** the `kpis` key is validated, and coverage history is read from the studies. The drafts per deck wait on Sean.
  - **E. Search:** popular/off-path tags, the exploration quota, `--seed` and `--log`.
  - **F. Digital only:** marketplaces side by side, unpinned cards named at merge (a warning until scanner import), dead ownership code removed.
  - **G. The map:** calm in use with an idle-only sway; each Atlas mode is one click away.
- **2026-12-09, Phase 2 started early: routing as code (3.2, 3.4).** `src/manamap/jarvis/routes.py` holds sixteen routes:
  - the skill's thirteen, word for word;
  - three the audit found missing: a cut question, a bracket question, and a go-ahead that states its cost first.

  Each route has a size tier, a plan, its agents and what it must never do. The skill's table is rendered from it, and `manamap pilot route "<his words>"` classifies a request in under a second. `tests/test_jarvis_routes.py` asks the audit's 16 failure cases as Sean asked them, and every one takes the route that avoids it. `tools/jarvis` (or `make jarvis`) starts a session that stays Jarvis until exit (3.3, case 17). It appends `.claude/jarvis-mode.md` to Claude Code's prompt; it does not use `--agent`, because the docs say a session agent replaces the default prompt. Sven was retired as a front door on Sean's word: `mm ask`, `/api/ask/stream`, the model loop and the `ask` extra are gone, and `sven.api`/`core`/`tools` stay behind the MCP tools. Hunter/judge shipped: `card-scout` is the hunter (an unranked pool, every query under `--log --hunt`, scored BROAD/NARROW by `manamap pilot hunt`), the new `card-judge` gives better/worse/situational against the incumbent citing `docs/rules-of-thumb.md` (the pilot's own dated rules), `validate-judgment` checks its form, and the Sarkhan miss is a corpus regression. Lanes shipped: `manamap pilot lane` sizes a change before any simulation (small -> judgment, no sim; a package -> the goldfish as one unit, unless blind or unreadable at the ceiling lift; an overhaul -> forge-deferred), the study keeps it as a `lane` fact, `validate-study` refuses a decided call on a change without one (from 2026-12-10; all 181 existing studies still pass), and `study template` lays out the synthesis (KPIs first and directional, blind value in words, the pod check, the package). Phase 2 is done; next is Phase 3, the branch loop.

**Phase 3 (2026-12-09):** branches carry a `--kind` and an `--intent` (or `--from-log`), a prompt-only branch opens an investigation study; the build card prints at `new` and every `stage` and refuses a Game Changer past the allowance; `deck-branch mana-tune` on the final list gates `propose`; every merge renders `CHANGELOG.md` (backfilled for seven decks; the legacy `HISTORY.md` is untouched); `deck-branch round` records each re-measure against the KPIs with the stopping rule; `/branch-loop` carries the round. Left: the Dec 23 dry run on three branches (Sean picks the decks).

**Phase 4 (2026-12-09, run early):**
- **Outclassed (5):** the rubric (four kinds; pips small, a number up by half medium), the
  queue, two nominators (index and text twins) behind a free screen, records kept pass and
  fail, the card panel showing checked records first. 60 checked, 8 passed; draining waits on
  Sean's word per run.
- **Background (7):** `manamap pilot nightly` (new sets, unread games, expired queue items,
  outclassed pairs at the front, planned studies), `findings`, the launchd plist (not
  installed: Sean's call). Drains and `/incubate` stay on Sean's word.
- **Deck documents (10):** the refresher on every deck page; the engine reading's `path` and
  `keep` (validated, charters re-briefed, rendered first); the constellation relabelled a view
  with a link to the map.
- **The map (9):** the arrival landing, search by property, `near:` and `about:`, the smoother
  wheel and fling (and pinch, which never worked), the star-chart terminal look, graph stats.
- **The board (8):** `viz/jarvis.html`, local only: jobs, findings, the routes graph, agent SLAs.
- **Left:** 6.5's findings push (needs Cloudflare), the Dec 23 dry run, the KPI drafts. The
  demo script is `demo-2026-12-31.md`; the write-up outlines are `writeups-2026-01.md`.

## Phase 0 — lock the decisions (Dec 9–10)

The decisions that block code. Each has a default, so nothing waits on it; Sean overrides
any of them.

| Decision | Default |
|---|---|
| Where Epics 8–11 sit | 11 in P1 (small, mostly done) · 9's nav and motion fixes in P1, its landing and search in P4 · 10 in P4 · 8 in P4, a diagnostics board only |
| Local UI vs the command line (8 vs 3.3) | the command line first: a `jarvis` launcher is the way in; the local UI sits beside it later |
| 2D or 3D (9.2) | 2D |
| A D3 rewrite (6.4, 9.6) | none: the front end is already d3 and canvas, so polish it in place |
| The look (9.7) | properly retro: a token pass over `tokens.css` and a deeper black |
| The cluster engine (10.4) | `engine.json` v2 stays the engine; the deck-map clusters become "see the deck on the map" (10.5), labelled a view |
| Outclassed impact size (5.4) | the mana-value difference plus the rules check's grade (small / medium / large) |
| One orchestrator or several (7.7) | one Jarvis, with a research mode for background work; the rename waits |
| Pins at merge (11.4) | mandatory |

**Spikes, half a day or less each:**
- Cloudflare Pages limits against our served files, and whether R2 holds the two oversized ones.
- The Claude Code launch mechanism that runs Jarvis as the session's own agent. This gets verified, not assumed.

## Phase 1 — foundations (Dec 10–15)

**A. Hosting (6.1, 6.2).**
- **Sean:**
  - Make the Cloudflare account.
  - Point seanmacrae.com's nameservers at Cloudflare. The registration can stay at Bluehost.
  - Export the WordPress site to static files.
- **The build:**
  - A `make deploy` target builds a dist folder from `viz/` and the served `data/`, then publishes it with wrangler.
  - The two oversized files go to R2, or are split and fetched by URL. One constant sets the data base URL, so `../data/` keeps working locally.
  - The personal site becomes a second Pages project.
  - A GitHub Action deploys on a push to main, in place of Pages-from-repo.
- **The gate:** a crawl of the deployed site, where every page and every data fetch returns 200.

**B. The Jarvis audit (3.1).** A dated audit doc covering:
- the command, the 30 charters with the context each is given and its response target, and `sla-report`'s figures;
- the three recorded failures, plus more mined from the session record;
- Sven's overlap with Jarvis.

Every failure becomes a routing-test fixture in P2.

**C. The corpus refresh (heavy, an hour or more).** `/refresh-corpus`, announced first and run
alone. The corpus is four months stale, and search, the new-set watch and Heliod b3-v1 all
need it.

**D. KPIs and coverage (2.6).**
- **KPIs:** each sleeved deck's `goldfish_targets.json` gains `kpis`: three or four net-change rows, each with its why.
  - Drafted from the deck's objective history and the backlog's examples (Sharknado: draw, discard, damage from both, commander damage; Goblin Storm: copied spells, creatures by T6).
  - Sean approves them deck by deck.
- **Validation:** a validator holds every named row to net-change's registry, with an entry in `deck_status.py`'s validated list.
- **Coverage history:** coverage is kept per run in a per-deck history.
- **Blind rows:** a DARK or invisible card prints "BLIND — not 'no change'" in place of a null.

**E. Search by what cards do (1.1, 1.4).**
- **`card-search --log`:** writes each query, its filters and its count to a per-deck search log.
- **A slot-job mode:** turns one job into several oracle phrasings plus a `similar-cards` pull from a seed, then merges and de-duplicates the results.
- **card-scout's charter:** oracle text first, never name or type alone. The dinosaur failure becomes a test.

**F. Digital only (11.1, 11.2, 11.4).**
- **The leftovers go:** the pull/add chip and the pull-list wording.
- **More prices:** TCGplayer and Cardmarket shown beside Mana Pool (Scryfall's prices already carry both).
- **Pins gate the merge:** merge refuses an unpinned card. `art` imports a card-scanner export; the format comes from Sean's app.

**G. The map's quick wins (9.1, 9.3).**
- **The swirl:** slower, and idle-only. It starts after some seconds without input and stops on input.
- **The nav:** every primary view is one click from every page, ordered by use.
- **Cache-busts:** bumped across all seven pages.

## Phase 2 — the router and valuation (Dec 15–19)

**Routing (3.2, 3.3, 3.4).**
- **The routes module:**
  - each intent, with its match rules;
  - the agent or command it routes to;
  - the context that agent is given;
  - a size tier with a response target: small under 30 s, medium under 3 min, large under 15 min.
- **The intent table:** the jarvis SKILL.md's table is rendered from it, and a test keeps the two in step.
- **The routing tests:** they run the audit's fixture questions through a deterministic classifier. The model only settles what that classifier calls ambiguous.
- **The entry point:** a `jarvis` launcher that stays in Jarvis until Sean exits. The P0 spike picks the mechanism; the fallback is a prompt hook that holds Jarvis mode until exit.
- **Sven:** folded in or retired as a front door, as the audit finds.

**The hunter and the judge (1.2, 1.3).**
- **The hunter:** card-scout becomes it.
  - It is scored on breadth: distinct queries, share of the pool, quota met.
  - It never ranks.
  - It tags each candidate popular or off-path, from `edhrec_rank` and the commander's inclusion rate.
  - The quota starts at half the shortlist and lives in config. When the quota falls short, the hunter widens its queries once.
- **The judge:** a new card-judge charter.
  - For each candidate against the incumbent it returns better, worse or situational, judged against the slot job.
  - Every verdict cites a rule from a new rules-of-thumb doc.
- **The regression:** on one deck, the new flow surfaces cards the old one missed.

**Lanes (2.1, 2.2, 2.3, 2.5).**
- **A lane command (planned):**
  - It classifies a change as small, medium or large.
  - It estimates the lift on the deck's KPIs and the games needed, with `sim/stats.py` and net-change's games-to-resolve.
  - It routes the change to judgment, to a goldfish package test, or to "Forge, deferred".
- **The study:** the lane, the estimate and the reason are stamped into the study as a fact.
  - Its synthesis leads with the KPIs.
  - The goldfish is shown as directional, and blind value is argued in words.
  - It carries the pod check and states fit to the branch's package.
- **The gate:** `validate-study` refuses a call with no lane.

## Phase 3 — the branch loop, which is the demo (Dec 20–24)

- **Kind (4.4):** each branch carries one: overhaul, package, upgrade or mana tune.
- **The mana-tune gate (4.4):** `propose` refuses unless `mana-fit` ran on the final list (its sha recorded) or the shortfall is zero.
- **Build checks (4.5):** opening and staging a branch run the size and legality check, colour identity, the bracket and the Game Changer count, and print a build card. The Game Changer limit moves from prose into code.
- **The net change report (4.6):** reruns on every stage, KPI rows first, the coverage mark on each.
- **Intent (4.7):** a branch opens with an intent, optionally from a log entry. A branch with no cards opens an investigation study.
- **The loop (4.1–4.3, 4.8):** a branch-loop skill, routed from Jarvis.
  - It runs hunt → judge → lane → stage on Sean's yes → re-measure.
  - It stops after N rounds, or when the KPIs stay flat beyond the MDE for two rounds.
  - When it stops, it says "not reachable in this style" or "needs an overhaul".
  - It never merges.
  - It reads the outclassed store for in-deck upgrades once P4 fills it.
- **The changelog (4.10):** a merge appends a readable entry to the deck's `HISTORY.md`. The entry covers where the branch started, the studies, what was tested and what happened, null results included.
- **Dry run, Dec 23:** three branches, one per use case (a single swap, a package, a prompt only), on decks Sean picks.

## Phase 4 — long-running work and polish (Dec 26–30, parallel lanes)

**Outclassed (5):**
- **The rubric:** a doc giving the three kinds, how close "very similar" may be, and the impact size.
- **The queue:** seeded from `obsolescence_index.json`. Decks under construction go first.
- **The records:** passes and fails are both kept, and a fail is never rechecked.
- **The check:** the rules-question agent, with the rubric.
- **The card panel:** shows validated records only.
- **The target:** a few hundred pairs drained by Dec 31, the fleet's cards first.
- **Token cost:** announced, with a nightly cap.

**Background work and the feed (7, 6.5):**
- **The nightly run:** a launchd job each night. It drains the queue, runs `/incubate` on a deck with new log or Context, drains the outclassed queue, and checks for a new set against Scryfall's set list.
- **The feed:** findings are written to a findings file, with a CLI and a local page. A macOS notification fires when something lands.
- **Planned studies:** pre-registered ahead of their sets. Sharknado waits for the February set; Edgar waits for the Marvel set with the Blade vampire.
- **Branches:** an agent asks before opening one.
- **The "server" for now (6.5):** Sean's Mac.
  - A Worker with D1 (or a file in R2) takes signed pushes of public-safe findings.
  - Buying a server is Sean's call.

**The map (9):**
- one landing that arrives zoomed on a random card or a cluster, with Discover's walk inside Explore;
- search by parsed property, cluster topic and nearness to a card;
- smoother zoom and pan;
- the retro token pass;
- graph statistics in the neighbour panel.

**Deck documents (10):**
- **The refresher:** a card at the top of the deck page with the plan, the key pieces, and **new since last played**. That last part diffs the list against the sha of the last logged game, plus the lines and combos added since.
- **The engine reading:** re-briefed to a strategist's path: how the engine turns on, its redundancy, and the top cards for each part (the Meren example).

**A local diagnostics board (8):** local only, served by `manamap serve`, never deployed.
- It shows the live job tree.
- It draws the routes as a DAG.
- Chat and inline cards wait for January.

## Phase 5 — demo and cutover (Dec 30–31)

- **The release:** the fleet regen (heavy, announced, on Sean's word), then `make deploy`, then the DNS cutover off GitHub Pages and Bluehost.
- **The demo script:**
  1. Enter Jarvis.
  2. Open three branches. Each shows the build card, a net change sized on the KPIs, the lane picked, the improvements proposed, the stop, the mana tune, and the merge with its changelog entry.
  3. Show the routes DAG.
  4. Show the public site live, and a findings push landing.
- **Write-up outlines** for Jan 1, naming the material each one draws on:
  - the card embedding: `architecture.md` and the eval data;
  - outclassed-by: the rubric and the records;
  - the adversarial stack resolution.

## Not by Dec 31 (the backlog's own later horizons)

- Forge control and treatment (2.4).
- The final Forge run at merge (4.9).
- The blog prose (6.3); outlines only.
- The self-hosted model (6.6).
- The rename (7.7).
- 3D (9.2).
- The evolution timeline (11.3, a stretch; the data exists).
- Epic 8's chat and inline cards.
- A hardware server.
- **Jarvis in the background (7, 6.5, 8.2; approved 2026-12-11, the January build):** research threads on a rented Linux box, a run log with tokens, a hand-written allowance in place of the per-run ask, and threads, activity, queue and metrics panels on the board. The design and its build order are in `docs/jarvis-background.md`.

**The cut line if days slip.** P1–P3 are the critical path: they are the demo. P4's slices
drop in this order:
1. the diagnostics board (8);
2. the landing and search (9.2, 9.4);
3. the engine re-brief (10);
4. background work (7);
5. outclassed (5).

## How each phase is checked

- **Per commit:** `make precommit`.
- **Per phase:** `make prepush`, run once, by the main session only.
- **Each new gate, proven red with its bug put back:**
  - the KPI validator;
  - the routing fixtures;
  - the table-in-step test;
  - `propose` without a mana fit;
  - `merge` with an unpinned card;
  - a study with no lane;
  - the cache-bust test.
- **Hosting:** the deployed-site crawl, and the browser suite pointed at the deployed URL.
- **End to end:** the Dec 23 dry run, and the Dec 31 demo script, start to finish.
