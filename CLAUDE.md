# CLAUDE.md — Mana Map

**A workbench for crafting, experimenting, researching and analysing Commander decks**
(`docs/vision.md` is the page everything is written against), on top of an MTG card
embedding pipeline: ~35,000 oracle cards from Scryfall, two small neural nets (128-dim), a
2D projection, and an interactive card map served from `viz/`.

**The decision is an argued call, recorded as a STUDY (2026-11-21).** Jarvis makes it with the
pilot from every source — the captain's log and its debrief, the Deck Context, the handbook, the
engine model, the strategy and rules companions, the card embeddings, dated recon and DeckCheck,
the agents, and the instruments — and every call names what decided it (`manamap pilot study`,
`data/decks/<slug>/studies/`). **An instrument reports; it never rules.** The seeded, paired
Monte Carlo goldfish (`try`, `net-change`: both lists game by game on the same seeds, sixteen
Holm-corrected rows read as a whole profile) prints what it could see of the cards in question
before any figure; it has no opponents, no blockers and no removal, and its word gates nothing —
`propose` rests on a study. Judgment is kept, stamped and gated like a measurement
(`validate-study`); the pilot's words outrank every source; the goldfish is under continual
development, its blind spots a register, not a footnote.
Since **2026-10-04 Forge is a targeted probe, never a gate**: `forge-cast-check` answers
"does the AI actually play this card", and a pod run is optional evidence whose loss is a
warning (`forge_warning`), not a block. A board can be lifted out of a Forge game
(`sim-scenario`) and proven with rules citations (`/resolve-stack`). Around that: a
deterministic builder, `deck-audit`'s 16 cited axes, `card-search` over the corpus, dated
`deck-recon`, versions from git, a captain's log, the pilot's keep list
(`protected.json`), and agents that turn a question into a priced, checked answer.

**PRD v2 (2026-10-07) is replacing the engine model, the handbook and the dossier** with one
living **Deck Context** per deck (`data/decks/<slug>/CONTEXT.md`, `docs/deck-context.md`) and
**Jarvis** (`/jarvis`), the one entry point that answers from it or routes to a small roster of
sub-agents with response-time targets. **Deck questions go through `/jarvis`.** Everything but
the deletions is in (2026-10-09); nothing old is deleted until every deck's context is approved.

**Five pages over one data layer** (the fleet page was removed 2026-12-10): the landing page (`viz/workbench.html`), the deck page
(`viz/deck.html?deck=<slug>`, where a deck is also CHANGED since 2026-12-10: the "Change it" panel, `deck-edit.js`), the branch workbench (`viz/branch.html`), Curate
(`viz/library.html`) and the embedding-space appendix (`viz/spaces.html`) — all rendering
committed artifacts, figures with their intervals. **The card atlas and its Build mode were removed 2026-12-10**: the map is the card viewer, reached from the bench through `viz/map.html`. A sixth, **local only**, is the goldfish page (`viz/goldfish.html?deck=<slug>`, 2026-12-12): one deck's gate, win, guardrails, stress tests and logged experiments, from `/api/goldfish`; with no deck named, every profiled deck side by side by bracket (2026-12-13), with no score or rank. A seventh, **local only**, is Jarvis's
diagnostics board (`viz/jarvis.html`, 2026-12-09): live jobs, the routes as a graph, agent SLAs
and open findings from `manamap serve`'s `/api/diagnostics`. The Jarvis terminal it held (2026-12-10) was **removed 2026-12-14**: Jarvis is talked to only in Claude Code (`/jarvis`), and the browser audits what it did. The bench's map links go through `viz/map.html` to the viewer. **Only the card viewer is published** (`viz/viewer/`, built by `make site`, live at seanmacrae.com/manamap/ since 2026-12-10 as its own Cloudflare Worker; `make deploy` on the pilot's word, `docs/hosting.md`; GitHub Pages is off): every page named here is the pilot's bench and stays local; `site.audit` fails a build that ships one. The
**The deck page is the one place a deck is read** (2026-11-22): the rendered Pilot's Operating
Handbook (`manuals/p/`) was retired, its data kept; the magazine before it was **deleted
2026-09-13** (record: `docs/gotchas-magazine-legacy.md`).
Runs locally on a Mac. **The pipeline and the pilot commands make zero LLM calls**; one
opt-in exception does — `serve.py`'s agent job for `branch/objective` (shells out to `claude -p`; the free-form `ask` was removed 2026-12-14). `mm ask`
(Sven) was retired as a second front door on 2026-12-09; Jarvis is the one entry, and
`sven.api` survives as the registry behind the MCP tools.

## Layout

```
src/manamap/          # the Python package (pip install -e ".[dev]")
  config.py           # ALL constants: paths, hyperparams, tag patterns, synergy rules,
                      #   and the goldfish's AUTHORED RATES (seats, Tithe pay, Geyser)
  mechanical_tags.py  # regex tags — a FROZEN, model-facing vocabulary
  progress.py         # live .progress/<job>.json + heartbeat (regen, simulate, pytest) for
                      #   the Claude Code job band; display only, never a result
  pipeline.py, cli.py # the STEPS registry; `manamap` console script
  ingest/ training/ export/ analysis/   # the card pipeline (docs/pipeline.md)
  sim/                # Forge, OUTSIDE the repo engine: forge.py (seeded harness), parse.py
                      #   (logs -> facts -> aggregates + CIs), stats.py (exact power, no
                      #   scipy), engine_casts.py (did the AI cast it, or hold it),
                      #   bridge.py / board_series.py (a board out of a game), pods
                      #   and opponents (docs/simulation.md)
  pilot/              # the bench, one evidence contract across all of it
                      # shared:   card_pool.py (THE ONLY reader of cards.csv),
                      #           common.py (paths, hashing, lifecycle — has a file map),
                      #           registry.py (every subcommand), model_coverage.py
                      #           (what the goldfish CANNOT see), card_search.py
                      # BUILD:    build_deck.py, manabase.py, bracket.py, pool_facts.py
                      # MEASURE:  goldfish.py + goldfish_{profiles,library,turn}.py (the
                      #           seeded Monte Carlo; every channel opt-in per deck),
                      #           diagnostic.py (paired readings), mana_analysis.py
                      # DECIDE:   try_swap.py (`try`), net_change.py, deck_branch.py,
                      #           protected.py (the keep list), decisions ledger
                      # PROVE:    validate_stack.py (the citation contract), the rules
                      #           and strategy DBs, game_state.py, scenario_facts.py
                      # DIAGNOSE: deck_audit.py, deck_status.py, engine_facts.py,
                      #           validate_diagnosis.py, prescribe.py
                      # EDIT:     deck_edit.py (`edit`, `save-version`: THE ONE writer of a
                      #           deck's decklist.txt, the undo journal, the rebuild)
                      # LOG:      deck_notes.py (append-only), deck_versions.py,
                      #           deck_state.py (THE ONE lifecycle writer), deck_delete.py
                      # PAGE:     deck_info.py (`--write` -> info.json), poh*.py,
                      #           deck_manifest.py (data/decks/index.json)
  studio/             # `manamap studio`: a PRIVATE custom card set (private/<set>/, gitignored —
                      #   family names, places, faces) — ingest, verify a reskin against the real
                      #   card, a viewer with feedback, and THE CARD PIPELINE: pipeline.py (nine
                      #   stages, card.json the one state writer, the two sign-offs), art.py (style
                      #   card -> prompt -> OpenAI art at 626:457), polish.py (frame, masked frame
                      #   polish with protected pixels pasted back, QA, print render). One-way: the
                      #   studio reads card_pool; nothing else imports the studio (test_studio.py)
tests/                # fast unless a test's own mark says otherwise; kit/ holds the fixture bench,
                      #   the browser kit and the model-free agent loop (docs/testing.md)
data/                 # artifacts; mostly gitignored, viz-served files tracked
  decks/<slug>/       #   one deck: decklist, cards.json, measurements, branches/, log
  pods/ opponents/    #   the named Forge tables and their seats (standard-v3 default)
  fleet/              #   analytics.json: the fleet compared — profiles and bands, never a score
tools/claude-plugins/ # the job-band Claude Code plugin (live progress above the prompt), installed
                      #   from this folder at project scope; reads .progress/ (manamap.progress)
viz/                  # static frontend: the pages above (no build step); viewer/ is the
                      #   published card viewer
                      #   (docs/viz.md)
docs/                 # docs/README.md indexes them
```

## Environment

- **Python 3.10** via conda `py310` → `.venv` in project root. PyTorch has NO wheels for 3.14.
- Install (macOS order matters — pacmap needs prebuilt numba wheels first), or `make setup`:
  ```bash
  .venv/bin/pip install llvmlite==0.41.1 numba==0.58.1
  .venv/bin/pip install -e ".[dev]"
  ```
- Training device: MPS → CUDA → CPU fallback.
- Version pins that matter: `sentence-transformers<4`, `numpy<2` (PyTorch 2.2.2 compat).

## Commands

`manamap pilot --help` lists every pilot subcommand; `docs/pilot.md` is the reference.
The annotated block this file used to carry, measurements included, is kept verbatim at the
end of `docs/gotchas-bench.md`.

```bash
manamap run [--from STEP]     # the card pipeline; `manamap --help` lists every top-level subcommand
manamap synergy && manamap power-creep && manamap cluster-regions && manamap card-roles
                              # analysis-only refresh, no retrain

# ── THE LOOP ──────────────────────────────────────────────────────────────
manamap pilot deck-info <slug>              # START HERE: where a deck stands and a derived NEXT
manamap pilot study <slug> new "<question>" [--branch B] [--out A --in B]   # THE DECISION RECORD
                              # (2026-11-21): the facts from every source with tier and stamp,
                              # then `add` each agent's answer, `call` with who decided and the
                              # pilot's words, `install`. `card-dossier <slug> "<card>"` is the
                              # per-card query it is built from. `propose --study NNN` requires one.
# ── THE INSTRUMENTS (one input to a study each; they report, never rule) ──
manamap pilot try <slug> --out "A" --in "B" [--out C --in D …] [--each] [--stage NAME --why "…"]
                              # ~10 s, nothing written: what the goldfish could SEE of the cards
                              # first, what the bench knows about each, then the paired rows and
                              # "GOLDFISH READ". `--stage` writes a branch with the PILOT's why.
manamap pilot edit <slug> --swap "A=B" [--add N] [--cut N] [--set N=Q] [--side] [--dry-run]
                              # a BENCH or BREWING deck, edited in place: one validator (`plan`,
                              # the same one `try` reads), the final list judged, journalled,
                              # rebuilt in seconds. `edit <slug> undo|redo|history`. A SLEEVED
                              # deck is refused with the branch path; archived -> revive.
manamap pilot save-version <slug> --note "…"   # the edits so far -> ONE git version, only
                              # the deck's own paths (`git commit --only`), after merge's pass
manamap pilot deck-branch <slug> new|stage|propose|withdraw|reject|merge …
                              # a candidate 99; `propose <name> --as v1.2.0` accepts it;
                              # merge on the pilot's word. Decisions go in the append-only ledger.
manamap pilot net-change <slug> --branch <name> --write
                              # sixteen Holm-corrected rows + one OPTIONAL guard (the
                              # objective, shown among them), paired per game, judged as
                              # a whole profile. A Forge loss is a WARNING.
manamap pilot card-search --deck <slug> --oracle REGEX     # mine the corpus
manamap pilot prices <slug> [--branch B] --write            # the list's prices as DATED evidence (prices.json)
manamap pilot scan-candidates <slug> [--dimension …] --write  # one pass along the deck's axes
manamap pilot model-coverage <slug>         # what the goldfish cannot see: seen / DARK / invisible
manamap pilot stress <slug>                 # the deck's declared stress tests: one scripted hit on the same
                              # seeds, its paired cost on the primary, secondary and guardrail rows
                              # (`kpis` tiers, `guardrails`, `stress` in goldfish_targets.json). Runnable
                              # today: graveyard_exile, commander_removal, wipe, permanent_removal (one named
                              # permanent), counterspell (one named spell; today only Approach's cast sites
                              # can take it). Unanswered unless the run says answered; a target the model cannot hit
                              # faithfully is named NOT RUNNABLE with the reason. `--sweep 4-8` runs each
                              # hit at every turn in the range (when is the deck most exposed). Every deck
                              # also takes a BLOCKER (one chump a turn from T5), and each wipe and removal
                              # is run answered too: from what the turn left, and held up (a ceiling)
manamap pilot experiments <slug>            # the goldfish experiment log: the pinned list's gate and win, then
                              # every logged run by thesis and group (`goldfish_log.jsonl`, append-only;
                              # `stress` writes one per hit; `try` and `net-change --write` only with
                              # `--thesis ID` or `--log`). `thesis <slug> open "<question>" --row R`
                              # names an idea about how the deck operates
manamap pilot goldfish-read <slug>          # the goldfish page as findings with ids, and the agent-written read over
                              # them (`goldfish_read.json`; reviewed / not reviewed / written for an older reading)
manamap pilot refresher <slug>              # before a game night: what changed since the last logged game
manamap pilot nightly --catch-up            # the fleet re-read at NIGHT (01:00 via `make nightly-install`):
                              # each stale profiled deck in turn, regen --slug + stress + snapshot, a
                              # commit of its own paths; by day re-read only the deck you iterate on
manamap pilot findings                      # what the nightly run found (new sets, unread games,
                              # queue items waiting, outclassed pairs), each with the command that acts
data/decks/<slug>/protected.json            # THE PILOT'S KEEP LIST, hand-written only;
                              # stage/new/propose/merge, try, the builder and the diagnosis
                              # gates all refuse to cut a card it names (`validate-protected`)

# ── BUILD, LOG, VERSION ───────────────────────────────────────────────────
manamap pilot build <slug> --commander "<name>" [--brief "…"]   # brief -> a legal, measured 99 in ~10 s
manamap pilot check-in <slug> --from <file>  # a PAPER list -> decklist.txt; refuses a wrong one
manamap pilot deck-version <slug> [list|show|tag|restore|paper] # `paper` marks what is SLEEVED
manamap pilot deck-state <slug> archive|retire|supersede|revive --reason "…"
manamap pilot deck-notes <slug> add "…" --result win|loss --cause <code> [--feel power=4 …]   # the captain's log (+ the pilot's 1-5 survey)
manamap pilot regen --slug S | --fleet [--only STAGE] [--jobs 8]
                              # LAZY (2026-10-21): --slug re-reads the deck you are iterating
                              # (its OPEN branches too; a decided one never); --fleet is the
                              # pilot's explicit fleet-wide rebuild at a release; a bare regen
                              # refuses. `make artifacts` is release-time only. Bit-identical
                              # across --jobs.

# ── FORGE: THE PROBE ──────────────────────────────────────────────────────
manamap pilot forge-cast-check <slug> --card "<name>"   # does the AI PLAY it? (two-seat shell)
manamap pilot forge-cast-check <slug> --branch B --adds --write   # every add, before any arm
manamap pilot simulate <slug> --pod standard-v3 --games N   # optional; prints its MDE first
manamap pilot experiment <slug> --a V1 --b working --pod <name> --games N [--looks K] [--aa]
manamap pilot sim-scenario <slug> <run> --game G --turn T --stack   # a board -> /resolve-stack

# ── AGENTS (Claude Code skills in .claude/skills/, charters in .claude/agents/) ──
# /publish-deck sequences the lifecycle; /diagnose-deck /prescribe /resolve-stack
# /engine-reading /build-deck /debrief /captains-log /sim-debrief /poh-procedures
# /write-manual /research-strategy /refresh-corpus /test-report (pre/post-test agents) /print-proxies
# /rate-deck /rate-fleet — the rating loop (deck-rater ⇄ rating-skeptic): ★ coaching over ◆ inputs, within a bracket
# /branch-read — the agent commentary over a branch's scorecard (branch-reader ⇄ branch-read-skeptic); the scorecard itself (claims, KPIs, charts, the pile) is drawn from branch_read.json, rewritten by every net-change --write
# /goldfish-read — the agent commentary at the top of a deck's goldfish page (goldfish-reader ⇄ goldfish-read-skeptic): cites only the page's findings, quotes only their figures; on the pilot's word
# /build-pile — a dev branch's pile from its hypothesis: angles, questions to the sub-agents, a scout per angle (oracle, keywords, embedding), the judge; never stages
# /branch-loop — an open branch carried round by round: hunt, judge, lane, pitch, stage on yes, re-measure, `deck-branch round` (stopping rule); never merges
# /outclassed-drain — the outclassed-by queue, N pairs: the checker rules each against docs/outclassed-rubric.md; the viewer shows only passes
# /release-branch — a sleeved deck's branch into the sleeves: measure, propose, merge, Keeper, commit, tag + paper, DeckCheck, re-rate
# /jarvis — THE ENTRY POINT (PRD v2): context-keeper writes CONTEXT.md, data-analyst computes (<30 s)
# /incubate — feedback -> incubation-pod proposes, challenger argues once -> data/queue.jsonl (`manamap pilot queue`)

make test                     # FAST: every test that needs no real deck or corpus. Before every commit.
make full                     # BEFORE A PUSH: the preflight, the fast tests, then the real decks and the corpus
make check-deck SLUG=<slug>   # a deck's own checks while iterating on its list (~1 min)
make test-browser             # BROWSER: the pages in a real Chromium
make test-report              # the fast tests + coverage -> data/test_reports/ (FULL=1: + the slow ones)
.venv/bin/pytest -n0 -k NAME  # one test

manamap serve                 # viz + a LOCAL /api, and a WARM WORKER: read-only `manamap
                              # pilot` commands route through it and skip the cold start
                              # (query-rules 6.9 s -> 0.16 s). Fails open. Restart it after
                              # a code change. MANAMAP_NO_DAEMON=1 opts out.
python -m http.server 8000    # or plain static, FROM REPO ROOT
# http://localhost:8000/viz/workbench.html   THE LANDING PAGE — start here
```

`.mcp.json` registers a read-only MCP server (`manamap.mcp_server`): deck_state, fleet,
search_docs, search_code, stats, run_command, command_help — structured data from the warm
daemon. It cannot write.

## Gotchas

One line per rule; the measurement behind each is in the page it points at. CLAUDE.md's
previous full-length digest is kept verbatim at the end of `docs/gotchas-bench.md`.

### Pipeline, data and models

- **Frozen config**: changing `MECHANICAL_TAGS` (or any model-facing dim in `config.py`) invalidates `model_ability.pt` — retrain steps 3–5. `ROLE_PATTERNS` is separate because roles change often and tags must not; editing roles needs only `manamap card-roles` then `manamap viz-index`.
- **Roles ≠ mechanical tags**: tags say what a card is LIKE; roles say what JOB it does in a 99 (one `ramp` tag, five `ramp:*` roles — a Signet is not a Dark Ritual).
- **Index alignment**: `projection[i]` == `cards.csv[i]` == `embeddings[i]`. After the card count changes, re-run from the changed step onward, never partially.
- **No Git LFS on `data/`**: GitHub Pages serves LFS pointers, which would break the viz.
- **Two embedding spaces, two jobs**: `embeddings.npy` is LAYOUT (colour/type), never a similarity source; `embeddings_ability.npy` is FUNCTION and is the bench's similarity (`spaces.DEFAULT`). The pages use CardBERT alone since 2026-10-10, by the pilot's choice (`spaces.UI`).
- **The obsolescence index publishes a measure, not a verdict** (`strength` 0–1; it shipped as "Obsoleted By" with 36.5% of pairs failing). → `docs/gotchas-analysis.md`
- **A trigger pattern's `.*` sits where the subject noun lives** — "a Goblin you control dies" and "another creature dies" read the same. → `docs/gotchas-analysis.md`

### Evidence

- **The goldfish is one instrument: it reports, it never rules (2026-11-21).** A call rests on a study that names what decided it; `validate-study` refuses the goldfish as sole decider and as any decider on a card it cannot read; `try`/`net-change` print coverage before a row; no command refuses or headlines on an instrument's word. The pilot said this fourteen times in forty-six days before it was code.
- **A validator that fires on correct data is worse than none — measure it against the whole fleet first.** → `docs/gotchas-evidence.md`
- **Absent means ABSENT, never zero.** An unmeasured figure is a missing key with a reason. → `docs/gotchas-bench.md`
- **Every rate carries its interval; a comparison carries the interval on the DIFFERENCE; a family carries its correction** (net-change: sixteen Holm-corrected rows plus one optional guard, judged as a whole profile). → `docs/gotchas-bench.md`
- **Pair what can be paired.** Every goldfish game has its own seed (`f"{seed}:{i}"`, harness v2) and two lists are aligned slot by slot, so `try` and `net-change` read a paired interval — roughly half the width of two independent samples. An A/A reads exactly zero. → `docs/simulation.md`
- **A mean is not a result.** Carry median, min and max beside it. → `docs/gotchas-bench.md`
- **Never `cache-record` to make a board green, and never hand-patch an agent's prose to pass a gate.** → `docs/gotchas-bench.md`
- **Every figure carries its definition in the report that prints it** (`net_change.METRICS` is the registry; a test holds it to `ROWS`). → `docs/pilot.md`
- **A measure computed from an authored file is not evidence**, however tight its interval; aim a branch at an OUTPUT. → `docs/gotchas-bench.md`
- **A rating is ★ coaching over ◆ inputs; the score never gates.** `rating.json` (2026-10-18) is a scorecard of traced figures plus one bounded agent judgment, ranked within a bracket with its n and no significance claim; the fleet artifact carries no composite at all. → `docs/pilot.md`
- **External prices are dated evidence in `prices.json`; agents quote it, never a live lookup** (`manamap pilot prices <slug> --write`; form gated, freshness never). → `docs/pilot.md`
- **DeckCheck's Threat Index is dated external evidence in `deckcheck.json`; the floor (`bracket_report.json`) gates, the DTI never does** (`deckcheck <slug> --write` after the pilot's own scan; an LLM's read that moves between scans, so every reading is kept and the omni is ours, not theirs). → `docs/pilot.md`
- **An authored rate driving a figure must name where it came from** — the attack tutor read 5.70 fires a game where Forge resolved 1.22. The goldfish's authored rates live in `config.py` and `try` names them. → `docs/gotchas-bench.md`

### Forge, the probe

- **No Forge rate or mean is graded without an A/A at the same N.** The champion read its own life removed as 74.39, 48.77 and 59.53 across three samples; at 200/arm one list reads ±0.09 apart from itself (MDE ~0.14). → `docs/gotchas-bench.md`
- **A 100-game run is not a result** (18/100, then 50/400 on one list; MDE 42 points at 20/arm, 8.5 at 400). → `docs/gotchas-bench.md`
- **Unflagged is not castable — prove every add with `forge-cast-check` before an arm.** `AI:RemoveDeck:All` means the AI never casts the card; X costs, curse-less −X/−X and no-`AILogic$` shapes refuse for their own reasons. `data/forge_overrides/unflag.txt` lists the overrides. → `docs/gotchas-bench.md`
- **A Forge result on a deck whose engine the AI never cast is a FLOOR** — read `engine_casts` and HELD-WHILE-CASTABLE before any rate. → `docs/gotchas-bench.md`
- **The AI will not sacrifice for a benefit its evaluator cannot price, nor target its own commander for a copy** — such a run measures a different deck. → `docs/gotchas-bench.md`
- **A Forge record describes the list it PLAYED, not the list on disk** (`forge.list_mismatch`). → `docs/gotchas-bench.md`
- **A lifted board is an inference**; `validate-lift` re-lifts every committed board. → `docs/gotchas-bench.md`
- **A harness change can move the table** — an `ai` patch for our card can change how the pod plays. → `docs/gotchas-bench.md`

### The goldfish

- **It has no blockers and no removal, so its verdict on board QUALITY is not evidence** (a go-wide refactor it preferred lost 31/400 to 50/400 in Forge). Damage is measured against ONE seat at 40 life; three seats (`GOLDFISH_OPPONENTS`) only for what we gain off opponents' draws.
- **Read `docs/simulation.md`'s channel table before trusting a figure.** Every channel is opt-in per deck in `goldfish_targets.json`.
- **A card the model cannot read looks exactly like a card that does not help.** Check `model-coverage` before trusting a null; measure the ceiling with the omission reversed and LABEL it. → `docs/gotchas-bench.md`
- **A card can be read correctly and never cast** — teach the casting predicate in the SAME commit as the ability (`model_coverage.never_cast`). → `docs/gotchas-bench.md`
- **A commander's ability is not modelled until somebody models it** (Edgar's eminence, Zur's animate were both absent). → `docs/gotchas-bench.md`
- **A creature that may not attack does not attack** — Defender and "can't attack unless" gate it (`attack_gate`); Kefnet was a free 5/5 flyer every turn. → `docs/simulation.md`
- **A flag the model sets is a claim the model must ACT ON** (`tests/test_metric_hygiene.py`).
- **A one-turn grant is not a permanent doubler; a channel placed where it cannot fire is not a channel.** → `docs/gotchas-bench.md`
- **A model change stales the fleet's STAMP, and that is a state, not a rebuild** (2026-10-21). `meta.model_version` hashes all five simulator files BYTE FOR BYTE (the four goldfish files and `pilot_policy.py`). Locally an older stamp is reported — `deck-status` says OLDER MODEL, the workbench shows a chip — and no test reds on it in `make full`; re-read the deck you are iterating with `regen --slug <slug>`; the fleet catches up with `regen --fleet` at a release or on the pilot's word; `make artifacts` is release-time only. A merged or rejected branch is never re-measured. → `docs/gotchas-bench.md`
- **The goldfish cannot rank two lands that make the same colours**; `mana-analysis` and `mana-fit` are the evidence for a land swap. → `docs/gotchas-bench.md`
- **Adding a metric requires re-running the independence check** (`pytest -m fleet`; one pair is over the line today — known-issues 9b).

### Changing a matcher

- **Widening a pattern needs a CORPUS SWEEP in the same commit** — newly matched, newly dropped, the extreme tail read card by card. → `docs/gotchas-bench.md`
- **A condition is scoped to the clause it attaches to** (Archway Commons read as an untapped five-colour land). → `docs/gotchas-bench.md`
- **A fetchland's colours are a property of the deck, not the card** — `land_colors(card, pool=…)`. → `docs/gotchas-bench.md`
- **A land whose only coloured mode costs extra is not a coloured source on curve** (`sources.gated`). → `docs/gotchas-bench.md`

### Branches, paths and artifacts

- **The bench has no notion of card ownership (2026-11-22).** A branch is a candidate list and a study; `propose --study` accepts it, `merge --write` runs on the pilot's word that the list is in the sleeves — no sourcing gate, no bill, no pull list, no boxes, no `--proxy`/`--ordered`. What stays physical: the paper lock (`deck-version paper`), pinned printings (`art`, `order`), `prices` as dated evidence for a LIST, and `proxies` (`--have` is his word, not an inventory); a brief's pool file is a constraint, never an inventory. → `docs/pilot.md`
- **A branched write needs a branched READ**, and every branch measurement records the branch's own `decklist_sha256`. → `docs/gotchas-bench.md`
- **A branch may not declare a model channel its deck does not** — that is two simulators, not an A/B. → `docs/gotchas-bench.md`
- **`--out` on a per-deck command is slug-scoped**; a shell redirect cannot be policed. → `docs/gotchas-bench.md`
- **A new tracked artifact needs a gate in the same commit** — a validator, a freshness test, or both — and a `deck_status.VALIDATED` entry. → `docs/gotchas-evidence.md`
- **One predicate, one home.** `common.deck_is_apart` decides "is this deck a pile"; `regen.is_retired` and `regen.is_pinned` read it. → `docs/gotchas-bench.md`
- **A decided branch is not an experiment**: `deck_branch.branch_state` derives six states and stores none. → `docs/pilot.md`
- **Count COPIES, not decklist entries** — `common.expand_copies()`. → `docs/gotchas-bench.md`

### Tests

- **A test calls production code with an input it builds itself and checks what the code did (2026-12-10).** It never greps source, docs or charters, compares wording to a sentence, pins a hash or a figure, re-runs a producer over a real deck to compare bytes, or tests the tooling. A test that needs a deck uses the fixture bench (`tests/kit/bench.py`). A test's tier is the mark written on it: `@pytest.mark.regression` beside any `requires_*`. → `docs/testing.md`
- **A test that re-derives the rule is testing itself.** Drive the production function and prove the test by re-introducing the bug. → `docs/testing.md`
- **Assert behaviour, not a pinned simulated figure**; a corpus count is a band (`assert_corpus_count`). → `docs/testing.md`
- **A loop over a possibly-empty collection needs `assert checked >= N`.**
- **Never edit source while the suite or `regen` is running** — the run reads a mix of both.
- **One heavy job at a time; a stopped task is not a dead tree.** A PreToolUse hook (`manamap.jobs`) refuses a suite, retrain, regen or Forge run beside another — subagents included; `make jobs` lists, `make reap` kills orphans after a `TaskStop` (2026-10-29: load 47, `train-ability` 8 h instead of ~4 min). → `docs/testing.md`

### The frontend

- **A pinned printing is the pilot's art: `manamap pilot art` sets it on any live deck, sleeved included, and it is never a version or a swap.** Compare cards through `common.split_printing`, never raw text. `deck_versions.same_list` keeps stamps current across a change of art. → `docs/pilot.md`
- **Cache-bust `?v=N` on every script and CSS tag in EVERY page under `viz/` after any JS/CSS change** (`tests/test_viz_cache_busts.py` holds every page to one number). Bump `DATA_VERSION` when a consumer would draw a DIFFERENT CONCLUSION from the bytes.
- **`viz/` and `data/` must stay top-level siblings**; every fetch is `../data/<file>`. Serve from the repo root.
- **The deck page is five chapters, one screen open (2026-11-22)**: brief, play it (the handbook's mulligan, turns, emergencies, table, the log's lessons), the cards, the record, the instruments last. Every other panel folds behind a count inside its `<section id="panel-…">`; every prose block says which list it was written for (`info.handbook`) and a line naming a departed card says so. `page_spec.DOSSIER_SECTIONS` owns the order. **The branch page is four** — the call (study, proposal, bill), the cards, the instruments (the goldfish closed), the trail — placed and folded after render by `arrange()`/`foldPanels()` so late-fetched panels and every id hold; **the workbench is the fleet (2026-12-14)**: one row per sleeved deck — version, bracket, ★, the gate and outcome with their intervals (`info.kpis`), branches as dots — and a drawer one click down; the other decks fold below. → `docs/viz.md`
- **A renderer kept behind a flag is a renderer nobody is testing.** → `docs/gotchas-viz.md`
- **Claude Code runs a CACHED copy of the job band, keyed on its version** — an edit to `tools/claude-plugins/job-band` without a `version` bump never runs (the SLA log stayed empty all of 2026-10-07). Bump it, `claude plugin marketplace update mana-map && claude plugin update job-band@mana-map`, restart; `manamap pilot sla-report` warns when the running band is stale.

### The full record, by subsystem

These do not load into every session; read the one that covers what you are about to touch.

| page | read before touching |
|---|---|
| `docs/gotchas-bench.md` | `src/manamap/pilot/`, `src/manamap/sim/` |
| `docs/gotchas-viz.md` | anything under `viz/` |
| `docs/gotchas-analysis.md` | `src/manamap/analysis/` |
| `docs/gotchas-evidence.md` | a validator, a citation, `engine.json` |
| `docs/gotchas-magazine-legacy.md` | nothing — the renderer is deleted; this is its record |

## Sleeved is built automatically; on the bench is triggered by hand

A deck with a **paper lock** (`deck_versions.paper`) is one the pilot plays, so `regen`
keeps its whole chain complete without being asked — measurements, then the agent
artifacts, then the handbook, then the dossier, in that order. A deck **on the bench**
changes daily and its stages run when the pilot asks; the dossier says per section what
is missing. `regen.is_pinned()` is the predicate. REFRESH is every live deck (an artifact
that exists is rebuilt wherever it lives); BOOTSTRAP — creating a missing one — is
sleeved decks only. **A 60-card deck (`formats.for_deck`, no commander) skips the goldfish
stages — goldfish, net-change, diagnose, benchmark — and `regen`, `deck-status` and
`deck-info` say `not modelled for Modern` rather than reporting them missing.**
**Bench and brewing decks are edited in place** (`edit` / `undo` / `save-version`, or
Build's tray: Apply / Undo / Save version); **a sleeved deck's list changes only through a
branch** (`try … --stage` → `net-change` → merge once the cards are sleeved), and an
archived deck is read-only until `deck-state revive`.

## Data artifacts

- **The deck manifest is generated**: `manamap pilot build-index` writes `data/decks/index.json`, which every page fetches; a test asserts it matches the artifacts.
- **The fleet artifact is generated and carries no score**: `manamap pilot fleet-analytics --write` writes `data/fleet/analytics.json` (the last step of `make artifacts` and of `regen`): every live deck's figures with interval, N, source and sha, per-bracket bands over the SLEEVED decks at three or more, placements, comparisons. The fleet is the sleeved decks: a bench deck keeps a row and joins no group, and no page draws it (the fleet page was removed 2026-12-10; `manamap pilot rating --all` prints the leaderboard). `validate-fleet-analytics` refuses a composite number; the rating is ★ and lives per sleeved deck.
- **`mana_analysis.json` is tracked and staleness-tested**: run `manamap pilot mana-analysis <slug>` AFTER `goldfish`, since it embeds goldfish figures.
- **CI** (`.github/workflows/test.yml`) runs the fast tests, the same tests against an empty data folder, and the slow tests on every push and PR. **Nightly** it adds the fleet regen and `make artifacts` with `git diff --exit-code -- data/decks/ data/fleet/` — the one place the suite asks whether the real decks' committed files are current. An `integration` job runs the browser suite on every push; Forge stays local. A weekly `corpus-gates` job downloads the corpus (the network leg) and runs the gates a push cannot reach.

## Pointers

- **`docs/vision.md`** — START HERE: what the bench is, the loop, the evidence contract, the vocabulary
- **`docs/simulation.md`** — both engines: the goldfish as one instrument and its channel table, then Forge
- **`docs/pilot.md`** — every command and artifact, the evidence and citation contracts
- **`docs/testing.md`** — the tiers, markers, the cache, how to write a test; the ONLY place counts and runtimes are stated
- **`docs/known-issues.md`** — what is wrong that no test fails on
- `docs/prd.md` — what is being built (Sept 2026); `PLAN.md` — current state and next steps
- `/publish-deck` — the deck lifecycle end to end, every phase with its gate
- `docs/architecture.md`, `docs/pipeline.md`, `docs/data-artifacts.md`, `docs/viz.md` — the card pipeline, every `data/` file, the frontend
- `docs/studio.md` — the custom-card studio: a PRIVATE gift-deck sandbox in gitignored `private/<set>/`; never feeds the corpus, training or pages; the nine-stage card pipeline (`studio status`); each set's `AGENTS.md` is where its work picks up
- `docs/agent-inventory.md` — every agent and skill; read before touching a charter. `docs/agent-cost.md` — where LLM spend lives
- `docs/README.md` — indexes every doc, current reference above history
