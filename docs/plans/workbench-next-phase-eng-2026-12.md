# Workbench, next phase: engineering requirements

*Status: APPROVED 2026-12-14 (the five decisions in §5, all yes); slices 0 to 2 built. These requirements translate the pilot's user requirements ("ManaMap workbench requirements: next phase", 2026-12-14) into engineering requirements. Every engineering ID traces to the user ID it serves.*

**Companion:** `docs/plans/commander-update-2026-12-14.md`. The bracket ladder changed today, and the fleet row's bracket badge (FLEET-2) and the branch checks (BR-10) depend on it, so it is **Epic 0** and lands first.

**This supersedes** `docs/plans/dev-stage-prod-2026-12.md` (PROPOSED 2026-12-13) where the two disagree (see §2).

---

## 1. The audit: what exists against each requirement

Legend:
- **Have:** works today and only needs wiring.
- **Part:** a piece exists.
- **New:** nothing exists.

| ID | State | What exists (file) | Gap |
|---|---|---|---|
| MAP-1 | Part | `viz/map.html` forwards to the card viewer `viz/viewer/index.html`. The landing page is `workbench.html`. | Nothing routes `/` to the map, and there is no `/workbench` path. |
| MAP-2 | New | — | No shared place-state between viewer and bench (`page-state.js` is bench-only). |
| MAP-3 | Part | A handful of hand-built `map.html?card=` links (`deck-view.js`, `branch-view.js`, `context-md.js`, `shell.js`). | No automatic linker, no hover card, and none in verdicts, history or logs. |
| MAP-4 | Part | The viewer draws neighbours and combos (`neighbours*.bin`, `combo_graph.json`). The outclassed verdicts exist (`data/outclassed/`). `pilot/ability_graph.py` builds typed produce/consume events. | No layer switch. "Plays well with" is not built, and outclassed is not drawn as a layer. |
| MAP-5, 6 | New | Piles exist only in Curate, in browser `localStorage` (`session.js` `STORE_KEY`). | No piles on the map, and no pile → branch. |
| MAP-7 | Part | `viz/library.html` + `library-view.js` (960 lines) have every listed function. | It sits on the map side of the nav and has the old skin. |
| MAP-8 | Part | The library is in `localStorage`. | It is one browser profile away from being lost. Move it to disk without dropping a card. |
| MAP-9 | Have | `make site` builds the viewer alone; `site.audit` refuses bench pages. | Must keep holding once the viewer gains bench features (E-MAP-1). |
| FLEET-1, 2 | Part | `workbench.js`: deck cards with bracket and ★ chips, a branch count, and attention rows ("accepted, not merged · merge once it is sleeved"). | It is cards, not rows. Branch state repeats in the attention list, and there are no KPIs on the row. |
| FLEET-3, 4 | Part | `deck_versions.json`, per-deck `CHANGELOG.md` / `HISTORY.md`, `decisions.jsonl`, `studies/`, and git tags. | No one view joins them, and the hypothesis and verdict are not on a version. |
| FLEET-5 | — | — | A layout requirement (E-FLEET-1). |
| FLEET-6 | New | git history, plus `deck_versions.json`. | A reconstruction script. |
| BR-1 | Part | Prod = paper lock (`deck_versions.paper`); branches (`deck_branch.py`, six derived states); `propose`, `merge`. | No dev/stage distinction on a branch. Bench decks are edited in place. |
| BR-2, 3 | Part | Several open branches per deck already work (Edgar has 17). | No pile → branch path. |
| BR-4, 5 | Part | Branch "intent" (`/branch-loop`), `thesis open`, study questions. | A hypothesis is not a required field and has no null default. |
| BR-6 | Part | `thesis open "<question>"`, and `/incubate` → `data/queue.jsonl`. | Not a branch. |
| BR-7 | Part | card-judge returns better/worse/situational (`validate-judgment`). | No accept/decline record per card, no override, no rationale. |
| BR-8 | Have | `net-change --branch --write`, `stress --branch`, `try`. | Stress isn't paired against prod (known, dev-stage-prod §hulk-v1). |
| BR-9 | Part | `decisions.jsonl` and per-deck `CHANGELOG.md`. | Not written as one record at merge. |
| BR-10 | Part | `validate-deck` (count, colours, legality), `bracket-check`, `mana-analysis` / `mana-fit`, art pins. | Not run as one branch gate; the mana tune isn't a required last step. |
| RQ-1, 2 | Part | `/incubate` queue (hypotheses), the nightly launchd job, and `serve`'s `ask` bridge (`claude -p`). | No card queue and no worker. |
| RQ-3 to 5, 8 | Have | card-judge, rules-question, `/resolve-stack`, `card-dossier`, `model-coverage`, branch-loop's lanes. | Not composed as one first-pass read with a fixed output. |
| RQ-6 | Part | `CONTEXT.md`, loaded by `/jarvis`. | One large file. |
| RQ-7 | Part | `card-search --set`, and card-scout over a set. | Not a queue submission. |
| RQ-9 to 11 | New | — | Verdict schema. |
| RQ-12, 13 | Part | The Jarvis board (`viz/jarvis.html`, `/api/diagnostics`): jobs, the route graph, SLAs, findings. | No queue panel, no trace link. |
| MEAS-1 to 4 | Have | `goldfish_targets.json` `kpis` (gate), win, guardrails, informational rows, for the 8 profiled decks (2026-12-12/13). | Outcome turns are T8 to T10 today, but MEAS-2 asks for T7 to T8. Re-pin per deck. |
| MEAS-5 | Part | The goldfish page's fleet view (`goldfish-fleet.js`, side by side by bracket, no score). | Not on the fleet row; no "stands out" marking. |
| MEAS-6, 7 | Have | Coverage first in `try` and `net-change`: seen / partial / dark / invisible (2026-12-13), and "not modelled". | — |
| MEAS-8 | Part | Every row carries an interval on the difference. | No minimum detectable effect is stated at the N used, so "too small to detect" and "no effect" read alike. |
| MEAS-9 | Have | `viz/goldfish.html`. | Re-order it around gate / outcome / informational. |
| CTX-1, 7 | Part | `data/decks/<slug>/CONTEXT.md` for 16 decks, with generated blocks, context-keeper (seed / log / deck-change), and the deck page renders it. | One file per deck. |
| CTX-2, 3 | New | — | The split, and load rules. |
| CTX-4 | Part | context-keeper `deck-change` mode; the deck page flags departed cards. | No validator refuses a departed card in context prose. |
| CTX-5, 6 | Part | context-keeper after a merge (`/release-branch`). | Not automatic, and a notes-only patch has no path. |
| MEM-1 to 4 | Part | Studies per deck (`studies/NNN-*.json`, 39 on Meren), and `validate-study`. | No content id, no fleet-wide index, no attach, and no record of a failed study. |
| BLD-1 to 3 | Part | `regen --slug`, `experiments --snapshot`, freshness stamps, and `make full`'s preflight. | Merge does not run them or refuse on stale. |
| JV-1 | Have | `/jarvis` skill. | — |
| JV-2 | Part | The job band (`tools/claude-plugins/job-band`), `.progress/`, and `sla-log.jsonl`. | No route or progress line per sub-agent in the CLI. |
| JV-3 | Have | `viz/jarvis.html`. | — |
| JV-4 to 6 | New | `sla-log.jsonl` holds timings only. | No call-level trace. |
| JV-7 | Have | The `/resolve-stack` skill, `validate_stack.py`, the rules DB. | Keep it. |
| Look | Part | The viewer's skin and fonts (`viz/viewer/fonts`); the bench has `tokens.css` and the new fonts. | The bench's layouts and textures are unchanged. |
| Removals | — | The terminal: `term.py`, `jarvis-term.js`, `viz/vendor/` xterm, serve's pty. Ownership was removed 2026-11-22 (confirm). The deck map constellation: `deck_map.json`, deck-cartographer. | See E-RM. |

**The finding that shapes the plan:** about two thirds of the requirements are wiring and presentation over parts that exist. The genuinely new engineering is four things:
1. the pile and branch data model
2. the research queue with its worker
3. the Jarvis call trace
4. the split context files

---

## 2. Conflicts with earlier decisions

| Earlier | This doc | Proposed resolution |
|---|---|---|
| dev-stage-prod (2026-12-13): **dev is an uncommitted sandbox**; a branch *is* stage. | BR-1 to 3: **a dev branch** collects cards; stage is the frozen change set. | Take this doc's model. A branch now has a `stage` field (dev / stage). The sandbox idea is dropped. Its quick read (`try --quick`) and KPI-first `try` survive as slices. |
| 2026-12-10: the Jarvis terminal goes on the landing page. | Remove the terminal and the chat page. | Remove both (E-RM-1). This reverses a four-day-old decision on the pilot's word. |
| 2026-12-10: the fleet page was removed, "the pilot never opened it". | The fleet view *is* the landing page. | No conflict: it replaces `workbench.html`'s cards and is not a second page. |
| CLAUDE.md: "the pipeline and pilot commands make zero LLM calls; one exception: `serve`'s `ask` bridge". | RQ-1: workers research without being asked. | A worker is a second named exception. It shells to `claude -p`, as the `ask` bridge does, under a daily allowance (E-RQ-3). It must be written into CLAUDE.md, and needs the pilot's standing yes, because "ask before any paid call" applies. |
| Jarvis background design (approved 2026-12-11): a rented Linux box, January 2027. | Workers now, locally. | Build the worker locally on the Mac first (one at a time, under the heavy-job lock). The January box runs the same worker. |
| Deck semver rule: patch = a land pass or one swap; minor = a set that moves metrics. | Patch = one card or notes; minor = 6 to 8 cards; major = an overhaul. | Computed default in E-BR-7; open question 2 answered there. |
| Bench and brewing decks are edited in place. | Every change goes through a branch. | **Sleeved decks only.** Bench decks keep `edit`, so the 8 sleeved decks are the fleet (FLEET-5). |
| MAP-1: "launching lands on the map". | MAP-9: the published map stays static. | One viewer with a local-only overlay (E-MAP-1). |

---

## 3. Engineering requirements

Each requirement lists what it serves, what to build, and its acceptance test. Tests follow `docs/testing.md`: behaviour over a fixture bench, proven red first, never a grep of source or wording.

### Epic 0: the Commander update
See the companion doc. Two dependencies on it:
- FLEET-2's bracket badge shows the 2026-12-14 ladder names.
- BR-10's Game Changer check uses the new limits, including Permanent Fast Mana.

### Epic A: one product (MAP)

**E-MAP-1: the map is home** (MAP-1, 2, 9)
- `manamap serve` serves `/` → `viz/viewer/index.html` and `/workbench` → the fleet page. The existing `viz/*.html` paths keep working.
- The viewer gains bench features only through `viz/js/bench-overlay.js`. `serve` injects it when it serves the viewer, and it does nothing unless `/api/health` answers.
- `make site` never ships the overlay, and `site.audit` fails a build whose viewer references `/api` or the overlay.
- Place-state: `{deck, branch, card}` lives in the URL hash on both sides, plus a `sessionStorage` key that the "Map ⇄ Workbench" control reads. One click each way, and you land where you were.
- **Test:** a browser test opens the map with deck X and branch B, goes to the workbench, lands on X's row with B open, and comes back to the same card. The published build carries no overlay.

**E-MAP-2: one card-link helper, applied everywhere** (MAP-3)
- `viz/js/cardlink.js` exports two functions:
  - `cardLink(name)`, for structured renders: deck lists, verdict rows, history.
  - `linkify(el)`, for prose: CONTEXT files, verdict text, Jarvis logs.
- `linkify` matches only exact corpus names. It takes the longest match first, matches on word boundaries, never inside code or an existing link, and has a stop list for one-word names that are English words ("Opt", "Shock"). Each name is linked once per paragraph.
- Names come from `/api/card-names` (one fetch, cached), built from `card_pool`.
- Hover shows the card image (local printing, if pinned) and a "map" link; click opens `/?card=<name>` with the deck's place-state.
- **Test:** across 50 CONTEXT.md files on the fixture bench, every exact card name in prose becomes one link. A sentence using "opt" as a word does not, and a pinned printing shows its own art.

**E-MAP-3: relationship layers** (MAP-4; open question 5)
- The viewer draws edges from the selected card under a layer switch:
  - **Like this:** ability-space neighbours (`neighbours.bin`, as now).
  - **Plays well with:** built from `ability_graph.py`'s typed events. A → B when A produces an event B consumes (token → sacrifice, discard → madness, a creature dying → a death trigger), ranked by how specific the event is, top 12. **Not the embedding.** Neighbours find likeness, not interaction, so the pilot is right about this.
  - **Combo lines:** `combo_graph.json`.
  - **Outclassed by:** checked passes only (`data/outclassed/`).
- Each layer's data is precomputed to a viewer file. The interaction layer can ship to the published viewer because it is static data and makes no LLM call (MAP-9 holds).
- **Test:** for a fixture pair (a token maker and a sac outlet), each appears in the other's "plays well with" list and not in its "like this" list. A layer with no data says so.

**E-MAP-4: piles live on disk and are one thing** (MAP-5 to 8; open question 8: yes)
- `data/library/piles.json` is tracked and written only by `manamap pilot pile add|remove|rename|move|order|delete`, plus `serve` POST endpoints over the same functions.
- Curate's piles and the map's piles are the same object.
- **Migration:** on first load, the overlay reads the old `localStorage` library and POSTs it. The server merges by card and never drops one. The old key is cleared only after the server confirms the count.
- The map's card panel gains "+ pile" (pick or create). The pile panel gains "send to deck → branch" (E-BR-2).
- **Test:**
  - Import a 300-card localStorage library and the same 300 cards come back.
  - A second import adds nothing.
  - Sending a pile to a deck with no open branch opens one.

**E-MAP-5: Curate moves into the workbench** (MAP-7)
- `library.html` keeps its functions. The nav moves it under Workbench, and it takes the new skin (E-LOOK).
- The existing `test_viz_library*` behaviour tests keep passing unchanged. That is the acceptance test: same functions, new place.

### Epic B: the fleet view (FLEET)

**E-FLEET-1: one row per deck** (FLEET-1, 2, 5, Walkthrough 8)
- `workbench.html` becomes a table with one row per **sleeved** deck. Bench decks fold below under a count.
- Columns:
  - name and commander
  - the prod version
  - the bracket badge (new names, from `bracket_report`'s ladder)
  - the rating badge (★, its date; greyed and labelled "old ladder" or "older reading" when stale)
  - gate and outcome (figure ± interval, a chip when the reading is on an older model)
  - branch indicators: one dot per open branch, filled for stage and hollow for dev, with a count past 5
  - links: map, context, branches, history
- **One endpoint:** `/api/fleet` composes it from `index.json`, `info.json`, `rating.json` and `diagnostic.json`. The page computes nothing.
- The attention rows and their separate sections are removed.
- **Scale:** a row is under 40 px; the table sorts and filters; it stays readable at 30 decks (tested with a 30-deck fixture).
- **Test:**
  - Each fleet deck appears exactly once.
  - An absent KPI is drawn as absent, never 0.
  - A branch in stage reads differently from one in dev.
  - A 30-deck fixture fits without horizontal scroll at 1440 px.

**E-FLEET-2: the deck drawer** (FLEET-3)
- Clicking a row opens a drawer, not a page. It holds:
  - the last 5 versions
  - "since last game" (from `refresher`)
  - the dev and stage branches with hypotheses
  - a jump to the deck page and its context files

**E-FLEET-3: deck history** (FLEET-4, BR-9)
- `manamap pilot history <slug> [--json]` joins `deck_versions.json`, tags, `decisions.jsonl`, studies and the merge record (E-BR-6) into: version → date, cards in and out, hypothesis, verdict, the pilot's words.
- The deck page draws it as a timeline.
- **Test:** a fixture deck with three merges shows three entries, in order, each with its card delta and hypothesis.

**E-FLEET-4: history rebuilt from git** (FLEET-6, nice to have)
- `manamap pilot history <slug> --rebuild` walks `git log -- data/decks/<slug>/decklist.txt` and fills the versions before the record began with card deltas and commit subjects. They are labelled "reconstructed" and never overwrite a recorded entry.

**E-FLEET-5: benchmarking the informational KPIs** (MEAS-5)
- The fleet table gains a toggle: "informational". It shows the informational rows per deck as small inline bars against the fleet's range.
- A deck outside the fleet's interquartile range is marked. That is a mark, not a score, and `validate-fleet-analytics` still refuses a composite.

### Epic C: the iteration loop (BR)

**E-BR-1: the branch record** (BR-1, 3, 4, 5)
- Each branch gains:
  - `hypothesis`: text. **Default:** "Null: this deck is optimized; no card in the pile moves its gate or outcome meaningfully."
  - `stage`: `dev` | `stage` (prod is the merged version and is not a branch state).
  - `pile`: cards with source and date.
  - `verdicts`: per card (E-RQ-4).
  - `overrides`: each with card, call, rationale and date.
- `deck_branch.branch_state` still derives its six lifecycle states. `stage` is stored, because it is the pilot's act (frozen), not a derivation.
- **Existing branches:**
  - Decided branches stay as history.
  - Open ones become `dev` with the null hypothesis unless a study names one. The migration prints the list for the pilot.
- **Test:** a new branch with no hypothesis reads the null; a branch with cards and a hypothesis round-trips.

**E-BR-2: pile → branch** (BR-2, MAP-6)
- `deck-branch <slug> add-pile <pile> [--branch B]`:
  - **No open dev branch:** opens one, named from the pile.
  - **Exactly one:** adds to it.
  - **More than one, and no `--branch`:** refuses, listing them. The UI shows a picker.
- Adding enqueues research (E-RQ-1).

**E-BR-3: investigation branches** (BR-6)
- A branch with a hypothesis and an empty pile enqueues a scout task (card-scout from the hypothesis) instead of a judge task. `thesis open` becomes an alias that opens one.

**E-BR-4: accept, decline, override** (BR-7, Walkthrough 4; open question 3)
- An accepted card is staged into the branch's delta automatically, with the replaced card the verdict named. A declined card stays in the pile, marked declined.
- `deck-branch <slug> override <branch> --card X --accept|--decline --why "…"`.
- **The rationale is required.** One line, the pilot's own words. The decisions ledger already demands the pilot's words for a call, and a reason-free override teaches the next study nothing.
- **Test:** an override with no `--why` is refused. An accepted override stages the card and logs the rationale on the branch.

**E-BR-5: promote dev → stage** (BR-1, BLD-1; open question 1)
- `deck-branch <slug> promote <branch>` freezes the delta. From then on the pile and delta refuse edits; going back to dev is explicit (`demote`).
- Promotion runs the branch gate (E-BR-8) and the stage build (E-BLD-1).
- **Stage means:** the accepted change set, frozen, built and measured, waiting on the pilot's merge. That is the pilot's working answer, adopted.

**E-BR-6: merge writes the changelog** (BR-9)
- `merge` appends one record to `data/decks/<slug>/CHANGELOG.md` and `decisions.jsonl`:
  - branch, opened, hypothesis
  - the studies and queue runs, with their ids
  - cards in and out
  - verdict
  - the pilot's words
  - the version bump and why
- **Test:** a fixture merge writes all those fields and refuses with none of the pilot's words.

**E-BR-7: version size is computed, then confirmed** (version table; open question 2)
- The bump is computed from the change:
  - **patch:** no card change (notes only); exactly one card; or lands and mana rocks only.
  - **minor:** 2 to 14 non-land cards. This answers the open question: **2 to 5 cards is a minor.** One swap is a patch, but a package is a change to how the deck plays even at 3 cards.
  - **major:** 15+ cards, a commander change, or the pilot says so.
- The pilot can override it at merge; the reason goes in the changelog.
- Update the deck-semver memory to match once approved.

**E-BR-8: the branch gate** (BR-10)
- One command, run at promote and at merge, refusing with named failures: `deck-branch <slug> check <branch>`. It runs:
  - card count and singleton (`validate-deck`)
  - colour identity
  - Commander legality, with the post-2026-12-14 bans
  - the bracket floor against the deck's declared bracket, and the Game Changer and fast-mana counts (Epic 0)
  - the keep list (`protected.json`)
- **The mana tune is the last step before merge:**
  - `mana-fit` runs on the final list. Its suggestions are shown for the pilot to take or decline, and the pilot's call is recorded.
  - Merge refuses if the step was never run, not if a suggestion was declined.
  - Lands stay ≥ 35 (memory: land count 35–36).
- Printings are pinned at merge: every card in the new list without a pinned printing is listed, and merge proceeds with the default printing recorded explicitly.

### Epic D: the research queue (RQ)

**E-RQ-1: the queue** (RQ-1, 7, 12)
- `data/research/queue.jsonl` is tracked and append-only. A task is `{id, kind: judge|scout|set, slug, branch, hypothesis, cards, attached_studies, state, created, started, finished, run_id}`.
- It is written by `add-pile`, investigation branches, and `manamap pilot research submit <slug> --set NOC [--hypothesis "…"]`.
- **A set submission** expands to that set's cards in the deck's colours. card-search prefilters them to those with any text the deck's roles touch, so 300 set cards become ~20 worth a judge.
- **States:** waiting, running, done, failed. A failed task keeps its error.
- **Test:** add-pile enqueues one task. A set submission on a fixture set enqueues only cards in the deck's identity. States move only forward.

**E-RQ-2: the worker** (RQ-2, 5, 6)
- `manamap pilot research work [--once]` takes the oldest waiting task, takes the heavy-job lock, and runs `claude -p` with the `/research-card` skill and the task as its brief.
- Its context is the deck's context files (E-CTX), the hypothesis, the pile and attached studies **only** (MEM-2).
- It is launched by:
  - `serve`, which checks every 60 s when idle and never beside another heavy job
  - the nightly job
  - by hand
- The worker writes its verdict through a validator. A verdict that fails form is a failed task, never hand-patched.

**E-RQ-3: the allowance** (cost, the pilot's control)
- `config.RESEARCH_DAILY_ALLOWANCE`: tasks per day, default 10. Plus a per-task time cap (10 min) and a sim cap (3 `try`/`net-change` runs per task; open question 9).
- **Stop rule:** a study stops when the first pass gives every card a call, or at the cap. It reports "stopped at the cap" as such.
- Workers start only once the pilot has given a standing yes, recorded in config. That is the "ask before any paid call" rule satisfied once, not per task.

**E-RQ-4: the first-pass read** (RQ-3, 4, 8, Walkthroughs 1 to 3)
- A new skill, `/research-card`, composes what exists, per card:
  1. **What it does.** The oracle text and rulings. Where the pilot's stated intent and the text disagree, `rules-question` runs, or `/resolve-stack` for a sequence. The call and its output go in the trace. **A corrected misread is a first-class result** (`misread: {claimed, actual, rule}`).
  2. **Does it play with this deck?** Read against the context's engine and core cards.
  3. **Its job here**, from the roles.
  4. **Better than the current holder?** A card-judge comparison, citing `docs/rules-of-thumb.md`.
  5. **What it replaces and the cost.** The slot, and what is lost: a role count, the curve, the colour sources.
- **The pile as a set:** one pass over the accepted cards together (shared slot, a package line, total cost).
- **Depth by size** (RQ-8; branch-loop's lanes):
  - 1 to 2 cards: judgment only.
  - A package: plus `try` on gate and outcome.
  - An overhaul: plus the full build and net change.
- A sim result is quoted only with its coverage and MDE (E-MEAS-2).

**E-RQ-5: the verdict** (RQ-9 to 11)
- `research/<task_id>.json`, validated by `validate-research`:
  - `hypothesis_verdict`: valid | invalid | unclear, with one line.
  - `cost_line`: "this works, but it costs X".
  - `cards`: a list of `{name, call: accept|decline, tags, reason (≤ 1 line), replaces, cost, misread?}`.
  - `follow_ups`.
  - `run_id`.
- **The validator refuses:**
  - a card with no call
  - a reason over 160 characters
  - an accept with no `replaces`
  - a cited sim figure absent from the run
- The rendered verdict leads with the hypothesis verdict and cost line, then one row per card. Every card name is linked (E-MAP-2), and a "trace" link goes to the run (RQ-13).

**E-RQ-6: queue panel** (RQ-12)
- On the fleet page and the Jarvis board: waiting / running / done, each with deck, branch, hypothesis, cards and tags. Done items open the verdict.

### Epic E: measurement (MEAS)

**E-MEAS-1: gate and outcome are per deck** (MEAS-1 to 4, 9)
- `goldfish_targets.json` `kpis` gains an explicit `outcome` (the pilot's T7 to T8 aim per deck) beside the gate. The 8 profiled decks' current wins are T8 to T10, so the pilot re-pins outcome turns per deck. That is a decision list, not code.
- The goldfish page and fleet row order: gate, outcome, informational.

**E-MEAS-2: "too small to detect" is its own answer** (MEAS-8)
- Every paired row prints the minimum detectable effect at its N (80% power, α after Holm).
- When the interval spans 0 **and** the MDE exceeds the effect the pilot cares about (`kpis.meaningful`, per deck, default 2 points on a gate), the row reads **"too small to detect at N"**, not "no change".
- **Test:** a fixture pair with a true 1-point effect at 2,000 games reads "too small to detect"; at 200,000 it reads the effect.

**E-MEAS-3: re-pin on a model change** (open question 10)
- Already built: the stamp marks the fleet stale and the nightly `--catch-up` (01:00) re-reads stale profiled decks one at a time.
- Add the fleet row's "older model" chip, so the comparison is never silently mixed.
- **Recommended answer:** yes, every fleet deck is re-read, at night, never by day.

### Epic F: deck knowledge (CTX, MEM, BLD)

**E-CTX-1: split context files** (CTX-1, 2; open question 7)
- `data/decks/<slug>/context/`. Files and when each loads:

| File | Holds | Loaded when |
|---|---|---|
| `deck.md` | What the deck is for, its bracket, its gate and outcome in words | Always (small, < 60 lines) |
| `piloting.md` | Mulligans, turns, table posture, matchups | "How do I play…", pre-game, a log |
| `cards.md` | Each card: its job here and whether it is core | Any card question, every research task |
| `interactions.md` | The lines and interactions, verified ones with their stack id | Combos, rules, research tasks |
| `learned.md` | What studies found, dated, with study ids | Research tasks, "why did we…" |

- Generated blocks (figures, coverage) stay in `deck.md`, owned by code as today.
- `/jarvis` loads by route: its router already classifies a question (`jarvis/routes.py`), so each route names its files. A table in the skill sets this, and a test drives `classify` over a question per route.
- **Migration:** context-keeper splits each `CONTEXT.md` once. The deck page renders the folder, and `CONTEXT.md` is removed after the pilot approves the split. That approval is pending on the deck-context review the pilot is doing now, so **sequence this after it**.

**E-CTX-2: current deck only** (CTX-4)
- `validate-context` refuses any card name in `cards.md` or `interactions.md` that is not in the current list.
- Prose in `learned.md` may name a departed card only inside a dated entry.

**E-CTX-3: knowledge reaches prod through a merge** (CTX-5, 6, Walkthrough 5)
- A study that learns something writes a proposed `learned.md` / `interactions.md` diff to its branch.
- A **notes-only branch** (no card delta) merges as a patch.
- A card merge runs context-keeper `deck-change` in the build (E-BLD-1).

**E-MEM-1: studies have ids and an index** (MEM-1, 4; open question 4)
- Every concluded study or research run gets `id = sha256(content)[:10]`.
- `data/research/index.jsonl` (fleet-wide, append-only) holds `{id, slug, branch, hypothesis, verdict, date, outcome: concluded|failed|stopped}`.
- `manamap pilot study find <text|id>`. The Jarvis board lists and filters it, failures included.
- **Workers see none by default (MEM-2).** The pilot asked for fresh eyes, and the context files already carry what was learned and approved. Adding the last two reviews would bring back the anchoring the pilot is removing.

**E-MEM-2: attaching a past study** (MEM-3, Walkthrough 7)
- `add-pile … --attach <id>` (and the UI field) puts that study into the worker's brief.
- The trace records each loaded file. The test asserts that the trace lists exactly the context files and the attached study.

**E-BLD-1: build on promote and merge** (BLD-1 to 3, Walkthrough 6)
- **promote:** `regen --slug` on the branch (net change, KPI profile, stress paired against prod), then the branch gate.
- **merge:**
  - context-keeper `deck-change` (or notes merge)
  - `regen --slug`
  - `experiments --snapshot`
  - the version stamp on all three
- **Merge refuses when:**
  - the context's `list_sha` differs from the new list
  - the metrics' model stamp is older than the current model
  - the snapshot is missing
- Context-keeper is an agent call, so a merge costs one agent run. Say so in `merge`'s plan output.

### Epic G: Jarvis (JV)

**E-JV-1: the call trace** (JV-4 to 6, RQ-13, Walkthrough 9)
- Claude Code hooks (PreToolUse, PostToolUse, SubagentStart/Stop) append to `data/jarvis/runs/<run_id>/trace.jsonl`. This is gitignored and kept for 90 days.
- Each event records:
  - `seq`, `t`, `parent`
  - `agent`
  - `kind`: route | spawn | tool | result | final
  - `name`
  - args (truncated to 2 KB, full copy beside it)
  - result (same)
- `run_id` comes from `/jarvis` or the worker and passes to sub-agents through their brief.
- The job band plugin already hooks these events, so extend it (and bump its version, per the gotcha).
- **Test:** a scripted fake run (the model-free agent loop in `tests/kit/`) produces a trace whose tree matches the spawn order, and a `/resolve-stack` call inside it appears as its own node.

**E-JV-2: richer CLI logging** (JV-2)
- `/jarvis` prints:
  - one line for the route chosen
  - one line per sub-agent spawned, with its target time
  - a heartbeat from `.progress/`
  - one line per return
- It uses the same events as the trace, so the CLI and the dashboard never disagree.

**E-JV-3: the run view** (JV-3 to 6)
- `viz/jarvis.html` gains:
  - a run list: CLI and worker runs together, filterable by deck, study and failed
  - a run diagram: the trace as a tree, with nodes in order
- Clicking a node shows the call and its output. The final node highlights which returns it quoted.
- It is the existing board's route-graph code, fed by `/api/runs/<id>`.

**E-JV-4: the stack resolver survives** (JV-7)
- Keep the `/resolve-stack` skill and `validate_stack.py` untouched by the removals.
- A fixture-scenario behaviour test (one exists, `test_validate_stack*`) is the guard. The skill must stay in `docs/agent-inventory.md`.

### Epic H: look and feel

**E-LOOK-1: one design language** (Look)
- Lift the viewer's tokens (colour, type scale, spacing, the two fonts) into `viz/css/tokens.css` as the one source. Every bench page, Curate and the Jarvis board use only tokens.
- Remove every physical texture and "bench" metaphor. That covers background images and wood or paper colours, and the copy "the bench" in UI labels. The code and docs may keep the word; UI labels do not.
- Badges become one component, `.mm-badge` with variants: bracket, rating, version, stale, dev, stage.
- **Test:** a browser test samples computed styles on each page against the tokens, and asserts no page loads a texture image.
- The map polish list is open (question 11) and needs the pilot's list. It is not specified here.

### Epic R: removals

| ID | Remove | Code | Confirm |
|---|---|---|---|
| E-RM-1 | The browser terminal and the Jarvis chat | `src/manamap/term.py`, `viz/js/jarvis-term.js`, `viz/vendor/` (xterm), serve's pty endpoints, the terminal panel on `jarvis.html`/workbench; the `ask` bridge if nothing else calls it | `serve` starts with no pty. CLAUDE.md's exception list loses the bridge. |
| E-RM-2 | "Net change" and "sleeve to deck" sections | `workbench.js` attention rows | Replaced by the fleet row (E-FLEET-1) |
| E-RM-3 | One card → one goldfish → one verdict as the default | `/jarvis`'s swap route sends a card to the research queue, not to `try` | `try` stays as an instrument |
| E-RM-4 | Curate on the map side | the nav entry | E-MAP-5 |
| E-RM-5 | Card ownership (carried over) | Removed 2026-11-22 (memory "no card ownership"). Audit: `grep -i "owned\|inventory\|boxes"` in `pilot/` hits `ability_graph`, `agent_cache`, `build_card`, `build_deck`, `card_search`. Each is checked for meaning, which may be a word clash. | Report the result in the first slice |
| E-RM-6 | The cluster "engine" view (carried over) | `deck_map.json` (the constellation), deck-cartographer, its panel in `deck-view.js` | **Recommend removing it.** The computed engine graph (`engine.json`) and E-MAP-3's interaction layer do its job with typed edges. On the pilot's yes. |

---

## 4. Answers proposed for the open questions

| # | Question | Proposal |
|---|---|---|
| 1 | Stage vs dev | Stage is the accepted change set, frozen, built and measured, waiting on merge (E-BR-5) |
| 2 | 2 to 5 cards | Minor. One card is a patch (E-BR-7) |
| 3 | Override rationale | Required, one line (E-BR-4) |
| 4 | Workers see past reviews? | No, unless attached (E-MEM-1) |
| 5 | "Plays well with" | Typed produce/consume events from `ability_graph.py`, not the embedding (E-MAP-3) |
| 6 | Rating badge | `rating.json` (★ coaching over ◆ inputs), dated. It shows "old ladder" until re-rated after Epic 0. It is settled enough to show, never to sort by. |
| 7 | Which context files | Five files with route-based loading (E-CTX-1) |
| 8 | Map pile = Curate pile? | Yes, one object on disk (E-MAP-4) |
| 9 | What limits a study | A daily allowance, plus per task 10 min and 3 sims, plus the stop rule that every card has a call (E-RQ-3) |
| 10 | Re-run decks on a goldfish change? | Yes, at night via `nightly --catch-up`; the fleet row marks anything older (E-MEAS-3) |
| 11 | Map polish list | Needs the pilot's list |

---

## 5. Order of work

Each slice is a commit with `make test` green and new tests proven red. Nothing is pushed without the pilot's word.

| # | Slice | Why here | Size |
|---|---|---|---|
| 0 | Commander update (companion doc) | Today's correctness. The badge and the branch gate depend on it | 1 day + refresh |
| 1 | E-RM-1, E-RM-5 audit, E-MAP-2 card links | Quick wins: remove, then link everything | 1 to 2 days |
| 2 | E-FLEET-1, E-FLEET-2, E-LOOK-1 on the fleet page | The new landing page and its look (Walkthrough 8) | 3 days |
| 3 | E-BR-1, 2, 4, 6, 7, 8, E-MAP-4, E-MAP-5 | The data model and pile → branch | 3 to 4 days |
| 4 | E-JV-1, E-JV-2 | The trace before any worker, so the first worker run is auditable | 2 days |
| 5 | E-RQ-1 to 6, E-MEM-1, 2 | The queue, the worker, the verdict (Walkthroughs 1 to 4, 7) | 4 to 5 days |
| 6 | E-BR-5, E-BLD-1, E-CTX-1 to 3 | Promote, the build, split contexts. **After the pilot's context review** (Walkthroughs 5, 6) | 3 to 4 days |
| 7 | E-JV-3, E-MAP-1, E-MAP-3 | The run view, the map as home, the layers (Walkthrough 9) | 3 days |
| 8 | E-MEAS-1, 2, E-FLEET-3 to 5, E-RM-6 | Measurement wording, history, benchmarks | 2 to 3 days |

About 25 working days in all. This collides with the December roadmap (Dec 31 hold for 11 epics), and the pilot should re-cut that roadmap against this doc rather than run both.

**Decisions before slice 3 — the pilot said yes to all five, 2026-12-14:**
1. The dev/stage model in §2 replaces the sandbox plan.
2. Workers may spend agent tokens under a daily allowance (default 10 tasks).
3. Removing the terminal reverses 2026-12-10.
4. E-RM-6: remove the constellation view.
5. Re-pin each deck's outcome turn (E-MEAS-1).
