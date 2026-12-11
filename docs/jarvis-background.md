# Jarvis in the background: research threads, a run log, and a box to run them on

**A DESIGN, NOT A DESCRIPTION OF THE CODE (approved 2026-12-11; build starts January 2027).**
None of the modules, commands, files or panels named below exists yet. What exists today is
under "What exists today". When a slice lands, move its part of this page into the reference
docs and say so here.

## Context

Sean (2026-12-11): pivot to the Jarvis view. Jarvis should have research threads that are
more or less always running, with a log, metrics, a dashboard of sub-agent activity,
findings and a prioritized queue, on a remote machine that jobs are submitted to.

His four decisions (2026-12-11):

1. **Compute:** a rented, always-on Linux box.
2. **Spend:** his Claude subscription (headless Claude Code signed in as him), not an API key.
3. **Threads:** all four: deck watch, card hunting, work the queue, outclassed drain.
   Each researches and proposes only. None stages, merges or pushes.
4. **Timing:** design now, build in January. The test cleanup runs to its Dec 18 cut line
   and the demo (dry run Dec 23, demo Dec 31) shows the existing board.

### What exists today (surveyed read-only, 2026-12-11)

- **Every agent run is interactive.** Skills spawn sub-agents inside a Claude Code session on
  the Mac. The one headless path is `serve.py` `_spawn` (`claude -p … --agents`, 1800 s
  timeout), whose job records live in memory and are lost on restart.
- **Live sub-agent activity is never written to disk.** The job band keeps it in memory.
  Disk gets one line per finished run in `.progress/sla-log.jsonl`
  (`type, status, elapsed_s, sla_s, missed, at, description`): no tokens, no outcome, and
  nothing for agents without an `sla_s`.
- **Two background stores, neither driven by a model:**
  `data/queue.jsonl` (`pilot/queue.py`: append-only, state computed, `ordered()` gives the
  priority; 51 items, none live) and `data/findings.json` (`pilot/nightly.py`: five
  deterministic sources, state not events; 11 open). The nightly launchd job is written
  and not installed.
- **A drainable agent queue already works end to end:** `pilot/outclassed.py`
  (`next` gives packets, the checker rules, `record` validates and appends, fails are never
  rechecked).
- **The board** (`viz/jarvis.html`, `viz/js/jarvis-board.js`, `diagnostics.board()`) polls
  `/api/diagnostics` every 3 s and draws jobs, findings, the route graph, agent response
  times and the terminal. No queue panel, no run history, no cost.
- **A test harness for an agent loop without a model** (`tests/kit/agents.py`, canned
  replies in `tests/fixtures/agents/`).
- **Constraints:** the repo is public on GitHub and `data/decks/` (lists, logs, studies) is
  already in it; `private/` never leaves the Mac. The corpus, embeddings and models
  (about 2.9 GB under `data/`) are untracked. Linux works: CI runs on Ubuntu, the device
  picker falls back to CPU, `caffeinate` is optional. Forge needs Java and macOS paths and
  stays on the Mac. `manamap serve` binds 127.0.0.1 and must keep doing so.
- **Standing rules this changes:** "never start `/incubate` unasked", "outclassed drains
  only on Sean's word", "ask before any token-spending run". Background threads replace the
  per-run ask with a standing allowance Sean writes by hand (below). Nothing runs until he
  has written one.

## The design

### 1. One runner, one run log

`src/manamap/jarvis/runner.py`: the only place a background agent is started.
`serve._spawn` moves here and the `ask` bridge calls it.

- Runs `claude -p` with one named charter, `--output-format json`, and an explicit tool
  allow-list taken from the charter. The JSON result carries turns, duration and token
  usage, which the runner records.
- Every run appends to `data/jarvis/runs.jsonl` (append-only, state computed from the
  lines, the same shape of design as `queue.py`): a `start` line
  (`id, thread, task, deck, agent, model, at, packet_sha`) and an `end` line
  (`state: done|invalid|failed|timeout|refused, elapsed_s, turns, tokens_in, tokens_out,
  wrote[], error`). The agent's raw reply is kept beside it in `data/jarvis/out/<id>.json`.
- The agent never writes a bench file. Its reply goes through the validator that already
  exists for that kind (`queue apply`, `outclassed record`, `validate-judgment`,
  `validate-study`). A refused reply is recorded as `invalid`, retried once, never patched.
- `spawn` is an injectable argument, so tests drive the runner with the canned replies in
  `tests/kit/agents.py`.

### 2. The allowance (what may run without asking)

`data/jarvis/allowance.json`, hand-written by Sean only, in the manner of `protected.json`:
per thread `enabled`, `runs_per_day`, `tokens_per_day`, and the hours it may run; one
overall daily ceiling. Absent file or absent thread means that thread does not run.

- The runner refuses a start that would pass a ceiling and records `refused` with the reason.
- A usage-limit error from Claude pauses every thread until the limit's reset time, so
  background work cannot lock Sean out of his own sessions repeatedly. Default hours are
  overnight.
- `validate-allowance` checks form; the board shows used against allowed.

### 3. Threads: planners that cost nothing, tasks that cost tokens

`src/manamap/jarvis/threads/`, one module per thread. A thread's `plan(state)` is
deterministic Python (no model) and returns ordered tasks; a task names its packet
builder, its charter, its validator and its recorder.

| thread | plan reads | agent | result lands in |
|---|---|---|---|
| outclassed | `outclassed.queue()` tiers | `outclassed-checker`, five pairs a run | `outclassed/records.jsonl` |
| queue | `queue.ordered()` promoted items, by `test.method` | `data-analyst`, `rules-question`, `strategist`, or no agent for `try` | a `result` line; Sean still decides |
| deck watch | each live deck on a rotation: undebriefed games, Context older than the list, days since last look | `debrief`, `context-keeper`, then `incubation-pod` and `challenger` only if something changed | log annotations, CONTEXT prose, hypotheses |
| card hunt | open questions, a new set in the corpus, KPIs that fell on an open branch | `card-scout` then `card-judge` | a study draft and a queue hypothesis; never a staged branch |

Rules that hold for every thread: nothing to do means no run; a card on a keep list is
never proposed as a cut; "only clear, obvious upgrades" is applied by the judge's existing
rubric; no thread calls Forge, `regen`, a retrain, or any paid API other than Claude.

### 4. The worker

`manamap pilot jarvis run [--once|--loop] [--thread T]`, `status`, `pause`, `resume`,
`log`. The loop: gather every enabled thread's plan, merge by priority (Sean's `rank`
first, then thread weights from the allowance), run one task at a time, record, sleep.
One agent run at a time on the box; `manamap.jobs` still guards heavy jobs.
`pilot nightly` (findings) becomes one step of the loop, so the launchd job is not needed.

### 5. The box

- A small Linux server, no public ports: SSH keys only, reached over a private network
  (Tailscale or plain SSH), automatic security updates. `tools/box/` holds the setup
  script and a systemd unit for the worker.
- **Code and tracked data** arrive by `git push box main` from the Mac (the box is a
  private git remote; it holds no GitHub or Cloudflare credential, so it cannot publish).
- **Untracked data** (card file, embeddings, rules and strategy indexes; not `private/`,
  not `data/cache`) is copied once with rsync and again after a corpus refresh.
- **Results come back on a branch.** The box applies validated results in its own checkout
  on branch `jarvis`, committing only an allow-list of paths (`data/queue.jsonl`,
  `data/outclassed/`, `data/jarvis/`, new study files, log annotations). `manamap pilot
  jarvis sync` on the Mac pushes main, fetches `jarvis`, prints what is new, and merges on
  Sean's word. Append-only files merge by union; box-made queue items take ids from their
  own range so they cannot collide.
- **Sign-in:** a long-lived Claude Code token for his subscription, stored on the box
  readable by the worker's user only. To confirm before building: the current way to sign
  in headless on a subscription, and that the usage terms cover an unattended server.
- **The board reaches the box through an SSH tunnel** to the box's own `manamap serve`
  (bound to 127.0.0.1 there too). The Mac's `diagnostics.board()` gains a `remote` block,
  absent with a reason when the tunnel is down.

### 6. The board

New panels on `viz/jarvis.html`, all drawn from server figures, each with a `data-*`
hook for tests:

- **Threads:** per thread its state (running, idle, paused, out of allowance), last run,
  next task, runs and tokens today against the allowance, with pause and resume.
- **Activity:** the run log, newest first: thread, deck, agent, outcome, time, tokens;
  open one to read what it wrote. Failed and refused runs are shown, not hidden.
- **Queue:** `queue.ordered()` with state and age, plus the worker's next tasks; raise,
  suppress and kill call the existing `queue rank|kill`.
- **Findings:** the existing panel, now also fed by the box.
- **Metrics:** runs a day, tokens a day, share of replies that passed validation, response
  time against target, findings raised against findings acted on. Counts with their n; no
  composite score.

### Risks to state plainly

- A rented box holds a token for Sean's Claude account. Mitigations are above; the risk
  is not zero.
- Agents with web access read pages that can carry instructions. They get read-only tools,
  only validated JSON is recorded, and the box cannot publish.
- Subscription limits are shared: a busy night can slow Sean's morning. The allowance and
  the limit back-off bound it; they do not remove it.
- Unattended research can produce noise. Every thread's value is measured on the board
  (acted on against raised) and a thread that does not earn its tokens gets turned off.

## Build order (January, each slice a commit with `make test` passing)

1. **Runner, run log, allowance**, on the Mac, model stubbed in tests. `ask` moves onto it.
2. **Worker and the outclassed thread** (the cheapest and best-gated), run by hand with
   `--once` on the Mac on Sean's word.
3. **Board panels**: threads, activity, queue, metrics, on the fixture bench.
4. **The box**: setup script, data copy, `sync`, the tunnel, the remote block. First
   unattended night with one thread and a small allowance.
5. **The other three threads**, one at a time: queue, deck watch, card hunt.
6. **Docs and rules**: `docs/jarvis-background.md`, roadmap Epic 7, CLAUDE.md, the
   skills whose "never unasked" lines now point at the allowance.


## Verification (when built)

- Runner, allowance and each thread's planner: fast tests on the fixture bench with canned
  replies (good, malformed, fails its validator), each proven red by planting the bug:
  an over-allowance start is refused, an invalid reply writes nothing, an empty plan
  starts no run, a keep-list card is never proposed.
- Board panels: browser tests through `tests/kit/browser.py` with a `board()` built from a
  temp run log; `make test-browser` and `make site` (the audit must still refuse Jarvis
  pages and `data/jarvis`).
- The box: a dry run with the model stubbed, then one real outclassed batch of five on
  Sean's word, checked on the board and through `sync`.
- Nothing is pushed, deployed, rented or signed in without Sean's word.
