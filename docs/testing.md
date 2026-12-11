# Testing

Three commands. Nothing chooses a subset for you.

```bash
make test           # FAST: every test that needs no real deck and no corpus. Before every commit.
make full           # BEFORE A PUSH: the preflight, the fast tests, then the slow ones
                    #   (the real decks, the corpus).
make test-browser   # BROWSER: the pages driven in a real Chromium.
```

And the plain pytest forms behind them:

```bash
.venv/bin/pytest -n0 -k NAME              # one test, no worker startup
.venv/bin/pytest -n0 tests/test_x.py      # one file
.venv/bin/pytest --lf                     # only what failed last time
.venv/bin/pytest -m forge                 # ONE real Forge game (needs ~/.mana-map/forge)
.venv/bin/pytest -m regen -n0             # the fleet regen, alone: it rewrites the real decks in place
make check-deck SLUG=x                    # one deck's own files, while its list is moving
make test-report                          # counts, time and coverage -> data/test_reports/
```

A bare `pytest` is `make test`: `addopts` in `pyproject.toml` carries
`-m unit -n auto --dist worksteal`.

**Counts and runtimes are not written in this file by hand.** `make test-report` measures
them and the block under "The measured report" is generated from the latest full report.
The dated record of how the suite got here is [`history/testing-log.md`](history/testing-log.md).

## What changed on 2026-12-10

The suite had five overlapping ways of deciding which tests to run: a tier guessed from
what a test touched, eleven change areas chosen from the diff, a coverage map, a list of
"core" tests, and a cache that skipped a test whose inputs had not moved. They are gone,
with the ten test files that tested them. What replaced them:

- **A test's tier is the mark written on it.** No mark means fast. `@pytest.mark.regression`
  means it reads the real decks or the corpus, or is slow. `browser`, `forge` and `network`
  mean an outside system. `tests/conftest.py` reads the marks and does nothing else.
- **`make full` starts with a preflight** (`python -m manamap.preflight`): the five things
  that used to fail fifteen minutes in, asked in about a minute. An untracked deck folder,
  a live-deck card Forge's AI will never cast, a composed status file behind its inputs, a
  deck whose own gates fail, an open branch staged after it was measured.
- **Every commit runs every fast test.** There is no "tests this change reaches".

## What a test is here

A test **calls production code with an input it builds itself and checks what the code
did**. It does not:

- read a source file, a doc, a charter or a stylesheet and search the text;
- compare page or terminal wording to a sentence written in the test;
- pin a hash, a simulated figure or a corpus count to a literal;
- re-run a producer over one of the pilot's real decks and compare bytes;
- test the test tooling.

When you write one:

- **Prove it by planting the bug.** Revert the line, blind the channel, watch the test
  fail, put the line back. A check never seen to fail proves nothing.
- **Assert behaviour, not a figure.** A pinned simulated number moves whenever anything
  else does. Assert the difference the test exists for.
- **A corpus count is a band** (`conftest.assert_corpus_count`), never an exact number.
- **A loop over a possibly-empty collection needs `assert checked >= N`.**
- **Wait for the condition, never for a timer** (browser). `open_page` waits for the page
  to say it is idle; the viewer tests run with reduced motion and wait for stillness.
- **Never leave the repository changed.** Write to `tmp_path`, or to a copy of the bench.
- **Import `conftest`, never `tests.conftest`.**

## The kit (`tests/kit/`)

| file | gives you |
|---|---|
| `kit/bench.py` | `bench` and `bench_copy`: a small bench the tests own. Two frozen lists in `tests/fixtures/decks/` (a 100-card Commander deck, `fixture-wheels`, and a 60-card list, `fixture-sixty`); everything else is built by the real producers into a temp folder in a few seconds. `bench` is shared and read-only; `bench_copy` is yours to write to. |
| `kit/browser.py` | `open_page(browser, viz_server, path, data=bench, files=…, api=…)`: one way to open a bench page. It records page errors, turns animation off, serves the fixture bench, answers `/api` from a dict and fails on a call nobody mocked. |
| `kit/agents.py` | `Loop`: a Jarvis loop with no model. A saved agent reply (`tests/fixtures/agents/`) goes through the real route, the real check on the reply, the study and the gate on the call. |

A test that needs a deck should use the fixture bench, not one of the pilot's decks. The
pilot's decks change every week and a test tied to one changes with them.

## The slow tests and the real decks

About 1,700 tests still carry `@pytest.mark.regression`, most of them gated on a real deck
or the corpus by one of these (each skips, with the command that builds what is missing):

| gate | needs | build it with |
|---|---|---|
| `requires_data` | `embeddings.npy` | `manamap run` |
| `requires_corpus` | `cards.csv` | `manamap download && manamap extract` |
| `requires_rules` | the rules index | `manamap pilot download-rules && manamap pilot build-rules-db` |
| `requires_rulings` | the rulings dump | `manamap pilot download-rulings` |
| `requires_deck` | `data/decks/goblin-storm/cards.json` | `manamap pilot fetch-deck goblin-storm` |
| `requires_strategy` | the strategy index | `manamap pilot build-strategy-db` |
| `requires_roles` | `card_roles.json` | `manamap card-roles` |
| `requires_branch` | any branch on the branch deck | `manamap pilot deck-branch <slug> new …` |

**A gate does not set the tier.** A test that carries one must also carry
`@pytest.mark.regression`, or it runs in the fast tests wherever the data happens to exist.
CI checks this from the outside: it runs the fast tests against an empty data folder.

These are being moved onto the fixture bench test by test (January 2027 work). The
byte-for-byte freshness tests over the real decks (`test_pilot_artifact_freshness.py`) go
when that is done; until then run them through `make full` or `make check-deck`, never as
a bare `pytest` of that file. Whether the real decks' committed files are current is asked
in one place: the nightly CI run rebuilds them and diffs.

## One heavy job at a time

On eight cores one `make full` is the whole machine. On 2026-10-29 a suite ran from the
main thread and from subagents at once beside a retrain; the load average reached 47 and a
four-minute training step took eight hours.

- **The guard.** `.claude/settings.json` runs `src/manamap/jobs.py hook` before every Bash
  call, subagents' included. A heavy command (`make test`, `make full`, `make test-browser`,
  a parallel pytest, a pipeline compute step, `regen` / `simulate` / `experiment` /
  `scenario-ab`) beside a running heavy job is refused, naming the job. `pytest -n0` is not
  heavy. It fails open. `MANAMAP_ALLOW_CONCURRENT=1` in the command overrides it.
- **After a stop.** `make jobs` lists what is running and marks orphans; `make reap` kills
  the orphans only.
- **Never edit source while a suite or a regen is running.** The run reads a mix of both.
- **Watching a run.** Every pytest run writes `.progress/pytest-<pid>.json` through
  `manamap.progress`, which the job-band plugin draws above the prompt.
  `MANAMAP_NO_PROGRESS=1` turns it off. After editing the plugin, `claude plugin test
  tools/claude-plugins/job-band` checks it.

## The measured report (`make test-report`)

`make test-report` runs the fast tests under coverage and records every test
(`tests/report_plugin.py`); `FULL=1` adds the slow ones. `python -m manamap.suite_report
record` folds the run into a dated, tracked report in `data/test_reports/`, `diff` compares
the latest two of the same scope, and `render --write-docs` rewrites the block below from
the latest FULL report. The `/test-report` skill runs it end to end. Coverage costs time, so
these walls compare only with each other.

<!-- suite-report:begin (generated by `python -m manamap.suite_report render --write-docs`; do not edit) -->

Measured 2026-10-05 at `71014751`, 8 CPUs, Python 3.10.0, by `make test-report` — the tracked record is `data/test_reports/2026-10-05-71014751.json`.

| tier | collected | passed | skipped | xfailed | failed | wall | in tests |
|---|---:|---:|---:|---:|---:|---:|---:|
| unit (uncached, under coverage) | 2,515 | 2,513 | 2 | 0 | 0 | **1:06** | 4:36 |
| regression (uncached, under coverage) | 1,664 | 1,651 | 10 | 3 | 0 | **38:19** | 173:25 |

Line coverage: the unit tier alone **56.6%**; both measured tiers **76.0%** of 30,805 statements in `src/manamap/` (7,387 never run).

The five slowest tests: `test_every_tracked_simulation_run_passes_its_validator[edgar-vampires]` 356s; `test_net_change_matches_a_fresh_run[goblin-storm@copy-burst-v1]` 268s; `test_net_change_matches_a_fresh_run[edgar-vampires@drain-v1]` 204s; `test_a_procedure_page_names_only_cards_the_deck_runs` 174s; `test_futility_stops_only_when_the_asked_for_effect_is_excluded` 163s.

<!-- suite-report:end -->

## Continuous integration (`.github/workflows/test.yml`)

- **Every push and PR:** the fast tests; the fast tests again against an empty data folder;
  the slow tests (corpus gates skip, there is no corpus there); the browser suite in its own job.
- **Nightly:** all of that, plus the fleet regen alone, plus every generated file rebuilt
  and diffed against what is committed.
- **Weekly:** the corpus is downloaded and every corpus gate runs.
- Forge has no engine in CI and stays local.
