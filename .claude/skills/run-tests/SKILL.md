---
name: run-tests
description: Run the Mana Map test suite and interpret results. Use before commits, after refactors, and after pipeline runs.
---

# Run the tests

Three commands (docs/testing.md). Nothing chooses a subset for you.

```bash
make test                 # FAST: every test that needs no real deck or corpus. Before every commit.
make full                 # BEFORE A PUSH: the preflight, the fast tests, then the slow ones
make test-browser         # BROWSER: the pages in a real Chromium
```

```bash
.venv/bin/pytest -n0 -k NAME          # one test, no worker startup
.venv/bin/pytest -n0 tests/test_x.py  # one file
make check-deck SLUG=x                # one deck's own files while its list is moving
make test-report                      # counts, time, coverage (FULL=1: + the slow tests) -> /test-report
.venv/bin/pytest -m forge             # ONE real Forge game (needs ~/.mana-map/forge; opt-in)
make jobs / make reap                 # what is running; kill orphans after a stop
```

One heavy job at a time: a hook refuses a second suite, regen or Forge run. Never edit
source while a suite runs.

## Interpreting results

- **A test's tier is the mark written on it.** No mark is fast; `@pytest.mark.regression`
  reads the real decks or the corpus; `browser` / `forge` / `network` need an outside system.
- **Data-gated tests skip** on a fresh clone (`requires_data` / `requires_corpus` /
  `requires_rules` / `requires_rulings` / `requires_deck` / `requires_strategy` /
  `requires_roles` / `requires_branch`), each naming the command that builds what is
  missing. A *failure* on a developed checkout usually means `data/` artifacts are mutually
  inconsistent (a partial pipeline run): re-run the pipeline from the changed step, never
  edit the test.
- **`make full` stops at its preflight** when a deck folder is untracked, a status file is
  behind its inputs, a deck's own gate fails or a branch was staged after its measurement.
  It prints the command that fixes each.
- **Never run the freshness file or `-m regression` as a bare `pytest`**: go through
  `make full` or `make check-deck`. `pytest -m regen -n0` rewrites the real decks in place
  and runs alone.
- **A strict xfail is a stated goal, not a broken test**: its reason names where the issue
  is tracked.
- The suite honours `MANAMAP_DATA_DIR`. The browser suite needs `playwright install chromium`.

## Writing a test

A test calls production code with an input it builds itself and checks what the code did.
Use the kit: `tests/kit/bench.py` (a fixture bench: `bench`, `bench_copy`),
`tests/kit/browser.py` (`open_page`), `tests/kit/agents.py` (a Jarvis loop with no model).
Prove a new test by planting the bug it guards. The rest is in `docs/testing.md`.
