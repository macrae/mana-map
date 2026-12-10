# Mana Map — the commands you actually need.
#
# `make setup` exists because the one install constraint that will break your
# machine was, until now, prose in two files and enforced nowhere: llvmlite and
# numba must be installed BEFORE the project, or pacmap pulls numba itself and
# pip falls back to building LLVM from source. That is a twenty-minute detour
# ending in a compiler error, and nobody reads the sentence warning about it
# until afterwards.

VENV    := .venv
# RESOLVE the tools; do not assume a venv exists. CI installs into the runner's
# system Python and never makes one, so `make manuals` died on
# `/bin/sh: .venv/bin/manamap: not found` the first time the workflow ran. A
# conda user who installed with `pip install -e .` outside a venv hits the same
# wall. Present venv wins; PATH otherwise.
PY      := $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
PIP     := $(if $(wildcard $(VENV)/bin/pip),$(VENV)/bin/pip,pip)
MANAMAP := $(if $(wildcard $(VENV)/bin/manamap),$(VENV)/bin/manamap,manamap)
PYTEST  := $(PY) -m pytest
PORT    ?= 8000

# The 3.10 interpreter to build the venv from. Overridable, because plenty of
# people have 3.10 without having `python3.10` on PATH — this repo's own
# development venv is a conda build, so `make setup` would have refused to run on
# the machine that wrote it:
#
#   make setup PYTHON310=$$HOME/opt/miniconda3/envs/py310/bin/python3.10
#   make setup PYTHON310=$$(pyenv which python3.10)
PYTHON310 ?= python3.10

.DEFAULT_GOAL := help
.PHONY: jarvis nightly-install nightly-uninstall site deploy deploy-preview site-check help setup smoke impact-map regression-scoped test test-unit-isolated regression integration prepush prepush-full check-deck test-all test-browser test-fresh test-report serve artifacts clean check demo docs-sizes jobs reap

help:  ## Show this help
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[1m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Serve the map with no Python at all:"
	@echo "    python3 -m http.server $(PORT)   then open localhost:$(PORT)/viz/index.html"

$(VENV):
	@"$(PYTHON310)" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,10) else 1)' \
	  2>/dev/null || { \
	  echo "ERROR: no usable Python 3.10 at '$(PYTHON310)'."; \
	  echo "  This project needs 3.10 EXACTLY — PyTorch publishes no wheels for"; \
	  echo "  3.13+, and the pins target torch 2.2.2."; \
	  echo ""; \
	  echo "  Install one:   brew install python@3.10   |   pyenv install 3.10"; \
	  echo "  Already have one that isn't called python3.10 on PATH?"; \
	  echo "    make setup PYTHON310=/path/to/python3.10"; \
	  exit 1; }
	"$(PYTHON310)" -m venv $(VENV)

setup: $(VENV)  ## Create .venv and install everything, in the order that works
	@echo "==> llvmlite + numba FIRST (prebuilt wheels; pacmap would source-build LLVM)"
	$(PIP) install --quiet --upgrade pip
	$(PIP) install llvmlite==0.41.1 numba==0.58.1
	@echo "==> the project and its dev extras"
	$(PIP) install -e ".[dev]"
	@echo "==> chromium for the browser tests (one time, ~150 MB)"
	$(PY) -m playwright install chromium
	@echo ""
	@echo "Done. Try:  make test"

# PYTEST_ARGS lets CI ask for a skip report without a second full run. A bare
# `make test` is unchanged; CI passes `-rs` so a green run has to say what it
# did not check.
PYTEST_ARGS ?=

# ── THE THREE TIERS (docs/testing.md; `tests/conftest.py` assigns them) ─────────
# unit: no tracked data, ~1 min, the inner loop. regression: the tracked fleet and
# corpus, every producer re-run. integration: a real browser, Forge, and the pages
# rebuilding byte-identically. `prepush` runs the tiers the diff can break (below).
test:  ## THE UNIT TIER: no tracked data, ~1 min — the inner loop (a bare pytest)
	$(PYTEST) $(PYTEST_ARGS)

# THE COMMIT GATE (2026-11-21). The long tier went red three times in one day on
# things a minute finds: composed status files behind their inputs, derived deck
# artifacts left stale by a swap, a gate failing on one deck. Those two preflights
# run first and the unit tier after; the regression tier runs ONCE per push batch
# (`make prepush`), never per commit. Under three minutes on eight cores.
precommit:  ## THE COMMIT GATE: the core + the unit tests the change reaches (~25 s); restamp --check is the prepush preflight's
	$(PY) -m manamap.check_scope precommit

impact-map:  ## Rebuild the measured test-impact map (the unit tier under per-test coverage, ~2 min)
	rm -f .pytest_cache/manamap/.coverage-impact*
	COVERAGE_FILE=.pytest_cache/manamap/.coverage-impact $(PYTEST) --no-test-cache --cov=manamap \
		--cov-context=test --cov-report= $(PYTEST_ARGS)
	$(PY) -m manamap.test_impact --build .pytest_cache/manamap/.coverage-impact

# The proof that the unit tier IS one: the same tests against an EMPTY data dir.
# A unit test that fails or skips here reads tracked data and must be marked
# `regression` (tests/test_tiers.py holds the classifier to its rules).
test-unit-isolated:  ## The unit tier against an EMPTY data dir — proves it reads no tracked data
	@tmp=$$(mktemp -d) && MANAMAP_DATA_DIR=$$tmp $(PYTEST) --no-test-cache -p no:cacheprovider $(PYTEST_ARGS); \
		rc=$$?; rm -rf $$tmp; exit $$rc

# Two steps: everything parallel, then the fleet regen ALONE — it writes the tracked
# decks in place (snapshotted and restored), so nothing else may read them meanwhile.
REGRESSION_PARALLEL := -m "regression and not regen"
REGRESSION_SERIAL := -m regen -n0
regression:  ## THE REGRESSION TIER: the tracked fleet + corpus, every producer re-run
	$(PYTEST) $(REGRESSION_PARALLEL) $(PYTEST_ARGS)
	$(PYTEST) $(REGRESSION_SERIAL) $(PYTEST_ARGS)

# What `make prepush` runs: the parallel half alone. The fleet regen (~7-15 min,
# serial) belongs to `make regression` and `prepush-full` (2026-10-09, cycle time).
# CI does NOT run it — the test is `requires_data` and skips there; CI's determinism
# gate is `make artifacts` + `git diff --exit-code` (docs/testing.md, 2026-10-21). The
# model-stamp equality test rides the same `regen` marker since 2026-10-21, so a
# model edit in the pilot's loop never reds the push: an older stamp is a state.
smoke:  ## THE CORE: the must-never-break contracts (tests/core_contracts.py), ~20 s
	$(PYTEST) -m "core and unit" $(PYTEST_ARGS)

regression-scoped:  ## the regression tier, no regen, per-deck loops only for changed + representative decks (CI per push)
	$(PYTEST) $(REGRESSION_PARALLEL) -k "$$($(PY) -m manamap.check_scope keyword)" $(PYTEST_ARGS)

regression-prepush:  ## the regression tier WITHOUT the fleet regen (CI runs that on every push)
	$(PYTEST) $(REGRESSION_PARALLEL) $(PYTEST_ARGS)

integration:  ## THE INTEGRATION TIER: browser + Forge + the pages rebuild byte-identically
	$(MAKE) test-browser
	$(PYTEST) -m "integration and not browser" -n0 $(PYTEST_ARGS)
	$(MAKE) artifacts
	git diff --exit-code -- data/decks/ data/fleet/

# SCOPED BY THE DIFF (src/manamap/check_scope.py): every TRACKED changed path lands
# in an area — docs, decks, data, viz, agents, plugin, python — and the plan is the
# union of the tiers those areas can break: docs -> the doc guards; a deck -> its
# own checks; viz -> unit + browser; python -> unit + isolated + regression; the
# harness itself (this file, pyproject, conftest, config.py, CI) or an unrecognised
# path -> everything. Regression and browser run side by side when both are in.
# An untracked file is never a reason. CI runs the full suite on every push.
# Both held awake (`KEEPAWAKE`, below): a laptop that slept mid-browser-tier
# stalled a prepush at 21% and failed it on timeouts (2026-10-10).
prepush:  ## Before every push — the tiers the diff can break, by area (docs/testing.md)
	$(KEEPAWAKE) $(PY) -m manamap.check_scope prepush

# The escape hatch: everything, whatever the diff says. The same runner as `prepush`
# so the regression tier and the browser suite still share the wall clock.
prepush-full:  ## unit + its isolation proof + regression + browser, unconditionally
	$(KEEPAWAKE) $(PY) -m manamap.check_scope full

SLUG ?=
check-deck:  ## A deck's own checks while iterating on a list: make check-deck SLUG=edgar-vampires
	@test -n "$(SLUG)" || { echo "usage: make check-deck SLUG=<deck>"; exit 2; }
	$(PY) -m manamap.check_scope deck $(SLUG)

test-fresh:  ## unit + regression with nothing served from the cache — trust this one
	$(PYTEST) --no-test-cache
	$(PYTEST) --no-test-cache $(REGRESSION_PARALLEL)
	$(PYTEST) --no-test-cache $(REGRESSION_SERIAL)

# THE MEASURED REPORT (docs/testing.md). unit and regression, nothing from the
# cache, under coverage, each recorded with `--record-run`; a failing tier still
# records (its exit status is in the report) and `record` then exits non-zero.
# Coverage costs time, so these walls compare only with other `test-report` walls.
REPORT_RAW := .pytest_cache/suite-report
# A MEASURED RUN MUST NOT SLEEP. The first report under the three tiers ran on a
# laptop that idled into sleep at 13:27 and crawled through DarkWakes for 1h50m —
# every wall and per-test duration would have counted the sleep. `caffeinate -i`
# (macOS) holds the machine awake for exactly the command it wraps; elsewhere it
# expands to nothing.
KEEPAWAKE := $(if $(shell command -v caffeinate 2>/dev/null),caffeinate -i,)
# DEFAULT: the unit tier alone, ~1-2 min — a report is something to ask for, not
# wait on. FULL=1 adds the regression tier (both steps, ~25 min): run that in the
# background when the baseline itself is the question.
COV := COVERAGE_FILE=$(REPORT_RAW)/.coverage
test-report:  ## The unit tier uncached + coverage -> data/test_reports/ (~2 min); FULL=1 adds regression
	rm -rf $(REPORT_RAW) && mkdir -p $(REPORT_RAW)
	-$(COV) $(KEEPAWAKE) $(PYTEST) --no-test-cache --record-run=$(REPORT_RAW)/unit.json \
		--cov=manamap --cov-report=json:$(REPORT_RAW)/coverage-unit.json
ifdef FULL
	-$(COV) $(KEEPAWAKE) $(PYTEST) --no-test-cache $(REGRESSION_PARALLEL) \
		--record-run=$(REPORT_RAW)/regression.json --cov=manamap --cov-append --cov-report=
	-$(COV) $(KEEPAWAKE) $(PYTEST) --no-test-cache $(REGRESSION_SERIAL) \
		--record-run=$(REPORT_RAW)/regression.regen.json \
		--cov=manamap --cov-append --cov-report=json:$(REPORT_RAW)/coverage.json
endif
	$(PY) -m manamap.suite_report record $(REPORT_RAW)

# BROWSER_WORKERS: four Chromiums alone; `prepush` passes 2 when the suite shares
# the machine with the regression tier's `-n auto` (src/manamap/check_scope.py).
BROWSER_WORKERS ?= 4
test-browser:  ## The playwright suite: the behaviour core per page + the feature files (~2.5 min; needs `make setup`)
	$(PYTEST) -m "browser" -n $(BROWSER_WORKERS)
# The serial phase (`-m "browser and serial_only" -n0`) is gone (2026-11-22): its one test
# was a wall-clock render budget, cut with the rest of the timing tests in the behaviour
# core, and an empty selection exits 5. A new wall-clock test does not belong here.

test-all: test-fresh test-unit-isolated integration  ## Every tier, uncached — what CI runs across its jobs

check: prepush  ## Alias for `make prepush` — what to run before opening a PR

serve:  ## Serve the map, the deck pages and the handbooks (PORT=8000 by default)
	@echo "  bench     http://localhost:$(PORT)/viz/workbench.html   <- start here"
	@echo "  atlas     http://localhost:$(PORT)/viz/index.html"
	@echo "  a deck    http://localhost:$(PORT)/viz/deck.html?deck=heliod"
	python3 -m http.server $(PORT)

jarvis:  ## Start a Claude Code session that is Jarvis until you exit (tools/jarvis)
	@tools/jarvis

# THE PUBLIC SITE (2026-12-09): the card viewer and its data, nothing else, built for
# seanmacrae.com/manamap/. `site` builds and audits dist/manamap/ (src/manamap/site.py);
# `site-check` HEADs every shipped file at SITE_URL. The host is an assets-only Cloudflare
# Worker routed at /manamap (wrangler.toml). BOTH deploy targets send files to Cloudflare:
# run them only on the pilot's word (docs/hosting.md).
SITE_URL   ?= https://seanmacrae.com
NIGHTLY_PLIST := $(HOME)/Library/LaunchAgents/com.manamap.nightly.plist

nightly-install:  ## Schedule `manamap pilot nightly --notify` daily at 06:30 (launchd; a STANDING job — ask first)
	mkdir -p .progress $(dir $(NIGHTLY_PLIST))
	sed 's#__REPO__#$(CURDIR)#g' tools/launchd/com.manamap.nightly.plist > $(NIGHTLY_PLIST)
	launchctl bootout gui/$$(id -u) $(NIGHTLY_PLIST) 2>/dev/null || true
	launchctl bootstrap gui/$$(id -u) $(NIGHTLY_PLIST)
	@echo "scheduled: $(NIGHTLY_PLIST) (log: .progress/nightly.log)"

nightly-uninstall:  ## Remove the nightly launchd job
	launchctl bootout gui/$$(id -u) $(NIGHTLY_PLIST) 2>/dev/null || true
	rm -f $(NIGHTLY_PLIST)

site:  ## Build the public site into dist/manamap/: the card viewer and its five data files, audited
	$(PY) -m manamap.site

deploy-preview: site  ## Upload the built viewer as a Worker version that takes NO traffic (a preview URL); ask before running
	npx wrangler versions upload

deploy: site  ## Build and send the viewer LIVE at seanmacrae.com/manamap/; ask before running
	npx wrangler deploy

site-check:  ## Every file in dist/ answers 200 at SITE_URL (run after a deploy)
	$(PY) -m manamap.site check $(SITE_URL)

artifacts:  ## Rebuild the version lists, the deck manifest and the fleet artifact (deterministic; should be a no-op)
# CI's DETERMINISM GATE: rebuild, then `git diff --exit-code -- data/decks/ data/fleet/`.
# It was `make manuals` and also re-rendered every handbook page under `manuals/p/`;
# the rendered handbook was RETIRED on 2026-11-22 — the deck page is the one place a
# deck is read — so the target lost the pages and its name.
# THE VERSION LISTS: `versions.json` is a git walk and is TRACKED, so it has to be
# regenerated by the same command that checks it — otherwise the gate is comparing
# against something nobody rebuilt.
	@for slug in $$(ls data/decks | grep -v '^index.json$$'); do \
	  test -f data/decks/$$slug/decklist.txt \
	    && $(MANAMAP) pilot deck-version $$slug list --write >/dev/null \
	    && echo "    versions.json  $$slug"; \
	done
	$(MANAMAP) pilot build-index
# THE FLEET ARTIFACT (2026-10-18): profiles across every deck, read from the files
# above, so it is rebuilt LAST and the same byte-diff gate covers data/fleet/.
	$(MANAMAP) pilot fleet-analytics --write

demo:  ## Rebuild everything the demo shows, then serve it. Run before presenting.
	@echo "==> the deck manifest (which decks exist, which are locked, what each has)"
	$(MANAMAP) pilot build-index
	@echo "==> the composed workbench view for every deck with cards"
	@for slug in $$(ls data/decks | grep -v '^index.json$$'); do \
	  test -f data/decks/$$slug/cards.json && $(MANAMAP) pilot deck-info $$slug --write >/dev/null \
	    && echo "    info.json  $$slug"; \
	done
	@echo '==> the version lists, the manifest and the fleet artifact (a git walk; tracked)'
	@$(MAKE) --no-print-directory artifacts
	@$(MANAMAP) pilot build-index
	@echo ""
	@echo "  Workbench   http://localhost:$(PORT)/viz/workbench.html   <- START HERE"
	@echo "  A deck      http://localhost:$(PORT)/viz/deck.html?deck=edgar-vampires"
	@echo "  The atlas   http://localhost:$(PORT)/viz/index.html"
	@echo ""
	@echo "  DO NOT run 'simulate' or 'experiment' while presenting - Forge saturates"
	@echo "  every core and the browser stops responding mid-click."
	@echo ""
	@# A server already on this port makes `python -m http.server` die with a
	@# traceback, which is the last thing anyone needs five minutes before
	@# presenting. Say what is happening instead: the pages are already served.
	@if lsof -ti :$(PORT) >/dev/null 2>&1; then \
	  echo "  Something is already serving port $(PORT) — everything above is"; \
	  echo "  rebuilt and live at those URLs. Nothing more to do."; \
	  echo "  (To restart it: kill \`lsof -ti :$(PORT)\` then make demo)"; \
	else \
	  python3 -m http.server $(PORT); \
	fi

# One heavy job at a time (src/manamap/jobs.py; the PreToolUse hook in
# .claude/settings.json refuses a second). A stopped background task can leave its
# children running — `train-ability` crawled for 8 h on 2026-10-29 — so after a stop,
# `make reap` kills whatever launchd adopted.
jobs:  ## What suite, pipeline step, xdist worker, headless browser or server is running
	@$(PY) -I src/manamap/jobs.py list

reap:  ## Kill the ORPHANS among them (parent died); a process with a live parent is left
	@$(PY) -I src/manamap/jobs.py reap

docs-sizes:  ## Re-derive the size column in docs/README.md (run after editing a doc)
	@$(PY) tools/docs_index_sizes.py

clean:  ## Drop caches and bytecode. Never touches data/.
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -not -path "./$(VENV)/*" -exec rm -rf {} +
