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
.PHONY: jarvis nightly-install nightly-uninstall site deploy deploy-preview site-check help setup test full check-deck test-browser test-report serve artifacts clean demo docs-sizes jobs reap

help:  ## Show this help
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[1m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Serve the map with no Python at all:"
	@echo "    python3 -m http.server $(PORT)   then open localhost:$(PORT)/viz/workbench.html"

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

# ── THE THREE COMMANDS (docs/testing.md) ────────────────────────────────────────
# A test is fast unless its own mark says otherwise (`tests/conftest.py`). Nothing
# chooses a subset for you: no change areas, no coverage map, no pass cache.
#
#   make test          every fast test: no real deck, no corpus. Before every commit.
#   make full          before a push: the preflight, then the fast tests and the ones
#                      that read the real decks and the corpus.
#   make test-browser  the pages in a real browser.
test:  ## FAST: every test that needs no real deck or corpus. Before every commit.
	$(PYTEST) $(PYTEST_ARGS)

# `not regen`: the fleet regen rewrites the tracked decks in place and runs alone
# (`.venv/bin/pytest -m regen -n0`); the nightly CI run is where it is asked.
KEEPAWAKE := $(if $(shell command -v caffeinate 2>/dev/null),caffeinate -i,)
SLOW := -m "regression and not regen"
full:  ## BEFORE A PUSH: the preflight, the fast tests, then the real decks and the corpus
	$(PY) -m manamap.preflight
	$(KEEPAWAKE) $(PYTEST) $(PYTEST_ARGS)
	$(KEEPAWAKE) $(PYTEST) $(SLOW) $(PYTEST_ARGS)

BROWSER_WORKERS ?= 4
test-browser:  ## BROWSER: the pages driven in a real Chromium (needs `make setup`)
	$(KEEPAWAKE) $(PYTEST) -m "browser" -n $(BROWSER_WORKERS)

# Not a fourth way to run the suite: one deck's own files checked while its list moves.
SLUG ?=
DECK_TESTS := tests/test_pilot_tracked_artifacts_validate.py tests/test_pilot_artifact_freshness.py \
	tests/test_pilot_deck_branch.py tests/test_pilot_validate_branch.py tests/test_pilot_deck_manifest.py \
	tests/test_pilot_deck_versions.py tests/test_pilot_deck_status.py tests/test_pilot_deck_info.py \
	tests/test_pilot_commit_protocol.py
check-deck:  ## One deck's own checks while iterating on its list: make check-deck SLUG=edgar-vampires
	@test -n "$(SLUG)" || { echo "usage: make check-deck SLUG=<deck>"; exit 2; }
	$(PYTEST) -o addopts= -q -n auto -m "not regen" -k "$(SLUG) or not ($(shell ls data/decks | grep -v '\.' | tr '\n' ' ' | sed 's/ *$$//; s/ / or /g'))" $(DECK_TESTS)

# THE MEASURED REPORT (docs/testing.md): the fast tests under coverage, every test
# recorded; a failing run still records and `record` then exits non-zero. Coverage
# costs time, so these walls compare only with other `test-report` walls. Held awake:
# a laptop that slept mid-run once counted the sleep in every duration. FULL=1 adds
# the slow tests (~25 min).
REPORT_RAW := .pytest_cache/suite-report
COV := COVERAGE_FILE=$(REPORT_RAW)/.coverage
test-report:  ## The fast tests under coverage -> data/test_reports/ (~3 min); FULL=1 adds the slow ones
	rm -rf $(REPORT_RAW) && mkdir -p $(REPORT_RAW)
	-$(COV) $(KEEPAWAKE) $(PYTEST) --record-run=$(REPORT_RAW)/unit.json \
		--cov=manamap --cov-report=json:$(REPORT_RAW)/coverage-unit.json
ifdef FULL
	-$(COV) $(KEEPAWAKE) $(PYTEST) $(SLOW) \
		--record-run=$(REPORT_RAW)/regression.json --cov=manamap --cov-append \
		--cov-report=json:$(REPORT_RAW)/coverage.json
endif
	$(PY) -m manamap.suite_report record $(REPORT_RAW)

serve:  ## Serve the map, the deck pages and the handbooks (PORT=8000 by default)
	@echo "  bench     http://localhost:$(PORT)/viz/workbench.html   <- start here"
	@echo "  map       http://localhost:$(PORT)/viz/map.html"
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

nightly-install:  ## Schedule `manamap pilot nightly --catch-up --notify` daily at 01:00 (launchd; a STANDING job — ask first)
	mkdir -p .progress $(dir $(NIGHTLY_PLIST))
	sed 's#__REPO__#$(CURDIR)#g' tools/launchd/com.manamap.nightly.plist > $(NIGHTLY_PLIST)
	launchctl bootout gui/$$(id -u) $(NIGHTLY_PLIST) 2>/dev/null || true
	launchctl bootstrap gui/$$(id -u) $(NIGHTLY_PLIST)
	@echo "scheduled: $(NIGHTLY_PLIST) (log: .progress/nightly.log)"

nightly-uninstall:  ## Remove the nightly launchd job
	launchctl bootout gui/$$(id -u) $(NIGHTLY_PLIST) 2>/dev/null || true
	rm -f $(NIGHTLY_PLIST)

site:  ## Build the public site into dist/manamap/: the card viewer and its six data files, audited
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
	@echo "  The map     http://localhost:$(PORT)/viz/map.html"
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

clean:  ## Drop caches and bytecode. Never touches data/.
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -not -path "./$(VENV)/*" -exec rm -rf {} +
