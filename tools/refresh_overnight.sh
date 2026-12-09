#!/bin/bash
# The corpus refresh's HEAVY HALF, unattended (roadmap Phase 1 C, 2026-12-09).
#
# `/refresh-corpus` sections 1, 2 and 2b: preflight, `manamap run` (~35 min) and the
# CardBERT retrain and its re-projection (~2 h 10 min on 2026-10-10). The judgment half —
# the gates, the region names, the doc sweep, DATA_VERSION, the cache pass, the commit —
# is the next session's, by the runbook, and is NOT done here.
#
# Detached and held awake (the runbook's lessons: a background shell is reaped at ~2 h,
# and the Mac must not sleep mid-retrain):
#     tools/refresh_overnight.sh            # detaches itself, prints the log path
# Watch:  tail -f data/.refresh/run.log     Stop:  kill $(cat data/.refresh/pid)
set -u
cd "$(dirname "$0")/.."
OUT=data/.refresh
mkdir -p "$OUT"

if [ "${REFRESH_CHILD:-}" != "1" ]; then
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "refusing: the tree has uncommitted changes — the run rewrites ~13 tracked files"
    git status --short --untracked-files=no
    exit 1
  fi
  if pgrep -f "manamap (run|train|pilot simulate|pilot regen)" >/dev/null; then
    echo "refusing: another heavy job is running (one heavy job at a time)"; exit 1
  fi
  REFRESH_CHILD=1 nohup caffeinate -i python3 -c \
    'import os,sys; os.setsid(); os.execvp("bash",["bash",sys.argv[1]])' "$(pwd)/tools/refresh_overnight.sh" \
    > "$OUT/run.log" 2>&1 < /dev/null &
  echo $! > "$OUT/pid"
  echo "corpus refresh started (pid $(cat "$OUT/pid")); log: $OUT/run.log"
  exit 0
fi

export PYTHONUNBUFFERED=1
MM=.venv/bin/manamap
step() {
  echo; echo "=== $(date '+%F %T') $*"
  if ! "$@"; then
    echo "=== $(date '+%F %T') FAILED: $*"
    echo "FAILED: $*" > "$OUT/status"
    exit 1
  fi
}
echo "RUNNING" > "$OUT/status"
$MM eval-embeddings > "$OUT/eval-before.txt" 2>&1 || echo "(baseline eval failed; see $OUT/eval-before.txt)"
cp data/.download-meta.json "$OUT/download-meta-before.json" 2>/dev/null || true
step $MM pilot download-rulings
step $MM run
step $MM span-cache --force
step $MM train-cardbert
step $MM reduce --space cardbert
step $MM cluster-regions --space cardbert
step $MM export --space cardbert
step $MM viz-index --space cardbert
step $MM eval-embeddings
echo "DONE $(date '+%F %T')" > "$OUT/status"
echo; echo "=== DONE — next: /refresh-corpus §3 onward (gates, region names, sweep, DATA_VERSION, cache pass)"
