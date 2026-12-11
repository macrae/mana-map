"""The checks `make full` runs before the tests: what fails in a minute, not in fifteen.

Each of these is a thing the slow tests would also catch, a quarter of an hour in. They
are asked first, in order, and the first one that fails stops the run with the command
that fixes it:

1. a deck folder under `data/decks/` with no tracked file (tests read the disk, CI reads
   git, so an uncommitted brew passes here and fails there);
2. a live-deck card Forge's AI will never cast that `unflag.txt` does not name;
3. a composed status file behind its inputs (`manamap pilot restamp --check`);
4. a deck whose own gates fail (`manamap pilot deck-status --all --live`);
5. an open branch staged after it was measured (`validate-net-change`).

    python -m manamap.preflight        # exit 0 to go on

This is all that is left of `check_scope.py` (removed 2026-12-10), which also chose
which tests a change had to pass. Nothing chooses now: `make test` runs every fast test.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DECKS = REPO / "data" / "decks"


def untracked_decks(decks=DECKS, repo=REPO):
    """Deck directories with NO tracked file."""
    done = subprocess.run(["git", "ls-files", "-z", "--", "data/decks"], cwd=repo,
                          capture_output=True, text=True)
    if done.returncode:
        return []
    tracked = {p.split("/")[2] for p in done.stdout.split("\0") if p.count("/") >= 3}
    return sorted(d.name for d in decks.iterdir() if d.is_dir() and d.name not in tracked)


def unflagged_cards():
    """`[(slug, card, stem)]`: live-deck cards carrying Forge's `AI:RemoveDeck:All` that
    `unflag.txt` does not name. Empty when the Forge scripts are not installed."""
    from manamap.sim import forge_cards, forge_pilot
    if not forge_cards.installed():
        return []
    return forge_pilot.unflag_candidates()


def _pilot(*args):
    return subprocess.run([sys.executable, "-m", "manamap.cli", "pilot", *args],
                          cwd=REPO, capture_output=True, text=True)


def run():
    """An exit code: 0 to go on."""
    loose = untracked_decks()
    if loose:
        print(f"PREFLIGHT: untracked deck folders {', '.join(loose)}. The tests read them from "
              "disk. Commit them (`git add data/decks/<slug>`) or move them out of data/decks/.")
        return 3
    flagged = unflagged_cards()
    if flagged:
        for slug, name, stem in flagged:
            print(f"    {slug}: {name}  ({stem})")
        print("PREFLIGHT: live-deck card(s) Forge's AI will never cast (AI:RemoveDeck:All) that "
              "data/forge_overrides/unflag.txt does not name. Add each stem to unflag.txt, run "
              "`manamap pilot forge-install --generate`, commit the list and the new scripts.")
        return 4
    print("  preflight: the composed status files (manamap pilot restamp --check)")
    done = _pilot("restamp", "--check")
    if done.returncode:
        print(done.stdout[-2000:] + done.stderr[-1000:])
        print("PREFLIGHT FAILED: run `manamap pilot restamp`, commit, retry")
        return done.returncode
    print("  preflight: every live deck's gates (manamap pilot deck-status --all --live)")
    done = _pilot("deck-status", "--all", "--live")
    if done.returncode:
        print(done.stdout[-2000:] + done.stderr[-1000:])
        print("PREFLIGHT FAILED: a deck's gate fails (`manamap pilot deck-status --all`)")
        return done.returncode
    from manamap.pilot.restamp import targets
    for slug, branch in targets("net_change.json"):
        if not branch:
            continue
        done = _pilot("validate-net-change", slug, "--branch", branch)
        if done.returncode:
            print(done.stdout + done.stderr)
            print(f"PREFLIGHT FAILED: {slug}@{branch} was staged after its measurement. "
                  f"`manamap pilot net-change {slug} --branch {branch} --write`")
            return done.returncode
    print("  preflight: passed")
    return 0


if __name__ == "__main__":
    sys.exit(run())
