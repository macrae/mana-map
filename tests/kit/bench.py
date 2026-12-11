"""A bench the tests own: a fixed list, and every derived file built by the real producers.

`tests/fixtures/decks/` holds only what a person writes for a deck: the decklist, its card
data and its goldfish declaration: a Jeskai wheels Commander list and a 60-card Elves
list, both frozen on 2026-12-10. `build()`
copies that into an empty data folder and runs the producers over it in a fresh process, so
`goldfish_metrics.json`, `mana_analysis.json`, `info.json` and the manifest are whatever
TODAY's code writes. Nothing here reads `data/decks/`: a test on this bench does not move
when the pilot changes a real deck, and it cannot go stale against the code.

    def test_x(bench):                 # session-wide, READ ONLY
        info = json.loads((bench / "decks" / SLUG / "info.json").read_text())

A test that writes takes `bench_copy` (its own copy, a fraction of a second).
The producers that need the 35,000-card corpus (bracket, deck-map, benchmark) are not run.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "decks"
SLUG = "fixture-wheels"      # a 100-card Commander deck, on the bench (no paper lock)
SIXTY = "fixture-sixty"      # a 60-card Modern list: the goldfish is not modelled for it
BRANCH = "tune-v1"           # an open branch on SLUG: one swap staged and measured
SWAP = ("Arcane Signet", "Mind Stone")
GAMES = 300          # enough for every figure to exist; no test may assert its value

_BUILD = """
import hashlib, json, sys
from pathlib import Path
from manamap import cli
from manamap.pilot import goldfish
from manamap.pilot.common import deck_dir
slug, sixty, games, branch, out, into, card = sys.argv[1:8]
games = int(games)

def pilot(*argv):
    sys.argv = ["manamap", "pilot", *argv]
    try:
        cli.main()
    except SystemExit as e:
        if e.code not in (None, 0):
            raise

doc = goldfish.run(slug, iterations=games, seed=7, quiet=True, _band=False)
with open(deck_dir(slug) / "goldfish_metrics.json", "w") as f:
    json.dump(doc, f, indent=2, sort_keys=True, ensure_ascii=False); f.write("\\n")
pilot("mana-analysis", slug)
pilot("mana-analysis", sixty)

# THE BRANCH: opened and staged by the real commands. Its cards.json is the deck's with
# the one card swapped for a frozen record, because fetching a card needs the network.
pilot("deck-branch", slug, "new", branch, "--kind", "upgrade",
      "--why", "a second rock that draws", "--intent", "more cards late")
pilot("deck-branch", slug, "stage", branch, "--out", out, "--in", into, "--why", "draws a card late")
home = deck_dir(slug, branch)
cards = json.loads((deck_dir(slug) / "cards.json").read_text())
record = json.loads(Path(card).read_text())
cards["cards"] = [record if c["name"] == out else c for c in cards["cards"]]
cards["decklist_sha256"] = hashlib.sha256((home / "decklist.txt").read_bytes()).hexdigest()
(home / "cards.json").write_text(json.dumps(cards))
pilot("net-change", slug, "--branch", branch, "--iterations", str(games), "--write")

pilot("deck-info", slug, "--write")
pilot("deck-info", sixty, "--write")
pilot("build-index")
"""


def build(root: Path, games: int = GAMES) -> Path:
    """Copy the fixture decks into `root/decks` and build their derived files there."""
    shutil.copytree(FIXTURES, root / "decks")
    shutil.copy(FIXTURES.parent / "card_roles.json", root / "card_roles.json")
    env = dict(os.environ, MANAMAP_DATA_DIR=str(root), MANAMAP_NO_DAEMON="1",
               MANAMAP_NET_OFFLINE="1")
    proc = subprocess.run([sys.executable, "-c", _BUILD, SLUG, SIXTY, str(games), BRANCH, *SWAP,
                           str(FIXTURES.parent / "cards" / "mind-stone.json")], env=env,
                          capture_output=True, text=True)
    assert proc.returncode == 0, f"the fixture bench did not build:\n{proc.stdout}\n{proc.stderr}"
    return root


@pytest.fixture(scope="session")
def bench(tmp_path_factory) -> Path:
    """The built fixture bench (a data folder). Shared by the session: do not write to it."""
    return build(tmp_path_factory.mktemp("bench"))


@pytest.fixture
def bench_copy(bench, tmp_path) -> Path:
    """This test's own copy of the bench, for a test that writes."""
    return Path(shutil.copytree(bench, tmp_path / "data"))
