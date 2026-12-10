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
GAMES = 300          # enough for every figure to exist; no test may assert its value

_BUILD = """
import json, sys
from manamap import cli
from manamap.pilot import goldfish
from manamap.pilot.common import deck_dir
slug, sixty, games = sys.argv[1], sys.argv[2], int(sys.argv[3])
doc = goldfish.run(slug, iterations=games, seed=7, quiet=True, _band=False)
with open(deck_dir(slug) / "goldfish_metrics.json", "w") as f:
    json.dump(doc, f, indent=2, sort_keys=True, ensure_ascii=False); f.write("\\n")
for argv in (["pilot", "mana-analysis", slug], ["pilot", "deck-info", slug, "--write"],
             ["pilot", "mana-analysis", sixty], ["pilot", "deck-info", sixty, "--write"],
             ["pilot", "build-index"]):
    sys.argv = ["manamap", *argv]
    try:
        cli.main()
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
"""


def build(root: Path, games: int = GAMES) -> Path:
    """Copy the fixture decks into `root/decks` and build their derived files there."""
    shutil.copytree(FIXTURES, root / "decks")
    env = dict(os.environ, MANAMAP_DATA_DIR=str(root), MANAMAP_NO_DAEMON="1",
               MANAMAP_NET_OFFLINE="1")
    proc = subprocess.run([sys.executable, "-c", _BUILD, SLUG, SIXTY, str(games)], env=env,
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
