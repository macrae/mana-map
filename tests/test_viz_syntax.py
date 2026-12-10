"""Every script under viz/js parses (2026-10-09).

Two agents each added a `const pr` to the same function of `mana-map.js`; the
cherry-picks merged without a textual conflict and the page died at parse time
("Identifier 'pr' has already been declared"), which no unit test saw and every
browser test reported as "the projection never loaded". A parse check is a second
of `node --check`, so it runs in the unit tier whenever node is on the PATH.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

# Marked by hand: a `skipif` alone would file these under regression, and a parse
# error is exactly what every commit should catch.
pytestmark = pytest.mark.unit

VIZ_JS = Path(__file__).resolve().parents[1] / "viz" / "js"
SCRIPTS = sorted(VIZ_JS.glob("*.js"))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on the PATH")
@pytest.mark.parametrize("script", SCRIPTS, ids=[s.name for s in SCRIPTS])
def test_every_viz_script_parses(script):
    proc = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr.strip()


INLINE_PAGES = [VIZ_JS.parent / "viewer" / "index.html", VIZ_JS.parent / "map.html"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on the PATH")
@pytest.mark.parametrize("page", INLINE_PAGES, ids=[p.parent.name + "/" + p.name for p in INLINE_PAGES])
def test_every_inline_script_parses(page, tmp_path):
    """The viewer and the map redirect carry their code in the page, where the check
    above never looked: the public page could ship a parse error and no test would say."""
    import re

    blocks = re.findall(r"<script>(.*?)</script>", page.read_text(), flags=re.S)
    assert blocks, f"{page.name} has no inline script"
    for i, code in enumerate(blocks):
        f = tmp_path / f"inline{i}.js"
        f.write_text(code)
        proc = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr.strip()


def test_the_check_covers_the_scripts_the_pages_load():
    assert len(SCRIPTS) >= 10, [s.name for s in SCRIPTS]
