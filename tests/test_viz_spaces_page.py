"""`viz/spaces.html` — the embedding-space reference page.

Static assertions only. The page is prose plus five canvases over a committed
artifact; what can rot is the artifact going missing, a cache-bust drifting out
of step, or a number here disagreeing with the code it describes.
"""

import json
import re

import pytest

from manamap.config import DATA_DIR

# Regression tier: these read the tracked fleet without a data gate
# (found by `make test-unit-isolated`, docs/testing.md).
pytestmark = pytest.mark.regression

PAGE = DATA_DIR.parent / "viz" / "spaces.html"
SCRIPT = DATA_DIR.parent / "viz" / "js" / "spaces-view.js"
PROJECTIONS = DATA_DIR / "eval" / "space_projections.json"


def test_every_projected_space_has_the_same_card_count():
    """One sample across all five is what makes the comparison fair; a panel with
    a different sample would be a different picture of a different corpus."""
    if not PROJECTIONS.exists():
        pytest.skip("run `manamap project-spaces`")
    data = json.loads(PROJECTIONS.read_text())
    counts = {k: len(v["points"]) for k, v in data["spaces"].items()}
    assert len(set(counts.values())) == 1, counts
    assert set(counts.values()) == {data["cards"]}
    for fact in data["facts"].values():
        assert len(fact) == data["cards"]


