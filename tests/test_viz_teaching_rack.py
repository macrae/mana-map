"""The workbench's Teaching rack, in a real browser, on the real manifest."""
from __future__ import annotations

import json

import pytest

from conftest_viz import page  # noqa: F401
from manamap.config import DECKS_DIR

pytestmark = pytest.mark.browser

TEACH = {f"teach-{c}" for c in ("white", "blue", "black", "red", "green")}


def _racks(page):
    """Shelf title -> the slugs of the deck rows in it: the fleet, then each fold."""
    return page.evaluate(r"""() => {
      const out = {};
      const shelves = [...document.querySelectorAll('#racks .fl-fleet, #racks details.fl-fold')];
      for (const r of shelves) {
        const h = r.querySelector('h2, summary');
        if (!h) continue;
        const slugs = [...r.querySelectorAll('tr.fl-row')].map(tr => tr.getAttribute('data-slug'));
        out[h.textContent.replace(/\s*\d+\s*$/, '').trim()] = slugs;
      }
      return out;
    }""")


def _open(page, manifest=None):
    if manifest is not None:
        page.route("**/data/decks/index.json*", lambda r: r.fulfill(
            status=200, content_type="application/json", body=json.dumps(manifest)))
    page.goto(page.url.split("/viz/")[0] + "/viz/workbench.html")
    page.wait_for_selector("#racks .fl-fleet", timeout=30000)


def test_the_teaching_shelf_holds_exactly_the_five_and_no_other_shelf_does(page):
    _open(page)
    racks = _racks(page)
    assert set(racks["Teaching"]) == TEACH, racks
    for title, slugs in racks.items():
        if title != "Teaching":
            assert not TEACH & set(slugs), (title, slugs)


def test_a_paper_lock_does_not_move_a_teaching_deck_into_the_fleet(page):
    manifest = json.loads((DECKS_DIR / "index.json").read_text(encoding="utf-8"))
    row = next(d for d in manifest["decks"] if d["slug"] == "teach-red")
    row.update(locked=True, stage="sleeved")
    _open(page, manifest)
    racks = _racks(page)
    assert "teach-red" in racks["Teaching"] and "teach-red" not in racks["The fleet"]
