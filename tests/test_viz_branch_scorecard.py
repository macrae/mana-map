"""The branch scorecard and the pile (2026-12-14), in a browser: the cards are the branch
read's findings, the charts are the measurement's series, the prose carries its state, and
nothing is computed on the page. Stated files stand in for the shapes the fixture branch
does not have."""
from __future__ import annotations

import json

import pytest

from kit.bench import BRANCH, SLUG
from kit.browser import open_page

pytestmark = pytest.mark.browser

HOME = f"branches/{BRANCH}/"
SERIES = {"champion": [{"turn": t, "rate": t / 20, "ci95": [t / 20 - .01, t / 20 + .01]} for t in range(1, 11)],
          "branch": [{"turn": t, "rate": t / 18, "ci95": [t / 18 - .01, t / 18 + .01]} for t in range(1, 11)]}


def _page(browser, viz_server, bench, files=None):
    page = open_page(browser, viz_server, f"branch.html?deck={SLUG}&branch={BRANCH}",
                     data=bench, files=files, viewport={"width": 1440, "height": 1200})
    page.evaluate("() => window.mmWhenIdle({timeout: 15000})")
    page.evaluate("document.querySelectorAll('details').forEach(d => { d.open = true; })")
    return page


def _stated(bench):
    nc = json.loads((bench / "decks" / SLUG / "branches" / BRANCH / "net_change.json").read_text())
    nc["curves"] = {"output.kill_by_turn": SERIES}
    claim = {"id": "N-0000000a-01", "kind": "claim", "name": "it kills sooner", "expect": "better",
             "row": "killed by T10", "unit": "rate", "better_is": "higher", "champion": .5, "branch": .5556,
             "delta": .0556, "ci95": [.04, .07], "verdict": "better", "series": "output.kill_by_turn",
             "turn": 10, "read": "as expected", "text": "claim 'it kills sooner': killed by T10"}
    gone = {"id": "N-0000000a-02", "kind": "claim", "name": "a row this run lacks", "expect": "hold",
            "row": "killed by T6", "absent": "not in this measurement", "text": "not in this measurement"}
    br = {"slug": SLUG, "branch": BRANCH, "hypothesis": "it kills sooner without costing the hand",
          "claims": [], "stamp": {"decklist_sha256": nc.get("decklist_sha256")},
          "findings": [claim, gone], "findings_sha256": "f" * 64, "state": "written for an older reading",
          "prose": {"headline": "The kill comes sooner.", "headline_cites": ["N-0000000a-01"],
                    "sections": [{"title": "The kill", "body": "It moved.", "cites": ["N-0000000a-01"]},
                                 {"title": "The rest", "body": "Read whole.", "cites": ["N-0000000a-01"]}],
                    "open_questions": [{"question": "Does it hold at a table?", "settled_by": "games", "cites": []}]},
          "prose_findings": [claim]}
    return {(SLUG, HOME + "net_change.json"): nc, (SLUG, HOME + "branch_read.json"): br}


def test_the_scorecard_draws_each_claim_from_its_finding_and_its_series(browser, viz_server, bench):
    page = _page(browser, viz_server, bench, files=_stated(bench))
    try:
        assert page.errors == []
        assert page.locator("#ch-call #scorecard").count() == 1, "the scorecard leads the call"
        card = page.locator('[data-br-card="N-0000000a-01"]')
        assert "as expected" in card.inner_text().lower() and "55.6%" in card.inner_text()
        # the chart has exactly the points the measurement holds, on both lists
        assert card.locator("svg.br-duo").get_attribute("data-points") == "10"
        assert card.locator("[data-br-line]").count() == 2
        # absent is said, never drawn as a zero
        gone = page.locator('[data-br-card="N-0000000a-02"]')
        assert "not in this measurement" in gone.inner_text() and "0.0%" not in gone.inner_text()
        # the prose carries its state and quotes its findings on hover
        assert "written for an older reading" in page.inner_text("#brRead")
        assert "killed by T10" in (page.locator("#brRead .gf-read-head [title]").get_attribute("title") or "")
    finally:
        page.close()


def test_every_measured_row_is_drawn_once_and_a_measurement_without_a_scorecard_says_how(browser, viz_server, bench):
    page = _page(browser, viz_server, bench, files={(SLUG, HOME + "branch_read.json"): None})
    try:
        assert page.errors == []
        nc = json.loads((bench / "decks" / SLUG / "branches" / BRANCH / "net_change.json").read_text())
        measured = [r["measure"] for r in nc["table"] if r.get("delta") is not None]
        drawn = page.locator("#brRows [data-br-row]").evaluate_all("els => els.map(e => e.dataset.brRow)")
        assert sorted(drawn) == sorted(measured)
        assert "branch-read" in page.inner_text("#scorecard")
    finally:
        page.close()


def test_the_pile_shows_each_card_with_its_call_and_marks_the_ones_in_the_list(browser, viz_server, bench):
    meta = json.loads((bench / "decks" / SLUG / "branches" / BRANCH / "branch.json").read_text())
    staged_in = meta["staged"][0]["in"]
    meta["pile"] = [{"name": staged_in, "source": "t", "at": "2026-12-14", "angle": "rocks", "verdict": "better",
                     "against": meta["staged"][0]["out"], "why": "draws late"},
                    {"name": "Sol Ring", "source": "t", "at": "2026-12-14", "angle": "rocks", "verdict": "situational",
                     "against": "Mind Stone", "why": "fast"}]
    page = _page(browser, viz_server, bench, files={(SLUG, HOME + "branch.json"): meta})
    try:
        assert page.errors == []
        cards = page.locator("#pile [data-br-pile]")
        assert cards.count() == 2
        assert "in the list" in page.locator(f'#pile [data-br-pile="{staged_in}"]').inner_text()
        assert "in the list" not in page.locator('#pile [data-br-pile="Sol Ring"]').inner_text()
    finally:
        page.close()


def test_the_proposal_opens_the_branchs_own_list_on_the_map(browser, viz_server, bench):
    """The pilot (2026-12-14): click through from the proposal to the proposed deck on the
    map. The link names the branch, and map.html hands the viewer the BRANCH's list, not the
    deck's. PROVED RED by reading the deck's cards.json in map.html."""
    page = _page(browser, viz_server, bench)
    try:
        link = page.locator("[data-branch-map]")
        assert link.get_attribute("href") == f"map.html?deck={SLUG}&branch={BRANCH}"
        branch_cards = json.loads((bench / "decks" / SLUG / "branches" / BRANCH / "cards.json").read_text())
        deck_cards = json.loads((bench / "decks" / SLUG / "cards.json").read_text())
        only_branch = {c["name"] for c in branch_cards["cards"]} - {c["name"] for c in deck_cards["cards"]}
        assert only_branch, "the fixture branch adds a card"
        page.route("**/viz/viewer/index.html*", lambda r: r.fulfill(body="<html>viewer</html>",
                                                                   content_type="text/html"))
        link.click()
        page.wait_for_url("**/viewer/index.html*")
        from urllib.parse import parse_qs, urlparse
        q = parse_qs(urlparse(page.url).query)
        names = q["d"][0].removeprefix("list:").split("|")
        assert only_branch <= set(names) and q["dn"][0].endswith(f"@ {BRANCH}")
    finally:
        page.close()
