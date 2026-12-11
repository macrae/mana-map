"""The branch page, driven in a browser on the fixture bench's open branch.

The page a decision is read on. Every test opens `kit.bench.BRANCH` (one swap, measured),
or lays a stated report over it to reach a shape that branch does not have: a guard that
was missed, a row nobody grouped, a file that will not parse, no file at all.

Behaviour only. A page state is read from the DOM's own hooks (`data-state`,
`data-absent`, a panel's id), and a figure or a sentence is asserted only when this file
supplied it.
"""
from __future__ import annotations

import pathlib
import re

import pytest

from kit.bench import BRANCH, SLUG, SWAP
from kit.browser import open_page

pytestmark = pytest.mark.browser

REPORT = f"branches/{BRANCH}/net_change.json"


def _branch_page(browser, viz_server, bench, branch=BRANCH, files=None, hash_="", unfold=True):
    page = open_page(browser, viz_server, f"branch.html?deck={SLUG}&branch={branch}{hash_}",
                     data=bench, files=files, viewport={"width": 1440, "height": 1200})
    page.evaluate("() => window.mmWhenIdle({timeout: 15000})")
    if unfold:      # past the call the page folds; these tests read inside the folds
        page.evaluate("document.querySelectorAll('details').forEach(d => { d.open = true; })")
    return page


def test_a_measured_branch_draws_every_part_of_the_decision(browser, viz_server, bench):
    page = _branch_page(browser, viz_server, bench)
    try:
        assert page.errors == []
        for panel in ("study", "summary", "net-change", "measured", "blindSpots", "mana",
                      "trail", "definitions"):
            assert page.locator("#" + panel).count() == 1, f"#{panel} is not on the page"
        assert page.locator("[data-absent]").count() == 0, "a measured branch shows no absent state"
        assert page.locator("#bill").count() == 0, "no bill: the bench has no card ownership"
        # Every row's name links to its own definition at the foot of the page.
        links = page.locator("#measured th.nc-name a").evaluate_all("els => els.map(a => a.getAttribute('href'))")
        assert len(links) >= 10
        missing = [h for h in links if page.locator(h).count() != 1]
        assert missing == [], f"rows with no definition: {missing}"
        # Figures arrive as text, never as markup.
        assert "<b>" not in page.inner_text("#measured") and "&amp;" not in page.inner_text("body")
    finally:
        page.close()


def test_the_summary_follows_the_study_and_pairs_the_swap_it_really_made(browser, viz_server, bench):
    """Heliod b3-v1's summary once paired a cut the list never had. Every card the summary
    shows leaving must be one the diff also cuts; here that is exactly the staged swap."""
    out, into = SWAP
    page = _branch_page(browser, viz_server, bench)
    try:
        order = page.locator("#ch-call .panels > section.panel").evaluate_all("els => els.map(e => e.id)")
        assert order[:2] == ["study", "summary"], order
        cut = page.locator("#summary table.exec-swaps td.del a.cardname").all_inner_texts()
        add = page.locator("#summary table.exec-swaps td.add a.cardname").all_inner_texts()
        assert cut == [out] and add == [into]
        assert set(cut) <= set(page.locator("#net-change li.del a.cardname").all_inner_texts())
    finally:
        page.close()


def test_the_cards_panel_shows_what_left_and_the_two_sides_balance(browser, viz_server, bench):
    """A diff that omits its deletions is not a diff, and the headline counts COPIES: a
    same-size branch reads the same number out as in."""
    out, into = SWAP
    page = _branch_page(browser, viz_server, bench)
    try:
        assert page.locator("#net-change li.del").count() == 1
        assert page.locator("#net-change li.add").count() == 1
        assert out in page.locator("#net-change li.del a.cardname").all_inner_texts()
        assert into in page.locator("#net-change li.add a.cardname").all_inner_texts()
        nums = [int(n) for n in re.findall(r"\d+", page.inner_text(".panel.netchange .headline"))]
        out_n, in_n, base_size, size = nums[:4]
        assert (out_n, in_n) == (1, 1) and base_size == size == 100, nums
    finally:
        page.close()


def test_an_open_branch_says_it_is_open(browser, viz_server, bench):
    page = _branch_page(browser, viz_server, bench)
    try:
        assert page.locator("#branchState .br-state").get_attribute("data-state") == "open"
        assert page.errors == []
    finally:
        page.close()


def test_an_unknown_branch_is_its_own_state_and_nothing_else_is_drawn(browser, viz_server, bench):
    page = _branch_page(browser, viz_server, bench, branch="no-such-branch")
    try:
        assert page.errors == []
        assert page.locator("[data-absent='no-branch']").count() == 1
        assert page.locator("#study, #measured, #summary").count() == 0
    finally:
        page.close()


def test_an_unmeasured_branch_still_shows_the_call_and_offers_the_measurement(browser, viz_server, bench):
    page = _branch_page(browser, viz_server, bench, files={(SLUG, REPORT): None})
    try:
        assert page.errors == []
        assert page.locator("[data-absent='unmeasured'] pre.cmd").count() == 1
        assert page.locator("#study").count() == 1 and page.locator("#summary").count() == 1
        assert page.locator("#measured").count() == 0
    finally:
        page.close()


def test_a_broken_report_is_not_called_unmeasured(browser, viz_server, bench):
    """It told the pilot to measure a branch that had been measured."""
    page = _branch_page(browser, viz_server, bench, files={(SLUG, REPORT): "{not json"})
    try:
        assert page.locator("[data-absent='unreadable']").count() == 1
        assert page.locator("[data-absent='unmeasured']").count() == 0
        assert page.locator("#study").count() == 1, "the call is still drawn"
    finally:
        page.close()


def test_the_workbenchs_deep_links_exist_and_the_page_lands_on_them(browser, viz_server, bench):
    """The panels are built after a fetch, so the browser's own jump fired before the
    element existed and every deep link landed at the top. `scrollToHash` runs after the
    render; drop that call and the last assertion fails."""
    page = _branch_page(browser, viz_server, bench)
    try:
        for anchor in ("measured", "net-change", "swaps"):
            assert page.locator("#" + anchor).count() == 1, anchor
    finally:
        page.close()
    page = _branch_page(browser, viz_server, bench, hash_="#measured", unfold=False)
    try:
        page.wait_for_function("() => window.scrollY > 0", timeout=5000)
    finally:
        page.close()


def test_a_pile_can_be_handed_over_without_throwing(browser, viz_server, bench):
    """`Shell.consider()` read `store.zoneNames()`, a getter, as a method: every press
    raised a TypeError before reaching the server check, for months. With a real pile and
    no local server the right behaviour is a notice and no exception."""
    page = _branch_page(browser, viz_server, bench)
    try:
        got = page.evaluate("""() => {
          Session.library.add('Sol Ring');
          const n = Session.library.zoneNames.length;
          let alerted = null, threw = null;
          window.alert = (m) => { alerted = m; };
          try { Shell.consider(); } catch (e) { threw = String(e); }
          return { n, threw, alerted };
        }""")
        assert got["n"] >= 1, "the pile must be non-empty for the path to run"
        assert got["threw"] is None, got["threw"]
        assert got["alerted"], "with no server the pilot is told, not left with a dead button"
        assert page.errors == []
    finally:
        page.close()


def test_a_direction_that_does_not_resolve_falls_through_to_the_pilot(browser, viz_server, bench):
    """A refusal is an answer and must not be a dead end. "Make it better" names no axis;
    the doctor returns `axis: null` with its reasoning, the page shows that reasoning and
    asks the pilot, and the pilot's own answer is what is used."""
    page = _branch_page(browser, viz_server, bench)
    try:
        got = page.evaluate("""async (slug) => {
          const calls = [];
          window.Api = { ready: true, has: () => true, call: (name) => {
            calls.push(name);
            if (name === 'branch/objective') return Promise.resolve({id: 'j1'});
            if (name === 'job') return Promise.resolve({state: 'done',
              output: 'wrote the file. ' + JSON.stringify({objective: {axis: null}, unresolved: 'faster than what?'})});
            return Promise.resolve({});
          }};
          window.confirm = () => true;
          let asked = null;
          window.prompt = (m) => { asked = m; return 'kill_by_8 >= 0.30'; };
          const out = await Shell.__objectiveFor(slug, 'make it better');
          return {out, asked, calls};
        }""", SLUG)
        assert got["calls"] == ["branch/objective", "job"]
        assert "faster than what?" in got["asked"], "the doctor's reasoning is shown"
        assert got["out"] == "kill_by_8 >= 0.30", "the pilot's own answer is used"
        assert page.errors == []
    finally:
        page.close()


# ── a stated report: the shapes the fixture branch does not have ─────────────

_NC_REPORT = {
    "slug": "ur-dragon", "branch": "x", "decklist_sha256": "0" * 64, "staged": [],
    "harness": {"iterations": 10000, "seed": 1, "model_version": "m"},
    "design": {"exploratory_rows": 2, "primary": None},
    "table": [
        {"measure": "killed by T6", "unit": "rate", "better_is": "higher", "champion": 0.083,
         "branch": 0.161, "delta": 0.078, "ci95_diff": [0.07, 0.087], "mde": 0.01, "verdict": "better",
         "reads_as": "8 games in 100 -> 16 in 100", "what": "Share of games.", "why_we_care": "A clock."},
        {"measure": "a metric from next year", "unit": "mean", "better_is": "lower", "champion": 12.0,
         "branch": 12.5, "delta": 0.5, "ci95_diff": [-0.1, 1.1], "mde": 0.9, "verdict": "noise",
         "reads_as": "no call", "what": "New.", "why_we_care": "New."},
    ],
    "recommendation": {"state": "do not merge", "because": "Guard missed. WARNING — a Forge run lost.",
                       "forge_warning": "WARNING — a Forge run lost.", "notes": [],
                       "reward": [], "risk": [], "rose": [], "fell": [], "no_call": []},
    "objective": {"axis": "stall", "op": "<=", "value": 0.11, "why": "because"},
    "objective_grade": {"state": "not met", "reading": 0.145, "why": "it did not"},
    "blind_spots": [{"class": "removal", "cards": ["Swords to Plowshares"], "headline": "1 card",
                     "why": "a removal spell has nothing to remove"}],
    "limits": ["The goldfish has no opponents."],
    "mana": {"available": True, "note": "Deterministic.", "lands": [35, 36], "enters_tapped_always": [4, 2],
             "life": [{"recurring_per_tap_cycle": 1, "one_time_on_entry": 9},
                      {"recurring_per_tap_cycle": 4, "one_time_on_entry": 9}],
             "on_curve": {"G": [0.82, 0.88], "U": [None, None]},
             "colours": [{"colour": "U", "target": [0, 0], "have": [0, 0], "gap": [0, 0], "delta": 0},
                         {"colour": "G", "target": [36, 36], "have": [30, 34], "gap": [-6, -2], "delta": 4}]},
    "forge": {"available": False, "why": "no Forge run"},
    "changes": {},
    "definitions": {"derived": [{"name": "PRIMARY", "what": "The sixteen rows are a family.", "why": "y"}],
                    "forge_endpoints": {}, "rows": {}},
}


def _stated(browser, viz_server, bench):
    return _branch_page(browser, viz_server, bench, files={(SLUG, REPORT): _NC_REPORT})


def test_the_report_draws_what_it_used_to_drop(browser, viz_server, bench):
    """Four things the file carried and the page lost: a blind spot's reason, the mana
    block, the guard's own reading, and a colour the deck never touches drawn as a row.
    Every value asserted is one `_NC_REPORT` states."""
    page = _stated(browser, viz_server, bench)
    try:
        assert page.errors == []
        assert "a removal spell has nothing to remove" in page.inner_text("#blindSpots")
        mana = page.inner_text("#mana")
        assert "88%" in mana, "green's on-curve rate (0.88) is drawn"
        assert page.locator("#mana tr").count() >= 1
        assert "0.145" in page.inner_text("#guard"), "the guard shows its reading"
        assert "failed" in page.locator("#guard").get_attribute("class").split(), "a missed guard is marked as one"
        assert "The 2 rows are a family" in page.inner_text("#definitions"), (
            "the definition counts this report's own rows, not a fixed sixteen")
    finally:
        page.close()


def test_a_row_nobody_grouped_is_still_on_the_page(browser, viz_server, bench):
    page = _stated(browser, viz_server, bench)
    try:
        table = page.inner_text("#measured table")
        assert "a metric from next year" in table
        assert "8.3%" in table and "16.1%" in table and "+7.8 pts" in table, table
        assert page.locator("#measured .c-better b").inner_text() == "1"
    finally:
        page.close()


def test_the_page_groups_rows_exactly_as_the_terminal_does():
    """Two copies of one list, and only this holds them equal."""
    from manamap.pilot import net_change
    js = pathlib.Path("viz/js/branch-view.js").read_text()
    block = js[js.index("var ROW_GROUPS = ["):js.index("var READ_WORD")]
    for title, names in net_change.ROW_GROUPS:
        at = block.index(f"['{title}'")
        for name in names:
            quoted = f"'{name}'" if "'" not in name else f'"{name}"'
            assert quoted in block[at:], f"{name} is not under {title} on the page"
    grouped = sum(len(n) for _, n in net_change.ROW_GROUPS)
    # EVERY quoted string in the block is a group title or a row label, so a label on the page
    # and in no group is counted whatever its wording. A wording list ("@T|by T|…|big bodies")
    # missed each new label until someone added its word: Meren's turns-saved row (2026-11-07),
    # then "turns until the watched card is castable" (2026-11-28, CI red since).
    quoted_strings = re.findall(r"""'[^']*'|"[^"]*\"""", block)
    assert len(quoted_strings) - len(net_change.ROW_GROUPS) == grouped
