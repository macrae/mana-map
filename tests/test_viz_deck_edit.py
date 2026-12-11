"""The deck page's edit tray ("Change it", deck-edit.js) and the branch page's two verbs.

The pilot's ruling (2026-10-10): a bench or brewing deck is edited straight on the deck
from its page, with a preview, undo and redo; a sleeved deck offers a branch instead; an
archived deck is read only; with no local server the page offers no edit at all.

Every deck file comes from the fixture bench (`kit.bench`), the manifest row's rung is
set by the test, and the local server is a fake that records what the page posted
(`kit.browser`). A test here checks what the page posted, which mode it took and what it
drew by its hooks, never its sentences.
"""
from __future__ import annotations

import copy
import json

import pytest

from conftest_viz import serve_card_images_locally
from kit.bench import BRANCH, SIXTY, SLUG, SWAP, bench  # noqa: F401
from kit.browser import open_page, unfold

pytestmark = pytest.mark.browser

CUT, CUT2, ADD = "Brainstorm", "Counterspell", "Llanowar Elves"      # two in the 99, one not
SIXTY_CUT = "Arbor Elf"                                              # four copies in the 60
INDEX = ("index.json", "")
ARCHIVED = ["broken-down", "BROKEN DOWN FOR PARTS", "Pulled for parts."]
SUPERSEDED = ["superseded", "SUPERSEDED", "Replaced by a newer build."]

GOLDFISH = {
    "table": [
        {"measure": "kill_by_8", "champion": 0.269, "branch": 0.301, "delta": 0.032,
         "ci95_diff": [0.011, 0.053], "verdict": "better"},
        {"measure": "stall", "champion": 0.089, "branch": 0.087, "delta": -0.002,
         "ci95_diff": [-0.008, 0.004], "verdict": "noise"},
    ],
    "call": "better", "better": ["kill_by_8"], "worse": [],
    "trust": "every card in and out is seen by the goldfish",
    "caveat": "the goldfish has no blockers and no removal",
}


def _sha(bench, slug):
    return json.loads((bench / "decks" / slug / "cards.json").read_text())["decklist_sha256"]


def _manifest(bench, slug, stage, status=None):
    """The bench's manifest with `slug` put on a rung (or taken off every rung)."""
    doc = json.loads((bench / "decks" / "index.json").read_text())
    for row in doc["decks"]:
        if row["slug"] == slug:
            row["stage"], row["status"], row["locked"] = stage, status, stage == "sleeved"
    return doc


def _api(bench, slug):
    """A local server for `slug`: `(commands, state)`. `state["posted"]` holds every body
    the page sent, by command."""
    st = {"posted": {}, "undo": 0, "redo": 0, "sha": _sha(bench, slug), "jobs": {}}
    names = sorted({c["name"] for c in json.loads(
        (bench / "decks" / slug / "cards.json").read_text())["cards"]} | {ADD})

    def record(name, args):
        st["posted"].setdefault(name, []).append(args)

    def history(args):
        return {"slug": slug, "entries": [], "undo": st["undo"], "redo": st["redo"],
                "in_sync": True, "decklist_sha256": st["sha"],
                "since_save": {"out": {}, "in": {}}, "saved_version": 3, "rebuilding": False}

    def preview(args):
        record("deck/edit/preview", args)
        st["jobs"]["pv1"] = {"id": "pv1", "state": "done",
                             "result": {"superseded": False, "goldfish": GOLDFISH}}
        return {"slug": slug, "base_sha": st["sha"], "ops": args["ops"],
                "diff": {"out": {CUT: 1}, "in": {ADD: 1}},
                "size": {"before": 100, "after": 100}, "blocking": [], "warnings": [],
                "keep_list_hits": [],
                "curve": {"before": {"1": 5, "2": 12}, "after": {"1": 6, "2": 11}},
                "roles": {"ramp:dork": 1, "recursion": -1},
                "combos": {"gained": [], "lost": [{"cards": [CUT, "Worldgorger Dragon"]}],
                           "before": 3, "after": 2},
                "price": {"as_of": "2026-10-01", "source": "manapool",
                          "dates": ["2026-10-01"], "delta_cents": -150, "unpriced": []},
                "colour_sources": {"B": {"before": 30, "after": 30, "target": 25, "short_after": 0}},
                "goldfish": {"pending": "pv1"}, "job": {"id": "pv1", "state": "running"},
                "token": "t1"}

    def edit(args):
        record("deck/edit", args)
        st["sha"], st["undo"], st["redo"] = "sha-after-edit", st["undo"] + 1, 0
        st["jobs"]["rb1"] = {"id": "rb1", "state": "done",
                             "result": {"decklist_sha256": st["sha"], "ran": ["fetch-deck"]}}
        return {"slug": slug, "written": True, "after_sha": st["sha"],
                "diff": {"out": {CUT: 1}, "in": {ADD: 1}}, "warnings": [],
                "entry": {"kind": "edit", "source": "ui"}, "job": {"id": "rb1", "state": "running"}}

    def undo(args):
        record("deck/edit/undo", args)
        st["sha"], st["undo"], st["redo"] = _sha(bench, slug), st["undo"] - 1, st["redo"] + 1
        st["jobs"]["rb2"] = {"id": "rb2", "state": "done",
                             "result": {"decklist_sha256": st["sha"], "ran": []}}
        return {"slug": slug, "after_sha": st["sha"], "diff": {"out": {ADD: 1}, "in": {CUT: 1}},
                "entry": {"kind": "undo"}, "job": {"id": "rb2", "state": "running"}}

    def net_change(args):
        record("branch/net-change", args)
        st["jobs"]["nc1"] = {"id": "nc1", "state": "done", "result": {"recommendation": {}}}
        return {"id": "nc1", "state": "running"}

    def recorded(name, result):
        def answer(args):
            record(name, args)
            return result
        return answer

    def card_names(args):
        q = (args.get("q") or "").lower()
        return {"q": q, "cards": [{"name": n, "type_line": "Creature", "mana_cost": "", "identity": []}
                                  for n in names if q in n.lower()][:10]}

    commands = {
        "card-names": card_names,
        "deck/edit": edit, "deck/edit/preview": preview, "deck/edit/undo": undo,
        "deck/edit/history": history,
        "deck/edit/redo": recorded("deck/edit/redo", {}),
        "deck/save-version": recorded("deck/save-version", {}),
        "job": lambda args: st["jobs"].get(args.get("id"), {"id": args.get("id"), "state": "failed",
                                                             "error": "unknown job"}),
        "branch/axes": {"slug": slug, "read": True, "axes": [
            {"axis": "kill_by_8", "current": 0.269, "lower_is_better": False, "needs": None},
            {"axis": "stall", "current": 0.089, "lower_is_better": True, "needs": None}]},
        "branch/new": recorded("branch/new", {"url": "branch.html"}),
        "branch/stage": recorded("branch/stage", {"ok": True}),
        "branch/upgrades": {"swaps": [], "notes": []},
        "branch/net-change": net_change,
    }
    return commands, st


def _open(browser, viz_server, bench, slug, *, stage="bench", status=None, served=True,
          path=None):
    """Open `slug`'s edit panel (or `path`). Returns `(page, state)`; state is None with no server."""
    commands, st = _api(bench, slug) if served else (None, None)
    page = open_page(browser, viz_server, path or f"deck.html?deck={slug}#panel-edit",
                     data=bench, files={INDEX: _manifest(bench, slug, stage, status)},
                     api=commands, before=serve_card_images_locally)
    return page, st


def _mode(page, mode):
    page.wait_for_function("m => window.DeckEdit && DeckEdit.mode === m", arg=mode)


def _ready(page):
    _mode(page, "edit")
    page.wait_for_function("() => DeckEdit.baseSha")


def _until(page, cond, timeout_ms=10000):
    """Let the page run (route handlers fire inside Playwright waits) until `cond()`."""
    waited = 0
    while not cond():
        assert waited < timeout_ms, "timed out waiting on the fake server"
        page.wait_for_timeout(50)
        waited += 50


def _btn(name, act=None):
    sel = '#deFound .de-card[data-name="%s"] ' % name
    return sel + ("[data-de-act='%s']" % act if act else "button")


def _press(page, name, act):
    """Find a card by name in the panel's box and press one of its buttons."""
    page.fill("#deSearch", name)
    page.wait_for_selector(_btn(name, act))
    page.click(_btn(name, act))


def _balance(page):
    el = page.locator("#deRows .de-balance")
    return tuple(el.get_attribute(a) for a in ("data-out", "data-in", "data-whole"))


def test_a_bench_edit_previews_applies_and_undoes(browser, viz_server, bench):
    """Cut one and add one: the preview is asked for those two edits and drawn from the
    answer, Apply posts them against the list it was built on, and Undo posts against
    the list the edit made."""
    page, st = _open(browser, viz_server, bench, SLUG)
    ops = [{"op": "cut", "card": CUT, "qty": 1}, {"op": "add", "card": ADD, "qty": 1}]
    try:
        _ready(page)
        _press(page, CUT, "cut")
        _press(page, ADD, "add")
        assert page.evaluate("() => DeckEdit.tray") == ops
        assert page.locator("#deRows .de-row").count() == 2
        assert _balance(page) == ("1", "1", "1")

        # The instant part, then the goldfish part: each measure under the verdict it was given.
        page.wait_for_selector("#dePreview .de-preview:not(.is-stale) .de-gf")
        groups = page.evaluate("""() => Object.fromEntries(
            [...document.querySelectorAll('#dePreview .de-gf-group')].map(g =>
                [g.dataset.verdict, [...g.querySelectorAll('.de-gf-m')].map(m => m.textContent)]))""")
        assert groups["better"] == ["kill_by_8"]
        assert "stall" in [m for verdict, ms in groups.items() if verdict != "better" for m in ms]
        intervals = page.locator("#dePreview .de-ci").all_text_contents()
        assert len(intervals) == 2 and all(intervals), "a row lost the interval on its difference"
        assert "Worldgorger Dragon" in page.text_content("#dePreview")       # the combo it loses
        assert st["posted"]["deck/edit/preview"][-1] == {"slug": SLUG, "ops": ops}

        page.click("#deActions .de-apply")
        page.wait_for_function("() => DeckEdit.tray.length === 0 && DeckEdit.baseSha === 'sha-after-edit'")
        assert st["posted"]["deck/edit"] == [{"slug": SLUG, "expect_sha": _sha(bench, SLUG), "ops": ops}]

        # The rebuild lands and Undo is offered from the history.
        page.wait_for_function(
            "() => { const u = document.querySelector('#deActions .de-undo');"
            " return !document.querySelector('.de-measuring') && u && !u.disabled; }")
        _press(page, CUT2, "cut")
        assert len(page.evaluate("() => DeckEdit.tray")) == 1
        page.click("#deActions .de-undo")
        page.wait_for_function("() => DeckEdit.tray.length === 0")
        assert st["posted"]["deck/edit/undo"] == [{"slug": SLUG, "expect_sha": "sha-after-edit"}]
        assert page.errors == []
    finally:
        page.close()


def test_the_balance_follows_the_tray(browser, viz_server, bench):
    """A cut alone leaves the list short; the add that rebalances it makes it whole. A
    card already in the tray offers no second Cut."""
    page, _ = _open(browser, viz_server, bench, SLUG)
    try:
        _ready(page)
        _press(page, CUT, "cut")
        assert _balance(page) == ("1", "0", "0")
        assert page.locator(_btn(CUT, "cut")).count() == 0
        _press(page, ADD, "add")
        assert _balance(page) == ("1", "1", "1")
        assert page.errors == []
    finally:
        page.close()


def test_a_sleeved_deck_offers_a_branch_and_no_apply(browser, viz_server, bench):
    """A sleeved list changes only through a branch: no Apply, no Undo, and a branch
    whose tray is unbalanced is refused before anything is posted."""
    page, st = _open(browser, viz_server, bench, SLUG, stage="sleeved")
    try:
        _mode(page, "branch")
        page.wait_for_selector("#deckEditTray[data-mode='branch']")
        assert page.locator("#deckEditTray .de-apply").count() == 0
        assert page.locator("#deckEditTray .de-undo").count() == 0
        assert page.locator("#deckEditTray .de-start-branch").count() == 0     # nothing to branch yet

        _press(page, CUT, "cut")
        page.wait_for_selector("#deActions .de-start-branch")
        # The guard's select is filled from the deck's own axes, with the current reading.
        page.wait_for_function("() => [...document.querySelectorAll('[data-de-field=axis] option')]"
                               ".some(o => o.value === 'kill_by_8')")
        page.select_option("[data-de-field=axis]", "kill_by_8")
        assert page.input_value("[data-de-field=value]") == "0.269"
        page.fill("[data-de-field=branch]", "trim-v1")
        page.click("#deActions .de-start-branch")
        page.wait_for_selector("#deStatus .de-error")
        assert "branch/new" not in st["posted"]
        assert page.errors == []
    finally:
        page.close()


def test_with_no_local_server_the_panel_offers_no_edit(browser, viz_server, bench):
    page, _ = _open(browser, viz_server, bench, SLUG, served=False)
    try:
        _mode(page, "noapi")
        page.wait_for_selector("#deckEditNoApi")
        assert page.locator("#deckEditTray").count() == 0
        # The box still finds the deck's own cards, and offers no button to change them.
        page.fill("#deSearch", CUT)
        page.wait_for_selector('#deFound .de-card[data-name="%s"]' % CUT, state="attached")
        assert page.locator("#deFound button").count() == 0
        assert page.errors == []
    finally:
        page.close()


@pytest.mark.parametrize("status", [ARCHIVED, SUPERSEDED], ids=["broken-down", "superseded"])
def test_a_deck_off_every_rung_is_read_only(browser, viz_server, bench, status):
    """Archived or superseded: no tray, and not one call to the edit verbs."""
    page, st = _open(browser, viz_server, bench, SLUG, stage=None, status=status)
    try:
        _mode(page, "readonly")
        page.wait_for_selector("#deckEditReadonly")
        assert page.locator("#deckEditTray").count() == 0
        assert not any(k.startswith("deck/edit") for k in st["posted"]), st["posted"]
        assert page.errors == []
    finally:
        page.close()


def test_the_branch_page_unstages_and_measures(browser, viz_server, bench):
    """Each staged swap has its own Unstage, which posts that swap; Measure posts the
    branch and the page comes back with a fresh, enabled button."""
    page, st = _open(browser, viz_server, bench, SLUG,
                     path=f"branch.html?deck={SLUG}&branch={BRANCH}")
    try:
        page.wait_for_selector("#benchActions [data-act='unstage']", state="attached")
        unfold(page)                                  # the bench verbs fold behind their title
        assert page.locator("#benchActions [data-act='unstage']").count() == 1
        page.click("#benchActions [data-act='unstage']")
        _until(page, lambda: st["posted"].get("branch/stage"))
        assert st["posted"]["branch/stage"] == [{"slug": SLUG, "branch": BRANCH, "undo": True,
                                                "out": SWAP[0], "card": SWAP[1]}]
        page.wait_for_selector("#benchActions [data-act='measure']", state="attached")
        unfold(page)                                  # re-rendered from the files, folded again
        page.click("#benchActions [data-act='measure']")
        _until(page, lambda: st["posted"].get("branch/net-change"))
        page.wait_for_function(
            "() => { const b = document.querySelector('#benchActions [data-act=measure]');"
            " const s = document.getElementById('measureState');"
            " return b && !b.disabled && s && s.textContent === ''; }")
        assert st["posted"]["branch/net-change"] == [{"slug": SLUG, "branch": BRANCH}]
        assert page.errors == []
    finally:
        page.close()


def _stored(page):
    return page.evaluate("""() => Object.keys(sessionStorage)
        .filter(k => k.indexOf('mm.deckEdit.') === 0).sort()""")


def test_the_tray_survives_a_reload_until_the_list_moves(browser, viz_server, bench):
    """The tray is kept under the deck and the list it was built on: the same list gets
    it back after a reload; a list that moved (another tab, the CLI) drops it."""
    page, st = _open(browser, viz_server, bench, SLUG)
    tray = [{"op": "cut", "card": CUT, "qty": 1}]
    try:
        _ready(page)
        _press(page, CUT, "cut")
        assert page.evaluate("() => DeckEdit.tray") == tray
        assert _stored(page) == [f"mm.deckEdit.{SLUG}.{st['sha']}"]

        page.reload()
        page.wait_for_function("() => window.DeckEdit && DeckEdit.baseSha && DeckEdit.tray.length === 1")
        assert page.evaluate("() => DeckEdit.tray") == tray
        assert page.locator("#deRows .de-row").count() == 1

        old = st["sha"]
        st["sha"] = "sha-moved-elsewhere"            # the next history read says so
        page.reload()
        page.wait_for_function("s => window.DeckEdit && DeckEdit.baseSha === s", arg=st["sha"])
        assert page.evaluate("() => DeckEdit.tray") == []
        assert f"mm.deckEdit.{SLUG}.{old}" not in _stored(page)
        assert page.locator("#deRows .de-row").count() == 0
        assert page.errors == []
    finally:
        page.close()


def test_a_sixty_card_deck_edits_copy_counts(browser, viz_server, bench):
    """A 60-card list runs up to four copies: a cut row carries a copy count, and the
    typed count is the `qty` the preview and Apply post."""
    page, st = _open(browser, viz_server, bench, SIXTY)
    want = [{"op": "cut", "card": SIXTY_CUT, "qty": 3}]
    try:
        _ready(page)
        _press(page, SIXTY_CUT, "cut")
        assert _balance(page)[:2] == ("1", "0")
        qty = page.wait_for_selector("#deRows input.de-qty[data-de-qty='0']")
        assert qty.input_value() == "1"
        qty.fill("3")
        qty.dispatch_event("change")
        page.wait_for_function("() => DeckEdit.tray[0].qty === 3")
        assert _balance(page)[:2] == ("3", "0")
        _until(page, lambda: (st["posted"].get("deck/edit/preview") or [{}])[-1].get("ops") == want)
        page.click("#deActions .de-apply")
        _until(page, lambda: st["posted"].get("deck/edit"))
        assert st["posted"]["deck/edit"] == [{"slug": SIXTY, "expect_sha": _sha(bench, SIXTY), "ops": want}]
        assert page.errors == []
    finally:
        page.close()


def test_the_branch_page_says_when_the_base_moved(browser, viz_server, bench):
    """`info.json`'s branch row carries the sentence; the page shows it once, as given."""
    info = copy.deepcopy(json.loads((bench / "decks" / SLUG / "info.json").read_text()))
    line = "base moved since 0123456789ab: the deck's list changed after this branch was cut"
    row = next(b for b in info["branches"] if b["name"] == BRANCH)
    row["base_moved"] = line
    page = open_page(browser, viz_server, f"branch.html?deck={SLUG}&branch={BRANCH}",
                     data=bench, files={(SLUG, "info.json"): info})
    try:
        page.wait_for_selector("#baseMoved")
        assert page.locator("#baseMoved").count() == 1
        assert page.inner_text("#baseMoved") == line
        assert page.errors == []
    finally:
        page.close()
