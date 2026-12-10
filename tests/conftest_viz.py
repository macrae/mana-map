"""Page fixtures for the behavioural viz tests.

The session-scoped `browser` and `viz_server` fixtures live in `conftest.py`, NOT here.
They used to live here and be imported by each test module — which registers a SEPARATE
session fixture per importing module, so two files importing `browser` opened two
concurrent `sync_playwright()` contexts and every browser test errored at setup. It only
showed up in a full run: each file passed alone.

Playwright is still not imported unless a browser test actually runs; `importorskip` sits
inside the fixture body, so the 1,000+ non-browser tests pay nothing.

The suite serves the repo root on an ephemeral port, because every fetch in `viz/` is
`../data/<file>` relative to `viz/index.html` — `viz/` and `data/` must be siblings under
the server root, which is the same constraint GitHub Pages imposes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Card art comes from Scryfall over the public internet. A failed image fetch surfaces as
# a console error, so a rate-limit or a dropped connection failed whichever browser test
# happened to be running — `ERR_CONNECTION_RESET` took out `test_escape_returns_the_whole_atlas`,
# which does not load an image on purpose and has nothing to do with Scryfall.
#
# Filtered NARROWLY, and only for resource loads the app does not control. A ReferenceError,
# a TypeError, a failed fetch of our OWN data — all still fail the test, which is the whole
# point of capturing these. See docs/testing.md on waiting for conditions rather than timers:
# this is the same lesson one layer down, about not asserting on the network.
_EXTERNAL_NOISE = ("Failed to load resource",)


def _record(errors):
    """Console/page error sink that ignores third-party resource failures."""
    def add(text):
        text = str(text)
        if any(marker in text for marker in _EXTERNAL_NOISE):
            return
        errors.append(text)
    return add

# The map eagerly fetches a 12.9 MB projection before it renders anything, then loads
# region labels in the background. Every wait below is generous on purpose: a flaky
# browser test is worse than a slow one, because it teaches you to ignore red.
#
# Raised from 60s after one unreproducible fixture ERROR during a full 1,007-test run.
# It recurred once at 1,092 tests and then did NOT reproduce across two consecutive full
# runs — so it is rare and still undiagnosed. Per this comment's own earlier instruction
# the timeout has deliberately NOT been raised again; `_wait_for_boot` below now reports
# page state on failure instead, so the next occurrence says something instead of just
# saying "ERROR at setup".
BOOT_TIMEOUT_MS = 120_000


def idle(page, graph=False, quiet_ms=None, timeout=20_000):
    """Wait until the page says nothing is loading or moving (`mmWhenIdle`, api.js):
    no fetch or body read, no image, no camera move or drill, and with `graph=True`
    no force-layout tick. Every page loads api.js. Replaces a fixed sleep, which is
    slow on a quiet machine and wrong on a loaded one; a timeout names what was busy."""
    opts = {"graph": graph, "timeout": timeout}
    if quiet_ms is not None:
        opts["quietMs"] = quiet_ms
    page.evaluate("o => window.mmWhenIdle(o)", opts)


# Discovery is the landing now, so every existing fixture asks for the map explicitly.
# A test about rendering 34,322 points should say so rather than rely on what boot
# happens to produce — and it documents the change for whoever reads these next.
EXPLORE = "?mode=explore"


def _wait_for_boot(page, condition, what):
    """Wait, and if it times out say what the page was actually doing.

    A bare `wait_for_function` timeout surfaces as "ERROR at setup" with no page state at
    all, which is why the last occurrence of this went undiagnosed and got a bigger
    timeout instead of an explanation. Everything gathered here is cheap and is exactly
    what the first debugging question would ask for.
    """
    try:
        page.wait_for_function(condition, timeout=BOOT_TIMEOUT_MS)
    except Exception as exc:  # noqa: BLE001 - re-raised with context below
        try:
            state = page.evaluate("""() => ({
                url: location.href,
                readyState: document.readyState,
                hasMM: typeof window.MM !== 'undefined',
                rows: (window.MM && MM.allData) ? MM.allData.length : -1,
                hasDiscovery: typeof window.Discovery !== 'undefined',
                discoveryReady: !!(window.Discovery && Discovery.isReady()),
                scripts: [...document.scripts].map(s => s.src.split('/').pop()),
            })""")
        except Exception as inner:  # noqa: BLE001
            state = f"page unreachable: {inner}"
        raise AssertionError(
            f"boot never satisfied {what!r} within {BOOT_TIMEOUT_MS} ms.\n"
            f"page state: {state}\n"
            f"console errors: {getattr(page, 'js_errors', None)}"
        ) from exc



def _card_png(w=488, h=680):
    """A real, decodable PNG the shape of a Scryfall `normal` card image (488x680).

    THE LANDING'S ART CAME FROM SCRYFALL, LIVE. `discover_page` tests that wait on
    the image (`naturalHeight > 0`) then waited on the network: the art-crop test
    timed out at 120 s once a run whenever Scryfall was slow, and passed in 2 s
    alone (2026-10-08). The page code is unchanged — only the bytes come from here."""
    import struct
    import zlib
    raw = b"".join(b"\x00" + b"\x80\x80\x80" * w for _ in range(h))
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


CARD_PNG = _card_png()


WATCHLIST_FIXTURE = Path(__file__).parent / "fixtures" / "viz" / "watchlist.sharknado.json"


def serve_watchlist_fixture(page):
    """Route sharknado's `watchlist.json` to a frozen copy. The tracked file is the
    pilot's live review ledger — nine verdicts landed in it the first evening the grid
    was used, and every test that assumed "0 reviewed" fell over. The fixture is the
    pre-review snapshot; the ledger can change freely."""
    body = WATCHLIST_FIXTURE.read_text(encoding="utf-8")
    page.route("**/data/decks/sharknado/watchlist.json*",
               lambda route: route.fulfill(status=200, content_type="application/json", body=body))


def serve_card_images_locally(page):
    """Route Scryfall's image endpoint to `CARD_PNG`. A test that needs another answer
    (a 404 for a DFC's full name, say) registers its own route afterwards, which wins."""
    page.route("https://api.scryfall.com/cards/named*",
               lambda route: route.fulfill(status=200, content_type="image/png", body=CARD_PNG)
               if "format=image" in route.request.url else route.continue_())



@pytest.fixture
def page(browser, viz_server):
    """A bench page with its errors recorded, opened on the workbench.

    The fixture for a test that then goes where it needs (`page.url.split("/viz/")[0]` is the
    server). Until 2026-12-10 it booted the atlas; the atlas is gone and the tests that only
    wanted a page kept the name.
    """
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors: list[str] = []
    _add = _record(errors)
    page.on("pageerror", lambda e: _add(e))
    page.on("console", lambda m: _add(m.text) if m.type == "error" else None)
    page.goto(f"{viz_server}/viz/workbench.html")
    page.add_style_tag(content="*, *::before, *::after {"
                               " transition: none !important; animation: none !important; }")
    page.js_errors = errors        # the whole point: a ReferenceError must fail a test
    try:
        yield page
    finally:
        page.close()


@pytest.fixture(scope="session")
def corpus_count():
    """The corpus size the viz should display, DERIVED rather than hardcoded.

    `projection_2d.json` is literally what boots into `MM.allData`, and by the
    index-alignment invariant its length IS the corpus size — so asserting
    against it keeps the browser suite honest across Scryfall refreshes instead
    of failing on a stale literal every time the card count moves.
    """
    import json

    from manamap.config import PROJECTION_PATH

    with open(PROJECTION_PATH) as f:
        return len(json.load(f))


SCRYFALL_PRINTS_FIXTURE = Path(__file__).parent / "fixtures" / "scryfall" / "prints_arcane_signet.json"


def serve_scryfall_prints_locally(page, fixture=SCRYFALL_PRINTS_FIXTURE):
    """Route Scryfall's search AND the local `printings` endpoint to one fixture.

    The page asks `/api/printings`; serve would ask `api.scryfall.com/cards/search`.
    Both are answered here from the same file — the local answer projected through
    the real `serve.project_printings`, so the strip the test sees is what the
    server would have sent, with no server and no network. Returns the projected
    list for the test to assert against."""
    import json

    from manamap import serve

    doc = json.loads(fixture.read_text(encoding="utf-8"))
    projected = serve.project_printings([doc])
    page.route("https://api.scryfall.com/cards/search*",
               lambda route: route.fulfill(status=200, content_type="application/json",
                                           body=json.dumps(doc)))
    page.route("**/api/printings*",
               lambda route: route.fulfill(
                   status=200, content_type="application/json",
                   body=json.dumps({"ok": True, "command": "printings",
                                    "result": {"name": doc["data"][0]["name"],
                                               "printings": projected, "truncated": False}})))
    return projected
