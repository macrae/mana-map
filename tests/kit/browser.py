"""One way to open a bench page in a browser test.

    page = open_page(browser, viz_server, "workbench.html",
                     decks=[deck_row("alpha")],                 # the manifest the page reads
                     files={("alpha", "info.json"): {...}},     # a deck's files; None is a 404
                     api={"diagnostics": {...}})                # a local server that answers these

    page = open_page(browser, viz_server, f"deck.html?deck={SLUG}", data=bench)
                                                                # a whole built bench (kit.bench)

What it settles for every test, so no test file has to:

- `decks` and `files` are served from the test, never from `data/decks/`, so a test does
  not move when the pilot changes a real list. A deck file the test did not name is a 404.
  Leave `decks` out and the page reads the real manifest and files (a few tests want that).
- `api=None` is a bench with NO local server (how GitHub Pages and a bare `http.server`
  look). `api={...}` is one that is up: each key is a command, each value its result, or a
  function of the posted arguments returning the result. A command the test did not name
  answers 500 and is listed in `page.unmocked`, so a page that starts calling something
  new fails the test that opened it instead of passing quietly.
- Page errors land in `page.errors` (a third party's failed image does not count).
- Motion is off (the browser asks for reduced motion), and the call returns when the page
  is idle. Wait for a condition after that, never for a clock.
"""
from __future__ import annotations

import json

IGNORED_ERRORS = ("Failed to load resource",)


def deck_row(slug, **over):
    """A manifest row (`data/decks/index.json`) for a made-up deck."""
    row = {"slug": slug, "deck_name": slug.upper(), "commander": "Someone",
           "image": None, "status": None, "verified": 0, "decisions": 0,
           "sim_runs": [], "experiments": [], "prescriptions": [],
           "locked": False, "paper": None, "published": True, "has": {}}
    row.update(over)
    return row


def _json(route, doc, status=200):
    route.fulfill(status=status, content_type="application/json", body=json.dumps(doc))


def serve_decks(page, decks, files=None):
    """Answer the manifest and every per-deck file from the test."""
    files = files or {}

    def deck_file(route):
        slug, name = route.request.url.split("?")[0].split("/")[-2:]
        doc = files.get((slug, name))
        if doc is None:
            route.fulfill(status=404, body="")
        elif isinstance(doc, str):
            route.fulfill(status=200, body=doc)
        else:
            _json(route, doc)

    page.route("**/data/decks/*/*", deck_file)
    page.route("**/data/decks/index.json*", lambda route: _json(route, {"decks": decks}))


def serve_data(page, root, files=None):
    """Answer every `data/decks/...` request from the folder `root` (a bench from
    `kit.bench`), with `files` laid over it: {(slug, name): doc}, None for a 404."""
    import mimetypes
    from pathlib import Path
    files = files or {}

    def answer(route):
        rel = route.request.url.split("/data/decks/", 1)[1].split("?")[0]
        parts = rel.split("/")
        key = (parts[0], "/".join(parts[1:]))
        if key in files:
            doc = files[key]
            if doc is None:
                return route.fulfill(status=404, body="")
            return route.fulfill(status=200, body=doc) if isinstance(doc, str) else _json(route, doc)
        path = Path(root) / "decks" / rel
        if not path.is_file():
            return route.fulfill(status=404, body="")
        route.fulfill(status=200, body=path.read_bytes(),
                      content_type=mimetypes.guess_type(path.name)[0] or "text/plain")

    page.route("**/data/decks/**", answer)


def overlay(page, files):
    """Lay `files` over the REAL `data/decks/` (for the few tests still on a real deck)."""
    def answering(doc):
        def answer(route):
            if doc is None:
                return route.fulfill(status=404, body="")
            return route.fulfill(status=200, body=doc) if isinstance(doc, str) else _json(route, doc)
        return answer

    for (slug, name), doc in files.items():
        page.route(f"**/data/decks/{slug}/{name}*", answering(doc))


UNFOLD = "document.querySelectorAll('section.panel.fold > details').forEach(d => { d.open = true; })"


def unfold(page):
    """Open every folded panel: a browser will not read or click what is not visible."""
    page.evaluate(UNFOLD)


def serve_api(page, api):
    """A local server that is up and answers exactly the commands in `api`."""
    page.unmocked = []

    def answer(route):
        req = route.request
        command = req.url.split("/api/", 1)[1].split("?")[0].strip("/")
        if command == "":
            return _json(route, {"ok": True, "commands": sorted(api)})
        if command == "health":
            return _json(route, {"ok": True, "result": {"ok": True, "api": 1}})
        if command not in api:
            page.unmocked.append(command)
            return _json(route, {"ok": False, "error": f"{command}: unmocked in test"}, 500)
        result = api[command]
        if callable(result):
            try:
                args = json.loads(req.post_data or "{}")
            except ValueError:
                args = {}
            result = result(args)
        _json(route, {"ok": True, "command": command, "result": result})

    page.route("**/api/**", answer)


def open_page(browser, viz_server, path, *, decks=None, files=None, api=None, data=None,
              viewport=None, wait=True, before=None):
    """Open `viz/<path>` and return the page once it is idle. The caller closes it."""
    page = browser.new_page(viewport=viewport or {"width": 1440, "height": 900},
                            reduced_motion="reduce")
    page.errors = []
    page.unmocked = []

    def note(err):
        text = str(err)
        if not any(marker in text for marker in IGNORED_ERRORS):
            page.errors.append(text)

    page.on("pageerror", note)
    if data is not None:
        serve_data(page, data, files)
    elif decks is not None:
        serve_decks(page, decks, files)
    elif files:
        overlay(page, files)
    if api is not None:
        serve_api(page, api)
    if before:
        before(page)
    page.goto(f"{viz_server}/viz/{path}")
    if wait:
        page.wait_for_function("() => typeof window.mmWhenIdle === 'function'")
        page.evaluate("() => window.mmWhenIdle({timeout: 20000})")
    return page
