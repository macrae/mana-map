"""The page-state beacon on the pages (`viz/js/page-state.js`), on the fixture bench.

Each page registers one function that describes itself, and the beacon posts that
snapshot to the local server's `page/state` so Jarvis can resolve "this deck". Two
servers, two behaviours:

- a plain static server (how the published site looks): the snapshot is right and
  nothing is posted;
- `serve`'s own handler, started here on a free port with `page_state.PATH` pointed at
  a temp file: the snapshot lands in that file.
"""
from __future__ import annotations

import functools
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from conftest import ROOT, _free_port
from kit.bench import SLUG, bench  # noqa: F401
from kit.browser import open_page

pytestmark = pytest.mark.browser

COLLECT = "() => PageState.collect()"


def _open(browser, base, bench, path):
    """Open a page on the bench, noting every POST to `page/state` in `page.posts`."""
    posts: list[str] = []

    def listen(page):
        page.on("request", lambda r: posts.append(r.url)
                if r.method == "POST" and "/api/page/state" in r.url else None)

    page = open_page(browser, base, path, data=bench, before=listen)
    page.posts = posts
    return page


def test_with_no_server_the_deck_page_names_its_deck_and_posts_nothing(browser, viz_server, bench):
    page = _open(browser, viz_server, bench, f"deck.html?deck={SLUG}")
    try:
        page.wait_for_function("() => window.Api && Api.probed")
        snap = page.evaluate(COLLECT)
        assert snap["page"] == "deck" and snap.get("deck") == SLUG, snap
        page.wait_for_timeout(3500)          # two of the beacon's poll periods: an absence needs a clock
        assert page.posts == []
        assert page.errors == []
    finally:
        page.close()


@pytest.mark.parametrize("path, expect", [
    ("workbench.html?view=table&sort=played", {"page": "workbench", "view": "table"}),
    (f"branch.html?deck={SLUG}&branch=nope", {"page": "branch", "deck": SLUG, "branch": "nope"}),
    ("library.html", {"page": "library"}),
    ("spaces.html", {"page": "spaces", "view": "identity"}),
])
def test_every_other_page_describes_itself(browser, viz_server, bench, path, expect):
    page = _open(browser, viz_server, bench, path)
    try:
        snap = page.evaluate(COLLECT)
        assert {k: snap.get(k) for k in expect} == expect, snap
        assert page.errors == []
    finally:
        page.close()


@pytest.fixture
def serve_server(tmp_path, monkeypatch):
    """serve's own Handler over the repo root, with page/state writing to tmp."""
    from manamap import serve
    from manamap.pilot import page_state

    state = tmp_path / "page" / "state.json"
    monkeypatch.setattr(page_state, "PATH", state)
    port = _free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port),
                                functools.partial(serve.Handler, directory=str(ROOT)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_under_serve_the_snapshot_lands_in_page_state(browser, serve_server, bench):
    base, state = serve_server

    def landed():
        if not state.exists():
            return []
        return [t for t in json.loads(state.read_text())["tabs"].values()
                if t.get("page") == "deck" and t.get("deck") == SLUG]

    page = _open(browser, base, bench, f"deck.html?deck={SLUG}")
    try:
        page.wait_for_function("s => PageState.collect().deck === s", arg=SLUG)
        for _ in range(40):
            if landed():
                break
            page.wait_for_timeout(250)
        assert landed(), "the deck page's snapshot never reached page/state"
        assert page.posts, "the request was never seen"
        assert page.errors == []
    finally:
        page.close()
