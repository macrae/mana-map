"""Browser behaviour: the Jarvis terminal (viz/jarvis.html, local only).

The static test server has no API, so `/api/term/*` is answered here by the REAL bridge
(`serve.call` into `manamap.term`) with a harmless shell in place of `claude`. The page must
start nothing by itself, carry keystrokes in and output back, and find the same session again
after a reload.
"""
from __future__ import annotations

import json

import pytest

from conftest_viz import _record
from manamap import serve, term

pytestmark = pytest.mark.browser


@pytest.fixture()
def shell(monkeypatch):
    monkeypatch.setattr(term, "COMMAND", ["sh", "-c", "printf 'ready\\n'; stty -echo; while read l; do echo \"got:$l\"; done"])
    yield
    term.close()


def _open(browser, viz_server, calls):
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors: list[str] = []
    page.on("pageerror", _record(errors))

    def answer(route):
        name = route.request.url.split("/api/")[1].split("?")[0]
        payload = json.loads(route.request.post_data or "{}")
        calls.append((route.request.method, name, payload))
        if name == "term/read":
            payload["wait"] = 0.2                      # the handler runs on the test's thread
        try:
            body, status = {"ok": True, "command": name, "result": serve.call(name, payload)}, 200
        except (ValueError, RuntimeError) as exc:
            body, status = {"error": str(exc)}, 400
        route.fulfill(status=status, content_type="application/json", body=json.dumps(body))

    page.route("**/api/term/**", answer)
    page.goto(f"{viz_server}/viz/jarvis.html")
    page.js_errors = errors
    return page


def _screen(page):
    return page.evaluate("() => { const r = document.querySelector('#jbTermScreen .xterm-rows'); return r ? r.innerText : ''; }")


def test_the_terminal_starts_on_request_carries_typing_and_survives_a_reload(browser, viz_server, shell):
    calls = []
    page = _open(browser, viz_server, calls)
    try:
        page.wait_for_function("() => !document.getElementById('jbTerm').hidden", timeout=15_000)
        assert page.get_attribute("#jbTerm", "data-state") == "idle"
        assert term.state() == {"open": False}, "opening the page started a session"
        assert [c[1] for c in calls] == ["term/state"]

        page.click("#jbTermGo")
        page.wait_for_function("() => document.getElementById('jbTerm').dataset.state === 'live'", timeout=15_000)
        page.wait_for_function("() => (document.querySelector('#jbTermScreen .xterm-rows') || {innerText: ''}).innerText.includes('ready')", timeout=15_000)
        opened = next(c for c in calls if c[1] == "term/open")[2]
        assert opened["cols"] > 60 and opened["rows"] > 10, f"the screen was measured before it was shown: {opened}"

        page.click("#jbTermScreen")
        page.keyboard.type("hello jarvis")
        page.keyboard.press("Enter")
        page.wait_for_function("() => document.querySelector('#jbTermScreen .xterm-rows').innerText.includes('got:hello jarvis')", timeout=15_000)
        assert all(method == "POST" for method, _, _ in calls), "a terminal call went out as a GET"
        started = term.state()["started"]

        page.reload()
        page.wait_for_function("() => document.getElementById('jbTerm').dataset.state === 'live'", timeout=15_000)
        page.wait_for_function("() => document.querySelector('#jbTermScreen .xterm-rows').innerText.includes('got:hello jarvis')", timeout=15_000)
        assert term.state()["started"] == started, "the reload started a second session"
        assert page.js_errors == []
    finally:
        page.close()


def test_without_a_server_there_is_no_terminal(browser, viz_server):
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    try:
        page.goto(f"{viz_server}/viz/jarvis.html")
        page.wait_for_function("() => !document.getElementById('jbAbsent').hidden", timeout=15_000)
        assert page.is_hidden("#jbTerm")
    finally:
        page.close()
