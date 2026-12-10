"""The Jarvis terminal's bridge (`manamap.term`): one pty session, a byte log with offsets."""

import base64
import time

import pytest

from manamap import serve, term


@pytest.fixture()
def shell(monkeypatch):
    """A harmless command in place of `claude`: say hello, then echo what is typed."""
    monkeypatch.setattr(term, "COMMAND", ["sh", "-c", "printf 'ready\\n'; stty -echo; while read l; do echo \"got:$l\"; done"])
    yield
    term.close()


def _text(result):
    return base64.b64decode(result["data"]).decode("utf-8", "replace")


def _until(needle, offset=0, seconds=10):
    seen, deadline = "", time.time() + seconds
    while needle not in seen and time.time() < deadline:
        got = term.read(offset, wait=1)
        seen += _text(got)
        offset = got["offset"]
    return seen, offset


def test_nothing_runs_until_it_is_opened():
    assert term.state() == {"open": False}
    assert term.read(0, wait=0) == {"open": False, "data": "", "offset": 0}
    with pytest.raises(ValueError, match="no terminal session"):
        term.write("ls\n")


def test_what_is_typed_reaches_the_session_and_its_output_comes_back(shell):
    state = term.open_(cols=100, rows=30)
    assert state["open"] and state["alive"] and (state["cols"], state["rows"]) == (100, 30)
    seen, offset = _until("ready")
    assert "ready" in seen
    assert term.write("hello jarvis\n") == {"written": 13}
    seen, offset = _until("got:hello jarvis", offset)
    assert "got:hello jarvis" in seen
    # A read past the end waits and comes back empty rather than repeating itself.
    again = term.read(offset, wait=0.2)
    assert _text(again) == "" and again["offset"] == offset


def test_a_reload_finds_the_same_session_and_replays_its_screen(shell):
    first = term.open_()
    _until("ready")
    second = term.open_(cols=90, rows=20)
    assert second["started"] == first["started"], "opening again started a second session"
    assert (second["cols"], second["rows"]) == (90, 20)
    assert "ready" in _text(term.read(0, wait=0)), "the screen so far was not replayed from offset 0"


def test_a_session_that_ended_says_so_and_the_next_open_starts_a_new_one(shell, monkeypatch):
    monkeypatch.setattr(term, "COMMAND", ["sh", "-c", "echo bye; exit 3"])
    first = term.open_()
    deadline = time.time() + 10
    while term.state()["alive"] and time.time() < deadline:
        term.read(0, wait=0.5)
    assert term.state()["alive"] is False and term.state()["exit"] == 3
    with pytest.raises(ValueError, match="no terminal session"):
        term.write("x")
    monkeypatch.setattr(term, "COMMAND", ["sh", "-c", "echo again; cat"])
    assert term.open_()["started"] != first["started"]
    assert "again" in _until("again")[0]


def test_a_reader_that_fell_behind_is_told_where_the_log_starts(shell, monkeypatch):
    monkeypatch.setattr(term, "KEEP", 1000)
    monkeypatch.setattr(term, "COMMAND", ["sh", "-c", "i=0; while [ $i -lt 400 ]; do echo line-$i-xxxxxxxxxx; i=$((i+1)); done; echo done; cat"])
    term.open_()
    _until("done")
    got = term.read(0, wait=0)
    assert got["start"] > 0 and got["skipped"] == got["start"]
    assert len(base64.b64decode(got["data"])) <= 1000 and "done" in _text(got)


def test_the_command_is_fixed_and_missing_is_said_plainly(monkeypatch):
    monkeypatch.setattr(term, "COMMAND", ["no-such-command-xyz"])
    with pytest.raises(RuntimeError, match="not on PATH"):
        term.open_()
    assert term.state() == {"open": False}


def test_the_server_offers_the_terminal_by_post_only_and_takes_no_command(shell):
    names = {n for n in serve.ENDPOINTS if n.startswith("term/")}
    assert names == {"term/state", "term/open", "term/read", "term/write", "term/resize", "term/close"}
    assert not names & serve.GETTABLE, "a terminal call must never be a GET"
    for name in names:
        assert not {"command", "argv", "cmd", "cwd", "env"} & set(serve.ENDPOINTS[name][1]), name
    state = serve.call("term/open", {"cols": 80, "rows": 24, "command": "rm -rf /", "argv": ["x"]})
    assert state["command"] == "sh"
    serve.call("term/write", {"data": "via the api\n"})
    assert "got:via the api" in _until("got:via the api")[0]
    assert serve.call("term/close", {}) == {"open": False}
