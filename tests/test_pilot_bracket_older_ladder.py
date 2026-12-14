"""`bracket.written_on_older_ladder`: a file last committed before the current ladder,
and unchanged since, is stale on the bracket; anything newer or edited is checked in full."""
from __future__ import annotations

import os
import subprocess

from manamap.config import BRACKET_LADDER
from manamap.pilot import bracket


def _git(repo, *args, date=None):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    if date:
        env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def _repo(tmp_path, date):
    _git(tmp_path, "init", "-q")
    f = tmp_path / "plan.json"
    f.write_text("{}\n")
    _git(tmp_path, "add", "plan.json")
    _git(tmp_path, "commit", "-qm", "plan", date=date)
    return f


def test_a_file_committed_before_the_ladder_is_older(tmp_path):
    f = _repo(tmp_path, "2026-12-01T12:00:00")
    assert bracket.written_on_older_ladder(f) == "2026-12-01"
    assert BRACKET_LADDER in bracket.older_ladder_note("2026-12-01")


def test_a_file_committed_on_or_after_the_ladder_is_checked(tmp_path):
    f = _repo(tmp_path, f"{BRACKET_LADDER}T12:00:00")
    assert bracket.written_on_older_ladder(f) is None


def test_an_old_file_edited_since_is_checked(tmp_path):
    f = _repo(tmp_path, "2026-12-01T12:00:00")
    f.write_text('{"edited": true}\n')
    assert bracket.written_on_older_ladder(f) is None


def test_a_file_outside_git_is_checked(tmp_path):
    f = tmp_path / "plan.json"
    f.write_text("{}\n")
    assert bracket.written_on_older_ladder(f) is None
