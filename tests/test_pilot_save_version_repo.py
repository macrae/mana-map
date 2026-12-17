"""`save-version` against a repository with a real deck's history shape.

The unit tier's `test_save_version_commits_only_the_decks_paths` builds a
seven-card toy deck in an empty repo. This one is the realistic init: a tmp git
repo holding the REAL meren-recursion directory (every artifact it tracks), the
real manifest, the real `.gitignore`, its handbook page and an unrelated tracked
doc, in one prior commit. A swap goes through `deck_edit.edit` against the real
corpus; `save_version` runs with its consistency tail stubbed (the tail is
regen + build-index, which are tested elsewhere) except that the stub rewrites
`index.json`, the way `build-index` does when a list moves.

Realistic init rather than `git clone --local --no-hardlinks` of the repo: the
pack is ~300 MB, and the shape that matters — a deck dir with its full artifact
set, a manifest, ignore rules and other tracked files — is all here.
"""
import json
import shutil
import subprocess

import pytest

from conftest import decklist_names
from manamap import config
from manamap.pilot import deck_edit

OUT = "Sol Ring"


def _editable_black_deck():
    """The subject is CHOSEN, never pinned: a deck edited in place (dev or bench —
    a SLEEVED one is refused by `deck_edit.guard`) that runs Sol Ring and can cast
    a black reanimation spell. meren-recursion was the subject until it was
    sleeved (2026-12); the edit was then refused before the test began."""
    from manamap.pilot import promote
    for slug in ("valgavoth", "meren-recursion"):
        if not (config.DECKS_DIR / slug / "decklist.txt").exists():
            continue
        if promote.stage(slug) in (promote.DEV, promote.BENCH) and OUT in decklist_names(slug):
            return slug
    return None


SLUG = _editable_black_deck() or "valgavoth"
# CHOSEN FROM THE LIST, never pinned: meren's V5 (2026-11-07) took Necromancy in and the edit
# this test makes was refused as a duplicate. IN is the first of these the deck does not run.
_LIST = config.DECKS_DIR / SLUG / "decklist.txt"
_HAVE = decklist_names(SLUG) if _LIST.exists() else set()
IN = next(c for c in ("Necromancy", "Exhume", "Victimize", "Reanimate") if c not in _HAVE)
REAL_ROOT = config.DECKS_DIR.parent.parent

pytestmark = [
    pytest.mark.regression,
    pytest.mark.skipif(not (config.DATA_DIR / "cards.csv").exists()
                       or not (config.DECKS_DIR / SLUG / "decklist.txt").exists(),
                       reason=f"needs the corpus and the tracked {SLUG} deck"),
]


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                          text=True, check=True).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch, request):
    root = tmp_path / "repo"
    decks = root / "data" / "decks"
    decks.mkdir(parents=True)
    # Only what a checkout tracks: the gitignored local state stays behind.
    shutil.copytree(config.DECKS_DIR / SLUG, decks / SLUG,
                    ignore=shutil.ignore_patterns("edits.jsonl*", ".*.lock", "*.bak",
                                                  "*.prev", ".agent-out"))
    if getattr(request, "param", None) == "brew":
        # A brew as Glarb was (2026-12-17): never saved, so no page and no version list.
        for f in ("info.json", "versions.json"):
            (decks / SLUG / f).unlink(missing_ok=True)
    shutil.copy2(config.DECKS_DIR / "index.json", decks / "index.json")
    shutil.copy2(REAL_ROOT / ".gitignore", root / ".gitignore")
    (root / "docs").mkdir()
    (root / "docs" / "notes.md").write_text("tracked, unrelated\n")
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "a prior commit")

    from manamap.pilot import deck_context, deck_history
    monkeypatch.setattr(config, "DECKS_DIR", decks)
    monkeypatch.setattr(deck_history, "_REPO_ROOT", root)
    monkeypatch.setattr(deck_edit, "_NAME_MEMO", {})

    def consistency(slug, echo):
        # build-index's part of the tail: the manifest moves with the list.
        doc = json.loads((decks / "index.json").read_text())
        doc["_test_rebuilt"] = True
        (decks / "index.json").write_text(json.dumps(doc, indent=1) + "\n")
        return {"ran": ["build-index"], "failures": [], "invalid": []}
    monkeypatch.setattr(deck_edit, "_consistency", consistency)
    monkeypatch.setattr(deck_context, "list_change", lambda slug, before_text=None: None)
    return root


def test_save_version_is_the_list_then_its_version_list(repo):
    from manamap.pilot import deck_versions
    assert _editable_black_deck(), ("no dev/bench deck runs Sol Ring and black — "
                                    "repoint `_editable_black_deck`")
    before_versions = len(deck_versions.versions(SLUG))
    head = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "docs" / "notes.md").write_text("an edit the pilot has not committed\n")

    deck_edit.edit(SLUG, [{"op": "swap", "out": OUT, "in": IN}])
    assert deck_edit.unsaved(SLUG) == {"since": "git HEAD", "out": {OUT: 1}, "in": {IN: 1}}

    r = deck_edit.save_version(SLUG, "a reanimation slot for the rock")

    # Two commits: the list, then the version list that can only name it after.
    assert _git(repo, "rev-list", "--count", f"{head}..HEAD").strip() == "2"
    versions_json = f"data/decks/{SLUG}/versions.json"
    committed = _git(repo, "show", "--name-only", "--format=", "HEAD~1").split()
    allowed = (f"data/decks/{SLUG}/", "data/decks/index.json")
    assert committed and all(p.startswith(allowed) for p in committed), committed
    assert f"data/decks/{SLUG}/decklist.txt" in committed
    assert "data/decks/index.json" in committed
    assert versions_json not in committed
    assert not any("edits.jsonl" in p or p.endswith((".lock", ".bak")) for p in committed)
    second = _git(repo, "show", "--name-only", "--format=", "HEAD").split()
    assert versions_json in second and f"data/decks/{SLUG}/decklist.txt" not in second
    assert set(second) == {versions_json}, second
    assert r["commit"] == _git(repo, "rev-parse", "HEAD~1").strip()
    assert r["versions_commit"] == _git(repo, "rev-parse", "HEAD").strip()

    msg = _git(repo, "log", "-1", "--format=%B", "HEAD~1")
    assert "a reanimation slot for the rock" in msg.splitlines()[0]
    assert f"+in {IN} / −out {OUT}" in msg, msg
    assert _git(repo, "log", "-1", "--format=%s").strip().endswith(
        f": V{r['version']} version list")

    assert len(deck_versions.versions(SLUG)) == before_versions + 1
    assert r["version"] == deck_versions.report(SLUG)["current_version"]
    committed_list = json.loads(_git(repo, "show", f"HEAD:{versions_json}"))
    assert committed_list["current_version"] == r["version"]
    # No figure was left behind: the deck's tree is clean after the save.
    assert _git(repo, "status", "--porcelain", "--", f"data/decks/{SLUG}",
                "manuals") == ""
    assert deck_edit.unsaved(SLUG) is None

    # The pilot's unrelated edit is still modified and still uncommitted.
    assert _git(repo, "status", "--porcelain", "--", "docs/notes.md").startswith(" M")


@pytest.mark.parametrize("repo", ["brew"], indirect=True)
def test_a_brews_first_save_writes_its_page_and_starts_its_version_list(repo):
    """A brewing deck with no `info.json` and no `versions.json` (Glarb, 2026-12-17: two saves
    and `make full` refused the push for both). The save writes the page into the list's
    commit and starts the version list in the second; nothing is left behind."""
    deck_edit.edit(SLUG, [{"op": "swap", "out": OUT, "in": IN}])
    r = deck_edit.save_version(SLUG, "first save of a brew")
    assert f"data/decks/{SLUG}/info.json" in r["paths"], r["paths"]
    assert r["versions_paths"] == [f"data/decks/{SLUG}/versions.json"], r
    assert _git(repo, "status", "--porcelain", "--", f"data/decks/{SLUG}") == ""
