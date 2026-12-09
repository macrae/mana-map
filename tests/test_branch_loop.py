"""Phase 3, the branch loop (roadmap 4.4, 4.5, 4.7, 4.10; 2026-12-09).

A branch is one package with a stated kind and intent; it gets a build card when it
opens and after every staged swap, and a Game Changer past the bracket's allowance is
refused there; it cannot be proposed without a mana tune on its final list; and every
merge is in a rendered change log.
"""

import json
import shutil
from types import SimpleNamespace

import pytest

from manamap.pilot import build_card, deck_branch, history

from conftest import requires_data, requires_deck

SLUG = "ur-dragon"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A copy of ur-dragon in a temp data dir (the lifecycle tests' pattern)."""
    from manamap import config
    from manamap.pilot import deck_versions
    real = config.DECKS_DIR / SLUG
    if not (real / "decklist.txt").exists():
        pytest.skip(f"no {SLUG} fixture")
    decks = tmp_path / "decks"
    shutil.copytree(real, decks / SLUG,
                    ignore=shutil.ignore_patterns("branches", "sim", "*.bak", "edits.jsonl*",
                                                  ".edits.lock", ".rebuild.lock", "studies"))
    monkeypatch.setattr(config, "DECKS_DIR", decks)
    monkeypatch.setattr(deck_versions, "report", lambda slug: {"current_version": None})
    return decks


# ── 4.4 kinds, 4.7 intent ───────────────────────────────────────────────────

@requires_deck
def test_a_branch_kind_is_one_of_four(sandbox):
    text = (sandbox / SLUG / "decklist.txt").read_text()
    with pytest.raises(SystemExit, match="one of overhaul, package, upgrade, mana-tune"):
        deck_branch.new(SLUG, "k-v1", text, kind="tweak")
    deck_branch.new(SLUG, "k-v1", text, kind="package", intent="make it faster", from_log="007")
    doc = deck_branch.meta(SLUG, "k-v1")
    assert (doc["kind"], doc["intent"], doc["from_log"]) == ("package", "make it faster", "007")


@requires_data
@requires_deck
def test_a_prompt_only_branch_opens_an_investigation(sandbox, capsys):
    args = SimpleNamespace(slug=SLUG, action="new", name="faster-v1", source=None, objective=None,
                           why=None, kind="overhaul", intent="make the deck faster",
                           from_log=None)
    deck_branch._dispatch(args) if hasattr(deck_branch, "_dispatch") else deck_branch.main(args)
    out = capsys.readouterr().out
    assert "BUILD CARD" in out and "investigation: study" in out
    studies = list((sandbox / SLUG / "studies").glob("*.json"))
    assert len(studies) == 1
    doc = json.loads(studies[0].read_text())
    assert doc["question"] == "make the deck faster" and doc["branch"] == "faster-v1"


# ── 4.5 the build card ──────────────────────────────────────────────────────

@requires_data
@requires_deck
def test_the_build_card_reads_a_real_deck():
    c = build_card.card(SLUG, deck_branch._list_text(SLUG))
    assert c["cards"] == 100 and c["commanders"] and c["lands"] >= 30
    assert c["bracket"]["floor"] >= 1 and "game_changer_cap" in c["bracket"]
    assert "BUILD CARD" in build_card.format_card(c)


@requires_data
@requires_deck
def test_a_game_changer_past_the_cap_is_refused_at_stage(sandbox, monkeypatch):
    """The Jarvis skill's "a Game Changer past the bracket's three is refused on the
    spot" was prose until 2026-12-09. Here it is the stage refusing."""
    text = (sandbox / SLUG / "decklist.txt").read_text()
    deck_branch.new(SLUG, "gc-v1", text)
    monkeypatch.setattr(build_card, "target_bracket", lambda slug: 2)      # cap 0
    from manamap.pilot import card_pool
    pool = card_pool.load_pool()
    have = {e["name"] for e in deck_branch._parsed(SLUG, "gc-v1")}
    gc = next(n for n, r in sorted(pool.items())
              if r.get("game_changer") and n not in have and not r.get("color_identity"))
    out = next(e["name"] for e in deck_branch._parsed(SLUG, "gc-v1")
               if not e.get("is_commander") and "Land" not in (pool.get(e["name"]) or {}).get("type_line", ""))
    with pytest.raises(SystemExit, match="Game Changers for bracket 2"):
        deck_branch.stage(SLUG, "gc-v1", out, gc)
    assert deck_branch._list_text(SLUG, "gc-v1") == text, "a refused swap wrote the list"


# ── 4.4 the mana tune gate ──────────────────────────────────────────────────

def test_the_mana_gate(monkeypatch):
    monkeypatch.setattr(deck_branch, "_sha_of_list", lambda s, b: "sha-now")
    monkeypatch.setattr(deck_branch, "mana_short", lambda s, b: ({"R": 2}, 36))
    assert "no mana tune on the final list" in deck_branch.mana_gate("d", "b", {})
    assert deck_branch.mana_gate("d", "b", {"mana_tune": {"decklist_sha256": "sha-now"}}) is None
    stale = deck_branch.mana_gate("d", "b", {"mana_tune": {"decklist_sha256": "sha-old"}})
    assert "earlier list" in stale
    monkeypatch.setattr(deck_branch, "mana_short", lambda s, b: ({}, 36))
    assert deck_branch.mana_gate("d", "b", {}) is None


def test_a_mana_tune_with_a_shortfall_needs_the_reason(monkeypatch):
    monkeypatch.setattr(deck_branch, "_sha_of_list", lambda s, b: "sha-now")
    monkeypatch.setattr(deck_branch, "mana_short", lambda s, b: ({"B": 1}, 35))
    written = {}
    monkeypatch.setattr(deck_branch, "meta", lambda s, b: {})
    monkeypatch.setattr(deck_branch, "_write_meta", lambda s, b, d: written.update(d))
    with pytest.raises(SystemExit, match="record why it stands"):
        deck_branch.mana_tune("d", "b")
    got = deck_branch.mana_tune("d", "b", why="the splash is two cards")
    assert got["decklist_sha256"] == "sha-now" and written["mana_tune"]["short"] == {"B": 1}


def test_propose_refuses_without_a_tune(monkeypatch, tmp_path):
    (tmp_path / "b").mkdir()
    monkeypatch.setattr(deck_branch, "branch_root", lambda s: tmp_path)
    monkeypatch.setattr(deck_branch, "meta", lambda s, b: {"slug": s, "branch": b})
    monkeypatch.setattr(deck_branch, "mana_gate", lambda s, b, d: "no mana tune on the final list")
    from manamap.pilot import protected
    monkeypatch.setattr(protected, "names", lambda s: [])
    with pytest.raises(SystemExit, match="no mana tune"):
        deck_branch.propose("d", "b", "v1.0.1", study="001")


# ── 4.10 the change log ─────────────────────────────────────────────────────

@pytest.mark.parametrize("staged, want", [
    ([("A", "B"), ("B", "C")], [("A", "C")]),                     # a chain nets to one
    ([("A", "B"), ("B", "A")], []),                               # staged back out
    ([("X", "C"), ("Y", "X")], [("Y", "C")]),                     # a cut card returns
    ([("Forest", "A"), ("B", "Forest")], [("Forest", "A"), ("B", "Forest")]),   # basics are copies
])
def test_net_swaps(staged, want):
    pairs = history.net_swaps([{"out": o, "in": i, "why": "w"} for o, i in staged])
    assert [(p["out"], p["in"]) for p in pairs] == want


def _merged_branch(root, name, at, **extra):
    d = root / "branches" / name
    d.mkdir(parents=True)
    doc = {"branch": name, "opened": "2026-12-01", "why": "faster",
           "staged": [{"out": "A", "in": "B", "why": "B is cheaper"}],
           "merged": {"at": at}, "proposal": {"as_version": "v1.1.0", "why": "ok"}}
    doc.update(extra)
    (d / "branch.json").write_text(json.dumps(doc))


def test_the_history_renders_every_merge_oldest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "deck_dir", lambda slug, branch=None: tmp_path)
    monkeypatch.setattr(history, "_studies", lambda s, b: [])
    _merged_branch(tmp_path, "late-v1", "2026-12-05", kind="upgrade")
    _merged_branch(tmp_path, "early-v1", "2026-11-01")
    (tmp_path / "branches" / "open-v1").mkdir()
    (tmp_path / "branches" / "open-v1" / "branch.json").write_text(json.dumps({"branch": "open-v1"}))
    text = history.render("d")
    assert text.index("early-v1") < text.index("late-v1") and "open-v1" not in text
    assert "A → **B**: B is cheaper" in text
    assert "never measured by the goldfish" in text
    assert "Kind:** upgrade" in text and "Kind:** not stated" in text


def test_the_history_gate_refuses_a_hand_edit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(history, "deck_dir", lambda slug, branch=None: tmp_path)
    monkeypatch.setattr(history, "_studies", lambda s, b: [])
    _merged_branch(tmp_path, "x-v1", "2026-12-05")
    from manamap.pilot import validate_history
    monkeypatch.setattr(validate_history, "deck_dir", lambda slug, branch=None: tmp_path)
    args = SimpleNamespace(slug="d", write=True)
    history.main(args)
    validate_history.main(args)
    assert "OK" in capsys.readouterr().out
    path = tmp_path / history.ARTIFACT
    path.write_text(path.read_text() + "a hand edit\n")
    with pytest.raises(SystemExit):
        validate_history.main(args)
    assert "never hand-edit" in capsys.readouterr().out


@requires_deck
def test_every_tracked_history_is_what_its_branches_render():
    from manamap import config
    checked = 0
    for path in sorted(config.DECKS_DIR.glob("*/CHANGELOG.md")):
        slug = path.parent.name
        assert path.read_text() == history.render(slug), f"{slug}: CHANGELOG.md is stale"
        checked += 1
    assert checked >= 5


def test_the_change_log_never_writes_the_legacy_history():
    """Four decks keep a hand-written HISTORY.md, the pilot's own ledger. The first
    cut of the change log wrote over all four (2026-12-09; git had them back)."""
    assert history.ARTIFACT == "CHANGELOG.md"
    from manamap.pilot.deck_status import VALIDATED
    assert "HISTORY.md" not in VALIDATED
