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

@pytest.mark.regression
@requires_deck
def test_a_branch_kind_is_one_of_four(sandbox):
    text = (sandbox / SLUG / "decklist.txt").read_text()
    with pytest.raises(SystemExit, match="one of overhaul, package, upgrade, mana-tune"):
        deck_branch.new(SLUG, "k-v1", text, kind="tweak")
    deck_branch.new(SLUG, "k-v1", text, kind="package", intent="make it faster", from_log="007")
    doc = deck_branch.meta(SLUG, "k-v1")
    assert (doc["kind"], doc["intent"], doc["from_log"]) == ("package", "make it faster", "007")


@pytest.mark.regression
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

@pytest.mark.regression
@requires_data
@requires_deck
def test_the_build_card_reads_a_real_deck():
    c = build_card.card(SLUG, deck_branch._list_text(SLUG))
    assert c["cards"] == 100 and c["commanders"] and c["lands"] >= 30
    assert c["bracket"]["floor"] >= 1 and "game_changer_cap" in c["bracket"]
    assert "BUILD CARD" in build_card.format_card(c)


@pytest.mark.regression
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


@pytest.mark.regression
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


# ── 4.2, 4.3, 4.8 the loop's record and its stopping rule ──────────────────

from manamap.pilot import branch_loop  # noqa: E402


def _round(n, **kpis):
    """kpis: label=(delta, mde, verdict)."""
    return {"n": n, "kpis": {k: {"delta": d, "mde": m, "verdict": v} for k, (d, m, v) in kpis.items()},
            "profile": {"better": 0, "worse": 0, "noise": 0}, "staged": n,
            "decklist_sha256": f"{n:064d}"}


def test_a_kpi_that_fell_is_a_fix_and_all_flat_or_better_is_a_clear_win():
    fix = branch_loop.assess([_round(1, kill=(-0.02, 0.01, "worse"), dmg=(5, 2, "better"))])
    assert fix["status"] == "FIX" and fix["fell"] == ["kill"] and not fix["stop"]
    win = branch_loop.assess([_round(1, kill=(0.0, 0.01, "noise"), dmg=(5, 2, "better"))])
    assert win["status"] == "CLEAR WIN" and win["rose"] == ["dmg"]
    flat = branch_loop.assess([_round(1, kill=(0.0, 0.01, "noise"))])
    assert flat["status"] == "FLAT"


def test_moved_means_a_delta_changed_by_its_mde():
    a = _round(1, dmg=(5.0, 2.0, "better"))
    assert not branch_loop.moved(a, _round(2, dmg=(6.5, 2.0, "better")))   # 1.5 < MDE 2
    assert branch_loop.moved(a, _round(2, dmg=(7.5, 2.0, "better")))       # 2.5 >= 2


def test_the_loop_stops_when_the_kpis_stop_moving():
    rounds = [_round(1, dmg=(5.0, 2.0, "better")), _round(2, dmg=(5.5, 2.0, "better")),
              _round(3, dmg=(5.9, 2.0, "better"))]
    a = branch_loop.assess(rounds)
    assert a["stop"] and a["flat_streak"] == 2 and "clear win" in a["recommendation"]
    assert not branch_loop.assess(rounds[:2])["stop"]


def test_the_loop_stops_at_the_cap_and_names_what_it_needs():
    rounds = [_round(i, dmg=(i * 10.0, 2.0, "noise")) for i in range(1, branch_loop.ROUND_CAP + 1)]
    a = branch_loop.assess(rounds, kind="package")
    assert a["stop"] and "cap" in a["stop_reason"]
    assert "larger overhaul" in a["recommendation"]
    assert "not achievable in this style" in branch_loop.assess(rounds, kind="overhaul")["recommendation"]


def test_a_round_needs_a_current_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(branch_loop, "deck_dir", lambda slug, branch=None: tmp_path)
    with pytest.raises(SystemExit, match="not measured"):
        branch_loop.reading("d", "b", "sha-now")
    (tmp_path / "net_change.json").write_text(json.dumps({"decklist_sha256": "sha-old", "table": []}))
    with pytest.raises(SystemExit, match="earlier list"):
        branch_loop.reading("d", "b", "sha-now")


def test_a_round_is_recorded_once_per_list_and_never_on_a_decided_branch(monkeypatch):
    doc = {"rounds": [{"n": 1, "decklist_sha256": "sha-now"}]}
    monkeypatch.setattr(deck_branch, "is_decided", lambda s, b: False)
    monkeypatch.setattr(deck_branch, "meta", lambda s, b: doc)
    monkeypatch.setattr(deck_branch, "_sha_of_list", lambda s, b: "sha-now")
    with pytest.raises(SystemExit, match="already read this list"):
        branch_loop.record("d", "b")
    monkeypatch.setattr(deck_branch, "is_decided", lambda s, b: True)
    with pytest.raises(SystemExit, match="decided"):
        branch_loop.record("d", "b")


def test_the_net_change_report_leads_with_the_decks_kpis(monkeypatch):
    from manamap.pilot import lane, net_change
    monkeypatch.setattr(lane, "kpi_rows", lambda slug: (
        [("damage @T10", "speed"), ("killed by T6", "the clock")], ["commander damage"], True))
    doc = {"slug": "d", "table": [{"measure": "damage @T10", "delta": 4.0, "mde": 2.0,
                                   "verdict": "better"}]}
    text = "\n".join(net_change.kpi_lines(doc))
    assert "THE DECK'S KPIs (declared)" in text and "directional" in text
    assert "speed: damage @T10" in text and "+4.000" in text
    assert "the clock: killed by T6" in text and "not in this report" in text
    assert "commander damage: no goldfish row — BLIND" in text


def test_the_report_says_which_kpi_is_primary_and_which_guardrail_fell(monkeypatch):
    from manamap.pilot import lane, net_change
    monkeypatch.setattr(lane, "kpi_rows", lambda slug: (
        [("damage @T10", "speed"), ("extra cards by T8", "cards")], [], True))
    monkeypatch.setattr(lane, "profile", lambda slug: {
        "guardrails": ["mulliganed", "missed drop by T5"]})
    doc = {"slug": "d", "table": [
        {"measure": "damage @T10", "delta": 4.0, "mde": 2.0, "verdict": "better"},
        {"measure": "extra cards by T8", "delta": 0.1, "mde": 0.2, "verdict": "noise"},
        {"measure": "mulliganed", "delta": 0.03, "mde": 0.01, "verdict": "worse"},
        {"measure": "missed drop by T5", "delta": 0.0, "mde": 0.01, "verdict": "noise"}]}
    lines = net_change.kpi_lines(doc)
    primary = next(l for l in lines if "damage @T10" in l)
    second = next(l for l in lines if "extra cards by T8" in l)
    assert "PRIMARY" in primary and "PRIMARY" not in second
    assert any("1 of 2 fell" in l for l in lines)
    assert next(l for l in lines if "mulliganed" in l).rstrip().endswith("FELL")
    assert next(l for l in lines if "missed drop by T5" in l).rstrip().endswith("held")


def test_a_fallen_guardrail_makes_the_round_a_fix_even_when_the_kpis_rose():
    r = _round(1, dmg=(5, 2, "better"))
    r["guardrails_fell"] = ["mulliganed"]
    a = branch_loop.assess([r])
    assert a["status"] == "FIX" and "guardrail" in a["why"] and "mulliganed" in a["why"]
    r["guardrails_fell"] = []
    assert branch_loop.assess([r])["status"] == "CLEAR WIN"


def test_a_blind_primary_keeps_the_word_and_no_measured_row_borrows_it(monkeypatch):
    from manamap.pilot import lane, net_change
    monkeypatch.setattr(lane, "kpi_rows", lambda slug: (
        [("extra cards by T8", "cards")], ["commander damage"], True))
    monkeypatch.setattr(lane, "profile", lambda slug: {
        "primary": {"name": "commander damage", "row": None}, "guardrails": []})
    doc = {"slug": "d", "table": [
        {"measure": "extra cards by T8", "delta": 0.1, "mde": 0.2, "verdict": "noise"}]}
    lines = net_change.kpi_lines(doc)
    assert "secondary" in next(l for l in lines if "extra cards by T8" in l)
    blind = next(l for l in lines if "commander damage" in l)
    assert "PRIMARY" in blind and "BLIND" in blind
