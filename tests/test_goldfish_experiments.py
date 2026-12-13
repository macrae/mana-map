"""The goldfish experiment log (2026-12-12): one append-only file per deck, a run under an
optional thesis and group, and the pinned list's figures beside them. A thesis is an idea
about how the deck operates, opened with a question and closed with the pilot's reason."""

import json
import os
import subprocess
import sys

from kit.bench import SLUG, bench, bench_copy  # noqa: F401 — fixtures
from manamap.pilot import net_change


def _pilot(data, *argv, ok=True):
    env = dict(os.environ, MANAMAP_DATA_DIR=str(data), MANAMAP_NO_DAEMON="1",
               MANAMAP_NET_OFFLINE="1")
    proc = subprocess.run([sys.executable, "-m", "manamap.cli", "pilot", *argv], env=env,
                          capture_output=True, text=True)
    assert (proc.returncode == 0) == ok, proc.stdout + proc.stderr
    return proc.stdout + proc.stderr


def _declare(data):
    path = data / "decks" / SLUG / "goldfish_targets.json"
    doc = json.loads(path.read_text())
    doc.update(kpis=[{"name": "gate", "tier": "primary", "why": "w", "row": "a mana ahead on T5"},
                     {"name": "cards", "why": "w", "row": "extra cards by T8"}],
               stress=[{"kind": "graveyard_exile", "turn": 5, "why": "the wheels come back"}])
    path.write_text(json.dumps(doc))


def _log(data):
    path = data / "decks" / SLUG / "goldfish_log.jsonl"
    return [json.loads(ln) for ln in path.read_text().splitlines()] if path.exists() else []


def test_a_run_is_logged_under_its_thesis_and_read_on_the_thesis_row(bench_copy):
    """PROVED RED by dropping the thesis's own row from the run."""
    _declare(bench_copy)
    _pilot(bench_copy, "thesis", SLUG, "open", "What if the wheels were the win?",
           "--name", "wheel-win", "--row", "killed by T8")
    _pilot(bench_copy, "stress", SLUG, "--iterations", "300", "--thesis", "wheel-win",
           "--group", "yard hate")
    _pilot(bench_copy, "stress", SLUG, "--iterations", "300")
    _pilot(bench_copy, "stress", SLUG, "--iterations", "300", "--no-log")
    opened, *runs = _log(bench_copy)
    # each stress run logs the declared hit and the blocker every deck takes
    assert sorted({r["label"] for r in runs}) == ["blockers from turn 5",
                                                  "graveyard exile before turn 5"]
    exile = [r for r in runs if r["label"].startswith("graveyard")]
    tagged, bare = exile
    assert opened["type"] == "thesis" and opened["id"] == "wheel-win"
    assert (tagged["thesis"], tagged["group"], tagged["n"]) == ("wheel-win", "yard hate", 1)
    assert tagged["iterations"] == 300 and tagged["model_version"] and tagged["decklist_sha256"]
    rows = {r["row"]: r for r in tagged["rows"]}
    assert rows["killed by T8"]["tier"] == "thesis"
    assert all(r["mde"] is not None and r["ci95_diff"] is not None for r in tagged["rows"])
    assert bare["thesis"] is None and "killed by T8" not in {r["row"] for r in bare["rows"]}
    out = json.loads(_pilot(bench_copy, "experiments", SLUG, "--json"))
    assert [t["id"] for t in out["theses"]] == ["wheel-win"]
    assert out["theses"][0]["groups"][0]["name"] == "yard hate"
    assert [r["n"] for r in out["untagged"]] == [3, 4]
    said = _pilot(bench_copy, "experiments", SLUG)
    assert "THESIS wheel-win (open)" in said and "GROUP yard hate" in said
    assert "OK" in _pilot(bench_copy, "validate-experiments", SLUG)


def test_the_pinned_list_has_a_figure_or_a_reason(bench_copy):
    """A row the reading holds has its figure and interval; one it does not, and a KPI with
    no row, are absent with the reason. PROVED RED by reading an absent cell as zero."""
    _declare(bench_copy)
    path = bench_copy / "decks" / SLUG / "goldfish_targets.json"
    doc = json.loads(path.read_text())
    doc["kpis"].append({"name": "commander damage", "why": "w", "row": None, "gap": "no row"})
    path.write_text(json.dumps(doc))
    (bench_copy / "decks" / SLUG / "diagnostic.json").write_text(json.dumps({
        "model_version": "m", "steam": {"extra_cards_by_turn": {
            "8": {"rate": 3.0, "ci95": [2.9, 3.1], "n": 300}}}}))
    base = json.loads(_pilot(bench_copy, "experiments", SLUG, "--json"))["baseline"]["rows"]
    cards = next(b for b in base if b["row"] == "extra cards by T8")
    assert (cards["tier"], cards["rate"], cards["ci95"], cards["n"]) == (
        "secondary", 3.0, [2.9, 3.1], 300)
    gate = next(b for b in base if b["row"] == "a mana ahead on T5")
    assert gate["tier"] == "primary" and "rate" not in gate and "regen" in gate["absent"]
    blind = next(b for b in base if b["name"] == "commander damage")
    assert "rate" not in blind and "blind" in blind["absent"]


def test_a_thesis_is_opened_once_and_closed_with_a_reason(bench_copy):
    """PROVED RED by letting a closed thesis take a run."""
    _declare(bench_copy)
    _pilot(bench_copy, "thesis", SLUG, "open", "More protection?")
    assert "already exists" in _pilot(bench_copy, "thesis", SLUG, "open", "More protection?", ok=False)
    assert "not a goldfish row" in _pilot(bench_copy, "thesis", SLUG, "open", "Faster?",
                                          "--row", "vibes by T3", ok=False)
    assert "say why" in _pilot(bench_copy, "thesis", SLUG, "close", "more-protection",
                               "--state", "dropped", ok=False)
    _pilot(bench_copy, "thesis", SLUG, "close", "more-protection", "--state", "dropped",
           "--why", "it never came up")
    assert "dropped" in _pilot(bench_copy, "thesis", SLUG, "list")
    assert "takes no new runs" in _pilot(bench_copy, "stress", SLUG, "--iterations", "300",
                                         "--thesis", "more-protection", ok=False)
    assert "no thesis" in _pilot(bench_copy, "stress", SLUG, "--iterations", "300",
                                 "--thesis", "nope", ok=False)
    assert [ln["type"] for ln in _log(bench_copy)] == ["thesis", "thesis"]


def test_the_gate_refuses_a_log_that_is_not_what_the_commands_write(bench_copy):
    """PROVED RED by making the validator accept a run under a thesis nobody opened."""
    path = bench_copy / "decks" / SLUG / "goldfish_log.jsonl"
    path.write_text(json.dumps({"type": "run", "n": 1, "thesis": "ghost", "iterations": 300,
                                "model_version": "m", "rows": []}) + "\n")
    assert "was not open" in _pilot(bench_copy, "validate-experiments", SLUG, ok=False)
    path.write_text(json.dumps({"type": "run", "n": 1, "thesis": None, "rows": [
        {"row": "killed by T8", "delta": 0.1}]}) + "\n")
    said = _pilot(bench_copy, "validate-experiments", SLUG, ok=False)
    assert "how many games" in said and "could resolve" in said


def test_a_card_tried_under_a_thesis_is_a_run_with_the_gate_rows(bench_copy):
    """`try` logs only when asked (`--thesis` or `--log`): a bare try writes nothing.
    PROVED RED by leaving the gate rows out of what `try` keeps."""
    from kit.bench import SWAP
    _declare(bench_copy)
    swap = ("try", SLUG, "--out", SWAP[0], "--in", "Island", "--iterations", "300", "--blind-ok")
    _pilot(bench_copy, *swap)
    assert _log(bench_copy) == []
    _pilot(bench_copy, "thesis", SLUG, "open", "Fewer rocks, more cards?", "--name", "rocks")
    said = _pilot(bench_copy, *swap, "--thesis", "rocks", "--group", "signets out")
    assert "THE GATE AND THE WIN" in said and "logged as run #1" in said
    _pilot(bench_copy, *swap, "--log")
    _opened, tagged, bare = _log(bench_copy)
    assert (tagged["kind"], tagged["thesis"], tagged["group"]) == ("try", "rocks", "signets out")
    assert tagged["change"] == {"swaps": [{"out": SWAP[0], "in": "Island"}]}
    gate = next(r for r in tagged["rows"] if r["row"] == "a mana ahead on T5")
    assert gate["tier"] == "primary" and gate["mde"] is not None and gate["delta"] is not None
    assert bare["thesis"] is None and bare["n"] == 2
    assert "OK" in _pilot(bench_copy, "validate-experiments", SLUG)


def test_a_measured_branch_is_one_run_only_when_asked(bench_copy):
    """A regen re-reads an open branch; it must not append a run each time. PROVED RED
    by logging on every `--write`."""
    from kit.bench import BRANCH
    _declare(bench_copy)
    measure = ("net-change", SLUG, "--branch", BRANCH, "--iterations", "300", "--write")
    _pilot(bench_copy, *measure)
    assert _log(bench_copy) == []
    _pilot(bench_copy, "thesis", SLUG, "open", "Fewer rocks?", "--name", "rocks")
    _pilot(bench_copy, *measure, "--thesis", "rocks")
    _opened, run = _log(bench_copy)
    assert (run["kind"], run["branch"], run["thesis"]) == ("net-change", BRANCH, "rocks")
    assert run["iterations"] == 300 and run["model_version"] and run["decklist_sha256"]
    assert {r["row"] for r in run["rows"]} == {"a mana ahead on T5", "extra cards by T8",
                                               *net_change.ROUTE_LABELS["8"]}
    assert all(r["delta"] is not None and r["mde"] is not None for r in run["rows"])
    assert "branch " + BRANCH in _pilot(bench_copy, "experiments", SLUG)


_DASH = """
import json, sys
from manamap.pilot import experiments, stress
from manamap.pilot.common import deck_dir
slug = sys.argv[1]
before = experiments.dashboard(slug)
path = deck_dir(slug) / "goldfish_targets.json"
doc = json.loads(path.read_text())
doc.update(kpis=[{"name": "gate", "tier": "primary", "why": "w", "row": "a mana ahead on T5"},
                 {"name": "cards", "why": "w", "row": "extra cards by T8"},
                 {"name": "commander damage", "why": "w", "row": None}],
           guardrails=[{"row": "mulliganed", "why": "bad keeps"}],
           stress=[{"kind": "graveyard_exile", "turn": 5, "why": "yard"},
                   {"kind": "permanent_removal", "target": "Not A Card", "why": "x"}])
path.write_text(json.dumps(doc))
cell = lambda r: {"rate": r, "ci95": [r - .1, r + .1], "n": 300}
(deck_dir(slug) / "diagnostic.json").write_text(json.dumps({
    "slug": slug, "model_version": "old", "decklist_sha256": "x", "harness": {"iterations": 300},
    "steam": {"extra_cards_by_turn": {str(t): cell(t / 2) for t in range(1, 11)}},
    "mana": {"mulliganed": cell(.2)}}))
first = experiments.dashboard(slug)
two = lambda: {"cleared": cell(.8), "missed": cell(.3)}
(deck_dir(slug) / "diagnostic.json").write_text(json.dumps({
    "slug": slug, "model_version": "old", "decklist_sha256": "x", "harness": {"iterations": 300},
    "steam": {"extra_cards_by_turn": {str(t): cell(t / 2) for t in range(1, 11)}},
    "mana": {"mulliganed": cell(.2)},
    "gate": {"mana_ahead_by_turn": {"4": cell(.3), "5": cell(.5)}, "sets_up": {
        "mana_ahead_by_turn": {"5": {"output.kill_by_turn@8": two()},
                               "4": {"steam.extra_cards_by_turn@8": two()}}}}}))
doc["kpis"][1] = {"name": "win", "why": "w", "row": "killed by T8"}
path.write_text(json.dumps(doc))
gated = experiments.dashboard(slug)["kpis"][0]
doc["kpis"][1] = {"name": "cards", "why": "w", "row": "extra cards by T8"}
path.write_text(json.dumps(doc))
(deck_dir(slug) / "diagnostic.json").write_text(json.dumps({
    "slug": slug, "model_version": "old", "decklist_sha256": "x", "harness": {"iterations": 300},
    "steam": {"extra_cards_by_turn": {str(t): cell(t / 2) for t in range(1, 11)}},
    "mana": {"mulliganed": cell(.2)}}))
row = {"tier": "primary", "row": "extra cards by T8", "champion": 4, "branch": 3, "delta": -1,
       "mde": .2, "ci95_diff": [-1.2, -.8], "verdict": "worse"}
experiments.record(slug, "stress", "x", doc["stress"][0], [row],
                   {"harness": {"iterations": 300}, "model_version": "old"}, landed={"landed_share": .9})
print(json.dumps({"before": before, "after": experiments.dashboard(slug), "gated": gated,
                  "list": experiments.dashboard()}))
"""


def test_the_dashboard_is_the_profile_joined_to_the_reading_and_the_log(bench_copy):
    """PROVED RED by reading a row the reading lacks as a figure, and by joining a hit to
    a run of another hit."""
    proc = subprocess.run([sys.executable, "-c", _DASH, SLUG], capture_output=True, text=True,
                          env=dict(os.environ, MANAMAP_DATA_DIR=str(bench_copy), MANAMAP_NO_DAEMON="1"))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.splitlines()[-1])
    assert "absent" in out["before"] and "kpis" not in out["before"]
    assert out["list"]["decks"] == [SLUG]
    d = out["after"]
    gate, cards, blind = d["kpis"]
    assert gate["tier"] == "primary" and "rate" not in gate and "regen" in gate["absent"]
    assert (cards["rate"], cards["ci95"], cards["turn"]) == (4.0, [3.9, 4.1], "8")
    assert [p["turn"] for p in cards["curve"]] == [str(t) for t in range(1, 11)]
    assert cards["better_is"] == "higher" and cards["what"] and cards["unit"]
    assert "rate" not in blind and "blind" in blind["absent"]
    (guard,) = d["guardrails"]
    assert (guard["rate"], guard["better_is"], guard["why"]) == (.2, "lower", "bad keeps")
    assert "curve" not in guard                      # one figure a game
    exile, removal, blockers = d["stress"]
    assert blockers["standard"] and blockers["kind"] == "blockers" and blockers["run"] is None
    assert not exile["standard"]
    assert exile["run"]["landed"] == {"landed_share": .9} and exile["run"]["rows"][0]["delta"] == -1
    assert removal["run"] is None and "not in this list" in removal["absent"]
    assert d["reading"]["stale_model"] and d["reading"]["stale_list"]
    assert [r["n"] for r in d["experiments"]["runs"]] == [1]
    # The gate's own KPI carries the next KPI's rate when cleared and when missed, and
    # only for the win the profile names (T5 against killed by T8; the T4 cell is another).
    assert "sets_up" not in gate and "sets_up" not in cards
    sets = out["gated"]["sets_up"]
    assert (sets["win"], sets["cleared"]["rate"], sets["missed"]["rate"]) == ("killed by T8", .8, .3)
    assert [p["turn"] for p in out["gated"]["curve"]] == ["4", "5"]


def test_a_snapshot_is_written_once_per_list_and_model(bench_copy):
    """PROVED RED by appending on every ask."""
    _declare(bench_copy)
    root = bench_copy / "decks" / SLUG
    cell = {"rate": 3.0, "ci95": [2.9, 3.1], "n": 300}
    reading = {"slug": SLUG, "model_version": "m1", "decklist_sha256": "x",
               "harness": {"iterations": 300}, "steam": {"extra_cards_by_turn": {"8": cell}}}
    (root / "diagnostic.json").write_text(json.dumps(reading))
    assert "1 row(s)" in _pilot(bench_copy, "experiments", SLUG, "--snapshot")
    assert "nothing written" in _pilot(bench_copy, "experiments", SLUG, "--snapshot")
    (root / "diagnostic.json").write_text(json.dumps(dict(reading, model_version="m2")))
    _pilot(bench_copy, "experiments", SLUG, "--snapshot")
    snaps = _log(bench_copy)
    assert [(s["type"], s["model_version"], s["decklist_sha256"]) for s in snaps] == [
        ("baseline", "m1", "x"), ("baseline", "m2", "x")]
    # The gate is not in this reading: it is left out of the snapshot, never written as 0.
    assert snaps[0]["rows"] == [{"tier": "secondary", "row": "extra cards by T8", **cell}]
    assert "OK" in _pilot(bench_copy, "validate-experiments", SLUG)
    assert "no runs logged" in _pilot(bench_copy, "experiments", SLUG)
    (root / "goldfish_log.jsonl").write_text(json.dumps(
        {"type": "baseline", "decklist_sha256": "x", "model_version": "m",
         "rows": [{"row": "killed by T8", "rate": .5}]}) + "\n")
    assert "its interval" in _pilot(bench_copy, "validate-experiments", SLUG, ok=False)


_FLEET = """
import json, shutil, sys
from manamap.pilot import experiments
from manamap.pilot.common import deck_dir
slug, other = sys.argv[1], sys.argv[1] + "-two"
shutil.copytree(deck_dir(slug), deck_dir(slug).parent / other)
cell = lambda r: {"rate": r, "ci95": [r - .1, r + .1], "n": 300}
for s, kill, gate in ((slug, .5, .4), (other, .7, .6)):
    path = deck_dir(s) / "goldfish_targets.json"
    doc = json.loads(path.read_text())
    doc.update(kpis=[{"name": "gate", "tier": "primary", "why": "w", "row": "a mana ahead on T5"},
                     {"name": "win", "why": "w", "row": "killed by T8"}],
               guardrails=[{"row": "mulliganed", "why": "w"}],
               stress=[{"kind": "graveyard_exile", "turn": 5, "why": "yard"}])
    path.write_text(json.dumps(doc))
    reading = {"slug": s, "model_version": "old", "decklist_sha256": "x", "harness": {"iterations": 300},
               "output": {"kill_by_turn": {str(t): cell(kill * t / 8) for t in range(1, 9)}},
               "gate": {"mana_ahead_by_turn": {"5": cell(gate)}, "declared": cell(gate)}}
    if s == slug:                                      # one deck alone holds this row
        reading["mana"] = {"mulliganed": cell(.2)}
    (deck_dir(s) / "diagnostic.json").write_text(json.dumps(reading))
row = lambda name, d: {"row": name, "champion": .5, "branch": .5 + d, "delta": d, "mde": .05,
                       "ci95_diff": [d - .02, d + .02], "verdict": "worse"}
experiments.record(slug, "stress", "x", json.loads((deck_dir(slug) / "goldfish_targets.json").read_text())["stress"][0],
                   [row("a mana ahead on T5", 0.0), row("killed by T8", -.3)],
                   {"harness": {"iterations": 300}, "model_version": "old"}, landed={"landed_share": .9})
print(json.dumps(experiments.fleet([slug, other])))
"""


def test_the_all_decks_view_reads_each_deck_on_its_own_rows_and_shares_only_what_two_hold(bench_copy):
    """PROVED RED by sharing a row one deck alone holds, by sharing the declared gate, and
    by reading a hit on a row other than the deck's own win."""
    proc = subprocess.run([sys.executable, "-c", _FLEET, SLUG], capture_output=True, text=True,
                          env=dict(os.environ, MANAMAP_DATA_DIR=str(bench_copy), MANAMAP_NO_DAEMON="1"))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.splitlines()[-1])
    assert out["fleet"] and [r["slug"] for r in out["rows"]] == [SLUG, SLUG + "-two"]
    one, two = out["rows"]
    assert (one["gate"]["rate"], one["win"]["rate"]) == (.4, .5)
    assert (two["gate"]["rate"], two["win"]["rate"]) == (.6, .7)
    assert one["bracket"]["group"] and "sleeved" in one
    hit, blk = one["hits"]
    assert blk["kind"] == "blockers" and "absent" in blk
    assert hit["landed_share"] == .9 and hit["win"]["delta"] == -.3 and hit["gate"]["delta"] == 0.0
    assert "absent" in two["hits"][0] and "win" not in two["hits"][0]
    shared = {s["row"]: s for s in out["shared"]}
    assert set(shared["killed by T8"]["cells"]) == {SLUG, SLUG + "-two"}
    assert shared["killed by T8"]["series"] == "output.kill_by_turn" and shared["killed by T8"]["better_is"] == "higher"
    assert "mulliganed" not in shared and "the deck's own gate" not in shared
    per = out["series"]["output.kill_by_turn"]
    assert [p["turn"] for p in per[SLUG]] == [str(t) for t in range(1, 9)]


_TABLE = """
import json, sys
from manamap.pilot import deck_notes, experiments
slug = sys.argv[1]
games = [("win", {"gate_cleared": 1, "game_turns": 8, "wiped_turn": 0}),
         ("win", {"gate_cleared": 1, "game_turns": 9, "wiped_turn": 6}),
         ("loss", {"gate_cleared": 1, "game_turns": 11, "wiped_turn": 5}),
         ("loss", {"gate_cleared": 0, "game_turns": 7}),
         ("loss", {}),
         (None, {"gate_cleared": 1})]                 # a note, not a game
for result, marks in games:
    e = deck_notes.append_entry(slug, "a game", result=result)
    if marks:
        deck_notes.set_marks(slug, e["id"], marks)
print(json.dumps(experiments._table(slug)))
"""


def test_the_table_reads_the_pilots_marks_beside_the_goldfish(bench_copy):
    """PROVED RED by counting the gate on every marked note, game or not."""
    proc = subprocess.run([sys.executable, "-c", _TABLE, SLUG], capture_output=True, text=True,
                          env=dict(os.environ, MANAMAP_DATA_DIR=str(bench_copy), MANAMAP_NO_DAEMON="1"))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.splitlines()[-1])
    assert (out["games"], out["marked"]) == (5, 4)
    cleared, missed = out["gate"]["cleared"], out["gate"]["missed"]
    assert (cleared["won"], cleared["games"], cleared["rate"]) == (2, 3, 0.6667)
    assert cleared["ci95"][0] < .6667 < cleared["ci95"][1]
    assert (missed["won"], missed["games"]) == (0, 1)
    assert out["wiped_turn"] == {"marked": 3, "happened": 2, "median": 6, "min": 5, "max": 6}
    assert out["game_turns"]["median"] == 9 and "commander_removed_turn" not in out
