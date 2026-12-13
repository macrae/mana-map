"""The diagnostics board's one read (src/manamap/diagnostics.py; roadmap Epic 8)."""
import json

from manamap import diagnostics, site
from manamap.jarvis import routes as jroutes
from kit.bench import bench, bench_copy  # noqa: F401 — fixtures


def _job(directory, stem, **kw):
    (directory / f"{stem}.json").write_text(json.dumps({"id": stem, **kw}))


def test_jobs_nest_under_their_parent_and_a_silent_heartbeat_is_stale(tmp_path):
    now = 10_000.0
    _job(tmp_path, "prepush-1", label="prepush", state="running",
         started_at=now - 100, updated_at=now - 2)
    _job(tmp_path, "pytest-2", label="pytest unit", state="passed", parent="prepush-1",
         started_at=now - 90, updated_at=now - 50, done=10, total=10)
    _job(tmp_path, "regen-3", label="regen", state="running",
         started_at=now - 900, updated_at=now - 600)          # heartbeat stopped
    (tmp_path / "broken-4.json").write_text("{not json")     # caught mid-write

    doc = diagnostics.jobs(directory=tmp_path, now=now)
    assert doc["n"] == 3
    roots = {j["id"]: j for j in doc["roots"]}
    assert set(roots) == {"prepush-1", "regen-3"}, "a child must nest, not sit at the root"
    assert [c["id"] for c in roots["prepush-1"]["children"]] == ["pytest-2"]
    assert roots["regen-3"]["state"] == "stale"
    assert roots["prepush-1"]["state"] == "running"
    assert doc["counts"] == {"running": 1, "passed": 1, "stale": 1}


def test_no_progress_directory_is_absent_not_empty(tmp_path):
    doc = diagnostics.jobs(directory=tmp_path / "nope", now=0)
    assert "absent" in doc and "roots" not in doc


def test_the_route_graph_is_the_routing_table():
    g = diagnostics.route_graph()
    routes = [n for n in g["nodes"] if n["kind"] == "route"]
    assert [n["key"] for n in routes][:len(jroutes.PRIORITY)] == list(jroutes.PRIORITY)
    assert routes[-1]["key"] == jroutes.DEFAULT and routes[-1]["default"], (
        "the default route is where an unrecognised question lands; it belongs on the board")
    assert {n["key"] for n in routes} == set(jroutes.ROUTES)
    want = {(f"route:{k}", f"agent:{a}") for k, r in jroutes.ROUTES.items() for a in r.agents}
    assert {(e["from"], e["to"]) for e in g["edges"]} == want
    checked = 0
    for n in routes:
        assert n["target_s"] == jroutes.TIERS[n["tier"]]
        checked += 1
    assert checked >= 10


def _finding(key, **kw):
    return dict({"key": key, "status": "open", "kind": "queue", "deck": "d", "text": "t",
                 "act": "manamap pilot queue", "first_seen": "2026-12-01"}, **kw)


def test_findings_are_the_open_unacknowledged_ones_in_a_steady_order(tmp_path):
    path = tmp_path / "findings.json"
    path.write_text(json.dumps({
        "b": _finding("b", kind="sets", deck=None),
        "a": _finding("a", deck="zed"),
        "c": _finding("c", deck="abe"),
        "done": _finding("done", status="closed"),
        "seen": _finding("seen", acked=True)}))
    doc = diagnostics.findings(path)
    assert doc["open"] == 3
    assert [v["key"] for v in doc["items"]] == ["c", "a", "b"], "by kind, then deck, then key"
    assert all(v["act"] for v in doc["items"]), "each finding carries the command that acts"


def test_no_findings_file_or_a_broken_one_is_absent_not_zero(tmp_path):
    assert "absent" in diagnostics.findings(tmp_path / "nope.json")
    broken = tmp_path / "findings.json"
    broken.write_text("{not json")
    doc = diagnostics.findings(broken)
    assert "absent" in doc and "open" not in doc


def test_the_board_never_ships_on_the_public_site():
    shipped = {dest for _, dest in site.plan()}
    assert shipped, "the site plans nothing"
    assert not [dest for dest in shipped if "jarvis" in dest], "the board would be published"


_GOLDFISH = """
import json, sys
from manamap import diagnostics
from manamap.pilot import experiments
from manamap.pilot.common import deck_dir
slug = sys.argv[1]
before = diagnostics.goldfish([slug])
path = deck_dir(slug) / "goldfish_targets.json"
doc = json.loads(path.read_text())
doc["kpis"] = [{"name": "gate", "tier": "primary", "why": "w", "row": "a mana ahead on T5"}]
path.write_text(json.dumps(doc))
experiments.open_thesis(slug, "Fewer rocks?", name="rocks")
row = {"tier": "primary", "row": "a mana ahead on T5", "champion": .5, "branch": .4,
       "delta": -.1, "mde": .05, "ci95_diff": [-.15, -.05], "verdict": "worse"}
reading = {"harness": {"iterations": 300, "seed": 1}, "model_version": "m"}
experiments.record(slug, "try", "A -> B", {}, [row], reading, thesis="rocks", group="g")
experiments.record(slug, "stress", "a wipe", {}, [row], reading)
print(json.dumps({"before": before, "after": diagnostics.goldfish([slug])}))
"""


def test_the_goldfish_block_is_the_pinned_rows_and_each_logged_run(bench_copy):
    """A deck with no declared profile is left out; one with a profile carries its pinned
    rows and every run, tagged or not. PROVED RED by dropping the untagged runs."""
    import os
    import subprocess
    import sys
    from kit.bench import SLUG
    proc = subprocess.run([sys.executable, "-c", _GOLDFISH, SLUG], capture_output=True, text=True,
                          env=dict(os.environ, MANAMAP_DATA_DIR=str(bench_copy), MANAMAP_NO_DAEMON="1"))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.splitlines()[-1])
    assert "absent" in out["before"]
    (deck,) = out["after"]["decks"]
    assert [b["row"] for b in deck["baseline"]] == ["a mana ahead on T5"]
    assert [(r["n"], r["thesis"], r["group"]) for r in deck["runs"]] == [
        (1, "rocks", "g"), (2, None, None)]
    assert deck["runs"][0]["rows"][0]["ci95_diff"] == [-.15, -.05]
    assert [(t["id"], t["state"], t["runs"]) for t in deck["theses"]] == [("rocks", "open", 1)]
