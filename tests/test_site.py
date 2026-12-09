"""The public site build (`manamap.site`, roadmap 6.2): what ships, and the cap."""

import json

import pytest

from manamap import site


def test_registered_files_come_from_the_page(tmp_path):
    js = tmp_path / "m.js"
    js.write_text("x = DATA_BASE + 'a.json'; y = DATA_BASE + 'b.bin'; z = DATA_BASE + 'a.json';")
    assert site.registered_files(js) == ["a.json", "b.bin"]


def test_the_atlas_registers_the_files_the_site_ships():
    names = site.registered_files()
    assert "viz_index.json" in names and "synergy_graph.json" in names
    assert "combo_details.json" not in names          # Python reads it; no page does


def test_a_deck_ships_without_its_run_records():
    assert site.DECK_SKIP.search("sharknado/experiments/x.json")
    assert site.DECK_SKIP.search("edgar/branches/b/sim/run.json")
    assert not site.DECK_SKIP.search("sharknado/studies/001.json")
    assert not site.DECK_SKIP.search("sharknado/simple.json")


def test_a_large_object_splits_into_parts_that_merge_back():
    doc = {f"card {i}": ["x" * 50] * 10 for i in range(400)}
    parts = site.split_object(doc, part_bytes=20_000)
    assert len(parts) > 1
    assert all(len(json.dumps(p, separators=(",", ":")).encode()) <= 20_000 for p in parts)
    merged = {}
    for p in parts:
        merged.update(p)
    assert merged == doc


def test_build_splits_an_over_cap_object_and_refuses_anything_else(tmp_path, monkeypatch):
    """Driven through `build`: the cap is enforced on what reaches dist/."""
    big = tmp_path / "big.json"
    big.write_text(json.dumps({f"k{i}": "v" * 200 for i in range(200)}))
    monkeypatch.setattr(site, "plan", lambda: [(big, "data/big.json")])
    monkeypatch.setattr(site, "MAX_BYTES", 10_000)
    monkeypatch.setattr(site, "PART_BYTES", 8_000)
    dist = tmp_path / "dist"
    monkeypatch.setattr(site, "ROOT", tmp_path)
    out = site.build(dist, echo=lambda *a: None)
    assert out["split"]["data/big.json"]
    assert not (dist / "data" / "big.json").exists()
    manifest = json.loads((dist / "data" / "big.parts.json").read_text())
    merged = {}
    for name in manifest["parts"]:
        merged.update(json.loads((dist / "data" / name).read_text()))
    assert merged == json.loads(big.read_text())

    blob = tmp_path / "big.bin"
    blob.write_bytes(b"0" * 20_000)
    monkeypatch.setattr(site, "plan", lambda: [(blob, "data/big.bin")])
    with pytest.raises(SystemExit, match="only a JSON object can be split"):
        site.build(dist, echo=lambda *a: None)
