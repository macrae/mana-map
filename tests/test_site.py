"""The public site build (`manamap.site`): the viewer and its data, and nothing else.

The boundary (the pilot, 2026-12-09): what is published is a card-embedding viewer over a
static database. No decks, no fleet, no workbench, no server calls, nothing kept in the
visitor's browser. `site.audit` reads the built files and names anything that crosses it;
these tests plant each crossing and watch it be named.
"""

import pytest

from manamap import site


def test_only_the_viewer_and_its_data_are_planned():
    dests = [rel for _, rel in site.plan()]
    assert f"{site.MOUNT}/index.html" in dests
    assert all(rel.startswith(f"{site.MOUNT}/") for rel in dests), "a file outside the mount"
    data = sorted(rel.split("/data/", 1)[1] for rel in dests if "/data/" in rel)
    assert data == sorted(site.DATA_FILES)
    private = ("decks", "fleet", "workbench", "jarvis", "branch", "library", "deck-view")
    assert not [rel for rel in dests if any(word in rel for word in private)]


def test_the_page_fetches_exactly_the_data_the_site_ships():
    """Both ways: a file the page starts fetching must ship, and nothing ships unread."""
    assert site.page_fetches() == sorted(site.DATA_FILES)


def _site(tmp_path, page, extra=None):
    """A tiny built site: one page plus optional extra files. Returns (dist, planned)."""
    dist = tmp_path / "dist"
    files = {"manamap/index.html": page, **(extra or {})}
    for rel, text in files.items():
        path = dist / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return dist, set(files)


CLEAN = ("<script src='vendor/d3.min.js'></script><script>fetch('data/viewer_cards.json');"
         "img.src='https://cards.scryfall.io/normal/front/a/b/x.jpg'</script>"
         + "".join(words for words, _ in site.REQUIRED))


def test_a_clean_page_passes_the_audit(tmp_path):
    dist, planned = _site(tmp_path, CLEAN, {
        # Third-party code is a pinned library: it names storage and URLs the page never calls.
        "manamap/vendor/d3.min.js": "localStorage; 'https://d3js.org'; '../x'"})
    assert site.audit(dist, planned) == []


@pytest.mark.parametrize("planted, says", [
    ("fetch('/api/decks')", "local API"),
    ("localStorage.setItem('seen', 1)", "visitor's browser"),
    ("document.cookie = 'a=1'", "visitor's browser"),
    ("indexedDB.open('x')", "visitor's browser"),
    ("fetch('../data/decks/index.json')", "outside the site's folder"),
    ("fetch('data/decks/edgar/info.json')", "bench data"),
    ("fetch('data/fleet/analytics.json')", "bench data"),
    ("<a href='workbench.html'>bench</a>", "private page"),
    ("<a href='deck.html?deck=edgar'>deck</a>", "private page"),
    ("<link href='https://fonts.googleapis.com/css2?family=X'>", "outside host (fonts.googleapis.com)"),
    ("<script src='https://cdn.jsdelivr.net/npm/d3@7'></script>", "outside host (cdn.jsdelivr.net)"),
    # Scryfall's API is rate limited to two card lookups a second; pictures use its file host.
    ("<img src='https://api.scryfall.com/cards/named?exact=x&format=image'>", "outside host (api.scryfall.com)"),
])
def test_the_audit_names_each_way_across_the_boundary(tmp_path, planted, says):
    dist, planned = _site(tmp_path, CLEAN + planted)
    found = site.audit(dist, planned)
    assert len(found) >= 1 and any(says in line for line in found), found


def test_a_list_kept_in_the_tab_crosses_no_boundary(tmp_path):
    """sessionStorage is the viewer's "your list" (2026-12-14): it lives in the tab and goes
    with it, so the audit lets it through while it refuses what outlives the tab."""
    dist, planned = _site(tmp_path, CLEAN + "sessionStorage.setItem('manamap-list', '[]')")
    assert site.audit(dist, planned) == []


@pytest.mark.parametrize("words, what", site.REQUIRED)
def test_the_audit_names_what_the_page_must_say_and_does_not(tmp_path, words, what):
    dist, planned = _site(tmp_path, CLEAN.replace(words, ""))
    assert any(f"lacks {what}" in line for line in site.audit(dist, planned))


def test_the_audit_names_a_file_nobody_planned_and_one_over_the_cap(tmp_path, monkeypatch):
    dist, planned = _site(tmp_path, CLEAN, {"manamap/data/big.json": "x" * 5000})
    (dist / "manamap/data/decks").mkdir()
    (dist / "manamap/data/decks/index.json").write_text("{}")
    monkeypatch.setattr(site, "MAX_BYTES", 1000)
    found = site.audit(dist, planned)
    assert any("decks/index.json: not a file the site plans" in line for line in found)
    assert any("big.json" in line and "over the" in line for line in found)


def _plan_from(tmp_path, monkeypatch, page):
    src = tmp_path / "src.html"
    src.write_text(page, encoding="utf-8")
    monkeypatch.setattr(site, "plan", lambda: [(src, f"{site.MOUNT}/index.html")])


def test_build_points_the_page_at_the_sites_own_data(tmp_path, monkeypatch):
    _plan_from(tmp_path, monkeypatch, f"<script>{site.DATA_LINE[0]} fetch(DATA + 'a.json')</script>"
               + "".join(words for words, _ in site.REQUIRED))
    dist = tmp_path / "dist"
    out = site.build(dist, echo=lambda *a: None)
    built = (dist / site.MOUNT / "index.html").read_text()
    assert site.DATA_LINE[1] in built and "../" not in built
    assert out["files"] == 1


def test_build_refuses_a_page_without_the_data_line(tmp_path, monkeypatch):
    _plan_from(tmp_path, monkeypatch, "<script>const DATA = 'somewhere/';</script>")
    with pytest.raises(SystemExit, match="exactly once"):
        site.build(tmp_path / "dist", echo=lambda *a: None)


def test_a_site_that_crosses_the_boundary_is_never_left_in_dist(tmp_path, monkeypatch):
    _plan_from(tmp_path, monkeypatch,
               f"<script>{site.DATA_LINE[0]} fetch('/api/ask'); localStorage.x = 1</script>")
    dist = tmp_path / "dist"
    with pytest.raises(SystemExit, match="crosses the public boundary") as refused:
        site.build(dist, echo=lambda *a: None)
    assert "local API" in str(refused.value) and "visitor's browser" in str(refused.value)
    assert not dist.exists()


@pytest.mark.regression
def test_the_real_site_builds_clean(tmp_path):
    """The tracked viewer and the tracked corpus files, built and audited end to end."""
    dist = tmp_path / "dist"
    out = site.build(dist, echo=lambda *a: None)
    shipped = {p.relative_to(dist).as_posix() for p in dist.rglob("*") if p.is_file()}
    assert shipped == {rel for _, rel in site.plan()}
    assert site.audit(dist) == []
    assert out["largest"] <= site.MAX_BYTES
    # A viewer and five data files: a site of thousands of files means the bench came along.
    assert out["files"] < 40


def test_the_worker_takes_only_its_own_paths_and_a_bad_path_gets_the_404_page():
    """`seanmacrae.com/manamap*` would also take /manamap-anything from the root site."""
    import re
    config = (site.ROOT / "wrangler.toml").read_text(encoding="utf-8")
    patterns = re.findall(r'^pattern = "([^"]+)"', config, flags=re.M)
    assert sorted(patterns) == ["seanmacrae.com/manamap", "seanmacrae.com/manamap/*"]
    assert 'not_found_handling = "404-page"' in config
    page = (site.ROOT / site.VIEWER / "404.html").read_text(encoding="utf-8")
    # Served from any depth, so nothing in it may be a relative address.
    addresses = re.findall(r'(?:href|src)="([^"]+)"', page)
    assert addresses and all(a.startswith(f"/{site.MOUNT}/") for a in addresses), addresses
    assert "<script" not in page
