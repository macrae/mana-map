"""The public site, built: `dist/manamap/`, the card viewer and the data it reads.

WHAT IS PUBLISHED IS THE VIEWER AND NOTHING ELSE (the pilot, 2026-12-09). Mana Map on the
web is a card-embedding viewer over a static database: search cards, link cards, walk
paths, explore combos. The workbench, the fleet, the deck and branch pages, Curate, the
old Atlas and Jarvis's board are the pilot's own bench and stay on this machine. So:

  * THE PAGES are the tracked files under `viz/viewer/`: one page, its 404 page, d3
    and the two typefaces beside it.
  * THE DATA is `DATA_FILES`, six corpus files. No `data/decks`, no `data/fleet`.
    A test holds the list to the fetches the page makes, both ways.
  * THE ADDRESS is seanmacrae.com/manamap/ (`MOUNT`), so the build is `dist/manamap/`
    and every path inside it is relative. The page reads `../../data/` in the repo and
    `data/` when built; the build rewrites that one line and refuses if it is not there.
  * `audit` READS THE BUILT FILES and names anything that would break the boundary: a
    file nobody planned, a call to `/api`, browser storage, a path out of the folder, a
    link to a private page, or a request to a host that is not on `HOSTS`; and anything
    the page must say and does not (`REQUIRED`: the fan-content note, the provenance
    mark, the link home, the canonical address, a description). `build` fails on any finding, so a site that crosses the line is never left in `dist/`.

`make site` builds. Publishing is a separate step on the pilot's word (`docs/hosting.md`).
"""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DIST = ROOT / "dist"
#: Where the viewer lives in the repo, and the folder it is served from.
VIEWER = "viz/viewer"
MOUNT = "manamap"
#: The corpus files the viewer fetches. Nothing else under data/ is published.
DATA_FILES = ("viewer_cards.json", "sky_ability.json", "regions_ability.json",
              "neighbours.bin", "combo_index.json", "viewer_embedding.bin")
#: The one line that differs between the repo and the built site.
DATA_LINE = ("const DATA = '../../data/';", "const DATA = 'data/';")
#: The host's per-file limit (Cloudflare static assets: 25 MiB).
MAX_BYTES = 25 * 1024 * 1024
#: Outside hosts the built pages may name: card pictures come from Scryfall's image
#: files. Not its API, which allows two card lookups a second (`export/viewer_cards.py`).
#: The site's own address is named once, as the page's canonical link; nothing is fetched from it.
HOSTS = frozenset({"cards.scryfall.io", "seanmacrae.com"})
#: What the page must SAY, word for word. The four sentences are the note Wizards' Fan
#: Content Policy asks fan content to carry (company.wizards.com/en/legal/fancontentpolicy,
#: last updated 2017-11-15, read 2026-12-09); the mark is the site's provenance rule.
REQUIRED = (
    ("Mana Map is unofficial Fan Content permitted under the Fan Content Policy.", "the fan-content note"),
    ("Not approved/endorsed by Wizards.", "the fan-content note"),
    ("Portions of the materials used are property of Wizards of the Coast.", "the fan-content note"),
    ("©Wizards of the Coast LLC.", "the fan-content note"),
    ("AI-assisted", "the provenance mark"),
    ('href="/"', "the link home"),
    ('<link rel="canonical" href="https://seanmacrae.com/manamap/">', "the canonical address"),
    ('<meta name="description" content="', "the description"),
)
#: Text a built page may not contain, and why. Third-party code in vendor/ is not read:
#: it is a pinned library, and it names storage and URLs in ways the page never calls.
FORBIDDEN = (
    # A path, not a host: `//api.scryfall.com` is the picture host, `/api/…` is `manamap serve`.
    (re.compile(r"(?<![/\w])/api\b(?!\.)"), "calls the local API"),
    # sessionStorage IS allowed (2026-12-14, the pilot): "your list" lives in the tab, with no
    # account, and goes when the tab closes. What persists past the tab is still refused.
    (re.compile(r"localStorage|indexedDB|document\.cookie"),
     "keeps something in the visitor's browser past the tab"),
    (re.compile(r"\.\./"), "reaches outside the site's folder"),
    (re.compile(r"data/(decks|fleet|pods|opponents|queue|outclassed)\b"), "reads the pilot's bench data"),
    (re.compile(r"\b(workbench|deck|branch|fleet|library|jarvis|goldfish|spaces)\.html"),
     "links to a private page"),
)
URL = re.compile(r"https?://([A-Za-z0-9.-]+)")
AUDITED = {".html", ".css", ".js"}


def tracked(prefix):
    out = subprocess.run(["git", "ls-files", "-z", prefix], cwd=ROOT, check=True,
                         capture_output=True).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p]


def plan():
    """Every (source, dest-relative) pair the site ships."""
    pairs = [(ROOT / p, f"{MOUNT}/{p[len(VIEWER) + 1:]}") for p in tracked(VIEWER)]
    pairs += [(ROOT / "data" / name, f"{MOUNT}/data/{name}") for name in DATA_FILES]
    return pairs


def page_fetches(html=None):
    """The data files the viewer page asks for (`DATA + '<file>'`), read from its source."""
    text = (html or (ROOT / VIEWER / "index.html")).read_text(encoding="utf-8")
    return sorted(set(re.findall(r"DATA \+ '([^']+)'", text)))


def audit(dist=DIST, planned=None):
    """Every way the built site crosses the public boundary, as readable lines. Empty = clean."""
    planned = {rel for _, rel in plan()} if planned is None else set(planned)
    found = []
    for path in sorted(p for p in dist.rglob("*") if p.is_file()):
        rel = path.relative_to(dist).as_posix()
        if rel not in planned:
            found.append(f"{rel}: not a file the site plans to ship")
        if path.stat().st_size > MAX_BYTES:
            found.append(f"{rel}: {path.stat().st_size:,} bytes, over the {MAX_BYTES:,}-byte cap")
        if path.suffix not in AUDITED or "/vendor/" in f"/{rel}":
            continue
        text = path.read_text(encoding="utf-8")
        for pattern, why in FORBIDDEN:
            hit = pattern.search(text)
            if hit:
                found.append(f"{rel}: {why} ({hit.group(0)!r})")
        for host in sorted(set(URL.findall(text)) - HOSTS):
            found.append(f"{rel}: names an outside host ({host})")
        if rel == f"{MOUNT}/index.html":
            for words, what in REQUIRED:
                if words not in text:
                    found.append(f"{rel}: lacks {what} ({words!r})")
    return found


def build(dist=DIST, echo=print):
    """Build the site into `dist` (replaced) and audit it. Returns a summary dict."""
    if dist.exists():
        shutil.rmtree(dist)
    pairs = plan()
    if not any(rel == f"{MOUNT}/index.html" for _, rel in pairs):
        raise SystemExit(f"{VIEWER}/index.html is not tracked — there is no page to publish")
    total = 0
    for src, rel in pairs:
        if not src.exists():
            raise SystemExit(f"the site needs {rel} and it does not exist — run the "
                             f"step that makes it, or stop the page from fetching it")
        dest = dist / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rel == f"{MOUNT}/index.html":
            text = src.read_text(encoding="utf-8")
            if text.count(DATA_LINE[0]) != 1:
                raise SystemExit(f"{VIEWER}/index.html must say {DATA_LINE[0]!r} exactly once; "
                                 f"the build rewrites that line to read the site's own data/")
            dest.write_text(text.replace(*DATA_LINE), encoding="utf-8")
        else:
            shutil.copyfile(src, dest)
        total += dest.stat().st_size
    found = audit(dist, {rel for _, rel in pairs})
    if found:
        shutil.rmtree(dist)
        raise SystemExit("the built site crosses the public boundary; nothing was left in "
                         f"{dist.name}/:\n  " + "\n  ".join(found))
    biggest = max(p.stat().st_size for p in dist.rglob("*") if p.is_file())
    summary = {"files": len(pairs), "bytes": total, "largest": biggest}
    echo(f"SITE — {len(pairs)} files, {total / 1e6:,.1f} MB in {dist.name}/{MOUNT}/; "
         f"largest {biggest / 1e6:.1f} MB (cap {MAX_BYTES / 1e6:.1f} MB); audit clean")
    return summary


def check(base_url, dist=DIST, echo=print, workers=16):
    """Every file in `dist` answers 200 at `base_url` (a HEAD each). Returns the misses.

    Run after a deploy: a page can render while a data file it fetches later is a 404,
    and only asking for every file says the whole site arrived.
    """
    import concurrent.futures
    import urllib.request
    rels = sorted(p.relative_to(dist).as_posix() for p in dist.rglob("*") if p.is_file())

    def head(rel):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/{rel}", method="HEAD",
                                     headers={"User-Agent": "manamap-site-check/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return rel, r.status
        except Exception as exc:                         # noqa: BLE001 — reported
            return rel, getattr(exc, "code", None) or type(exc).__name__

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(head, rels))
    misses = [(rel, code) for rel, code in got if code != 200]
    echo(f"SITE CHECK — {len(rels) - len(misses):,} of {len(rels):,} files answer 200 "
         f"at {base_url}")
    for rel, code in misses[:20]:
        echo(f"  {code}  {rel}")
    return misses


def main(argv=None):
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["check"]:
        if len(args) < 2:
            raise SystemExit("usage: python -m manamap.site check <base-url>")
        raise SystemExit(1 if check(args[1]) else 0)
    build()


if __name__ == "__main__":
    main()
