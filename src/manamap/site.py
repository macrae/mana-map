"""The public site, built: `dist/` from `viz/` and the `data/` the pages read (roadmap 6.2).

The site is static and LLM-free by construction: no chat, no `/api`, nothing that
calls a model. Two rules decide what ships:

  * THE PAGES SAY WHAT THEY READ. The top-level data files are the ones `mana-map.js`
    registers as `DATA_BASE + '<file>'`, read out of the source rather than listed
    here, so a file the page starts fetching ships without a second edit. Beside
    them, the folders the pages fetch from by path: `decks/`, `fleet/`, and
    `eval/space_projections.json`. Inside `decks/`, only TRACKED files, and never a
    deck's `sim/` or `experiments/` (Forge run records, up to 15 MB each, that no
    page reads).
  * NO FILE OVER THE HOST'S CAP. Cloudflare Pages refuses an asset over 25 MiB.
    A JSON OBJECT over the cap is split by key into parts with a small manifest
    (`<name>.parts.json`); the page reads the parts when the whole file 404s
    (`mana-map.js`, `loadSynergyGraph`). Anything else over the cap fails the build
    rather than shipping a site with a hole in it.

`make site` builds; `make deploy` builds and publishes with wrangler.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DIST = ROOT / "dist"
#: Cloudflare Pages' per-asset limit.
MAX_BYTES = 25 * 1024 * 1024
#: Split a large object into parts comfortably under the cap.
PART_BYTES = 20 * 1024 * 1024
#: Folders under data/ the pages fetch by path, and single files beside them.
DATA_DIRS = ("decks", "fleet")
DATA_FILES = ("eval/space_projections.json", "outclassed/validated.json")
#: Never shipped from inside a deck: run records no page reads.
DECK_SKIP = re.compile(r"(^|/)(sim|experiments)/")
#: LOCAL ONLY: the diagnostics board reads `manamap serve`'s /api/diagnostics (jobs on
#: this machine, agent timings) and the public site is LLM-free and API-free, so it
#: never ships (roadmap Epic 8).
LOCAL_ONLY = frozenset({"viz/jarvis.html", "viz/js/jarvis-board.js", "viz/css/jarvis-board.css"})


def registered_files(source=None):
    """The top-level data files the Atlas registers (`DATA_BASE + '<file>'`)."""
    text = (source or (ROOT / "viz" / "js" / "mana-map.js")).read_text(encoding="utf-8")
    return sorted(set(re.findall(r"DATA_BASE \+ '([^'/]+\.[a-z]+)'", text)))


def tracked(prefix):
    out = subprocess.run(["git", "ls-files", "-z", prefix], cwd=ROOT, check=True,
                         capture_output=True).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p]


def plan():
    """Every (source, dest-relative) pair the site ships, before any splitting."""
    pairs = [(ROOT / "index.html", "index.html")]
    pairs += [(ROOT / p, p) for p in tracked("viz") if p not in LOCAL_ONLY]
    for name in registered_files():
        pairs.append((ROOT / "data" / name, f"data/{name}"))
    for rel in DATA_FILES:
        pairs.append((ROOT / "data" / rel, f"data/{rel}"))
    for d in DATA_DIRS:
        for p in tracked(f"data/{d}"):
            if d == "decks" and DECK_SKIP.search(p[len("data/decks/"):]):
                continue
            pairs.append((ROOT / p, p))
    return pairs


def split_object(doc, part_bytes=None):
    """Split a JSON object by key into dicts each serialising under `part_bytes`
    (default `PART_BYTES`, read at call time)."""
    part_bytes = PART_BYTES if part_bytes is None else part_bytes
    parts, cur, size = [], {}, 2
    for key, value in doc.items():
        piece = len(json.dumps({key: value}, separators=(",", ":"), ensure_ascii=False)
                    .encode("utf-8"))
        if cur and size + piece > part_bytes:
            parts.append(cur)
            cur, size = {}, 2
        cur[key] = value
        size += piece
    if cur:
        parts.append(cur)
    return parts


def write_parts(src, dest):
    """Write `dest`'s parts and manifest instead of `dest`. Returns the part names."""
    doc = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise SystemExit(f"{src.name} is over {MAX_BYTES} bytes and not a JSON object — "
                         f"it cannot be split by key; shrink it or host it elsewhere")
    stem = dest.name[:-len(".json")]
    names = []
    for i, part in enumerate(split_object(doc)):
        name = f"{stem}.part{i}.json"
        (dest.parent / name).write_text(json.dumps(part, separators=(",", ":"),
                                                   ensure_ascii=False), encoding="utf-8")
        names.append(name)
    (dest.parent / f"{stem}.parts.json").write_text(
        json.dumps({"source": dest.name, "parts": names}), encoding="utf-8")
    return names


def build(dist=DIST, echo=print):
    """Build the site into `dist` (replaced). Returns a summary dict."""
    if dist.exists():
        shutil.rmtree(dist)
    files, total, split = 0, 0, {}
    for src, rel in plan():
        if not src.exists():
            raise SystemExit(f"the site needs {rel} and it does not exist — run the "
                             f"step that makes it, or stop the page from fetching it")
        dest = dist / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = src.stat().st_size
        if size > MAX_BYTES:
            if src.suffix != ".json":
                raise SystemExit(f"{rel} is {size:,} bytes, over the {MAX_BYTES:,}-byte "
                                 f"cap, and only a JSON object can be split")
            split[rel] = write_parts(src, dest)
            files += len(split[rel]) + 1
            total += sum((dest.parent / n).stat().st_size for n in split[rel])
            continue
        shutil.copyfile(src, dest)
        files += 1
        total += size
    biggest = max((p.stat().st_size for p in dist.rglob("*") if p.is_file()), default=0)
    assert biggest <= MAX_BYTES, "a file over the cap reached dist/"
    summary = {"files": files, "bytes": total, "split": split, "largest": biggest}
    echo(f"SITE — {files:,} files, {total / 1e6:,.1f} MB in {dist.relative_to(ROOT)}/; "
         f"largest {biggest / 1e6:.1f} MB (cap {MAX_BYTES / 1e6:.1f} MB)")
    for rel, names in split.items():
        echo(f"  split {rel} into {len(names)} part(s) + a manifest")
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
