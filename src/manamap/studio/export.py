"""The last two steps of a set: the print export and the card back.

export  every polished card at the exact Magic card shape (63 x 88 mm, 2.5 x 3.5 in), in three
        folders: an upload set for MakePlayingCards' template (300 dpi, 0.12 in of bleed on
        every side: 822x1122), the same layout at 600 dpi (1644x2244), and the trimmed card with
        no bleed (1500x2100), for services that take a card-sized image and add their own bleed.
        The card is scaled uniformly, never stretched: the master is 63:88 to within a pixel, and
        that pixel comes out of the card's own black border. The bleed is solid black to match
        it, so an off cut never shows white. A README and a contact sheet ride along. A finished
        card back (art/back/final/back.png) goes in as "000 - Card back.png".

back    a custom card back. Its brief is art/back/style-card.md, whose prompt is everything under
        a "## Prompt" heading, and its references are art/back/base/*. `back` generates n portrait
        options (a dry run unless go=True; a paid call, so the designer says go first). `finish_back`
        takes the chosen option, finds its painted frame (the generator's own black edge is never
        even), and gives it a clean, even black border at the exact card shape.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from manamap.studio import sandbox

CARD_IN = (2.5, 3.5)                 # a Magic card, in inches (63 x 88 mm)
MPC_BLEED_IN = 0.12                  # MakePlayingCards' template: 822x1122 at 300 dpi
BORDER_IN = 0.097                    # a real card's black border (~2.5 mm; 29 px of 745)
BLACK = (10, 10, 10)
BACK_SIZE = "1104x1536"              # portrait, near 63:88; finish_back makes it exact
FOLDERS = {
    "mpc300": ("1 - MPC 300 dpi, 822x1122 (with bleed)", 300, MPC_BLEED_IN),
    "hi600": ("2 - High-res 600 dpi, 1644x2244 (with bleed)", 600, MPC_BLEED_IN),
    "trim600": ("3 - Trimmed 600 dpi, 1500x2100 (exact card, no bleed)", 600, 0.0),
}


# --- geometry -----------------------------------------------------------------------------

def card_at(img, w: int, h: int):
    """The card at exactly w x h: one uniform scale to cover the box, then a centred crop of
    whatever overhangs (a pixel or two of the card's border). Never a stretch."""
    from PIL import Image
    s = max(w / img.width, h / img.height)
    sw, sh = max(w, round(img.width * s)), max(h, round(img.height * s))
    big = img.resize((sw, sh), Image.LANCZOS)
    x, y = (sw - w) // 2, (sh - h) // 2
    return big.crop((x, y, x + w, y + h))


def with_bleed(img, px: int, colour=BLACK):
    from PIL import Image
    if px <= 0:
        return img
    out = Image.new("RGB", (img.width + 2 * px, img.height + 2 * px), colour)
    out.paste(img, (px, px))
    return out


def size_at(dpi: int, bleed_in: float) -> tuple[int, int, int]:
    """(card width, card height, bleed px) at a dpi."""
    return round(CARD_IN[0] * dpi), round(CARD_IN[1] * dpi), round(bleed_in * dpi)


def _safe(name: str) -> str:
    return re.sub(r'[/:\\?*"<>|]', "", name).strip()


# --- export -------------------------------------------------------------------------------

README = """{title}: print files

Every folder holds the same {n} cards at the exact Magic card shape, 63 x 88 mm (2.5 x 3.5 in).

{f1}
    MakePlayingCards' own template: the card plus 0.12 in of black bleed on every side
    (2.74 x 3.74 in). The printer trims the bleed away.

{f2}
    The same layout at 600 dpi, for printers that take 600 dpi.

{f3}
    The card itself, edge to edge, with no bleed: for services that take a card-sized
    image and add their own bleed, and for sharing.
{back}
The bleed is solid black to match the cards' black border. Print at 100%, no scaling.
"""


def export(slug: str, out: Path, cards: list | None = None) -> dict:
    """Write the three folders, the README and a contact sheet to `out`. Every card must be
    polished on its current frame; one that isn't stops the export rather than shipping stale."""
    from PIL import Image

    from manamap.studio import polish
    cards = cards if cards is not None else sandbox.load_set(slug)["cards"]
    missing, sources = [], []
    for c in sorted(cards, key=lambda c: int(c["num"])):
        rec = polish.latest(slug, c)
        if not rec:
            missing.append(f"#{c['num']} {c.get('name', '')}".strip())
            continue
        sources.append((f"{int(c['num']):03d} - {_safe(c['name'])}.png",
                        polish._final(slug, c["num"]) / rec["file"]))
    if missing:
        raise SystemExit("not polished on its current frame, so not exported: " + ", ".join(missing))
    back = sandbox.path(slug, "art/back/final/back.png")
    if back.exists():
        sources.insert(0, ("000 - Card back.png", back))
    out = Path(out)
    written = {}
    for key, (folder, dpi, bleed_in) in FOLDERS.items():
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        w, h, px = size_at(dpi, bleed_in)
        for fn, src in sources:
            img = card_at(Image.open(src).convert("RGB"), w, h)
            with_bleed(img, px).save(d / fn, dpi=(dpi, dpi))
        written[key] = {"folder": str(d), "files": len(sources), "size": (w + 2 * px, h + 2 * px)}
    # a contact sheet of the trimmed cards, ten across
    trim = out / FOLDERS["trim600"][0]
    tiles = [Image.open(trim / fn).resize((250, 350)) for fn, _ in sources]
    cols = 10
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (250 * cols, 350 * rows), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 250, (i // cols) * 350))
    sheet.save(out / "Contact sheet.jpg", quality=85)
    title = sandbox.load_set(slug).get("name", slug) if cards is None else slug
    (out / "README.txt").write_text(README.format(
        title=title, n=len(sources) - (1 if back.exists() else 0),
        f1=FOLDERS["mpc300"][0], f2=FOLDERS["hi600"][0], f3=FOLDERS["trim600"][0],
        back=("\nThe card back is \"000 - Card back.png\" in each folder: upload it as the custom "
              "back for every card.\n" if back.exists() else "")), encoding="utf-8")
    return {"out": str(out), "cards": len(sources), "back": back.exists(), "folders": written}


# --- the card back ------------------------------------------------------------------------

def back_prompt(slug: str) -> str:
    p = sandbox.path(slug, "art/back/style-card.md")
    if not p.exists():
        raise SystemExit("no art/back/style-card.md: write the back's brief first")
    parts = re.split(r"^## Prompt\s*$", p.read_text(encoding="utf-8"), flags=re.M)
    if len(parts) < 2 or not parts[1].strip():
        raise SystemExit("art/back/style-card.md has no '## Prompt' section")
    return re.split(r"^## ", parts[1], flags=re.M)[0].strip()


def back_refs(slug: str) -> list:
    d = sandbox.path(slug, "art/back/base")
    return sorted(p for p in d.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) \
        if d.is_dir() else []


def back(slug: str, n: int = 4, go: bool = False, post=None, key: str | None = None) -> dict:
    """n portrait options for the back. Without go, nothing is sent: the record says what would be."""
    from manamap.studio import art
    text, refs = back_prompt(slug), back_refs(slug)
    plan = {"dry_run": not go, "n": n, "size": BACK_SIZE, "refs": [p.name for p in refs],
            "words": len(text.split()), "model": art.DEFAULT_MODEL}
    if not go:
        return plan
    if post is None:
        import requests
        post = requests.post
    headers = {"Authorization": f"Bearer {key or art.api_key()}"}
    fields = {"model": art.DEFAULT_MODEL, "prompt": text, "n": str(n), "size": BACK_SIZE,
              "quality": "high"}
    if refs:
        files = [("image[]", (f"ref-{i}.jpg", art._upload_bytes(p), "image/jpeg"))
                 for i, p in enumerate(refs)]
        resp = post(f"{art.API}/edits", headers=headers, data=fields, files=files, timeout=900)
    else:
        resp = post(f"{art.API}/generations", headers=headers, json=dict(fields, n=n), timeout=900)
    if getattr(resp, "status_code", 200) >= 400:
        raise SystemExit(f"OpenAI refused the call ({resp.status_code}): {resp.text[:300]}")
    body = resp.json()
    d = sandbox.path(slug, "art/back")
    h = art.prompt_hash(f"{text}|{BACK_SIZE}")
    written = []
    for i, item in enumerate(body.get("data") or []):
        f = d / f"{h}-{i + 1}.png"
        f.write_bytes(base64.b64decode(item["b64_json"]))
        written.append(f.name)
    usage = body.get("usage") or {}
    rec = dict(plan, dry_run=False, hash=h, written=written, usage=usage,
               cost_usd=art.cost(usage, art.DEFAULT_MODEL))
    log = d / f"{h}.calls.json"
    calls = json.loads(log.read_text()) if log.exists() else []
    log.write_text(json.dumps(calls + [rec], indent=1))
    return rec


def frame_box(img, dark: int = 60, cover: float = 0.9) -> tuple[int, int, int, int]:
    """The painted frame inside the generator's black edge: the outermost rows and columns that
    are mostly not dark, sampled away from the corners (where a rounded edge would mislead)."""
    g = img.convert("L").point(lambda v: 255 if v > dark else 0)
    W, H = g.size
    ys, xs = range(H // 8, H - H // 8, 4), range(W // 8, W - W // 8, 4)
    col = [sum(1 for y in ys if g.getpixel((x, y))) / len(ys) for x in range(W)]
    row = [sum(1 for x in xs if g.getpixel((x, y))) / len(xs) for y in range(H)]
    m = 4                                              # skip a light anti-aliased outer pixel
    try:
        L = next(x for x in range(m, W) if col[x] > cover)
        R = max(x for x in range(W - m) if col[x] > cover)
        T = next(y for y in range(m, H) if row[y] > cover)
        B = max(y for y in range(H - m) if row[y] > cover)
    except (StopIteration, ValueError):
        raise SystemExit("could not find the back's painted frame")
    return L, T, R + 1, B + 1


def finish_back(src, dpi: int = 600, max_shave: float = 0.03):
    """The chosen option at the exact card shape with an even black border. A frame that's a
    little wider (or taller) than the card's inner box loses up to `max_shave` of its edge on
    the long side; whatever is left is taken up by the resize, a few percent at most."""
    from PIL import Image
    img = src.convert("RGB")
    L, T, R, B = frame_box(img)
    w, h, _ = size_at(dpi, 0)
    b = round(BORDER_IN * dpi)
    tw, th = w - 2 * b, h - 2 * b
    fw, fh = R - L, B - T
    if fw / fh > tw / th:                              # too wide: shave the sides
        cut = min(fw - round(fh * tw / th), round(fw * max_shave))
        L, R = L + cut // 2, R - (cut - cut // 2)
    else:                                              # too tall: shave top and bottom
        cut = min(fh - round(fw * th / tw), round(fh * max_shave))
        T, B = T + cut // 2, B - (cut - cut // 2)
    frame = img.crop((L, T, R, B)).resize((tw, th), Image.LANCZOS)
    card = Image.new("RGB", (w, h), BLACK)
    card.paste(frame, (b, b))
    return card


def finish_back_file(slug: str, option: str) -> Path:
    from PIL import Image
    src = sandbox.path(slug, f"art/back/{option}")
    if not src.exists():
        raise SystemExit(f"no art/back/{option}")
    out = sandbox.path(slug, "art/back/final")
    out.mkdir(parents=True, exist_ok=True)
    f = out / "back.png"
    finish_back(Image.open(src)).save(f, dpi=(600, 600))
    return f


# --- the commands -------------------------------------------------------------------------

def export_main(args) -> int:
    out = Path(args.out).expanduser() if args.out else sandbox.path(args.slug, "export")
    r = export(args.slug, out)
    print(f"exported {r['cards']} files{' (with the card back)' if r['back'] else ''} -> {r['out']}")
    for key, f in r["folders"].items():
        print(f"  {FOLDERS[key][0]}: {f['files']} x {f['size'][0]}x{f['size'][1]}")
    return 0


def back_main(args) -> int:
    if args.pick:
        f = finish_back_file(args.slug, args.pick)
        print(f"card back finished at exact card shape -> {f}")
        return 0
    r = back(args.slug, n=args.n, go=args.go)
    if r["dry_run"]:
        print(f"DRY RUN -- {r['n']} back options at {r['size']} with {len(r['refs'])} reference(s) "
              f"({', '.join(r['refs']) or 'none'}), prompt {r['words']} words. Add --go to send it.")
    else:
        print(f"wrote {', '.join(r['written'])} in art/back/  cost ${r['cost_usd']}")
    return 0
