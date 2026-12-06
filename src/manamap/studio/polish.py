"""Stages 7-9 of the card pipeline: frame, polish, QA, and the print render.

    frame   the card through card.js (the house frame) at 1088x1520 -> art/<num>/final/framed.png,
            plus regions.json: the frame and crown (repaintable) and the protected rects (the
            name and type plates, the art, the text box, the P/T, the info line)
    polish  an OpenAI masked edit that may repaint ONLY the frame and the crown; every protected
            rect is then pasted back from framed.png, so the art, text, pips and icons are the
            renderer's to the pixel whatever the model did -> final/polished-<hash>.png
    qa      deterministic checks, the protected pixels above all
    render  the polished card padded with 1/8" of black bleed -> print/<num>.png, and a
            home-test PDF at true size with crop marks
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from manamap.studio import sandbox

STATIC = Path(__file__).parent / "static"
WIDTH, HEIGHT = 1088, 1520           # 63:88 to the pixel row; multiples of 16 for the model
CARD_IN = 2.5                        # inches across a printed card
BLEED_IN = 0.125
PAD = 3                              # px of margin kept around each protected rect
MIN_FS = 0.6                         # the smallest rules size (em) QA accepts
MODEL = "gpt-image-2.6-sunburst"

PROMPT = (
    "This is a finished trading-card design. Repaint ONLY the transparent (masked) areas: the "
    "{frame} between the black outer border and the panels{crown_area}. Make that frame look like "
    "a real, professionally printed premium fantasy trading card frame: {material}, subtle "
    "embossed bevels and highlights, crisp thin dark pinlines framing each panel{crown_look}, and "
    "soft consistent light from the upper left. The solid black outer border is protected and "
    "stays plain black. Keep the layout, every edge and every proportion exactly where they are. "
    "Do not add any text, letters, numbers, symbols, logos, crowns or ornaments that are not "
    "already there, and no watermarks. Do not change anything inside the protected areas.")
MATERIAL = {
    "gold": ("multicolour gold card frame", "fine metallic gold-leaf texture"),
    "rainbow": ("five-colour card frame", "a rich iridescent blend of white, blue, black, red and "
                "green under fine metallic gold-leaf detailing"),
    "artifact": ("silver artifact card frame", "brushed and engraved silver-steel metal texture"),
    "land": ("earth-toned land card frame", "carved stone and aged bronze texture, keeping the "
             "frame's existing colours"),
    "W": ("white card frame", "pale polished marble and ivory with fine gold detailing"),
    "U": ("blue card frame", "deep sea-blue lacquer and polished sapphire-glass texture"),
    "B": ("black card frame", "dark smoky obsidian stone with subtle silver detailing"),
    "R": ("red card frame", "ember-red enamel over forged copper texture"),
    "G": ("green card frame", "living green jade and carved wood texture"),
}


def _final(slug, num) -> Path:
    return sandbox.path(slug, f"art/{num}/final")


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def tone(card: dict) -> str:
    raw = (card.get("colors") or "").upper()
    cols = [c for c in raw if c in "WUBRG"] if all(c in "WUBRG" for c in raw) else []
    if card.get("group") == "Commander":
        return "rainbow"
    if "Land" in (card.get("card_type") or ""):
        return "land"
    if len(cols) == 1:
        return cols[0]
    return "gold" if len(cols) > 1 else "artifact"


NAMES = {"W": "white", "U": "blue", "B": "black", "R": "red", "G": "green"}


def prompt(card: dict) -> str:
    """The polish prompt for this card's tone. A crown is named only on a legendary card (a
    plain card has none, and naming one invites the model to paint one); a two-colour gold card
    keeps its split pinline in its two colours."""
    frame, material = MATERIAL[tone(card)]
    legendary = "Legendary" in (card.get("supertype") or card.get("type_line") or "")
    raw = (card.get("colors") or "").upper()
    ident = "".join(c for c in (card.get("identity") or "").upper() if c in NAMES)
    if tone(card) == "land" and len(ident) == 2:
        # A dual land shows its two colours, split down the middle (Tilden, 2026-11-29: the
        # polish turned its black/green split into even bronze).
        material = (f"carved stone and aged bronze texture, with the frame's colours kept exactly "
                    f"as drawn: the left half tinted {NAMES[ident[0]]} and the right half tinted "
                    f"{NAMES[ident[1]]}, meeting softly in the middle")
    elif tone(card) == "land" and len(ident) == 1:
        material = (f"carved stone and aged bronze texture, tinted {NAMES[ident[0]]} as drawn")
    if tone(card) == "gold" and len(raw) == 2 and all(c in NAMES for c in raw):
        material += (f", with the thin inner pinline split half {NAMES[raw[0]]} and half "
                     f"{NAMES[raw[1]]} exactly as it is drawn")
    return PROMPT.format(
        frame=frame, material=material,
        crown_area=", and the ornamental crown above the name" if legendary else "",
        crown_look=(", a refined engraved filigree crown arching over the name plate"
                    if legendary else ""))


# --- 7. frame ------------------------------------------------------------------------

def frame(slug: str, card: dict) -> dict:
    """Render the card in the house frame with its approved pick, record the regions."""
    from playwright.sync_api import sync_playwright

    from manamap.studio import art
    num = card["num"]
    pick = art.selected(slug).get(str(num))
    if not pick:
        raise SystemExit(f"#{num}: no art is picked yet")
    art_file = (sandbox.path(slug, "art") / pick).resolve()
    out = _final(slug, num)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--allow-file-access-from-files"])
        pg = b.new_page(viewport={"width": WIDTH + 200, "height": HEIGHT + 200},
                        device_scale_factor=1)
        pg.goto((STATIC / "render.html").as_uri())
        pg.wait_for_function("window.studioReady === true")
        regions = pg.evaluate("([c, a, w]) => renderOne(c, a, w)",
                              [card, art_file.as_uri(), WIDTH])
        pg.locator(".mcard").screenshot(path=str(out / "framed.png"))
        b.close()
    from PIL import Image
    im = Image.open(out / "framed.png").convert("RGB")
    if im.size != (WIDTH, HEIGHT):
        im = im.resize((WIDTH, HEIGHT))
        im.save(out / "framed.png")
    regions.update({"art": pick, "sha": _sha(out / "framed.png"), "size": [WIDTH, HEIGHT]})
    (out / "regions.json").write_text(json.dumps(regions, indent=1))
    return regions


def framed_record(slug: str, card: dict) -> dict | None:
    p = _final(slug, card["num"]) / "regions.json"
    if not p.exists() or not (_final(slug, card["num"]) / "framed.png").exists():
        return None
    rec = json.loads(p.read_text())
    if rec.get("sha") != _sha(_final(slug, card["num"]) / "framed.png"):
        return None                     # the PNG moved under the record: not a frame we can trust
    return rec


# --- 8. polish -----------------------------------------------------------------------

def boxes(regions: dict, size=(WIDTH, HEIGHT)):
    """(open, keep): the rects the model may repaint (the frame, the crown) and the protected
    rects (each panel and the info line, padded), all clamped to the card."""
    W, H = size

    def clamp(x0, y0, x1, y1):
        return (max(0, int(x0)), max(0, int(y0)), min(W, int(round(x1))), min(H, int(round(y1))))
    f = regions["frame"]
    opened = [clamp(f["x"] + 2, f["y"] + 2, f["x"] + f["w"] - 2, f["y"] + f["h"] - 2)]
    if regions.get("crown"):
        c = regions["crown"]
        opened.append(clamp(c["x"] - PAD, c["y"] - PAD, c["x"] + c["w"] + PAD, c["y"] + c["h"] + PAD))
    keep = [clamp(r["x"] - PAD, r["y"] - PAD, r["x"] + r["w"] + PAD, r["y"] + r["h"] + PAD)
            for r in regions["keep"]]
    return opened, keep


def mask(regions: dict, size=(WIDTH, HEIGHT), base=None):
    """RGBA: opaque = KEEP (the black border and every panel), transparent = the model may
    repaint (the frame and the crown, minus the panels). Given the render (`base`), the crown
    is opened along ITS OWN SILHOUETTE (its drawn pixels, dilated a few px), not its bounding
    box -- the box rises into the black border, and the model painted a grey haze across it
    (Michelle, 2026-11-29)."""
    from PIL import Image, ImageFilter
    m = Image.new("RGBA", size, (0, 0, 0, 255))
    opened, keep = boxes(regions, size)
    m.paste((0, 0, 0, 0), opened[0])                          # the frame
    if len(opened) > 1:                                       # the crown
        cb = opened[1]
        if base is None:
            m.paste((0, 0, 0, 0), cb)
        else:
            drawn = base.convert("L").crop(cb).point(lambda v: 255 if v > 40 else 0)
            drawn = drawn.filter(ImageFilter.MaxFilter(9))     # a small margin round it
            alpha = m.getchannel("A")
            alpha.paste(Image.new("L", drawn.size, 0), cb[:2], drawn)
            m.putalpha(alpha)
    for b in keep:
        m.paste((0, 0, 0, 255), b)
    return m


def paste_back(out_img, framed_img, regions: dict):
    """EVERYTHING THE MASK KEEPS, from the render, exactly: the black border, every panel and
    the info line. Only the opened frame and crown take the model's pixels. (2026-11-29: the
    first version restored only the panels, and Michelle's polish left a grey haze in the black
    border, which the model had been asked, but not made, to keep.)"""
    from PIL import Image
    base = framed_img.convert("RGB")
    keep = mask(regions, base.size, base).getchannel("A")    # 255 = keep the render's pixel
    return Image.composite(base, out_img.convert("RGB").resize(base.size), keep)


def kept_changed(pol, framed, regions: dict) -> bool:
    """True when any pixel the mask keeps differs from the render."""
    from PIL import Image, ImageChops
    keep = mask(regions, framed.size, framed).getchannel("A")
    diff = ImageChops.difference(pol.convert("RGB"), framed.convert("RGB")).convert("L")
    return bool(ImageChops.multiply(diff.point(lambda v: 255 if v else 0), keep).getbbox())


def latest(slug: str, card: dict) -> dict | None:
    """The newest polish of the CURRENT frame, or None."""
    p = _final(slug, card["num"]) / "polishes.json"
    if not p.exists():
        return None
    framed = framed_record(slug, card)
    rows = [r for r in json.loads(p.read_text())
            if framed and r.get("framed_sha") == framed.get("sha")
            and (_final(slug, card["num"]) / r["file"]).exists()]
    return rows[-1] if rows else None


def polish(slug: str, card: dict, go: bool = False, again: bool = False,
           post=None, key: str | None = None) -> dict:
    """A dry run unless `go`. One OpenAI masked edit of the framed card, protected rects
    pasted back, the call logged in card.json. The same frame + prompt is never paid twice."""
    import base64

    from PIL import Image

    from manamap.studio import art, pipeline
    num = card["num"]
    regions = framed_record(slug, card)
    if not regions:
        raise SystemExit(f"#{num}: not framed (or the frame moved) -- `manamap studio frame {slug} {num}`")
    out = _final(slug, num)
    text = prompt(card)
    h = hashlib.sha256(f"{regions['sha']}|{text}|{MODEL}".encode()).hexdigest()[:10]
    log = out / "polishes.json"
    rows = json.loads(log.read_text()) if log.exists() else []
    if any(r["hash"] == h for r in rows) and not again:
        raise SystemExit(f"#{num}: this frame is already polished with this prompt ({h}); "
                         "pass --again to pay for another")
    plan = {"model": MODEL, "size": f"{WIDTH}x{HEIGHT}", "tone": tone(card), "prompt": text,
            "pricing": {"as_of": art.PRICING["as_of"], "source": art.PRICING["source"]}}
    if not go:
        return dict(plan, dry_run=True)
    framed = Image.open(out / "framed.png").convert("RGB")
    m = mask(regions, framed.size, framed)

    def png(im):
        b = io.BytesIO()
        im.save(b, "PNG")
        return b.getvalue()
    if post is None:
        import requests
        post = requests.post
    resp = post(f"{art.API}/edits", headers={"Authorization": f"Bearer {key or art.api_key()}"},
                data={"model": MODEL, "prompt": text, "n": "1", "size": f"{WIDTH}x{HEIGHT}",
                      "quality": "high"},
                files=[("image[]", ("card.png", png(framed), "image/png")),
                       ("mask", ("mask.png", png(m), "image/png"))], timeout=600)
    if getattr(resp, "status_code", 200) >= 400:
        raise SystemExit(f"OpenAI refused the polish ({resp.status_code}): {resp.text[:400]}")
    body = resp.json()
    raw = Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"]))).convert("RGB")
    if raw.size != framed.size:
        raw = raw.resize(framed.size, Image.LANCZOS)
    raw.save(out / f"polished-{h}.raw.png")
    paste_back(raw, framed, regions).save(out / f"polished-{h}.png")
    usage = body.get("usage") or {}
    rec = dict(plan, kind="polish", hash=h, file=f"polished-{h}.png", framed_sha=regions["sha"],
               usage=usage, cost_usd=art.cost(usage, MODEL))
    log.write_text(json.dumps(rows + [rec], indent=1))
    pipeline.log_call(slug, card, {k: rec[k] for k in ("kind", "hash", "model", "usage", "cost_usd")})
    return rec


# --- a touch-up: a masked fix to ONE candidate, everything else pasted back ------------------

TOUCHUP_PROMPT = ("Repaint ONLY the transparent (masked) areas of this image; everything else must "
                  "stay exactly as it is, and the repainted areas must match it seamlessly in "
                  "style, light and colour. The fix: ")


def touchup_mask(size, boxes):
    """RGBA, opaque everywhere (keep) except the boxes (x, y, w, h as fractions of the image),
    which are transparent (repaint)."""
    from PIL import Image, ImageDraw
    w, h = size
    m = Image.new("RGBA", size, (0, 0, 0, 255))
    d = ImageDraw.Draw(m)
    for (x, y, bw, bh) in boxes:
        d.rectangle([int(x * w), int(y * h), int((x + bw) * w), int((y + bh) * h)],
                    fill=(0, 0, 0, 0))
    return m


def touchup_blend(raw, base, boxes, feather: int = 6):
    """The model's pixels inside the boxes, the base's everywhere else, with a few pixels of
    feather inside each box's edge so the seam does not show. Outside the boxes: identical."""
    from PIL import Image, ImageFilter
    keep = touchup_mask(base.size, boxes).getchannel("A")
    soft = keep.filter(ImageFilter.MaxFilter(feather * 2 + 1)).filter(ImageFilter.GaussianBlur(feather))
    soft = Image.composite(keep, soft, keep)            # never soften INTO the kept area
    return Image.composite(base, raw, soft)


def touchup(slug: str, card: dict, src: str, boxes: list, note: str, refs: list = (),
            go: bool = False, post=None, key: str | None = None) -> dict:
    """A dry run unless `go`: one OpenAI masked edit of candidate `src` (art/<num>/<src>) that
    may repaint only `boxes`, with optional reference images (inside the set) attached after
    it; the result is blended back so every pixel outside the boxes is the candidate's own.
    Writes art/<num>/<stem>-touch-<hash>.png beside the candidates."""
    import base64

    from PIL import Image

    from manamap.studio import art, pipeline, sandbox
    num = card["num"]
    d = sandbox.path(slug, f"art/{num}")
    base_p = d / src
    if not base_p.is_file():
        raise SystemExit(f"#{num}: no candidate {src}")
    if not boxes or not (note or "").strip():
        raise SystemExit("a touch-up needs at least one --box and a --note")
    for b in boxes:
        if len(b) != 4 or not all(0 <= v <= 1 for v in b) or b[0] + b[2] > 1 or b[1] + b[3] > 1:
            raise SystemExit(f"box {b} is not x,y,w,h fractions inside the image")
    root = sandbox.path(slug, "").resolve()
    ref_paths = []
    for r in refs:
        rp = (root / r).resolve() if not str(r).startswith("/") else Path(r).resolve()
        if root not in rp.parents or not rp.is_file():
            raise SystemExit(f"reference {r} is not a file inside the set")
        ref_paths.append(rp)
    text = TOUCHUP_PROMPT + note.strip()
    h = hashlib.sha256(f"{src}|{boxes}|{text}|{[str(p) for p in ref_paths]}|{MODEL}".encode()
                      ).hexdigest()[:10]
    out = d / f"{Path(src).stem}-touch-{h}.png"
    plan = {"model": MODEL, "src": src, "boxes": boxes, "prompt": text,
            "references": [str(p.relative_to(root)) for p in ref_paths], "out": out.name}
    if not go:
        return dict(plan, dry_run=True)
    if out.exists():
        raise SystemExit(f"#{num}: this exact touch-up already exists ({out.name})")
    base = Image.open(base_p).convert("RGB")

    def png(im):
        b = io.BytesIO()
        im.save(b, "PNG")
        return b.getvalue()
    if post is None:
        import requests
        post = requests.post
    files = [("image[]", ("candidate.png", png(base), "image/png"))]
    files += [("image[]", (f"ref-{i}.jpg", art._upload_bytes(p), "image/jpeg"))
              for i, p in enumerate(ref_paths)]
    files.append(("mask", ("mask.png", png(touchup_mask(base.size, boxes)), "image/png")))
    resp = post(f"{art.API}/edits", headers={"Authorization": f"Bearer {key or art.api_key()}"},
                data={"model": MODEL, "prompt": text, "n": "1",
                      "size": f"{base.size[0]}x{base.size[1]}", "quality": "high"},
                files=files, timeout=600)
    if getattr(resp, "status_code", 200) >= 400:
        raise SystemExit(f"OpenAI refused the touch-up ({resp.status_code}): {resp.text[:400]}")
    body = resp.json()
    raw = Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"])))
    raw = Image.alpha_composite(Image.new("RGBA", raw.size, (0, 0, 0, 255)), raw.convert("RGBA")
                                ).convert("RGB")       # a transparent return reads as black
    if raw.size != base.size:
        raw = raw.resize(base.size, Image.LANCZOS)
    usage = body.get("usage") or {}
    rec = dict(plan, kind="touchup", hash=h, usage=usage, cost_usd=art.cost(usage, MODEL))
    blank = [b for b in boxes if touchup_is_blank(raw, base, b)]
    if blank:
        pipeline.log_call(slug, card, {**{k: rec[k] for k in ("kind", "hash", "model", "usage",
                                                             "cost_usd")}, "refused": "blank"})
        raise SystemExit(f"#{num}: the model returned a blank (black) area in box(es) {blank}; "
                         f"nothing written (charged ${rec['cost_usd']:.4f})")
    touchup_blend(raw, base, boxes).save(out)
    pipeline.log_call(slug, card, {k: rec[k] for k in ("kind", "hash", "model", "usage", "cost_usd")})
    return rec


def touchup_is_blank(raw, base, box, floor: float = 6.0) -> bool:
    """True when the model left a box empty: near-black and flat where the candidate was not
    (2026-12-05, #28's paws came back as a black square and were saved as a candidate)."""
    w, h = base.size
    r = (int(box[0] * w), int(box[1] * h), int((box[0] + box[2]) * w), int((box[1] + box[3]) * h))

    def dark(im):                                       # share of near-black pixels in the box
        hist = im.crop(r).convert("L").histogram()
        return sum(hist[:int(floor * 2)]) / max(1, sum(hist))
    # a share, not a mean: #20's blank box kept a few painted pixels at its edge (std 17.7)
    return dark(raw) > 0.8 and dark(base) < 0.3


def touchup_main(args) -> int:
    from manamap.studio import art, sandbox
    card = art.find(sandbox.load_set(args.slug)["cards"], [args.card])[0]
    boxes = [tuple(float(v) for v in b.split(",")) for b in args.box]
    rec = touchup(args.slug, card, args.src, boxes, args.note, args.ref or [], go=args.go)
    print(f"#{card['num']} {card['name']}: touch-up of {rec['src']}, {len(boxes)} area(s), "
          f"{len(rec['references'])} reference(s) -> {rec['out']}")
    print("  prompt: " + rec["prompt"])
    if rec.get("dry_run"):
        print("nothing sent: this was a dry run. Add --go to touch it up.")
    else:
        print(f"  cost ${rec['cost_usd']}")
    return 0


# --- 9. QA and the print render ---------------------------------------------------------

def rules_fit_fails(regions: dict) -> list[str]:
    """The rules-text fit check. `fs` is the font size the frame shrank the rules to; it is
    ABSENT (None) when the card has no rules text to fit -- a basic land's text box holds only
    its mana symbol -- and absent is not zero, so there is nothing to fail."""
    fs = regions.get("fs")
    if fs is not None and fs < MIN_FS:
        return [f"rules text shrank to {fs}em (< {MIN_FS})"]
    return []


def qa(slug: str, card: dict) -> list[str]:
    """[] when the card is ready for Sean's final sign-off; else every reason it is not."""
    from PIL import Image, ImageChops

    from manamap.studio import art, pipeline
    num = card["num"]
    fails = []
    doc = pipeline.load(slug, card)
    pick = art.selected(slug).get(str(num))
    regions = framed_record(slug, card)
    if not (doc.get("art_approved") and doc["art_approved"].get("art") == pick):
        fails.append("the art in use is not the art Sean approved")
    if not regions:
        return fails + ["not framed with the current art"]
    if regions.get("art") != pick:
        fails.append("the frame was rendered with a different pick")
    fails += rules_fit_fails(regions)
    rec = latest(slug, card)
    if not rec:
        return fails + ["not polished (or polished from an older frame)"]
    out = _final(slug, num)
    pol = Image.open(out / rec["file"]).convert("RGB")
    framed = Image.open(out / "framed.png").convert("RGB")
    if pol.size != (WIDTH, HEIGHT):
        fails.append(f"polished card is {pol.size}, not {WIDTH}x{HEIGHT}")
        return fails
    for b in boxes(regions)[1]:
        if ImageChops.difference(pol.crop(b), framed.crop(b)).getbbox():
            fails.append(f"protected pixels changed in {b}")
    if kept_changed(pol, framed, regions):
        fails.append("pixels outside the frame and crown changed (the black border or a panel)")
    return fails


def repaste(slug: str, card: dict) -> dict:
    """Re-apply the paste-back to the latest polish from its saved raw output: no new call."""
    from PIL import Image
    rec = latest(slug, card)
    out = _final(slug, card["num"])
    regions = framed_record(slug, card)
    raw = Image.open(out / rec["file"].replace(".png", ".raw.png"))
    paste_back(raw, Image.open(out / "framed.png"), regions).save(out / rec["file"])
    return rec


def render_print(slug: str, card: dict) -> dict:
    """print/<num>.png: the polished card with 1/8\" of black bleed on every side (turn the
    printer's margin toggle ON), and print/<num>-home-test.pdf: the card at true size on Letter
    with crop marks, for a home printer at 100%."""
    from PIL import Image, ImageDraw
    num = card["num"]
    rec = latest(slug, card)
    if not rec:
        raise SystemExit(f"#{num}: not polished yet")
    pol = Image.open(_final(slug, num) / rec["file"]).convert("RGB")
    dpi = pol.width / CARD_IN
    pad = round(BLEED_IN * dpi)
    bled = Image.new("RGB", (pol.width + 2 * pad, pol.height + 2 * pad), (0, 0, 0))
    bled.paste(pol, (pad, pad))
    d = sandbox.path(slug, "print")
    d.mkdir(parents=True, exist_ok=True)
    png = d / f"{int(num):03d}.png"
    bled.save(png, dpi=(round(dpi), round(dpi)))
    # home test: Letter at 300 dpi, the card at 2.5x3.5 in, crop marks outside it
    P = 300
    page = Image.new("RGB", (int(8.5 * P), int(11 * P)), "white")
    cw, ch = int(2.5 * P), int(3.5 * P)
    x0, y0 = (page.width - cw) // 2, (page.height - ch) // 2
    page.paste(pol.resize((cw, ch), Image.LANCZOS), (x0, y0))
    dr = ImageDraw.Draw(page)
    L, G = 60, 18
    for x in (x0, x0 + cw):
        dr.line([(x, y0 - G - L), (x, y0 - G)], fill="black", width=2)
        dr.line([(x, y0 + ch + G), (x, y0 + ch + G + L)], fill="black", width=2)
    for y in (y0, y0 + ch):
        dr.line([(x0 - G - L, y), (x0 - G, y)], fill="black", width=2)
        dr.line([(x0 + cw + G, y), (x0 + cw + G + L, y)], fill="black", width=2)
    pdf = d / f"{int(num):03d}-home-test.pdf"
    Image.init()                  # the PDF writer encodes through the JPEG plugin; load it
    page.save(pdf, resolution=P)
    return {"png": str(png), "png_size": bled.size, "dpi": round(dpi), "bleed_px": pad,
            "pdf": str(pdf)}


# --- the commands -------------------------------------------------------------------------

def _card(args):
    from manamap.studio import art
    return art.find(sandbox.load_set(args.slug)["cards"], [args.card])[0]


def frame_main(args) -> int:
    c = _card(args)
    r = frame(args.slug, c)
    print(f"#{c['num']} {c['name']}: framed {WIDTH}x{HEIGHT} with {r['art']} (rules {r['fs']}em) "
          f"-> art/{c['num']}/final/framed.png")
    return 0


def polish_main(args) -> int:
    c = _card(args)
    r = polish(args.slug, c, go=args.go, again=args.again)
    if r.get("dry_run"):
        print(f"#{c['num']} {c['name']}: DRY RUN -- {r['model']} {r['size']}, tone {r['tone']}, "
              f"repaints the frame and crown only; protected rects pasted back.\n  prompt: "
              f"{r['prompt']}\n  price basis {r['pricing']['as_of']} ({r['pricing']['source']}); "
              "about $0.06 per polish so far. Add --go to send it.")
    else:
        print(f"#{c['num']} {c['name']}: polished -> art/{c['num']}/final/{r['file']}  "
              f"cost ${r['cost_usd']}")
    return 0


def qa_main(args) -> int:
    c = _card(args)
    fails = qa(args.slug, c)
    if fails:
        print(f"#{c['num']} {c['name']}: QA FAILS")
        for f in fails:
            print(f"  - {f}")
        return 1
    print(f"#{c['num']} {c['name']}: QA passes -- ready for Sean's final sign-off")
    return 0


def render_main(args) -> int:
    c = _card(args)
    r = render_print(args.slug, c)
    print(f"#{c['num']} {c['name']}: print file {r['png']} {r['png_size'][0]}x{r['png_size'][1]} "
          f"({r['dpi']} dpi, {r['bleed_px']}px bleed -- toggle the printer's margin ON); "
          f"home test {r['pdf']} (print at 100%)")
    return 0
