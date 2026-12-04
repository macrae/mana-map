"""Art for a private set: the prompt, the candidates on disk, the pick.

Layout under private/<set>/art/:
  <num>/<hash>-<i>.png      a candidate; <hash> is the prompt's hash, so the same
                            prompt is never paid for twice
  <num>/<hash>.prompt.txt   the exact prompt that produced it
  selected.json             {num: "<num>/<file>"} — the designer's pick per card
style.md (beside cards.csv) is the art bible every prompt starts from.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from manamap.studio import sandbox

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")


def _selected_path(slug):
    return sandbox.path(slug, "art/selected.json")


def selected(slug: str) -> dict:
    p = _selected_path(slug)
    return json.loads(p.read_text()) if p.exists() else {}


def index(slug: str) -> dict:
    """{num: {"selected": rel|None, "candidates": [rel, …]}} for every card with art."""
    root = sandbox.path(slug, "art")
    picks = selected(slug)
    out = {}
    if root.exists():
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            files = sorted(f"{d.name}/{f.name}" for f in d.iterdir()
                           if f.suffix.lower() in IMAGE_EXT and ".fit." not in f.name)
            if files:
                out[d.name] = {"selected": picks.get(d.name), "candidates": files}
    for num, rel in picks.items():
        out.setdefault(num, {"selected": rel, "candidates": []})
    return out


def select(slug: str, num, rel: str) -> dict:
    num = str(num)
    target = (sandbox.path(slug, "art") / rel).resolve()
    root = sandbox.path(slug, "art").resolve()
    if root not in target.parents or not target.is_file():
        raise ValueError(f"no such art file: {rel}")
    rel = fit(slug, rel)
    picks = selected(slug)
    picks[num] = rel
    sandbox.write_json(slug, "art/selected.json", picks)
    return {"num": num, "selected": rel}


def fit(slug: str, rel: str) -> str:
    """THE PICK IS THE ART BOX EXACTLY: a selected candidate is centre-cropped to 626:457
    (ART_RATIO) and saved beside it as `<stem>.fit.png`; that is what the card shows and what
    prints. A candidate already on the ratio (within 0.1%) is used as it is. Returns the rel
    path to select."""
    from PIL import Image
    src = sandbox.path(slug, "art") / rel
    im = Image.open(src)
    w, h = im.size
    if abs(w / h - ART_RATIO) / ART_RATIO <= 0.001:
        return rel
    if w / h > ART_RATIO:                       # too wide: trim the sides
        nw = round(h * ART_RATIO)
        box = ((w - nw) // 2, 0, (w - nw) // 2 + nw, h)
    else:                                       # too tall: trim top and bottom
        nh = round(w / ART_RATIO)
        box = (0, (h - nh) // 2, w, (h - nh) // 2 + nh)
    out = src.with_name(src.stem + ".fit.png")
    im.crop(box).save(out)
    return str(out.relative_to(sandbox.path(slug, "art")))


def style(slug: str) -> str:
    p = sandbox.path(slug, "style.md")
    return p.read_text().strip() if p.exists() else ""


def style_card(slug: str, num) -> str:
    """Section B of `art/<num>/style-card.md`, the only part that feeds a prompt.

    A style card has A (study notes on the nearest REAL cards' art: names, artists, what
    they teach), B (the card's own style description) and C (what fed back into the
    story). The generator never sees real art and never reads a real artist's name: only
    B leaves the machine. '' when the card has no style card."""
    p = sandbox.path(slug, f"art/{num}/style-card.md")
    if not p.exists():
        return ""
    text = p.read_text(encoding="utf-8")
    start = text.find("\n## B.")
    if start < 0:
        return ""
    body = text[text.index("\n", start + 1) + 1:]
    end = body.find("\n## ")
    return (body[:end] if end >= 0 else body).strip().strip("-").strip()


#: Section B opens with the card's Treatment: its medium and technique, and whether it joins the
#: set's warm painted CORE or PUNCTUATES it (Sean, 2026-11-30: "the point of the style clusters
#: is not only for imagery… but for STYLE"). style.md holds only what every card shares.
TREATMENT_KINDS = ("core", "punctuation")


def treatment(slug: str, num) -> dict | None:
    """{kind, text} from the `**Treatment (core|punctuation).** …` paragraph of a style card's
    section B; None when the card has no style card or no Treatment line."""
    import re
    m = re.search(r"\*\*Treatment(?:\s*\((\w+)\))?\.\*\*\s*(.+?)(?:\n\s*\n|\Z)",
                  style_card(slug, num), re.S)
    if not m:
        return None
    kind = (m.group(1) or "").lower()
    return {"kind": kind if kind in TREATMENT_KINDS else "unstated",
            "text": " ".join(m.group(2).split())}


def collection(slug: str, cards: list | None = None) -> dict:
    """The whole set's art so far, as the next style card should read it: every card with a
    style card, its Treatment and whether its art is approved, plus the counts by kind."""
    from manamap.studio import pipeline
    rows = []
    for c in cards if cards is not None else sandbox.load_set(slug)["cards"]:
        if not style_card(slug, c["num"]):
            continue
        t = treatment(slug, c["num"]) or {"kind": "unstated", "text": ""}
        rows.append({"num": c["num"], "name": c["name"], "kind": t["kind"], "text": t["text"],
                     "approved": bool(pipeline.load(slug, c).get("art_approved"))})
    counts = {k: sum(1 for r in rows if r["kind"] == k) for k in (*TREATMENT_KINDS, "unstated")}
    return {"rows": rows, "counts": counts}


def collection_main(args) -> int:
    col = collection(args.slug)
    for r in col["rows"]:
        print(f"#{r['num']:>3} {r['name'][:34]:34s} {'✓' if r['approved'] else '·'} "
              f"{r['kind']:11s} {r['text'][:110]}")
    c = col["counts"]
    print(f"\n{len(col['rows'])} style cards: {c['core']} core, {c['punctuation']} punctuation"
          + (f", {c['unstated']} with no Treatment line" if c["unstated"] else "")
          + "  (target: about a third punctuation)")
    return 0


def prompt(slug: str, card: dict) -> str:
    """The style bible + this card's style card (or, without one, its art direction). The
    image must carry NO text or frame: the renderer draws both, so a typo fix never costs a
    regeneration."""
    sc = style_card(slug, card.get("num"))
    if not sc and sandbox.path(slug, f"art/{card.get('num')}/style-card.md").exists():
        # A style card whose section B cannot be found would otherwise send the bare art
        # direction and the generator paints the house default (2026-12-01: a "## B."
        # heading glued onto a table row cost a paid round of the wrong card).
        raise ValueError(f"#{card.get('num')}: art/{card.get('num')}/style-card.md has no "
                         "'## B.' section on its own line -- nothing to send; fix the style card")
    parts = [style(slug),
             f"Card: {card['name']} — {card['type_line']}.",
             sc or f"Scene: {card['art_direction']}",
             "Paint the illustration only: no text, no letters, no card frame, no border."]
    return "\n\n".join(p for p in parts if p)


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def find(cards: list[dict], keys: list[str]) -> list[dict]:
    out = []
    for k in keys:
        hit = [c for c in cards if str(c["num"]) == k or c["name"].lower() == k.lower()]
        if not hit:
            raise SystemExit(f"no card {k!r}")
        out.extend(hit)
    return out


# --- generation (OpenAI) -------------------------------------------------------------

#: Checked on the source page on `as_of`; a quote of cost reads only from here. Per 1M
#: tokens. Re-check before trusting an old date: the model list moves.
PRICING = {
    "as_of": "2026-11-29", "source": "https://developers.openai.com/api/docs/pricing",
    "per_million": {m: {"image_in": 8.00, "text_in": 5.00, "image_out": 30.00}
                    for m in ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare",
                              "gpt-image-2.5-sunburst", "gpt-image-2.5-flare", "gpt-image-2")},
}
DEFAULT_MODEL = "gpt-image-2.6-sunburst"
#: THE ART BOX IS 626:457 (1.37:1), the modern Magic frame's art window, measured off the
#: real art crops (336 of 400 style refs, 2026-11-29). card.css holds the same aspect-ratio,
#: so every picture sits in the same window. The model takes custom sizes in multiples of 16;
#: 1536x1120 is the nearest (1.371). A size off the ratio is refused (check_size).
ART_RATIO = 626 / 457
DEFAULT_SIZE = "1536x1120"


def check_size(size: str) -> str:
    """WxH, both multiples of 16, within 1% of ART_RATIO -- else refused, so a candidate is
    always composed for the window it will sit in."""
    try:
        w, h = (int(x) for x in size.lower().split("x"))
    except ValueError:
        raise SystemExit(f"size {size!r} is not WxH")
    if w % 16 or h % 16:
        raise SystemExit(f"size {size}: both edges must be multiples of 16")
    if abs(w / h - ART_RATIO) / ART_RATIO > 0.01:
        raise SystemExit(f"size {size} is {w / h:.3f}:1; the art box is {ART_RATIO:.3f}:1 "
                         f"(626x457) -- try {DEFAULT_SIZE}")
    return f"{w}x{h}"
DEFAULT_QUALITY = "high"
API = "https://api.openai.com/v1/images"
#: Who appears, by the card's tie column -> photos/<folder>/.
PEOPLE = ("sean", "michelle", "charlotte", "levi", "alice")
MAX_EDGE = 1536          # references are downscaled before upload: same likeness, fewer tokens


def people(card: dict) -> list[str]:
    """The default subjects: the people a card's tie names. A LAND is a place, so it attaches
    nobody by default -- a "Sean" or "All five" tie on a land once queued 3-19 face photos
    and the faces preamble would paint the family into a landscape (2026-12-04)."""
    if "land" in f"{card.get('type_line') or ''} {card.get('card_type') or ''}".lower():
        return []
    tie = (card.get("tie") or "").lower()
    if "all five" in tie:
        return list(PEOPLE)
    return [p for p in PEOPLE if p in tie]


def references(slug: str, card: dict) -> list:
    """The images a generation may attach: `art/<num>/base/*` (the designer's base images,
    strongest steer, first) then `photos/<person>/*` for everyone the card ties to. Only
    files INSIDE the set's private folder: the real-card style refs live outside it on
    purpose (data/cache/style-refs/) and can never be attached."""
    from manamap.studio import pipeline
    root = sandbox.path(slug, "").resolve()
    subjects = pipeline.load(slug, card)["subjects"]          # people, pets, places, things
    dirs = [sandbox.path(slug, f"art/{card['num']}/base")] + \
           [sandbox.path(slug, f"photos/{s}") for s in subjects]
    out = []
    for d in dirs:
        if d.is_dir():
            for f in sorted(d.iterdir()):
                r = f.resolve()
                if f.suffix.lower() in IMAGE_EXT and root in r.parents and r.is_file():
                    out.append(r)
    return out


def import_photos(slug: str, files: list, subject: str | None = None, base_of=None) -> list:
    """Stage 1/2: copy photos into photos/<subject>/ (or art/<num>/base/), upright, with EVERY
    metadata field dropped (GPS, camera, date) -- these may be sent to OpenAI."""
    import re

    from PIL import Image, ImageOps
    if base_of is not None:
        dest, stem = sandbox.path(slug, f"art/{base_of}/base"), f"base-{base_of}"
    else:
        stem = re.sub(r"[^a-z0-9]+", "-", (subject or "").lower()).strip("-")
        if not stem:
            raise SystemExit("name the subject: `manamap studio photos <set> <subject> <files…>`")
        dest = sandbox.path(slug, f"photos/{stem}")
    dest.mkdir(parents=True, exist_ok=True)
    n = len([f for f in dest.iterdir() if f.suffix.lower() in IMAGE_EXT])
    out = []
    for f in files:
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        clean = Image.new("RGB", im.size)
        clean.paste(im)
        n += 1
        target = dest / f"{stem}-{n:02d}.jpg"
        clean.save(target, "JPEG", quality=92)
        out.append(target)
    return out


def stylecard_scaffold(slug: str, card: dict, refs_root=None) -> Path:
    """Stage 4's starting page: the card, its story hooks and its nearest REAL cards' art crops
    (data/cache/style-refs/, never attached), with sections A-C for Claude to write. Never
    overwrites a style card that exists."""
    from manamap.config import DATA_DIR
    p = sandbox.path(slug, f"art/{card['num']}/style-card.md")
    if p.exists():
        return p
    root = Path(refs_root) if refs_root else DATA_DIR / "cache" / "style-refs"
    man = root / "manifest.json"
    refs = (json.loads(man.read_text()).get(str(card["num"])) or {}).get("refs", []) \
        if man.exists() else []
    lines = [f"# Style card — #{card['num']} {card['name']}", "",
             f"**Card:** {card['type_line']} · {card.get('colors') or ''} · {card.get('rarity') or ''}",
             f"**Rules:** {card.get('oracle') or ''}",
             f"**Flavour:** {card.get('flavor') or ''}",
             f"**Art direction (the designer's):** {card.get('art_direction') or ''}",
             f"**Story:** read lore.md for {card.get('tie') or 'this card'}; feed anything new "
             "back in section C.", "", "---", "",
             "## A. What the nearest real cards teach (study notes: never sent to the generator)",
             "", "Read each crop below. For each: what works (composition, camera, motion, light, "
             "palette, texture, mood, iconography) AND ITS TECHNIQUE (painterly, airbrushed, "
             "hyperreal, flat digital, ink, print…), and what this card takes from it.", ""]
    lines += [f"- `{r['file']}` — {r['name']} ({r.get('artist') or 'unknown artist'}, "
              f"cosine {r.get('cosine')})" for r in refs] or ["- (no style refs downloaded)"]
    lines += ["", "**The common thread:** …", "",
              "**Where this sits in the collection** (`manamap studio collection <set>`): what the "
              "set already looks like, and whether this card joins the core or punctuates it.", "",
              "---", "",
              "## B. The style card (this is what feeds the prompt)", "",
              "**Treatment (core|punctuation).** The medium and technique, line and edge, texture, "
              "palette and mood. This leads the prompt.", "",
              "**Moment.** …", "", "**Setting.** …", "", "**Likeness** (from photos/…). …", "",
              "**Camera and composition.** … everything well inside the frame.", "",
              "**Light and palette.** …", "", "**Mood.** …", "",
              "**Never.** Text, letters, a frame or border, glitter, a neon glow.", "", "---", "",
              "## C. Fed back into the story (written into `lore.md`)", "", "- …", ""]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _upload_bytes(path) -> bytes:
    """A reference as JPEG, longest edge <= MAX_EDGE, no metadata."""
    import io

    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((MAX_EDGE, MAX_EDGE))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def api_key() -> str:
    """OPENAI_API_KEY, else the macOS Keychain item `openai-api-key`. Never printed,
    never written to disk."""
    import os
    import subprocess
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        try:
            key = subprocess.run(["security", "find-generic-password", "-a",
                                  os.environ.get("USER", ""), "-s", "openai-api-key", "-w"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            key = ""
    if not key:
        raise SystemExit("no OpenAI key: export OPENAI_API_KEY, or save it in the Keychain "
                         "(`security add-generic-password -a \"$USER\" -s openai-api-key -w`)")
    return key


def cost(usage: dict, model: str) -> float | None:
    """Dollars for one call from the API's own `usage`, at the checked PRICING. None when
    the model is not in the table (never a guess)."""
    rate = PRICING["per_million"].get(model)
    if not rate or not usage:
        return None
    details = usage.get("input_tokens_details") or {}
    img_in = details.get("image_tokens", 0)
    txt_in = details.get("text_tokens", usage.get("input_tokens", 0) - img_in)
    out = usage.get("output_tokens", 0)
    return round((img_in * rate["image_in"] + txt_in * rate["text_in"]
                  + out * rate["image_out"]) / 1e6, 4)


def candidates_for(slug: str, num, h: str) -> list:
    d = sandbox.path(slug, f"art/{num}")
    return sorted(f for f in d.glob(f"{h}-*.png") if ".fit." not in f.name) if d.is_dir() else []


def generate(slug: str, card: dict, n: int = 1, model: str = DEFAULT_MODEL,
             size: str = DEFAULT_SIZE, quality: str = DEFAULT_QUALITY, again: bool = False,
             post=None, key: str | None = None) -> dict:
    """One call: the prompt + the references -> n candidates in art/<num>/<hash>-<i>.png,
    the prompt beside them, and a record of the call (model, size, references, usage,
    cost). The SAME prompt is never paid for twice unless `again`."""
    import base64

    size = check_size(size)
    text = prompt(slug, card)
    h = prompt_hash(f"{text}|{model}|{size}|{quality}")
    have = candidates_for(slug, card["num"], h)
    if have and not again:
        raise SystemExit(f"#{card['num']}: this exact prompt already has {len(have)} "
                         f"candidate(s) ({h}); edit the style card, or pass --again")
    refs = references(slug, card)
    if post is None:
        import requests
        post = requests.post
    headers = {"Authorization": f"Bearer {key or api_key()}"}
    fields = {"model": model, "prompt": text, "n": str(n), "size": size, "quality": quality}
    if refs:
        files = [("image[]", (f"ref-{i}.jpg", _upload_bytes(p), "image/jpeg"))
                 for i, p in enumerate(refs)]
        resp = post(f"{API}/edits", headers=headers, data=fields, files=files, timeout=600)
    else:
        resp = post(f"{API}/generations", headers=headers, timeout=600,
                    json=dict(fields, n=n))
    if getattr(resp, "status_code", 200) >= 400:
        raise SystemExit(f"OpenAI refused the call ({resp.status_code}): {resp.text[:400]}")
    body = resp.json()
    d = sandbox.path(slug, f"art/{card['num']}")
    d.mkdir(parents=True, exist_ok=True)
    start = len(have)
    written = []
    for i, item in enumerate(body.get("data") or []):
        f = d / f"{h}-{start + i + 1}.png"
        f.write_bytes(base64.b64decode(item["b64_json"]))
        written.append(f.name)
    (d / f"{h}.prompt.txt").write_text(text, encoding="utf-8")
    usage = body.get("usage") or {}
    record = {"hash": h, "model": model, "size": size, "quality": quality, "n": n,
              "references": [str(p.relative_to(sandbox.path(slug, "").resolve()))
                             for p in refs],
              "written": written, "usage": usage, "cost_usd": cost(usage, model),
              "pricing": {"as_of": PRICING["as_of"], "source": PRICING["source"]}}
    log = d / f"{h}.calls.json"
    calls = json.loads(log.read_text()) if log.exists() else []
    log.write_text(json.dumps(calls + [record], indent=1))
    from manamap.studio import pipeline
    pipeline.log_call(slug, card, {"kind": "art", "hash": h, "model": model, "n": n,
                                   "usage": usage, "cost_usd": record["cost_usd"]})
    return record


def main(args) -> int:
    cards = find(sandbox.load_set(args.slug)["cards"], args.cards)
    if not cards:
        raise SystemExit("name the cards: `manamap studio art <set> 1 2 …`")
    model = getattr(args, "model", None) or DEFAULT_MODEL
    size = check_size(getattr(args, "size", None) or DEFAULT_SIZE)
    quality = getattr(args, "quality", None) or DEFAULT_QUALITY
    for c in cards:
        text = prompt(args.slug, c)
        refs = references(args.slug, c)
        print(f"#{c['num']} {c['name']}  [prompt {prompt_hash(text)}]  "
              f"{model} {size} {quality} x{args.n}")
        if args.dry_run or not getattr(args, "go", False):
            print(text, "\n")
            print(f"  attaches {len(refs)} image(s), each downscaled to <= {MAX_EDGE}px, "
                  "metadata stripped:")
            for p in refs:
                print(f"    {p.relative_to(sandbox.path(args.slug, '').resolve())}")
            rate = PRICING["per_million"].get(model)
            print(f"  price ({PRICING['as_of']}, {PRICING['source']}): "
                  + (f"${rate['image_in']}/M image-in, ${rate['text_in']}/M text-in, "
                     f"${rate['image_out']}/M image-out tokens; the real cost is read from "
                     "the API's usage and printed after the call" if rate else "NOT IN TABLE"))
            continue
        rec = generate(args.slug, c, n=args.n, model=model, size=size, quality=quality,
                       again=getattr(args, "again", False))
        print(f"  wrote {', '.join(rec['written'])}  cost "
              + (f"${rec['cost_usd']:.4f}" if rec["cost_usd"] is not None else "unknown")
              + f"  usage {rec['usage']}")
    if not getattr(args, "go", False) and not args.dry_run:
        print("nothing sent: this was a dry run. Add --go to generate.")
    return 0
