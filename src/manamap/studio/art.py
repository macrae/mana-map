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
                           if f.suffix.lower() in IMAGE_EXT)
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
    picks = selected(slug)
    picks[num] = rel
    sandbox.write_json(slug, "art/selected.json", picks)
    return {"num": num, "selected": rel}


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


def prompt(slug: str, card: dict) -> str:
    """The style bible + this card's style card (or, without one, its art direction). The
    image must carry NO text or frame: the renderer draws both, so a typo fix never costs a
    regeneration."""
    sc = style_card(slug, card.get("num"))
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
    tie = (card.get("tie") or "").lower()
    if "all five" in tie:
        return list(PEOPLE)
    return [p for p in PEOPLE if p in tie]


def references(slug: str, card: dict) -> list:
    """The images a generation may attach: `art/<num>/base/*` (the designer's base images,
    strongest steer, first) then `photos/<person>/*` for everyone the card ties to. Only
    files INSIDE the set's private folder: the real-card style refs live outside it on
    purpose (data/cache/style-refs/) and can never be attached."""
    root = sandbox.path(slug, "").resolve()
    dirs = [sandbox.path(slug, f"art/{card['num']}/base")] + \
           [sandbox.path(slug, f"photos/{p}") for p in people(card)]
    out = []
    for d in dirs:
        if d.is_dir():
            for f in sorted(d.iterdir()):
                r = f.resolve()
                if f.suffix.lower() in IMAGE_EXT and root in r.parents and r.is_file():
                    out.append(r)
    return out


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
    return sorted(d.glob(f"{h}-*.png")) if d.is_dir() else []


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
