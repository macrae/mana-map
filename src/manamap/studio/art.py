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


def prompt(slug: str, card: dict) -> str:
    """The style bible + this card's direction. The image must carry NO text or frame:
    the renderer draws both, so a typo fix never costs a regeneration."""
    parts = [style(slug),
             f"Card: {card['name']} — {card['type_line']}.",
             f"Scene: {card['art_direction']}",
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


def main(args) -> int:
    cards = find(sandbox.load_set(args.slug)["cards"], args.cards)
    if not cards:
        raise SystemExit("name the cards: `manamap studio art <set> 1 2 …`")
    for c in cards:
        text = prompt(args.slug, c)
        print(f"#{c['num']} {c['name']}  [prompt {prompt_hash(text)}]")
        if args.dry_run:
            print(text, "\n")
    if not args.dry_run:
        raise SystemExit("generation is not wired yet — run with --dry-run")
    return 0
