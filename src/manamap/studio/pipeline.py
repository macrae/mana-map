"""The card pipeline: nine stages from references to Sean's sign-off, one state file per card.

    1 subject references   photos/<subject>/*           (people, pets, places, things)
    2 base images          art/<num>/base/*             (optional; the strongest steer)
    3 prompt               style.md + the style card's section B (art.prompt)
    4 style card           art/<num>/style-card.md      (A study notes, B the prompt body, C story)
    5 generate             art/<num>/<hash>-<i>.png     (studio art --go, the 626:457 box)
    6 ART APPROVED         a pick in art/selected.json + card.json art_approved (Sean's word)
    7 frame                art/<num>/final/framed.png + regions.json (the house frame)
    8 polish               art/<num>/final/polished-<hash>.png (frame repainted, the rest pasted back)
    9 FINAL APPROVED       QA passes + card.json final_approved (Sean's word)

`art/<num>/card.json` is the card's one state record and THIS module is its one writer: the
subjects, the two sign-offs (each with when and Sean's words) and every paid call. The stage
is never stored: `stage_of` derives it from what is on disk, so it cannot go stale.
"""
from __future__ import annotations

import datetime as _dt
import json

from manamap.studio import sandbox

STAGES = {
    1: "subject references", 2: "base images", 3: "prompt", 4: "style card",
    5: "generated art", 6: "art approved by Sean", 7: "framed", 8: "polished",
    9: "final approved by Sean",
}
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")


def _path(slug: str, num):
    return sandbox.path(slug, f"art/{num}/card.json")


def load(slug: str, card: dict) -> dict:
    """The card's state, with subjects defaulting to the people its tie names."""
    from manamap.studio import art
    p = _path(slug, card["num"])
    doc = json.loads(p.read_text()) if p.exists() else {}
    doc.setdefault("num", card["num"])
    doc.setdefault("name", card["name"])
    doc.setdefault("subjects", art.people(card))
    doc.setdefault("calls", [])
    return doc


def save(slug: str, card: dict, doc: dict, reason: str) -> dict:
    """Write card.json and commit it in the set's own git with the reason."""
    from manamap.studio import edit
    p = _path(slug, card["num"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    edit.commit(slug, f"#{card['num']} {card['name']}: {reason}")
    return doc


def set_subjects(slug: str, card: dict, subjects: list[str], reason: str) -> dict:
    doc = load(slug, card)
    doc["subjects"] = [s.strip().lower() for s in subjects if s.strip()]
    return save(slug, card, doc, f"subjects {doc['subjects']} -- {reason}")


def log_call(slug: str, card: dict, record: dict) -> dict:
    doc = load(slug, card)
    doc["calls"].append(record)
    return save(slug, card, doc, f"{record.get('kind', 'call')} ${record.get('cost_usd')}")


def approve(slug: str, card: dict, which: str, words: str) -> dict:
    """Sean's sign-off, in his words. 'art' needs a pick; 'final' needs the art approved and
    a passing QA. Nothing else sets either."""
    from manamap.studio import art, polish
    words = (words or "").strip()
    if not words:
        raise ValueError("a sign-off needs Sean's words")
    doc = load(slug, card)
    if which == "art":
        if not art.selected(slug).get(str(card["num"])):
            raise ValueError("no art is picked yet")
        doc["art_approved"] = {"at": _now(), "words": words,
                               "art": art.selected(slug)[str(card["num"])]}
        doc.pop("final_approved", None)          # new art: the finished card must be re-approved
    elif which == "final":
        if not doc.get("art_approved"):
            raise ValueError("the art is not approved yet")
        failures = polish.qa(slug, card)
        if failures:
            raise ValueError("QA fails: " + "; ".join(failures))
        doc["final_approved"] = {"at": _now(), "words": words,
                                 "polished": polish.latest(slug, card)["file"]}
    else:
        raise ValueError(f"approve what? {which!r} (art | final)")
    return save(slug, card, doc, f"{which} APPROVED -- \"{words}\"")


def unapprove(slug: str, card: dict, which: str, words: str = "") -> dict:
    """Withdraw a sign-off (the viewer's toggle). 'final' clears the final approval; 'art'
    clears the art approval AND the final one (the finished card rests on the art). The private
    git keeps both the sign-off and its withdrawal."""
    doc = load(slug, card)
    if which == "final":
        gone = doc.pop("final_approved", None)
    elif which == "art":
        gone = doc.pop("art_approved", None)
        doc.pop("final_approved", None)
    else:
        raise ValueError(f"withdraw what? {which!r} (art | final)")
    if not gone:
        return doc
    note = f' -- "{words.strip()}"' if (words or "").strip() else ""
    return save(slug, card, doc, f"{which} approval withdrawn{note}")


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _images(d) -> list:
    return sorted(f for f in d.iterdir() if f.suffix.lower() in IMAGE_EXT) if d.is_dir() else []


def stage_of(slug: str, card: dict) -> dict:
    """{stage, done{1..9}, missing, next}: the first stage not done, what is missing, and the
    command that moves it. Derived from disk every time; never stored."""
    from manamap.studio import art, polish
    num = card["num"]
    doc = load(slug, card)
    missing_subjects = [s for s in doc["subjects"]
                        if not _images(sandbox.path(slug, f"photos/{s}"))]
    pick = art.selected(slug).get(str(num))
    approved = doc.get("art_approved") or {}
    framed = polish.framed_record(slug, card)
    latest = polish.latest(slug, card)
    done = {
        1: not missing_subjects,
        2: True,                                         # optional; counted, never required
        3: bool(art.style(slug)),
        4: bool(art.style_card(slug, num)),
        5: bool([f for f in _images(sandbox.path(slug, f"art/{num}"))
                 if ".fit." not in f.name]),
        6: bool(pick) and approved.get("art") == pick,
        7: bool(framed) and framed.get("art") == pick,
        8: bool(latest) and bool(framed) and latest.get("framed_sha") == framed.get("sha"),
        9: bool(doc.get("final_approved")) and bool(latest)
           and doc["final_approved"].get("polished") == latest.get("file"),
    }
    why = {
        1: f"photos needed for: {', '.join(missing_subjects)} -- "
           f"`manamap studio photos {slug} <subject> <files…>`",
        3: "no style.md in the set",
        4: f"no style card -- `manamap studio stylecard {slug} {num}`, then write sections A-C",
        5: f"no candidates -- `manamap studio art {slug} {num} --n 4` (dry run), then --go",
        6: ("pick a candidate in the viewer" if not pick else
            "Sean approves the art -- the viewer's Approve art, or "
            f"`manamap studio approve {slug} {num} art --words \"…\"`"),
        7: f"frame it -- `manamap studio frame {slug} {num}`",
        8: f"polish it -- `manamap studio polish {slug} {num}` (dry run), then --go",
        9: f"QA, the print render, then Sean's Approve final -- `manamap studio qa {slug} {num}`",
    }
    stage = next((n for n in range(1, 10) if not done[n]), 10)
    return {"num": num, "name": card["name"], "stage": stage,
            "label": STAGES.get(stage, "done"), "done": done,
            "missing": why.get(stage, "") if stage <= 9 else "",
            "subjects": doc["subjects"], "base_images": len(_images(sandbox.path(slug, f"art/{num}/base"))),
            "spent_usd": round(sum(c.get("cost_usd") or 0 for c in doc["calls"]), 4)}


def status_main(args) -> int:
    from manamap.studio import art
    cards = art.find(sandbox.load_set(args.slug)["cards"], args.cards) if args.cards \
        else sandbox.load_set(args.slug)["cards"]
    for c in cards:
        s = stage_of(args.slug, c)
        ticks = "".join("✓" if s["done"][n] else "·" for n in range(1, 10))
        print(f"#{c['num']:>3} {c['name'][:38]:38s} [{ticks}] "
              + ("DONE (final approved)" if s["stage"] > 9
                 else f"waiting on stage {s['stage']}: {s['label']}")
              + (f"  ${s['spent_usd']:.2f}" if s["spent_usd"] else ""))
        if args.cards and s["missing"]:
            print(f"      next: {s['missing']}")
    return 0


def approve_main(args) -> int:
    from manamap.studio import art
    card = art.find(sandbox.load_set(args.slug)["cards"], [args.card])[0]
    try:
        approve(args.slug, card, args.which, args.words)
    except ValueError as e:
        raise SystemExit(f"#{card['num']}: {e}")
    print(f"#{card['num']} {card['name']}: {args.which} approved -- \"{args.words}\"")
    return 0


def subjects_main(args) -> int:
    from manamap.studio import art
    card = art.find(sandbox.load_set(args.slug)["cards"], [args.card])[0]
    doc = set_subjects(args.slug, card, args.subjects, args.reason or "set by hand")
    print(f"#{card['num']} {card['name']}: subjects {doc['subjects']}")
    return 0
