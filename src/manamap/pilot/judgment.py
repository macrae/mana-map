"""THE CARD JUDGE'S VERDICTS, FORM-CHECKED (roadmap 1.3, 2026-12-09).

`card-judge` takes the hunter's pool and compares each candidate against the card it
would replace, for one slot's job: better, worse or situational, each citing one rule of
thumb (`docs/rules-of-thumb.md`, the pilot's own rules). It returns JSON:

    {"deck": "<slug>", "slot_job": "<the job, in words>",
     "verdicts": [{"candidate": "...", "incumbent": "...", "verdict": "better",
                   "rule": "rot:engine-first", "why": "..."}]}

This checks the FORM before Jarvis relays a verdict or puts it in a study. It does not
check the judgment itself; that is the pilot's call, and the study records it.
- the deck is this deck, and the slot has a job;
- every verdict is one of the three, and cites a rule that exists;
- the incumbent is in the deck, and the candidate is a real card that is not;
- a keep (`protected.json`) is never the incumbent a candidate beats
  (`rot:keeps-are-kept`, enforced here rather than trusted).

Not a tracked artifact: a judgment lives in the study it informs (`study add`), so this
is a gate on an agent's answer, like `validate-diagnosis`, with no file of its own.
"""

import json
import re
import sys
from pathlib import Path

from manamap.pilot import protected

ROOT = Path(__file__).resolve().parents[3]
RULES_DOC = ROOT / "docs" / "rules-of-thumb.md"
VERDICTS = ("better", "worse", "situational")
WHY_MAX = 400


def rule_ids(path=None):
    """Every `rot:<name>` the rules doc defines, from its headings."""
    text = Path(path or RULES_DOC).read_text(encoding="utf-8")
    return set(re.findall(r"^### (rot:[a-z0-9-]+)", text, flags=re.M))


def _faces(name):
    name = str(name or "").strip()
    return {name.lower(), name.split(" // ")[0].strip().lower()}


def validate(doc, slug, deck=None, corpus=None, rules=None, keeps=None):
    """A list of problems; [] when the judgment's form is sound.

    `deck` and `corpus` are sets of card names (lower-cased faces are compared), and
    `keeps` the deck's protected names; each defaults to the real one.
    """
    if deck is None:
        from manamap.pilot.card_search import deck_names
        deck = deck_names(slug)
    if corpus is None:
        from manamap.pilot.card_pool import corpus_names
        corpus = corpus_names()
    rules = rule_ids() if rules is None else rules
    keeps = protected.names(slug) if keeps is None else keeps
    deck_l = {n.lower() for n in deck}
    corpus_l = {n.lower() for n in corpus} if corpus is not None else None
    keeps_l = set().union(*(_faces(k) for k in keeps)) if keeps else set()

    problems = []
    if not isinstance(doc, dict):
        return ["the judgment is not a JSON object"]
    if doc.get("deck") != slug:
        problems.append(f"deck is {doc.get('deck')!r}, not {slug!r}")
    if not str(doc.get("slot_job") or "").strip():
        problems.append("no slot_job: a verdict is better or worse AT a job; name it")
    verdicts = doc.get("verdicts")
    if not isinstance(verdicts, list) or not verdicts:
        return problems + ["no verdicts"]
    for i, v in enumerate(verdicts, 1):
        at = f"verdict {i}"
        if not isinstance(v, dict):
            problems.append(f"{at}: not an object")
            continue
        cand, inc = v.get("candidate"), v.get("incumbent")
        at = f"verdict {i} ({cand} vs {inc})"
        if v.get("verdict") not in VERDICTS:
            problems.append(f"{at}: verdict {v.get('verdict')!r} is not one of {', '.join(VERDICTS)}")
        if v.get("rule") not in rules:
            problems.append(f"{at}: rule {v.get('rule')!r} is not in docs/rules-of-thumb.md")
        why = str(v.get("why") or "").strip()
        if not why:
            problems.append(f"{at}: no why")
        elif len(why) > WHY_MAX:
            problems.append(f"{at}: why runs {len(why)} characters (at most {WHY_MAX})")
        if not cand:
            problems.append(f"{at}: no candidate")
        else:
            if _faces(cand) & deck_l:
                problems.append(f"{at}: the candidate is already in the deck")
            if corpus_l is not None and not (_faces(cand) & corpus_l):
                problems.append(f"{at}: the candidate is not a card in the corpus")
        if not inc:
            problems.append(f"{at}: no incumbent")
        else:
            if not (_faces(inc) & deck_l):
                problems.append(f"{at}: the incumbent is not in the deck")
            if v.get("verdict") == "better" and _faces(inc) & keeps_l:
                problems.append(f"{at}: {inc} is on the keep list; a candidate does not beat "
                                "a keep (rot:keeps-are-kept)")
    return problems


def main(args):
    raw = Path(args.file).read_text(encoding="utf-8") if args.file != "-" else sys.stdin.read()
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise SystemExit(f"the judgment is not JSON: {exc}")
    problems = validate(doc, args.slug)
    if problems:
        print(f"JUDGMENT — {args.slug}: {len(problems)} problem(s)")
        for p in problems:
            print(f"  ✗ {p}")
        raise SystemExit(1)
    counts = {k: sum(1 for v in doc["verdicts"] if v["verdict"] == k) for k in VERDICTS}
    print(f"JUDGMENT — {args.slug}: OK · {doc['slot_job']} · "
          + " · ".join(f"{n} {k}" for k, n in counts.items()))
