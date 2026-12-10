"""OUTCLASSED BY, VALIDATED (roadmap Epic 5, 2026-12-09).

The embedding proposes; a rules check decides. `obsolescence_index.json` (the regex and
embedding comparison) NOMINATES pairs; the `outclassed-checker` agent judges each one
against `docs/outclassed-rubric.md`; this module keeps the verdicts and serves them.

- **The queue is derived, never stored.** It is every pair the index nominates, minus
  every pair already recorded, ordered by priority: the cards in decks under
  construction (open branches, bench and dev decks) first, then the sleeved decks' cards,
  then the rest, each tier by the index's own strength with pairs that carry no listed
  cost first. A corpus refresh refills it with no extra step; a recorded pair leaves it
  for good. `data/outclassed/priority.json` (`{"cards": [...]}`) pins cards to the front.
- **The records are the database.** `data/outclassed/records.jsonl` keeps one line per
  pair checked: pass or fail, the kind and impact for a pass, the reason, the rules
  cited, who checked it and when. Fails are kept so no pair is checked twice.
- **The viewer reads only passes**, from `data/outclassed/validated.json`, rendered from
  the records by `outclassed export` and gated by `validate-outclassed`.
"""

import datetime
import hashlib
import json

from manamap.config import DATA_DIR
from manamap.pilot.common import load_json

ROOT = DATA_DIR / "outclassed"
RECORDS = ROOT / "records.jsonl"
VALIDATED = ROOT / "validated.json"
PRIORITY = ROOT / "priority.json"
INDEX = DATA_DIR / "obsolescence_index.json"

KINDS = ("same-for-less", "similar-for-less", "more-for-cost", "more-for-same")
IMPACTS = ("small", "medium", "large")
VERDICTS = ("pass", "fail")
REASON_MAX = 600


def pair_id(card, by):
    return hashlib.sha1(f"{card}→{by}".encode("utf-8")).hexdigest()[:12]


def read_records(path=None):
    path = path or RECORDS
    if not path.is_file():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError as exc:
                raise SystemExit(f"{path}:{n}: not JSON ({exc})")
    return out


def _deck_tiers():
    """{card name: tier}: 2 for a deck under construction (an open branch, a bench or
    dev deck), 1 for a sleeved deck; retired and broken-down decks give nothing."""
    from manamap.pilot import deck_branch
    from manamap.pilot.common import deck_dir
    idx = load_json(DATA_DIR / "decks" / "index.json") or {}
    tiers = {}

    def mark(names, tier):
        for n in names:
            for face in {n, n.split(" // ")[0]}:
                tiers[face] = max(tiers.get(face, 0), tier)

    for d in idx.get("decks") or []:
        slug = d.get("slug")
        if not slug or d.get("status"):
            continue
        try:
            names = list(deck_branch._entries(deck_branch._list_text(slug)))
        except Exception:                               # noqa: BLE001 — no list, nothing to mark
            continue
        mark(names, 2 if d.get("stage") in ("dev", "bench") else 1)
        root = deck_dir(slug) / "branches"
        for b in (sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []):
            try:
                if deck_branch.is_decided(slug, b):
                    continue
                mark(deck_branch._entries(deck_branch._list_text(slug, b)), 2)
            except Exception:                           # noqa: BLE001
                continue
    return tiers


#: THE FREE SCREEN (2026-12-09, after the first 20 checks failed 20 of 20). Spending a
#: checker on a pair the card data already rules out is waste, so a pair goes to the
#: checker only if it survives these. A screen is NOT a verdict: a screened pair is never
#: recorded, only held back, and a change to the screen brings it forward again.
KEYWORDS = ("flash", "haste", "hexproof", "shroud", "vigilance", "trample", "flying",
            "lifelink", "deathtouch", "indestructible", "double strike", "first strike",
            "menace", "reach", "ward", "protection", "split second", "storm", "cascade",
            "convoke", "affinity", "undying", "persist", "annihilator", "infect")
CARD_TYPES = ("Creature", "Instant", "Sorcery", "Artifact", "Enchantment", "Planeswalker",
              "Land", "Battle")
#: A card this much cheaper doing "the same thing" is almost always a different class of
#: card (Super-Adaptoid for Atarka, five mana apart). Authored; the 20 first checks.
MAX_GAP = 2


def keywords(kw_list, text):
    """The keyword abilities a card HAS, from Scryfall's own list (`card_keywords`), kept
    to the ones a swap can lose (KEYWORDS), plus 'uncounterable' from the text."""
    out = {k.lower() for k in kw_list or [] if k.lower() in KEYWORDS}
    if "can't be countered" in str(text or "").lower():
        out.add("uncounterable")
    return out


def _types(row):
    line = str((row or {}).get("type_line") or "").split("//")[0]
    return {t for t in CARD_TYPES if t in line}


def screen(item, pool, oracle, kws=None):
    """Why the card data alone rules this pair out, or None to send it to the checker."""
    def row(n):
        return (pool or {}).get(n) or (pool or {}).get(n.split(" // ")[0]) or {}
    a, b = row(item["card"]), row(item["by"])
    if not a or not b:
        return "a card the corpus cannot read"
    if b.get("legal") is False:
        return "B is not Commander-legal"
    ta, tb = _types(a), _types(b)
    if ("Creature" in ta or "Creature" in tb) and not ("Creature" in ta and "Creature" in tb):
        return "a creature against a non-creature"
    if "Creature" not in ta and ta != tb:
        return "different card types"
    if item.get("costs") or item.get("narrows"):
        return "the index lists a cost or narrowing on B"
    if item.get("also_differs"):
        return f"the index found a different function ({', '.join(item['also_differs'])})"
    def kw(n):
        return keywords(((kws or {}).get(n) or {}).get("keywords"), (oracle or {}).get(n))
    lost = kw(item["card"]) - kw(item["by"])
    if lost:
        return f"B lacks {', '.join(sorted(lost))}"
    ca, cb = a.get("cmc") or 0, b.get("cmc") or 0
    if ca - cb > MAX_GAP:
        return f"{ca - cb:g} mana apart: a different class of card"
    return None


# ── THE SECOND NOMINATOR: TEXT TWINS (2026-12-09) ─────────────────────────────────
# The index nominates only a NEWER card (`power_creep`'s gate 7) inside a similarity
# threshold, so it never offered Cancel -> Counterspell or Shock -> Lightning Bolt: the
# classic upgrades run backwards in time. A twin is found from the rules text alone:
# the same card types and the same text once the card's own name and reminder text are
# stripped (`exact`), or the same text with every number free (`numbers`), with B in A's
# colours, Commander-legal, and costing no more. Still a NOMINATION: the screen and the
# checker decide.
TWIN_TYPES = ("Creature", "Instant", "Sorcery", "Artifact", "Enchantment", "Planeswalker", "Battle")
#: A text shared by more cards than this is a vanilla or a template (a 2/2 for 2), not a twin.
TWIN_GROUP_MAX = 40
TWIN_MIN_TEXT = 12


def _twin_text(name, text):
    import re
    t = str(text or "")
    if not t or " // " in name:
        return None
    t = re.sub(r"\([^)]*\)", "", t)
    for n in {name, name.split(",")[0]}:
        t = t.replace(n, "~")
    t = re.sub(r"\bthis (creature|spell|enchantment|artifact|card|aura|equipment|vehicle)\b",
               "~", t, flags=re.I)
    t = " ".join(t.lower().split())
    return t if len(t) >= TWIN_MIN_TEXT else None


def _pips(cost):
    import re
    return len(re.findall(r"\{[WUBRG]\}", cost or ""))


def _numbers(text):
    import re
    return sum(int(n) for n in re.findall(r"\d+", text or ""))


def _twin_better(a, b, pool, kws, texts, loose):
    """Is B a plausible upgrade on A: in A's colours, no dearer, no smaller, and better
    somewhere (cheaper, fewer coloured pips, a bigger body, or bigger numbers)."""
    ra, rb = pool[a], pool[b]
    if not set(rb.get("color_identity") or ()) <= set(ra.get("color_identity") or ()):
        return False
    ca, cb = ra.get("cmc") or 0, rb.get("cmc") or 0
    if cb > ca:
        return False
    ka, kb = (kws or {}).get(a) or {}, (kws or {}).get(b) or {}
    for s in ("power", "toughness"):
        if ka.get(s) is not None and kb.get(s) is not None and kb[s] < ka[s]:
            return False
    if loose and _numbers(texts[b]) < _numbers(texts[a]):
        return False                                    # cheaper and smaller is not better
    body = lambda k: (k.get("power") or 0) + (k.get("toughness") or 0)
    if cb < ca or _pips(rb.get("mana_cost")) < _pips(ra.get("mana_cost")) or body(kb) > body(ka):
        return True
    return loose and _numbers(texts[b]) > _numbers(texts[a])


def twins(pool, oracle, kws):
    """[(card, by, source)] for every text twin, source 'twin:exact' or 'twin:numbers'."""
    import re
    texts, exact, loose = {}, {}, {}
    for n, r in (pool or {}).items():
        if not r.get("legal") or "Land" in str(r.get("type_line") or ""):
            continue
        t = _twin_text(n, (oracle or {}).get(n))
        if not t:
            continue
        texts[n] = t
        ty = frozenset(x for x in TWIN_TYPES if x in str(r.get("type_line") or "").split("//")[0])
        exact.setdefault((ty, t), []).append(n)
        loose.setdefault((ty, re.sub(r"\d+", "#", t)), []).append(n)
    out, seen = [], set()
    for groups, source, is_loose in ((exact, "twin:exact", False), (loose, "twin:numbers", True)):
        for g in groups.values():
            if len(g) < 2 or len(g) > TWIN_GROUP_MAX:
                continue
            for a in g:
                for b in g:
                    if a != b and (a, b) not in seen and _twin_better(a, b, pool, kws, texts, is_loose):
                        seen.add((a, b))
                        out.append((a, b, source))
    return out


SOURCE_RANK = {"twin:exact": 0, "twin:numbers": 1, "index": 2}


def queue(index=None, records=None, tiers=None, pins=None, pool=None, oracle=None, kws=None):
    """Every nominated pair not yet recorded, highest priority first; each carries
    `screen`, the free screen's reason to hold it back (None: send it to the checker)."""
    index = load_json(INDEX) if index is None else index
    records = read_records() if records is None else records
    tiers = _deck_tiers() if tiers is None else tiers
    pins = set((load_json(PRIORITY) or {}).get("cards") or []) if pins is None else set(pins)
    done = {r.get("pair") for r in records}
    items = []
    for card, entry in (index or {}).items():
        for c in (entry or {}).get("compare_with") or (entry or {}).get("obsoleted_by") or []:
            by = c.get("name")
            if not by:
                continue
            pid = pair_id(card, by)
            if pid in done:
                continue
            tier = 3 if card in pins else tiers.get(card, 0)
            clean = not (c.get("costs") or c.get("narrows"))
            items.append({"pair": pid, "card": card, "by": by, "tier": tier, "clean": clean,
                          "source": "index",
                          "strength": c.get("strength"), "similarity": c.get("similarity"),
                          "gains": c.get("gains") or [], "costs": c.get("costs") or [],
                          "narrows": c.get("narrows") or [],
                          "also_differs": c.get("also_differs") or []})
    if pool is None or oracle is None or kws is None:
        from manamap.pilot import card_pool
        pool = card_pool.load_pool() if pool is None else pool
        oracle = card_pool.corpus_oracle() if oracle is None else oracle
        kws = card_pool.card_keywords() if kws is None else kws
    have = {i["pair"] for i in items}
    for card, by, source in twins(pool, oracle, kws):
        pid = pair_id(card, by)
        if pid in done or pid in have:
            continue
        have.add(pid)
        items.append({"pair": pid, "card": card, "by": by, "source": source,
                      "tier": 3 if card in pins else tiers.get(card, 0), "clean": True,
                      "strength": None, "similarity": None, "gains": [], "costs": [],
                      "narrows": [], "also_differs": []})
    for i in items:
        i["screen"] = screen(i, pool, oracle, kws)
    items.sort(key=lambda i: (-i["tier"], SOURCE_RANK.get(i.get("source"), 9), not i["clean"],
                              -(i["strength"] or 0), i["card"], i["by"]))
    return items


def packet(item, pool=None, oracle=None):
    """What the checker reads for one pair: both cards' cost, type, legality and text,
    and what the index thought, labelled as a nomination."""
    from manamap.pilot import card_pool
    pool = card_pool.load_pool() if pool is None else pool
    oracle = card_pool.corpus_oracle() if oracle is None else oracle

    def side(name):
        row = (pool or {}).get(name) or {}
        return {"name": name, "mana_cost": row.get("mana_cost"), "cmc": row.get("cmc"),
                "type_line": row.get("type_line"), "commander_legal": row.get("legal"),
                "oracle_text": (oracle or {}).get(name)}
    return {"pair": item["pair"], "card": side(item["card"]), "by": side(item["by"]),
            "nominated_because": {"source": item.get("source", "index"),
                                  "gains": item["gains"], "costs": item["costs"],
                                  "narrows": item["narrows"], "strength": item["strength"]},
            "rubric": "docs/outclassed-rubric.md"}


def check_record(rec, known_pairs=None):
    """Problems with one record ([] when sound)."""
    p = []
    for k in ("pair", "card", "by", "verdict", "reason", "checked_at", "checker"):
        if not str(rec.get(k) or "").strip():
            p.append(f"no {k}")
    if rec.get("card") and rec.get("by") and rec.get("pair") != pair_id(rec["card"], rec["by"]):
        p.append("pair id does not match card → by")
    if rec.get("verdict") not in VERDICTS:
        p.append(f"verdict {rec.get('verdict')!r} is not pass or fail")
    if rec.get("verdict") == "pass":
        if rec.get("kind") not in KINDS:
            p.append(f"a pass needs a kind, one of {', '.join(KINDS)}")
        if rec.get("impact") not in IMPACTS:
            p.append(f"a pass needs an impact, one of {', '.join(IMPACTS)}")
    if len(str(rec.get("reason") or "")) > REASON_MAX:
        p.append(f"reason over {REASON_MAX} characters")
    if not isinstance(rec.get("rules", []), list):
        p.append("rules must be a list of CR numbers")
    return p


def record(verdicts, checker, model=None, path=None, now=None):
    """Append checked verdicts. Each needs card, by, verdict, reason (and kind + impact
    for a pass). A pair already recorded is refused: fails are kept, never rechecked."""
    path = path or RECORDS
    existing = {r.get("pair") for r in read_records(path)}
    at = now or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    lines, problems = [], []
    for v in verdicts:
        rec = {"pair": pair_id(v.get("card", ""), v.get("by", "")), "card": v.get("card"),
               "by": v.get("by"), "verdict": v.get("verdict"), "kind": v.get("kind"),
               "impact": v.get("impact"), "reason": " ".join(str(v.get("reason") or "").split()),
               "rules": list(v.get("rules") or []), "checked_at": at, "checker": checker,
               "model": model}
        if rec["verdict"] == "fail":
            rec["kind"] = rec["impact"] = None
        bad = check_record(rec)
        if rec["pair"] in existing:
            bad.append("already recorded — fails are kept, never rechecked")
        if bad:
            problems.append(f"{rec['card']} → {rec['by']}: " + "; ".join(bad))
            continue
        existing.add(rec["pair"])
        lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))
    if problems:
        raise SystemExit("Refusing the batch (nothing written):\n  - " + "\n  - ".join(problems))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    return len(lines)


def render(records=None):
    """{card: [passes, impact large first]}: the only thing the viewer shows."""
    records = read_records() if records is None else records
    out = {}
    order = {k: i for i, k in enumerate(reversed(IMPACTS))}
    for r in records:
        if r.get("verdict") != "pass":
            continue
        out.setdefault(r["card"], []).append(
            {"by": r["by"], "kind": r["kind"], "impact": r["impact"], "reason": r["reason"],
             "rules": r.get("rules") or [], "checked_at": r["checked_at"]})
    for v in out.values():
        v.sort(key=lambda x: (order.get(x["impact"], 9), x["by"]))
    checked = len({r.get("pair") for r in records})
    return {"meta": {"checked": checked, "passed": sum(len(v) for v in out.values()),
                     "rubric": "docs/outclassed-rubric.md"},
            "cards": dict(sorted(out.items()))}


def export(path=None):
    path = path or VALIDATED
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(render(), indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def status():
    recs = read_records()
    q = queue(records=recs)
    tiers, held, why = {}, 0, {}
    for i in q:
        if i["screen"]:
            held += 1
            key = i["screen"].split(" (")[0] if i["screen"].startswith("the index found") \
                else ("B lacks a keyword A has" if i["screen"].startswith("B lacks") else
                      ("too many mana apart" if "mana apart" in i["screen"] else i["screen"]))
            why[key] = why.get(key, 0) + 1
            continue
        tiers[i["tier"]] = tiers.get(i["tier"], 0) + 1
    return {"checked": len(recs), "passed": sum(1 for r in recs if r.get("verdict") == "pass"),
            "failed": sum(1 for r in recs if r.get("verdict") == "fail"),
            "queued": len(q) - held, "queued_by_tier": dict(sorted(tiers.items(), reverse=True)),
            "screened_out": held,
            "screened_by_reason": dict(sorted(why.items(), key=lambda kv: -kv[1]))}


def for_card(name, records=None):
    return render(records)["cards"].get(name, [])


TIER_NAMES = {3: "pinned", 2: "under construction", 1: "sleeved", 0: "corpus"}


def main(args):
    action = getattr(args, "action", None) or "status"
    as_json = getattr(args, "as_json", False)
    if action == "status":
        s = status()
        if as_json:
            print(json.dumps(s, indent=2))
            return
        print(f"OUTCLASSED — {s['checked']} checked ({s['passed']} pass, {s['failed']} fail); "
              f"{s['queued']} pair(s) queued for the checker")
        for t, n in s["queued_by_tier"].items():
            print(f"  {TIER_NAMES.get(t, t):<20} {n}")
        print(f"  held back by the free screen: {s['screened_out']} (never recorded; not a verdict)")
        for why, n in s["screened_by_reason"].items():
            print(f"    {n:>6}  {why}")
        return
    if action == "next":
        items = [i for i in queue() if not i["screen"]][:getattr(args, "n", None) or 10]
        if as_json:
            from manamap.pilot import card_pool
            pool, oracle = card_pool.load_pool(), card_pool.corpus_oracle()
            print(json.dumps([packet(i, pool, oracle) for i in items], indent=1, ensure_ascii=False))
            return
        for i in items:
            print(f"  {i['pair']}  [{TIER_NAMES.get(i['tier'])}] {i['card']} → {i['by']}"
                  f"  strength {i['strength']}" + ("" if i["clean"] else "  (index lists a cost)"))
        return
    if action == "record":
        src = getattr(args, "file", None)
        if not src:
            raise SystemExit("outclassed record --file <checker JSON: a list of verdicts>")
        import pathlib
        doc = json.loads(pathlib.Path(src).read_text(encoding="utf-8"))
        verdicts = doc.get("verdicts") if isinstance(doc, dict) else doc
        n = record(verdicts, checker=getattr(args, "checker", None) or "outclassed-checker",
                   model=getattr(args, "agent_model", None))
        print(f"recorded {n} verdict(s) -> {RECORDS}; `manamap pilot outclassed export` for the viewer")
        return
    if action == "export":
        print(f"wrote {export()}")
        return
    if action == "show":
        name = getattr(args, "card", None)
        rows = for_card(name)
        if not rows:
            print(f"{name}: no validated outclassed-by record (candidates are not records)")
        for r in rows:
            print(f"  {name} → {r['by']}  {r['kind']} · {r['impact']}: {r['reason']}")
        return
    if action == "pin":
        name = getattr(args, "card", None)
        doc = load_json(PRIORITY) or {"cards": []}
        if name not in doc["cards"]:
            doc["cards"].append(name)
        PRIORITY.parent.mkdir(parents=True, exist_ok=True)
        PRIORITY.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(f"pinned {name} to the front of the queue")
        return
    raise SystemExit(f"unknown action {action!r}")
