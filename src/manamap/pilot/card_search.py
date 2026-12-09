"""Pilot: deterministic card mining over the corpus.

The bench could measure a deck from nine directions and could not answer the
question every one of those measurements ends in — *which cards would fix it*.
`deck-audit` names an under-filled axis, `goldfish` prices a thin component,
`prescribe` asks the doctor for adds; all three then needed a human or an agent
to think of candidates, and an agent asked to think of candidates invents them.
This is the deterministic half: a filter over `cards.csv`, no model, no ranking
opinion beyond EDHREC's, so an agent proposing a card can be handed a list it
did not author and a validator can check membership.

Three rules it enforces so callers cannot get them wrong:

  * **Colour identity is DERIVED, never authored** — `--deck <slug>` takes it
    from that deck's commander, the same rule `build_deck.load_brief` follows.
    `--identity` exists for exploring without a deck and is the only way to
    state one by hand.
  * **A candidate is a card you do NOT already have.** `--deck` excludes the
    deck's own 99 by default, because a search that returns your own list back
    is the commonest way this kind of tool wastes a reader's time.
  * **Legality is a filter, not a note.** Commander-illegal cards are dropped
    before ranking rather than flagged afterwards.

It deliberately does NOT score fit. The repo has exactly one scorer
(`build_deck`) and one retrieval aid (the synergy graph, which its own docstring
says "is a retrieval aid and not a scoring function"); a second opinion here
would be a third answer to "is this card good" that nothing reconciles.
"""

import json
import re
from pathlib import Path

from manamap.pilot import card_pool, formats
from manamap.pilot.card_pool import corpus_oracle, load_pool
from manamap.pilot.common import (
    deck_dir,
    expand_faces,
    load_card_roles,
    load_deck_cards,
)

# A card with no EDHREC rank has never been played enough to have one. It sorts
# last rather than being dropped: the corpus carries plenty of unranked cards
# that are simply new, and a brand-new set's answer to a problem is exactly the
# kind of thing a search like this should be able to surface.
UNRANKED = 10 ** 9

MAX_RESULTS = 50

#: THE EXPLORATION QUOTA (2026-12-09, roadmap Story 1.2). Results sort by EDHREC
#: rank and are capped, so on any broad query the cap used to cut exactly the
#: less-played cards the pilot asked to see ("it recalls popular cards"). When a
#: result is truncated, this share of the shown slots is held for OFF-PATH cards.
EXPLORE_SHARE = 0.5
#: A card is POPULAR for a deck when that commander's EDHREC page shows it in at
#: least this share of decks; with no cached page for the commander, when its
#: global EDHREC rank is at or inside POPULAR_RANK. Both are deliberately simple
#: and both are printed with the result, so a reader can see what "popular" meant.
POPULAR_INCLUSION = 0.20
POPULAR_RANK = 1500
#: Where a deck-scoped search is logged (gitignored; a search is reviewable, not tracked).
SEARCH_LOG = "search_log.jsonl"


#: THE GOLDFISH CHANNELS A CARD FEEDS, as a searchable filter.
#:
#: THIS EXISTS BECAUSE OF A MEASURED FAILURE. Mining goblin-storm for cards that
#: would convert its card advantage into damage returned Guttersnipe, Firebrand
#: Archer and Kessig Flamebreather; all three were staged, and all three read as
#: VANILLA BODIES — the model had no spell count, so "whenever you cast" fired on
#: nothing. The branch measured WORSE and the decline was an artifact of the
#: instrument, not a verdict on the cards. A search that cannot say "the model
#: cannot price this" hands you that trap every time.
#:
#: Each entry is (label, predicate) over a card dict. `channels_for` annotates
#: every result; `--channel` filters on them.
def _channel_table():
    from manamap.pilot import goldfish_profiles as gp

    def _fodder(c):
        return gp.copy_fodder(c)

    def _pump(c):
        return gp.spell_pump(c) != (0, 0)

    def _draw(c):
        d = gp.draw_profile(c)
        return bool(d["spell_draw"] or d["etb_draw"] or d["recurring_draw"]
                    or d["arrival_draw"] or d["cast_draw"])

    def _storm(c):
        return gp.spell_count_profile(c)["storm"]

    def _percast(c):
        return bool(gp.spell_count_profile(c)["per_cast_damage"])

    def _magecraft(c):
        return gp.spell_count_profile(c)["magecraft"]

    return {
        "fodder": ("copied by a Zada-style ability (targets ONE creature)", _fodder),
        "pump": ("a one-turn pump from a spell", _pump),
        "draw": ("draws cards through a channel the model reads", _draw),
        "storm": ("has storm — copies scale with the spell count", _storm),
        "per-cast-damage": ("damage to each opponent per CAST (never a copy)", _percast),
        "magecraft": ("fires on cast OR COPY — Zada multiplies it", _magecraft),
    }


CHANNELS = None          # built lazily; importing profiles is not free


def channels_for(card):
    """Every goldfish channel this card feeds. Empty means the model reads it as
    a body and a mana cost and nothing else."""
    global CHANNELS
    if CHANNELS is None:
        CHANNELS = _channel_table()
    return sorted(k for k, (_desc, pred) in CHANNELS.items() if pred(card))


def parse_identity_arg(value):
    """`--identity` as a set of single-letter colours, from either spelling.

    `analysis.common.parse_color_identity` splits on commas because that is how
    `cards.csv` stores the column ("G, U"). Handed the COMPACT form a human types —
    `GU` — it returns `{"GU"}`, a single two-character token, and `{"U"} <= {"GU"}`
    is False for every coloured card. The filter then silently returned only
    COLOURLESS cards while reporting "identity GU": `--identity GU --oracle
    "additional combat phase"` found Genji Glove (colourless) and dropped
    Illusionist's Gambit (mono-blue). Same shape as the bug recorded in
    `card_pool._build_pool` — an identity set that can never be a superset, failing
    quietly rather than loudly.

    Accepts `GU`, `gu`, `G,U`, `G, U`. Anything that is not a WUBRGC letter is an
    error rather than a silent drop: a typo must not narrow a search invisibly.
    """
    raw = str(value or "").upper()
    letters = [c for c in raw if not c.isspace() and c != ","]
    bad = sorted({c for c in letters if c not in "WUBRGC"})
    if bad:
        raise SystemExit(f"--identity: {', '.join(bad)} is not a colour. "
                         f"Use WUBRG letters, e.g. GU or 'G, U'.")
    # C means colourless, which as an IDENTITY is the empty set, not a sixth colour.
    return {c for c in letters if c != "C"}


def commander_identity(slug, branch=None):
    """The colour identity of a deck, derived from its commander(s).

    Never read from a brief or a config: `build_deck` derives it the same way,
    and two derivations of one fact are two chances to disagree. `branch` reads
    the branch's own cards.json, so a candidate list with a different commander
    answers for itself.
    """
    # load_deck_cards returns the whole cards.json document, not the list.
    return deck_identity(load_deck_cards(slug, branch))


def deck_identity(doc):
    """The identity a cards.json DOCUMENT licenses — the one derivation
    `commander_identity`, `deck_combos`, `mana_analysis` and `mana_fit` read.

    With a commander (every format where `FormatSpec.commanders` is non-zero)
    it is the commanders' identity, as it always was. Without one — a 60-card
    deck, read off the document's own `format` — it is the UNION of the main
    cards' colour identities, and never WUBRG: a mono-green Modern deck is a
    green deck, and defaulting it to five colours would count every Command
    Tower in the pool as a source it can use. `doc["cards"]` is the mainboard;
    a sideboard lives under its own key and licenses nothing.
    """

    cards = doc.get("cards") or []
    ident = set()
    if formats.for_doc(doc).commanders:
        for c in cards:
            if c.get("is_commander"):
                ident |= set(c.get("color_identity") or [])
        return ident
    for c in cards:
        ident |= set(c.get("color_identity") or [])
    return ident


def deck_names(slug):
    """Every name in a deck, including both faces, for exclusion."""
    out = set()
    for c in load_deck_cards(slug).get("cards") or []:
        out |= expand_faces(c["name"])
    return out


def commander_popularity(slug):
    """`({name: inclusion}, source)` for a deck's commander(s), from the CACHED
    EDHREC commander page (`data/edhrec/themes-<commander>.json`), or `({}, None)`.

    Never fetched here: a search is offline and deterministic. The page's card
    rows carry `num_decks` / `potential_decks`, which is the inclusion rate for
    THAT commander — the honest meaning of "popular for this deck".
    """
    from manamap.ingest import edhrec
    from manamap.sim.opponents import edhrec_slug
    try:
        doc = load_deck_cards(slug)
    except Exception:
        return {}, None
    out, sources = {}, []
    for c in doc.get("cards") or []:
        if not c.get("is_commander"):
            continue
        path = edhrec.CACHE_DIR / f"themes-{edhrec_slug(c['name'].split(' // ')[0])}.json"
        if not path.exists():
            continue
        sources.append(path.name)
        for row in edhrec._cardviews(json.loads(path.read_text(encoding="utf-8"))):
            seen, of = row.get("num_decks"), row.get("potential_decks")
            if row.get("name") and seen is not None and of:
                out[row["name"]] = max(out.get(row["name"], 0.0), seen / of)
    return out, (", ".join(sources) or None)


def tag_popularity(rows, inclusion=None, popular_rank=POPULAR_RANK,
                   popular_inclusion=POPULAR_INCLUSION):
    """Mark every row `popular` or `off-path`, in place, and say why.

    With a commander page (`inclusion` non-empty), popular means played in at least
    `popular_inclusion` of that commander's decks; otherwise a global EDHREC rank at
    or inside `popular_rank`. An unranked card is always off-path.
    """
    for r in rows:
        if inclusion:
            share = inclusion.get(r["name"], 0.0)
            r["inclusion"] = round(share, 3)
            r["popularity"] = "popular" if share >= popular_inclusion else "off-path"
        else:
            rank = r.get("edhrec_rank")
            r["popularity"] = ("popular" if rank is not None and rank <= popular_rank
                               else "off-path")
    return rows


def apply_quota(rows, limit, share=EXPLORE_SHARE):
    """Cap `rows` (already rank-sorted) at `limit`, holding `share` of the slots for
    off-path cards. Returns `(kept, quota)`; `quota` says what was asked and what was met.

    Untruncated results keep every row: the quota only decides what a CAP drops.
    """
    want = int(round(limit * share)) if share else 0
    off = [r for r in rows if r.get("popularity") == "off-path"]
    on = [r for r in rows if r.get("popularity") != "off-path"]
    if len(rows) <= limit:
        kept = rows
    else:
        take_off = off[:max(want, limit - len(on))]
        kept_names = {r["name"] for r in take_off}
        kept_names |= {r["name"] for r in on[:limit - len(take_off)]}
        kept = [r for r in rows if r["name"] in kept_names]
    shown_off = sum(1 for r in kept if r.get("popularity") == "off-path")
    truncated = len(rows) > limit
    # Untruncated, every off-path match is shown and the quota has nothing to hold.
    quota = {"share": share, "wanted": min(want, len(kept)), "off_path_shown": shown_off,
             "off_path_matched": len(off),
             "met": (not truncated) or shown_off >= min(want, len(kept))}
    return kept, quota


def log_search(slug, doc, hunt=None):
    """Append one search to the deck's search log, so a hunt can be reviewed, scored
    (`manamap pilot hunt`) and repeated. `hunt` names the hunt this query belongs to."""
    from datetime import datetime, timezone
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "hunt": hunt,
             "query": doc["query"], "seeds": doc.get("seeds") or [],
             "matched": doc["meta"].get("matched"), "returned": doc["meta"].get("returned"),
             "quota": doc["meta"].get("quota"),
             "results": [{"name": r["name"], "popularity": r.get("popularity"),
                          "via": r.get("via", "text")} for r in doc["results"]]}
    path = deck_dir(slug) / SEARCH_LOG
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def date_bound(text, end):
    """'2024' / '2024-06' / '2024-06-15' -> an inclusive ISO bound.

    A partial date pads to the edge of its own range on the side the bound faces:
    `--released-before 2024` keeps everything from 2024, `--released-after 2024`
    starts on 1 January. ISO dates then compare correctly as strings.
    """
    parts = str(text).strip().split("-")
    if not (1 <= len(parts) <= 3 and all(p.isdigit() for p in parts) and len(parts[0]) == 4):
        raise SystemExit(f"not a date: {text!r} — use YYYY, YYYY-MM or YYYY-MM-DD")
    y, m, d = (parts + [None, None])[:3]
    m = m or ("12" if end else "01")
    d = d or ("31" if end else "01")
    return f"{y}-{int(m):02d}-{int(d):02d}"


def search(identity=None, oracle=None, names=None, types=None, roles=None, cmc_max=None,
           cmc_min=None, exclude=(), limit=MAX_RESULTS, allow_game_changers=True,
           require_all=False, channels=None, unmodelled=None,
           sets=None, released_after=None, released_before=None, spec=None,
           explore_share=None, inclusion=None):
    """Filter the corpus. Returns (rows, meta) — rows already ranked and capped.

    `oracle` is a list of regexes: a card matches when ANY of them hits, or ALL
    when `require_all`. ANY is the default because the question that brings
    someone here is usually "how do I do X" with several phrasings of X, and a
    card that says "additional combat phase" and one that says "untap all
    creatures" are alternative answers, not a conjunction.

    `sets` matches the CORPUS printing's set code, so it includes that set's
    reprints. `released_after` / `released_before` are inclusive ISO bounds on the
    date the card FIRST existed; a card whose first date is unknown matches no
    date bound rather than defaulting to one.
    """
    pool = load_pool()
    if pool is None:
        raise SystemExit(
            "cards.csv is absent — card-search reads the corpus. Run `manamap extract` "
            "first (a fresh clone can render and validate, but cannot mine cards).")
    oracle_text = corpus_oracle()
    try:
        roles_map = load_card_roles()
    except FileNotFoundError:
        roles_map = {}

    ident = set(identity or [])
    pats = [re.compile(p, re.IGNORECASE) for p in (oracle or [])]
    # Name search is separate from oracle search on purpose: `--oracle "Sol Ring"`
    # looks like it should find Sol Ring and finds every card whose RULES TEXT says
    # "Sol Ring" instead, which is a confusing empty result rather than an error.
    name_pats = [re.compile(p, re.IGNORECASE) for p in (names or [])]
    type_pats = [re.compile(t, re.IGNORECASE) for t in (types or [])]
    want_roles = set(roles or [])
    exclude = set(exclude or [])
    want_sets = {c.lower() for c in (sets or [])}
    # No ownership filter (2026-11-22): the bench no longer knows what anyone
    # holds, so a search answers "which cards do this" and nothing about hands.

    # A deck's FORMAT decides legality (`--deck elves` is Modern). The pool's
    # `legal` flag is Commander's, so another format reads its own column.
    other = spec is not None and spec.legality_key != "commander"
    legal_in = card_pool.legality(spec.legality_column) if other else None
    rows, skipped_illegal = [], 0
    for name, rec in pool.items():
        if name in exclude:
            continue
        if not (legal_in.get(name) == "legal" if other else rec["legal"]):
            skipped_illegal += 1
            continue
        if identity is not None and not rec["color_identity"] <= ident:
            continue
        if not allow_game_changers and rec["game_changer"]:
            continue
        cmc = rec["cmc"]
        if cmc_max is not None and cmc > cmc_max:
            continue
        if cmc_min is not None and cmc < cmc_min:
            continue
        if want_sets and rec.get("set_code", "").lower() not in want_sets:
            continue
        first = rec.get("first_released_at")
        if (released_after or released_before) and not first:
            continue
        if released_after and first < released_after:
            continue
        if released_before and first > released_before:
            continue
        if name_pats and not any(p.search(name) for p in name_pats):
            continue
        if type_pats and not any(p.search(rec["type_line"]) for p in type_pats):
            continue
        text = oracle_text.get(name, "")
        if pats:
            hits = [p.pattern for p in pats if p.search(text)]
            if (len(hits) != len(pats)) if require_all else (not hits):
                continue
        else:
            hits = []
        card_roles = roles_map.get(name) or []
        if want_roles and not (want_roles & set(card_roles)):
            continue
        # WHAT THE MODEL CAN PRICE. Annotated on every row, never only filtered:
        # an empty list is the answer to "why did this measure as nothing".
        card_for_profile = {"name": name, "type_line": rec["type_line"],
                            "oracle_text": text}
        chans = channels_for(card_for_profile)
        if channels and not (set(channels) & set(chans)):
            continue
        if unmodelled is True and chans:
            continue
        if unmodelled is False and not chans:
            continue
        rows.append({
            "name": name,
            "mana_cost": rec["mana_cost"],
            "cmc": cmc,
            "type_line": rec["type_line"],
            "color_identity": sorted(rec["color_identity"]),
            "edhrec_rank": rec["edhrec_rank"],
            "game_changer": rec["game_changer"],
            "set_code": rec.get("set_code"),
            "first_released_at": rec.get("first_released_at"),
            "roles": sorted(card_roles),
            "matched": hits,
            "channels": chans,
            "oracle_text": text,
        })

    rows.sort(key=lambda r: (r["edhrec_rank"] if r["edhrec_rank"] is not None else UNRANKED,
                             r["name"]))
    matched = len(rows)
    tag_popularity(rows, inclusion)
    rows, quota = apply_quota(rows, limit, EXPLORE_SHARE if explore_share is None
                              else explore_share)
    meta = {"matched": matched, "returned": len(rows),
            "commander_illegal_skipped": skipped_illegal,
            "quota": quota,
            "popular_means": (f"in >= {POPULAR_INCLUSION:.0%} of this commander's EDHREC decks"
                              if inclusion else f"EDHREC rank <= {POPULAR_RANK}")}
    if other:
        # Same count, named for the format it was checked against.
        meta["illegal_skipped"] = meta.pop("commander_illegal_skipped")
        meta["format"] = spec.legality_key
    if matched > len(rows):
        # Say what was dropped. A silently truncated list reads as "that is all
        # of them", which is the claim this tool must never make by accident.
        meta["truncated"] = matched - len(rows)
    return rows, meta


def analyze(args):
    identity = None
    exclude = set()
    derived_from = None
    if getattr(args, "deck", None):
        deck_dir(args.deck)                       # fail early with the good message
        identity = commander_identity(args.deck)
        derived_from = args.deck
        # `--include-in-deck` (was `--include-owned` until 2026-11-22; the flag
        # always meant the deck's own 99, never a box).
        if not getattr(args, "include_in_deck", False):
            exclude = deck_names(args.deck)
    if getattr(args, "identity", None) is not None:
        if derived_from:
            raise SystemExit(
                "--identity and --deck both given: a deck's identity is DERIVED from its "
                "commander and may not be overridden. Drop one.")
        identity = parse_identity_arg(args.identity)
    after = (date_bound(args.released_after, end=False)
             if getattr(args, "released_after", None) else None)
    before = (date_bound(args.released_before, end=True)
              if getattr(args, "released_before", None) else None)
    inclusion, inclusion_src = ({}, None)
    if getattr(args, "deck", None):
        inclusion, inclusion_src = commander_popularity(args.deck)
    explore = getattr(args, "explore_share", None)
    rows, meta = search(
        explore_share=explore, inclusion=inclusion,
        identity=identity,
        oracle=getattr(args, "oracle", None) or [],
        names=getattr(args, "name", None) or [],
        types=getattr(args, "type", None) or [],
        roles=getattr(args, "role", None) or [],
        channels=list(getattr(args, "channel", None) or []) or None,
        unmodelled=getattr(args, "unmodelled", None),
        cmc_max=getattr(args, "cmc_max", None),
        cmc_min=getattr(args, "cmc_min", None),
        exclude=exclude,
        limit=getattr(args, "limit", None) or MAX_RESULTS,
        allow_game_changers=not getattr(args, "no_game_changers", False),
        require_all=getattr(args, "require_all", False),
        sets=getattr(args, "set", None) or [],
        released_after=after,
        released_before=before,
        spec=formats.for_deck(args.deck) if getattr(args, "deck", None) else None,
    )
    if inclusion_src:
        meta["popular_source"] = inclusion_src
    # FUNCTION, NOT ONLY WORDS (2026-12-09, roadmap Story 1.4): `--seed` adds the
    # seed's neighbours in the function space under the same identity, legality and
    # exclusion, so a card that does the job in other words is in the same list.
    seeds = list(getattr(args, "seed", None) or [])
    if seeds:
        from manamap.pilot.similar_cards import similar
        near, _ = similar(seeds, identity=identity, exclude=exclude,
                          limit=getattr(args, "seed_limit", None) or 15,
                          allow_game_changers=not getattr(args, "no_game_changers", False),
                          spec=formats.for_deck(args.deck) if getattr(args, "deck", None) else None)
        have = {r["name"] for r in rows}
        extra_names = [r["name"] for r in near if r["name"] not in have]
        if extra_names:
            more, _ = search(
                identity=identity, exclude=exclude, inclusion=inclusion,
                names=["^" + re.escape(n) + "$" for n in extra_names],
                limit=len(extra_names), explore_share=0,
                allow_game_changers=not getattr(args, "no_game_changers", False),
                spec=formats.for_deck(args.deck) if getattr(args, "deck", None) else None)
            for r in rows:
                r["via"] = "text"
            for r in more:
                r["via"] = "neighbour of " + " + ".join(seeds)
            rows = rows + more
            meta["neighbours_added"] = len(more)
    doc = {
        "seeds": seeds,
        "identity": sorted(identity) if identity is not None else None,
        "identity_derived_from": derived_from,
        "excluded_deck_cards": len(exclude),
        "query": {"oracle": getattr(args, "oracle", None) or [],
                  "name": getattr(args, "name", None) or [],
                  "type": getattr(args, "type", None) or [],
                  "role": getattr(args, "role", None) or [],
                  "cmc_min": getattr(args, "cmc_min", None),
                  "cmc_max": getattr(args, "cmc_max", None),
                  "set": getattr(args, "set", None) or [],
                  "released_after": after,
                  "released_before": before,
                  "require_all": bool(getattr(args, "require_all", False))},
        "meta": meta,
        "results": rows,
    }
    return doc


def format_report(doc):
    m, out = doc["meta"], []
    ident = "".join(doc["identity"]) if doc["identity"] else "any"
    src = f" (derived from {doc['identity_derived_from']})" if doc["identity_derived_from"] else ""
    out.append(f"CARD SEARCH — identity {ident}{src} · {m['matched']} match(es), "
               f"showing {m['returned']}")
    if doc["excluded_deck_cards"]:
        out.append(f"  excluding {doc['excluded_deck_cards']} name(s) already in the deck")
    if m.get("truncated"):
        out.append(f"  {m['truncated']} further match(es) not shown — raise --limit")
    q = m.get("quota")
    if q:
        out.append(f"  off-path: {q['off_path_shown']} shown of {q['off_path_matched']} matched "
                   f"(quota {q['wanted']}{', MET' if q['met'] else ', SHORT — widen the query'})"
                   f" · popular = {m.get('popular_means')}")
    if m.get("neighbours_added"):
        out.append(f"  + {m['neighbours_added']} function-space neighbour(s) of "
                   f"{', '.join(doc.get('seeds') or [])}")
    out.append("")
    for r in doc["results"]:
        rank = r["edhrec_rank"]
        gc = " ★GC" if r["game_changer"] else ""
        tag = f"  [{r['popularity']}]" if r.get("popularity") else ""
        via = f"  ({r['via']})" if r.get("via", "text") != "text" else ""
        out.append(f"  {str(r['mana_cost']) or '—':<12} {r['name']}{gc}{tag}{via}")
        first = r.get("first_released_at")
        out.append(f"    {r['type_line']}  ·  edhrec "
                   f"{rank if rank is not None else 'unranked'}"
                   + (f"  ·  {r['set_code']}" if r.get("set_code") else "")
                   + (f", first {first[:4]}" if first else "")
                   + (f"  ·  roles {', '.join(r['roles'])}" if r["roles"] else ""))
        # THE LINE THAT WOULD HAVE SAVED A WHOLE BRANCH. "model: —" means the
        # goldfish reads this as a body and a mana cost: measure it and it will
        # come back as nothing, which is not the same as not helping.
        out.append(f"    model: {', '.join(r['channels']) if r.get('channels') else '—'}")
        text = " | ".join(str(r["oracle_text"]).splitlines())
        out.append(f"    {text[:240]}")
        out.append("")
    return "\n".join(out)


def main(args):
    doc = analyze(args)
    if getattr(args, "log", False):
        if not getattr(args, "deck", None):
            raise SystemExit("--log needs --deck: the log is kept with the deck it hunted for")
        log_search(args.deck, doc, hunt=getattr(args, "hunt", None))
    if getattr(args, "as_json", False):
        print(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(format_report(doc))
    out = getattr(args, "out", None)
    if out:
        # A search is not per-deck data even when --deck scoped it (the results are
        # corpus rows, not this deck's numbers), so `resolve_out_path`'s slug rule
        # does not bind. A directory still auto-names, for parity with the others.
        if Path(out).is_dir():
            stem = f"card-search-{args.deck}.json" if getattr(args, "deck", None) \
                else "card-search.json"
            out = str(Path(out) / stem)
        with open(out, "w") as f:
            json.dump(doc, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
        print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit("Run via `manamap pilot card-search ...`.")
