"""The corpus: the ONLY reader of cards.csv, and every view taken from it.

`cards.csv` is 24.7 MB across 35 columns. This module parses it once per process
and derives every shape the pilot layer needs — a frame, a name-keyed pool, the
bracket flags, the name set, the oracle map — each memoized on the same
`(mtime_ns, size)` signature, so asking twice is free. Nothing else in `pilot/`
may open the file; `tests/test_pilot_memo.py` fails if something does.

**One shared parse rather than a per-caller `usecols` memo**, because two callers
wanting different columns would miss each other's cache and the duplicate parses
would survive. The trade is measured and worth stating plainly: `build-deck`
(which needs three of these views) runs 1.78 -> 1.55s, while `bracket-check`
goes 0.93 -> 1.00s and `validate-build` 0.64 -> 0.70s, because each needs one
view and the 13-column union costs ~0.06s more than a 3-column read. Everything
else is flat. The cost is I/O and 34,322 rows, not column count or type
inference — `dtype=str`, `low_memory` and `na_filter` all measure inside noise.

So this is a correctness-and-maintenance win with a small, known latency cost:
one place to fix a bug rather than eight, and one `card_flags` dict rather than
three copies of the same comprehension.

Everything here is READ-ONLY and shared — `load_frame()` hands back one
DataFrame that callers must not mutate.

Naming: "pool" here means the *format-wide* corpus. In `pool_facts` it means the
names a brief constrains a build to. Different question, deliberately different
module.
"""

import csv

from manamap.analysis.common import parse_color_identity
from manamap.config import GAME_CHANGERS, OUTPUT_CSV_PATH
from manamap.pilot.common import expand_faces, mtime_memo

# Un-sets are not Commander-legal and their cards are joke designs; Stickers are
# not cards at all. Both would otherwise rank as pool candidates.
UNSET_CODES = {"unf", "sunf", "ust", "ugl", "unh", "und", "ulst"}

# The union of every column the pilot layer reads. Deliberately explicit rather
# than "all 35": the unread 22 are ~30% of the parse time and nothing wants them.
#
# `supertype` is here because `build_deck` reads it and a static scan of the
# other seven readers would not have found it — it reaches columns through
# `commander.to_dict()`, so the frame's shape is part of its contract. Adding a
# column here is cheap; discovering a missing one costs a wrong deck.
CORPUS_COLUMNS = [
    "name", "supertype", "layout", "type_line", "oracle_text",
    "color_identity", "cmc", "mana_cost", "edhrec_rank",
    "game_changer", "legal_commander", "mechanical_tags", "set_code",
]

#: Read when the corpus has them, absent otherwise. `first_released_at` arrived
#: with the 2026-10-02 refresh; a cards.csv extracted before it still parses, and
#: every reader treats the missing date as ABSENT (no date filter can match it),
#: never as some default date.
OPTIONAL_COLUMNS = ["first_released_at"]


#: Legality is read ON DEMAND, not folded into `CORPUS_COLUMNS`.
#:
#: `legal_commander` is in the default parse because every deck here is a
#: Commander deck. The other four formats' columns are not, because Commander is
#: the overwhelmingly common path and widening the default parse for every
#: `deck-facts` run to serve a rare one is the wrong trade — the comment above
#: sizes the unread columns at ~30% of parse time, and this keeps that argument
#: intact rather than eroding it a column at a time.
def legality(column):
    """`{card name: 'legal' | 'banned' | 'not_legal'}` for one format column.

    Front faces are keyed too, because decklists carry them while `cards.csv`
    keys the full "A // B" form — the same fallback every other name lookup in
    this repo makes.
    """
    # `mtime_memo`, like every other view here, rather than a bare dict: a
    # plain cache never invalidates, so a corpus refresh inside a long-running
    # process would keep answering from the old file. Keyed per column so the
    # four unused formats cost nothing.
    return mtime_memo(OUTPUT_CSV_PATH, f"corpus:legality:{column}",
                      lambda: _read_legality(column))


def _read_legality(column):
    """FIRST PRINTING DOES NOT WIN HERE, and that is the whole subtlety.

    Every other name lookup in this repo takes the first row for a name, which
    is right for identity: any printing of Sol Ring is Sol Ring. It is WRONG for
    legality, because some printings are not tournament objects. `cards.csv`
    carries two rows for Savage Lands — a store-championship promo (`fmsc`)
    marked `not_legal`, and the real one (`msc`) marked `legal` — and the promo
    sorts first, so first-wins reported a Commander staple as illegal and failed
    ur-dragon and radagast on their own tracked decklists.

    Combining rule, measured rather than guessed: across the whole corpus **16
    names disagree between printings and every disagreement is exactly
    {legal, not_legal}** — `banned` never co-occurs with either. So "any legal
    printing makes it legal" is unambiguous today. `banned` is still checked
    first, because it is a statement about the CARD rather than the printing and
    a legal reprint must not launder it; that branch is unreachable on today's
    data and is the correct answer if it ever stops being.
    """
    import pandas as pd

    frame = pd.read_csv(OUTPUT_CSV_PATH, usecols=["name", column])
    seen = {}
    for name, value in zip(frame["name"], frame[column]):
        keys = [name] + ([name.split(" // ")[0]] if " // " in name else [])
        for key in keys:
            seen.setdefault(key, set()).add(value)
    return {k: _unban(column, k, "banned" if "banned" in v else
                      "legal" if "legal" in v else
                      next(iter(v))) for k, v in seen.items()}


def _read_frame():
    import pandas as pd

    wanted = set(CORPUS_COLUMNS) | set(OPTIONAL_COLUMNS)
    frame = pd.read_csv(OUTPUT_CSV_PATH, usecols=lambda c: c in wanted)
    # The frame's `game_changer` is the PUBLISHED list (`is_game_changer`), so every
    # reader of the frame — the builder's pool mask, pool facts, the dossier — sees
    # the list WotC published rather than the corpus's copy of it as of the last
    # refresh. Scryfall's copy is kept beside it for the cross-check.
    if "game_changer" in frame.columns:
        frame["game_changer_corpus"] = frame["game_changer"].map(
            lambda v: str(v).lower() == "true")
        frame["game_changer"] = frame["name"].map(is_game_changer)
    if "legal_commander" in frame.columns:
        frame["legal_commander"] = [_unban("legal_commander", n, v)
                                    for n, v in zip(frame["name"], frame["legal_commander"])]
    return frame


def _unban(column, name, value):
    """THE 2026-12-14 UNBANS (`config.COMMANDER_UNBANNED`) over the corpus's word, until a
    refresh carries them: Commander only, and only a card the corpus calls banned."""
    from manamap.config import COMMANDER_UNBANNED
    if column == "legal_commander" and value == "banned" and name.split(" // ")[0] in COMMANDER_UNBANNED:
        return "legal"
    return value


def load_frame():
    """The corpus as a DataFrame over `CORPUS_COLUMNS`, parsed once per process.

    READ-ONLY — every caller shares this object. Returns None when cards.csv is
    absent (fresh clone, no pipeline run) so callers can degrade rather than
    fail; the ones that genuinely cannot proceed raise for themselves.
    """
    if not OUTPUT_CSV_PATH.exists():
        return None
    return mtime_memo(OUTPUT_CSV_PATH, "corpus:frame", _read_frame)


def _build_pool():
    frame = load_frame()
    pool = {}
    # `zip` over the seven columns this needs, not `itertuples` over all 13:
    # itertuples builds a 13-field namedtuple per row and there are 34,322 of
    # them, which cost more than the wider parse it was meant to amortise.
    has_first = "first_released_at" in frame.columns
    cols = ["name", "set_code", "type_line", "color_identity", "legal_commander",
            "edhrec_rank", "game_changer", "cmc", "mana_cost"]
    for row in _rows(frame, *cols, *(["first_released_at"] if has_first else [])):
        if str(row["set_code"] or "").lower() in UNSET_CODES:
            continue
        if "Stickers" in str(row["type_line"] or ""):
            continue
        rank = row["edhrec_rank"]
        pool[row["name"]] = {
            # cards.csv stores this as "B, R, W" — comma AND space separated.
            # `set(...)` on the raw string yields {' ', ',', 'B', 'R', 'W'},
            # which can never be a subset of a commander's identity, so an
            # eligibility check silently rejected EVERY multicoloured card in
            # the format. Mono-coloured and colourless cards have no separator
            # and worked, which is exactly why it survived: the mono-black
            # decks this was built on could not see the difference.
            "color_identity": parse_color_identity(_text(row["color_identity"])),
            "legal": _text(row["legal_commander"]) == "legal",
            "edhrec_rank": None if _missing(rank) else int(float(rank)),
            "game_changer": is_game_changer(_text(row["name"])),
            "type_line": _text(row["type_line"]),
            "cmc": 0.0 if _missing(row["cmc"]) else float(row["cmc"]),
            "mana_cost": _text(row["mana_cost"]),
            "set_code": _text(row["set_code"]),
            # None when unresolved or not extracted yet — absent, never a guess.
            "first_released_at": (_text(row["first_released_at"]) or None)
                                 if has_first else None,
        }
    return pool


def _rows(frame, *columns):
    """Iterate `columns` as dicts — much cheaper than `itertuples` on a wide frame.

    `itertuples` materialises a namedtuple carrying every column in the frame, so
    a view needing three fields pays for thirteen, once per row, 34,322 times.
    """
    keys = list(columns)
    for values in zip(*(frame[c] for c in keys)):
        yield dict(zip(keys, values))


def _missing(value):
    return value is None or value != value          # NaN is the pandas empty cell


def _text(value):
    """A cell as a string, with pandas' NaN read as empty.

    `csv.DictReader` yields '' for a blank cell and pandas yields NaN, so any
    code moving between them must convert: an unconverted NaN becomes the string
    'nan', which is truthy rather than empty and reads as a real value.
    """
    return "" if _missing(value) else str(value)


def load_pool():
    """name -> {color_identity, legal, edhrec_rank, game_changer, type_line, cmc, mana_cost}.

    Returns None when cards.csv is absent (fresh clone, no pipeline run), so every
    caller degrades to "no pool" rather than failing.
    """
    if not OUTPUT_CSV_PATH.exists():
        return None
    return mtime_memo(OUTPUT_CSV_PATH, "corpus:pool", _build_pool)


def is_game_changer(name):
    """Is `name` on WotC's published Game Changers list (`config.GAME_CHANGERS`)?

    THE ONE PREDICATE. The published list is the authority, not the corpus's
    Scryfall flag, which is only as current as the last refresh: on 2026-12-14 ten
    cards joined the list and four left it, and a corpus read the day before would
    have moved no floor. A double-faced card is on the list under its front face
    ("Tergrid, God of Fright"), and the corpus keys it as "A // B".
    """
    return name in GAME_CHANGERS or name.split(" // ")[0] in GAME_CHANGERS


def _build_flags():
    frame = load_frame()
    return {
        name: {"game_changer": is_game_changer(name),
               # Scryfall's copy, kept so `bracket-check` can say where the corpus
               # disagrees with the published list (a refresh is due).
               "game_changer_corpus": bool(gc),
               "legal_commander": legal}
        for name, gc, legal in zip(frame["name"], frame["game_changer_corpus"],
                                   frame["legal_commander"])
    }


def card_flags():
    """{name: {game_changer, legal_commander}} — the bracket engine's signal.

    Built once here for the three modules that need it (`bracket`, `build_deck`,
    `validate_build`), so a change to what "legal" means has one home.
    """
    if not OUTPUT_CSV_PATH.exists():
        raise FileNotFoundError(OUTPUT_CSV_PATH)
    return mtime_memo(OUTPUT_CSV_PATH, "corpus:flags", _build_flags)


def _build_names():
    names = set()
    for name in load_frame()["name"]:
        names |= expand_faces(name)
    return names


def corpus_names():
    """Every card name, plus each face of a DFC. None if the corpus is absent.

    Both faces are included because a scenario or decklist may legitimately name
    either one; `cards.csv` keys only the joined `"A // B"` form.
    """
    return mtime_memo(OUTPUT_CSV_PATH, "corpus:names", _build_names)


def _build_oracle():
    frame = load_frame()
    return {n: (t if isinstance(t, str) else "")
            for n, t in zip(frame["name"], frame["oracle_text"])}


def corpus_oracle():
    """{name: oracle_text}. {} if the corpus is absent."""
    return mtime_memo(OUTPUT_CSV_PATH, "corpus:oracle", _build_oracle, absent={}) or {}


def _read_oracle_ids():
    """{name: oracle_id}, keyed on the joined name AND each DFC face.

    A LEGAL PRINTING WINS, for the same reason `_read_legality` gives: 38 names
    carry more than one oracle_id in the corpus — Un-set six-packs, Jumpstart
    front cards, promo variants — and every Commander-relevant one of them has
    exactly one `legal` row. Otherwise first row wins. Read ON DEMAND like
    legality rather than folded into `CORPUS_COLUMNS`: it is the first
    oracle_id-keyed lookup in the pilot layer, the rulings are its only reader,
    and widening every `deck-facts` parse for it is the wrong trade.
    """
    import pandas as pd

    frame = pd.read_csv(OUTPUT_CSV_PATH, usecols=["name", "oracle_id", "legal_commander"])
    out, legal = {}, set()
    for name, oid, legality in zip(frame["name"], frame["oracle_id"], frame["legal_commander"]):
        if not isinstance(oid, str) or not oid:
            continue
        is_legal = legality == "legal"
        for key in expand_faces(name):
            if key not in out or (is_legal and key not in legal):
                out[key] = oid
            if is_legal:
                legal.add(key)
    return out


def corpus_oracle_ids():
    """{name: oracle_id} — the name -> Scryfall oracle identity bridge.

    `cards.json` deliberately carries no oracle_id (adding a field there would
    rewrite every deck and MISS every `cards:semantic` routine), so anything
    keyed by oracle_id — the rulings dump — resolves through the corpus. {} if
    the corpus is absent.
    """
    return mtime_memo(OUTPUT_CSV_PATH, "corpus:oracle_ids", _read_oracle_ids, absent={}) or {}


def read_pool_with_csv_module():
    """The pre-consolidation `csv`-module reader, kept ONLY as a test oracle.

`load_pool` slices the shared pandas frame; this reads the CSV directly with
    the stdlib. `csv` and pandas disagree about empty cells ('' versus NaN) and
    about numeric coercion, so `tests/test_pilot_card_pool.py` asserts the two
    agree field-by-field across all 33,540 cards rather than assuming it. Not
    called in production; delete it only together with that test.
    """
    if not OUTPUT_CSV_PATH.exists():
        return None
    pool = {}
    with open(OUTPUT_CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("set_code", "").lower() in UNSET_CODES:
                continue
            if "Stickers" in (row.get("type_line") or ""):
                continue
            pool[row["name"]] = {
                "color_identity": parse_color_identity(row.get("color_identity")),
                "legal": _unban("legal_commander", row.get("name") or "",
                                row.get("legal_commander")) == "legal",
                "edhrec_rank": int(float(row["edhrec_rank"])) if row.get("edhrec_rank") else None,
                "game_changer": is_game_changer(row["name"]),
                "type_line": row.get("type_line", ""),
                "cmc": float(row["cmc"]) if row.get("cmc") else 0.0,
                "mana_cost": row.get("mana_cost", ""),
            }
    return pool


#: KEYWORDS, POWER AND TOUGHNESS, read on demand like legality — the first corpus
#: view that needs them (`candidate_scan`, 2026-09-30: "big, evasive, scary Vampires"
#: is a question about printed keywords and printed power). Not folded into
#: `CORPUS_COLUMNS`: three more columns on every `deck-facts` parse for one reader is
#: the trade the comment on that list refuses. This module stays the only reader of
#: cards.csv (`tests/test_pilot_memo.py`).
KEYWORD_COLUMNS = ["name", "keywords", "power", "toughness"]


def _int_or_none(value):
    """A printed power/toughness as an int, or None for `*`, `1+*`, `X` and blanks —
    a characteristic-defining stat is not a number and must not read as 0."""
    text = _text(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _read_keywords():
    """FIRST PRINTING WINS, and here that is correct: keywords and printed stats are
    oracle properties and do not vary by printing the way legality does."""
    import pandas as pd

    frame = pd.read_csv(OUTPUT_CSV_PATH, usecols=KEYWORD_COLUMNS)
    out = {}
    for name, kw, p, t in zip(frame["name"], frame["keywords"], frame["power"], frame["toughness"]):
        if name in out:
            continue
        out[name] = {
            "keywords": [k.strip() for k in _text(kw).split(",") if k.strip()],
            "power": _int_or_none(p),
            "toughness": _int_or_none(t),
        }
    return out


def card_keywords():
    """{name: {keywords: [...], power: int|None, toughness: int|None}}. {} if the
    corpus is absent. Keyed on the joined "A // B" name like every other view."""
    return mtime_memo(OUTPUT_CSV_PATH, "corpus:keywords", _read_keywords, absent={}) or {}
