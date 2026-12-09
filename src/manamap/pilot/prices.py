"""Pilot: a deck's (or a branch's) card prices as DATED EVIDENCE — `prices.json`.

A price is the one figure on this bench that nobody here measures and everybody
quotes: an agent that says "about $4" from memory is guessing, and a live lookup in
the middle of an answer is a number with no date on it. So prices live in one
artifact beside the list, stamped `as_of` and `source`, written only by this
module (`--write`, and `prune` after an edit drops the cards that left — it never
prices), and every reader — `net-change`'s bill, the deck page's cover, the Build
panel, the card-scout and Jarvis — quotes THAT file, with its date, or says there
is none. Absent means absent, never zero (`docs/gotchas-bench.md`).

Two sources, one shape:

- **Mana Pool** (`source: "manapool"`, the default): the PUBLIC singles price
  feed (`config.MANAPOOL_PRICES_PATH`, verified against the OpenAPI spec
  2026-10-09 — no token needed), keyed by `scryfall_id`, with NM / LP+ / foil
  cents and a listing URL; the feed's own timestamp is kept as `feed_as_of`. A
  token, when `MANAPOOL_TOKEN` and `MANAPOOL_EMAIL` are set, rides along in the
  headers and changes nothing. A 400/404 on the feed prints one line and falls
  through to Scryfall rather than failing the command.
- **Scryfall** (`source: "scryfall"`): the same `/cards/collection` POST
  `fetch-deck` makes, read for `prices.usd` / `prices.usd_foil` — the fallback,
  and the one that resolves a `scryfall_id` for a cards.json written before that
  field existed.

Both go through `manamap.net`, so the feed is cached six hours and the collection
answer a day (`data/cache/manapool/`, `data/cache/scryfall/`), the unit tier runs
offline, and `net.Offline` is an operating condition this command reports in one
line and exits 1 on, writing nothing. NOT a lifecycle stage and NOT a regen stage:
a gate that fails when the network is down is a gate that gets switched off.
"""

import json
import os
import sys
import time
from datetime import date
from urllib.parse import urlsplit

import requests

from manamap import config, net
from manamap.pilot.common import deck_dir, load_deck_cards

ARTIFACT = "prices.json"
SOURCES = ("manapool", "scryfall")
#: The only hosts a `url` in the artifact may point at. A token can never end up
#: in a tracked file through a URL, because the validator refuses any other host.
ALLOWED_HOSTS = frozenset({"manapool.com", "www.manapool.com",
                           "scryfall.com", "api.scryfall.com"})
TOKEN_ENV = "MANAPOOL_TOKEN"
EMAIL_ENV = "MANAPOOL_EMAIL"
KEYCHAIN_SERVICE = "manamap-manapool"


# ── the two sources ──────────────────────────────────────────────────────

def manapool_headers():
    """The two auth headers, or None when either half is missing.

    The token comes through `net.load_token` (environment, with the Keychain
    recipe on stderr once per process); the email is plain environment, since
    it is not a secret. The price feed is public, so neither is required; one
    without the other sends neither.
    """
    token = net.load_token(TOKEN_ENV, keychain_service=KEYCHAIN_SERVICE)
    email = os.environ.get(EMAIL_ENV)
    if not token or not email:
        return None
    return {config.MANAPOOL_TOKEN_HEADER: token, config.MANAPOOL_EMAIL_HEADER: email}


def _feed_rows(doc):
    """The feed's rows, whatever envelope the (unverified) endpoint wraps them in."""
    if isinstance(doc, list):
        return doc
    if isinstance(doc, dict):
        for key in ("data", "prices", "singles", "results"):
            if isinstance(doc.get(key), list):
                return doc[key]
    return []


def manapool_feed(session=None, meta=None):
    """The singles price feed as `{scryfall_id: row}`, or None.

    None means "no Mana Pool source": the feed path answered 400/404. The caller
    falls through to Scryfall and the printed line says why. Any other HTTP
    failure, and `net.Offline`, propagate: a 503 after four retries is not a
    wrong path. `meta`, when a dict, receives the feed's own `as_of`.
    """
    headers = manapool_headers() or {}
    url = config.MANAPOOL_API_BASE + config.MANAPOOL_PRICES_PATH
    try:
        doc = net.get_json(url, headers=headers, service="manapool",
                           ttl_s=config.MANAPOOL_FEED_TTL_S, session=session)
    except requests.HTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (400, 404):
            print(f"  Mana Pool answered {status} on {url} — check "
                  f"config.py (MANAPOOL_PRICES_PATH) against the API docs; using "
                  f"Scryfall prices instead.")
            return None
        raise
    if isinstance(meta, dict) and isinstance(doc, dict):
        meta["as_of"] = (doc.get("meta") or {}).get("as_of")
    feed = {}
    for row in _feed_rows(doc):
        sid = (row or {}).get("scryfall_id")
        if sid:
            feed[str(sid)] = row
    return feed


def _identifier(card):
    """The Scryfall identifier for one cards.json entry: id, then printing, then name."""
    if card.get("scryfall_id"):
        return {"id": card["scryfall_id"]}
    if card.get("set") and card.get("collector_number"):
        return {"set": card["set"], "collector_number": str(card["collector_number"])}
    return {"name": card["name"]}


def scryfall_prices(cards, session=None):
    """`/cards/collection` for every card, read for its prices.

    Returns one dict keyed THREE ways for the same values — by Scryfall id, by
    `(set, collector_number)` and by lowercased name — so a card can be found
    from whichever of the three its cards.json entry carries. Each value is
    `{usd, usd_foil, id, set, collector_number, name, uri}`; the dollar figures
    are Scryfall's strings or None. Cached a day under `data/cache/scryfall/`.
    """
    identifiers = [_identifier(c) for c in cards]
    out = {}
    for start in range(0, len(identifiers), config.SCRYFALL_BATCH_SIZE):
        batch = identifiers[start:start + config.SCRYFALL_BATCH_SIZE]
        if start > 0:
            time.sleep(config.SCRYFALL_REQUEST_DELAY_S)
        doc = net.post_json(config.SCRYFALL_COLLECTION_URL, {"identifiers": batch},
                            service="scryfall", ttl_s=config.SCRYFALL_PRICES_TTL_S,
                            session=session)
        for sc in doc.get("data") or []:
            prices = sc.get("prices") or {}
            row = {"usd": prices.get("usd"), "usd_foil": prices.get("usd_foil"),
                   "eur": prices.get("eur"),
                   "id": sc.get("id"), "set": sc.get("set"),
                   "collector_number": sc.get("collector_number"),
                   "name": sc.get("name"), "uri": sc.get("scryfall_uri")}
            if row["id"]:
                out[row["id"]] = row
            if row["set"] and row["collector_number"]:
                out[(row["set"], str(row["collector_number"]))] = row
            if row["name"]:
                out[row["name"].lower()] = row
    return out


# ── the artifact ─────────────────────────────────────────────────────────

def _cents(value):
    """Dollars-as-string (Scryfall) or cents-as-number (Mana Pool) -> int cents or None."""
    if value is None or value == "":
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _dollars_to_cents(value):
    if value is None or value == "":
        return None
    try:
        return int(round(float(value) * 100))
    except (TypeError, ValueError):
        return None


def _safe_url(url):
    """A URL on an allowed host, or None — never a token-bearing query string."""
    if not url or not isinstance(url, str):
        return None
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS or parts.query:
        return None
    return url


def _printing(set_code, number):
    if set_code and number:
        return f"({str(set_code).upper()}) {number}"
    return None


def _scryfall_row(card, sc):
    sid = card.get("scryfall_id") or (sc or {}).get("id")
    if not sc or (sc.get("usd") is None and sc.get("usd_foil") is None):
        return None, sid
    return {
        "scryfall_id": sid,
        "printing": _printing(sc.get("set") or card.get("set"),
                              sc.get("collector_number") or card.get("collector_number")),
        "nm_cents": _dollars_to_cents(sc.get("usd")),
        "lp_cents": None,
        "foil_cents": _dollars_to_cents(sc.get("usd_foil")),
        "url": _safe_url(sc.get("uri")),
        "quantity": int(card.get("quantity") or 1),
        "note": None if sc.get("usd") is not None else "foil listing only",
    }, sid


#: The marketplaces Scryfall reports for a printing, and the key each lands under.
#: EUR stays EUR: converting it would be a number nobody quoted.
MARKETS = (("tcgplayer_usd", "usd"), ("cardmarket_eur", "eur"))


def markets(sc):
    """`{tcgplayer_usd, cardmarket_eur}` in cents (or None) for one Scryfall row.

    Informational, beside the chosen source: never summed into the totals, which stay
    one source's figures so a total is never a mix of two marketplaces.
    """
    return {key: _dollars_to_cents(sc.get(field)) for key, field in MARKETS}


def _row_nm(row):
    """A feed row's NM cents, falling back to its plain `price_cents`."""
    nm = _cents(row.get("price_cents_nm"))
    return _cents(row.get("price_cents")) if nm is None else nm


def _manapool_row(card, sid, feed, by_name, pinned=False):
    row = feed.get(sid) if sid else None
    note = None
    if row is None and pinned:
        # THE PILOT CHOSE THIS ART, so another printing's price is not its price:
        # overwriting the row is how an order quietly came to mean different cards.
        # Absent from the totals (absent, never zero); the cheapest other listing
        # rides along, labelled, so the pilot can decide.
        cheapest = by_name.get(card["name"].lower())
        return {
            "scryfall_id": sid,
            "printing": _printing(card.get("set"), card.get("collector_number")),
            "nm_cents": None, "lp_cents": None, "foil_cents": None, "url": None,
            "quantity": int(card.get("quantity") or 1),
            "note": "pinned printing not listed on Mana Pool",
            "pinned_unavailable": True,
            "cheapest_other": None if cheapest is None else {
                "printing": _printing(cheapest.get("set_code"), cheapest.get("number")),
                "nm_cents": _row_nm(cheapest)},
        }
    if row is None:
        # The deck's exact printing is not listed; the cheapest listing of the
        # NAME is still a price, said as such.
        row = by_name.get(card["name"].lower())
        if row is None:
            return None
        note = "cheapest listed printing, not the deck's"
    nm = _row_nm(row)
    if "available_quantity" in row and (row.get("available_quantity") or 0) == 0:
        note = (note + "; " if note else "") + "out of stock"
    return {
        "scryfall_id": row.get("scryfall_id") or sid,
        "printing": _printing(row.get("set_code") or card.get("set"),
                              row.get("number") or card.get("collector_number")),
        "nm_cents": nm,
        "lp_cents": _cents(row.get("price_cents_lp_plus")),
        "foil_cents": _cents(row.get("price_cents_nm_foil")),
        "url": _safe_url(row.get("url")),
        "quantity": int(card.get("quantity") or 1),
        "note": note,
    }


def unit_cents(row):
    """One copy of this row as the pilot means to buy it: a foil pin at the foil
    price, everything else at NM. Foil-only printings have no NM price at all, so
    Goblin Storm's foil Zada used to count for nothing. None means unpriced."""
    if row.get("foil") and row.get("foil_cents") is not None:
        return row["foil_cents"]
    return row.get("nm_cents")


def _totals(cards):
    """The document's two totals over its priced rows — `build` and `prune` both
    say them through here, so a pruned file re-adds exactly as a fresh one."""
    every, singles = 0, 0
    for r in cards.values():
        parts = r.get("printings") or [r]
        priced = [p for p in parts if unit_cents(p) is not None]
        # Every copy: what buying the list as sleeved would cost.
        every += sum(unit_cents(p) * p["quantity"] for p in priced)
        # ONE copy of each priced card — the "singles" figure, where eleven
        # Islands count once.
        if priced:
            singles += unit_cents(priced[0])
    return {"total_cents": every, "total_nm_cents": singles}


def build(slug, branch=None, source="auto", session=None):
    """The artifact for a deck or a branch — see the module docstring for the shape.

    `source`: `auto` tries Mana Pool's public feed and falls through to
    Scryfall on a 400/404; `manapool` insists (and raises on one); `scryfall`
    never touches the feed. The Scryfall collection is fetched whenever any card lacks a
    `scryfall_id` (every cards.json written before 2026-10-09) or when it is the
    price source — one cached POST either way.
    """
    if source not in SOURCES + ("auto",):
        raise ValueError(f"source must be one of auto, manapool, scryfall — not {source!r}")
    doc = load_deck_cards(slug, branch)
    cards = doc.get("cards") or []

    feed, feed_meta = None, {}
    if source in ("auto", "manapool"):
        feed = manapool_feed(session=session, meta=feed_meta)
        if feed is None and source == "manapool":
            raise SystemExit(
                "no Mana Pool source: the price feed answered 400/404 (see the line "
                "above); run with --source scryfall.")
    used = "manapool" if feed is not None else "scryfall"

    # ALWAYS READ NOW (2026-12-09, roadmap Story 11.2): Scryfall's collection carries
    # TCGplayer (`usd`) and Cardmarket (`eur`) beside whatever the source is, so every
    # row can show the marketplaces side by side. One cached POST per 75 cards.
    sc_map = scryfall_prices(cards, session=session)

    by_name = {}
    if feed is not None:
        for row in feed.values():
            name = str(row.get("name") or "").lower()
            nm = _row_nm(row)
            if not name or nm is None:
                continue
            if name not in by_name or nm < _row_nm(by_name[name]):
                by_name[name] = row

    # A line that names a printing is the pilot's choice; the rest is what Scryfall
    # happened to show, and any listing of the name will do.
    from manamap.pilot.fetch_deck import parse_decklist
    list_path = deck_dir(slug, branch) / "decklist.txt"
    pinned = ({e["name"].lower().split(" // ")[0]
               for e in parse_decklist(list_path.read_text(encoding="utf-8")) if e.get("set")}
              if list_path.exists() else set())

    out_cards, missing = {}, []
    for card in cards:
        sc = (sc_map.get(card.get("scryfall_id"))
              or sc_map.get((card.get("set"), str(card.get("collector_number"))))
              or sc_map.get(card["name"].lower()))
        if used == "manapool":
            sid = card.get("scryfall_id") or (sc or {}).get("id")
            is_pin = card["name"].lower().split(" // ")[0] in pinned
            row = _manapool_row(card, sid, feed, by_name, pinned=is_pin)
            if row is not None and card.get("printings"):
                # Split art: each printing has its own price, under the one card.
                row["printings"] = []
                for art in card["printings"]:
                    sub = _manapool_row(dict(card, **art), art.get("scryfall_id"), feed, by_name,
                                        pinned=is_pin)
                    if sub is not None:
                        if art.get("foil"):
                            sub["foil"] = True
                        row["printings"].append(sub)
        else:
            row, _sid = _scryfall_row(card, sc)
        if row is None:
            missing.append(card["name"])
        else:
            if card.get("foil"):
                row["foil"] = True
            if sc:
                row["markets"] = markets(sc)
            out_cards[card["name"]] = row

    extra = {"feed_as_of": feed_meta["as_of"]} if used == "manapool" and feed_meta.get("as_of") else {}
    return {
        "slug": slug,
        "branch": branch,
        "as_of": date.today().isoformat(),
        "source": used,
        "currency": "USD",
        "decklist_sha256": doc.get("decklist_sha256"),
        "cards": out_cards,
        **_totals(out_cards),
        "missing": sorted(missing),
        # When the SOURCE's figures were taken, beside the day we read them.
        **extra,
    }


def _write(path, doc):
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prune(slug, branch=None):
    """Bring an EXISTING `prices.json` back in line with the list beside it, offline.

    An edit moves `cards.json` and leaves the dated file naming cards that left —
    which `validate-prices` rightly fails, and `info.json` then reads as a broken
    gate until somebody re-prices by hand (Elves V2, 2026-10-11). Pruning is not
    re-pricing: it keeps only the `cards` rows and `missing` names still in
    cards.json, refreshes each row's `quantity`, re-adds the totals through
    `_totals` exactly as `build` does, and keeps `as_of`, `source` and
    `decklist_sha256` — the date says when the figures were TAKEN, and nothing
    here takes one. A card that came in has no row; it is named in `unpriced`,
    never priced as zero (absent means absent). No network, so an offline save
    never breaks; absent file (or no cards.json) means nothing to do.

    Returns None when there is no file to prune, else
    `{path, dropped, unpriced, changed}`; writes only when a byte would move.
    """
    path = deck_dir(slug, branch) / ARTIFACT
    cards_path = deck_dir(slug, branch) / "cards.json"
    if not path.is_file() or not cards_path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    qty = {c["name"]: int(c.get("quantity") or 1)
           for c in load_deck_cards(slug, branch).get("cards") or []}
    old_cards = doc.get("cards") or {}
    old_missing = doc.get("missing") or []
    cards = {n: {**row, "quantity": qty[n]} for n, row in old_cards.items() if n in qty}
    missing = sorted(n for n in old_missing if n in qty)
    new = {**doc, "cards": cards, "missing": missing, **_totals(cards)}
    changed = new != doc
    if changed:
        _write(path, new)
    return {
        "path": str(path),
        "dropped": sorted({n for n in list(old_cards) + list(old_missing) if n not in qty}),
        "unpriced": sorted(n for n in qty if n not in cards and n not in missing),
        "changed": changed,
    }


def _dollars(cents):
    return "—" if cents is None else f"${cents / 100:,.2f}"


def print_report(doc):
    rows = sorted(((r.get("nm_cents") or 0) * r.get("quantity", 1), name, r)
                  for name, r in doc["cards"].items())
    print(f"{doc['slug']}{'@' + doc['branch'] if doc.get('branch') else ''} — prices "
          f"from {doc['source']} as of {doc['as_of']} ({doc['currency']})"
          + (f"; feed taken {doc['feed_as_of']}" if doc.get("feed_as_of") else ""))
    print(f"  {len(doc['cards'])} priced, {len(doc['missing'])} missing; total at NM "
          f"{_dollars(doc['total_cents'])} (every copy), {_dollars(doc['total_nm_cents'])} "
          f"(one of each)")
    print(f"  top 10 by NM price:{'':22}{doc['source']:>10}  {'TCGplayer':>10}  {'Cardmarket':>10}")
    for _line, name, r in sorted(rows, key=lambda t: -(t[2].get("nm_cents") or 0))[:10]:
        qty = f" x{r['quantity']}" if r.get("quantity", 1) > 1 else ""
        note = f"   ({r['note']})" if r.get("note") else ""
        mk = r.get("markets") or {}
        eur = mk.get("cardmarket_eur")
        print(f"    {name[:36]:38} {_dollars(r.get('nm_cents')):>10}  "
              f"{_dollars(mk.get('tcgplayer_usd')):>10}  "
              f"{'—' if eur is None else f'€{eur / 100:,.2f}':>10}{qty:4}  "
              f"{r.get('printing') or '':12}{note}")
    if doc["missing"]:
        print(f"  no listing ({len(doc['missing'])}): " + ", ".join(doc["missing"][:12])
              + (" …" if len(doc["missing"]) > 12 else ""))


def main(args):
    branch = getattr(args, "branch", None)
    source = getattr(args, "source", None) or "auto"
    try:
        doc = build(args.slug, branch, source=source)
    except net.Offline as exc:
        print(f"  prices: the network could not be had — {exc}")
        sys.exit(1)
    if getattr(args, "as_json", False):
        print(json.dumps(doc, indent=2, sort_keys=True))
    else:
        print_report(doc)
    if getattr(args, "write", False):
        path = deck_dir(args.slug, branch) / ARTIFACT
        _write(path, doc)
        print(f"  wrote {path}")
