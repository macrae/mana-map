"""Each card in a private set, placed in CardBERT space beside its nearest REAL cards.

The custom card is encoded exactly as the corpus was:
- Typed fields go through `card_fields.encode`, using the schema rebuilt from the
  vocabularies SAVED IN THE CHECKPOINT. The corpus is never re-read for slot
  order, so a moved corpus cannot silently remap a slot.
- Ability lines go through the span cache. A line the cache has never seen is
  encoded with the same MiniLM and the same mean pooling `span_encoder.build`
  used.
- `edhrec_rank` is MASKED: a homemade card has no rank, and the model was
  trained to read a masked field as "unknown". Absent would mean "not ranked",
  a different claim.

Every vector is L2-normalised, so cosine is a dot product against
`embeddings_cardbert.npy`, whose rows are `cards.csv` rows (the index alignment
invariant).

Writes private/<set>/neighbors.json. Nothing here writes outside the set.
"""
from __future__ import annotations

import gzip
import json
import re

import numpy as np

from manamap.studio import sandbox

K_DEFAULT = 8
SCRYFALL_SEARCH = "https://scryfall.com/search?q=!%22{}%22"
COLOUR_ORDER = "BGRUW"            # cards.csv writes colours sorted: "B, R, W"


def _colour_cell(value: str) -> str:
    v = (value or "").upper()
    if not re.fullmatch(r"[WUBRG]+", v):
        return ""
    return ", ".join(c for c in COLOUR_ORDER if c in v)


def produced_mana(text: str) -> list[str]:
    """What the card's 'Add …' abilities make, the way Scryfall's produced_mana reads."""
    out = set()
    for clause in re.findall(r"[Aa]dd ([^.]*)", text or ""):
        out.update(s for s in re.findall(r"\{([WUBRGC])\}", clause))
        if re.search(r"any (one )?colou?r|of that colou?r|any combination of colou?rs|any type", clause):
            out.update("WUBRG")
    return sorted(out)


def keywords(text: str, vocab: set[str]) -> list[str]:
    """Keyword abilities the text uses, as Scryfall lists them: a line of keywords
    ("Flying, trample, haste"), a keyword with its cost ("Equip {2}", "Crew 3",
    "Ward {1}"), or an ability word ("Landfall — …")."""
    by_low = {k.lower(): k for k in vocab}
    found = set()
    for line in (text or "").split("\n"):
        line = re.sub(r"\([^)]*\)", "", line).strip().rstrip(".")
        if " — " in line and line.split(" — ")[0].lower() in by_low:
            found.add(by_low[line.split(" — ")[0].lower()])
        for part in (p.strip().lower() for p in line.split(",")):
            if part in by_low:
                found.add(by_low[part])
                continue
            m = re.match(r"([a-z][a-z' -]*?) (\{|\d)", part)
            if m and m.group(1) in by_low:
                found.add(by_low[m.group(1)])
    return sorted(found)


def record(card: dict, kw_vocab: set[str]) -> dict:
    """A set card -> the corpus record shape the encoders read."""
    from manamap.ingest.extract import derive_supertype
    from manamap.studio.ingest import rules_identity

    power, _, tough = (card.get("pt") or "").partition("/")
    rarity = (card.get("rarity") or "").lower()
    return {
        "name": card["name"], "layout": "normal", "type_line": card["type_line"],
        "supertype": derive_supertype(card["type_line"]),
        "mana_cost": card["mana_cost"],
        "cmc": float(card["mv"]) if str(card.get("mv") or "").strip().isdigit() else 0.0,
        "colors": _colour_cell(card.get("colors")),
        # By the rules, from the symbols: the CSV column is the designer's note and
        # gave five-colour lands like Command Tower an identity they do not have.
        "color_identity": _colour_cell(rules_identity(card["mana_cost"], card["oracle"], card.get("subtype", ""))),
        "oracle_text": card["oracle"],
        "keywords": ", ".join(keywords(card["oracle"], kw_vocab)),
        "power": power.strip() or None, "toughness": tough.strip() or None,
        "loyalty": None, "rarity": rarity if rarity in ("common", "uncommon", "rare", "mythic") else "rare",
        "produced_mana": produced_mana(card["oracle"]),
        "edhrec_rank": None,
    }


class _GrowingCache:
    """The span cache, plus MiniLM vectors for lines it has never seen."""

    def __init__(self, cache):
        self.cache = cache
        self.lookup = cache.vector          # the ORIGINAL bound method, before any patch
        self.extra = {}

    def fill(self, texts):
        from manamap.training import span_encoder as SE
        missing = sorted({t for t in texts if t not in self.cache.rows and t not in self.extra})
        if not missing:
            return 0
        import torch
        from transformers import AutoModel, AutoTokenizer

        from manamap.config import TEXT_MODEL_NAME
        name = f"sentence-transformers/{TEXT_MODEL_NAME}"
        assert SE.load()[0].meta.get("encoder") == name
        tok = AutoTokenizer.from_pretrained(name)
        enc = AutoModel.from_pretrained(name).eval()
        for i in range(0, len(missing), 64):
            batch = tok(missing[i:i + 64], truncation=True, max_length=128, padding=True,
                        return_tensors="pt")
            with torch.no_grad():
                hidden = enc(**batch).last_hidden_state
            w = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = ((hidden * w).sum(1) / w.sum(1).clamp(min=1e-9)).numpy()
            for t, v in zip(missing[i:i + 64], pooled):
                self.extra[t] = v.astype(np.float32)
        return len(missing)

    def vector(self, text):
        return self.extra[text] if text in self.extra else self.lookup(text)


def art_index(names: set[str]) -> dict:
    """{name: {art, image, scryfall}} from the Scryfall bulk's default printing."""
    from manamap.config import RAW_JSON_PATH
    out = {}
    with gzip.open(RAW_JSON_PATH, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip().rstrip(",")
            if not line or line in "[]":
                continue
            card = json.loads(line)
            if card.get("name") not in names:
                continue
            uris = card.get("image_uris") or ((card.get("card_faces") or [{}])[0].get("image_uris") or {})
            out[card["name"]] = {"art": uris.get("art_crop"), "image": uris.get("normal"),
                                 "scryfall": card.get("scryfall_uri"),
                                 "artist": card.get("artist"), "set": card.get("set_name")}
    return out


def embed_set(cards: list[dict]):
    """(vectors[n, d], notes) for the set's cards, in CardBERT space."""
    import pandas as pd
    import torch

    from manamap.config import OUTPUT_CSV_PATH
    from manamap.training import card_fields as CF
    from manamap.training import span_encoder as SE
    from manamap.training import train_cardbert as TC
    from manamap.training.model_cardbert import CardBERT

    ck = torch.load(TC.MODEL_PATH, map_location="cpu")
    vocabs = ck.get("vocabs")
    if vocabs is None:
        raise SystemExit("the CardBERT checkpoint carries no vocabularies; retrain")
    schema = CF.build_schema(vocabs)
    if [f.name for f in schema] != list(ck.get("fields") or []):
        raise SystemExit("the CardBERT schema moved since the checkpoint; retrain")
    cache, why = SE.load()
    if cache is None:
        raise SystemExit(f"span cache unusable ({why})")
    kw_vocab = {k.strip() for v in pd.read_csv(OUTPUT_CSV_PATH, usecols=["keywords"])["keywords"].dropna()
                for k in str(v).split(",") if k.strip()}
    recs = [record(c, kw_vocab) for c in cards]

    grow = _GrowingCache(cache)
    lines = [t for r in recs for v in SE.card_spans(r, r["oracle_text"]).values() for t in v]
    fresh = grow.fill(lines)
    cache.vector = grow.vector                       # the cache now knows our lines

    masked = ("edhrec_rank",) if "edhrec_rank" in {f.name for f in schema} else ()
    tab, spans = [], []
    tab_off = span_off = None
    for r in recs:
        t, tab_off = CF.encode(r, schema, masked=masked)
        s, span_off = cache.encode(r, r["oracle_text"])
        tab.append(t)
        spans.append(s)
    model = CardBERT(schema, SE.SPAN_SLOTS, span_dim=cache.dim, d_model=ck["d_model"],
                     layers=ck["layers"], heads=max(4, ck["d_model"] // 32))
    model.load_state_dict(ck["state"])
    model.eval()
    with torch.no_grad():
        out = model.embed(torch.from_numpy(np.stack(tab)), torch.from_numpy(np.stack(spans)),
                          tab_off, span_off).numpy()
    return out, {"fresh_spans": fresh, "masked": list(masked), "epoch": ck.get("epoch"),
                 "records": recs}


def neighbors(slug: str, k: int = K_DEFAULT) -> dict:
    import pandas as pd

    from manamap.config import OUTPUT_CSV_PATH
    from manamap.spaces import SPACES

    cards = sandbox.load_set(slug)["cards"]
    vecs, notes = embed_set(cards)
    corpus = np.load(SPACES["cardbert"].npy)
    names = pd.read_csv(OUTPUT_CSV_PATH, usecols=["name"])["name"].tolist()
    if len(names) != corpus.shape[0]:
        raise SystemExit(f"index alignment broken: {len(names)} names vs {corpus.shape[0]} rows")
    sims = vecs @ corpus.T
    rows = []
    for card, rec, sim in zip(cards, notes["records"], sims):
        order = np.argsort(-sim)[:k]
        rows.append({"num": card["num"], "name": card["name"], "plays_as": card["plays_as"],
                     "keywords": rec["keywords"], "produced_mana": rec["produced_mana"],
                     "nearest": [{"name": names[i], "cosine": round(float(sim[i]), 4)} for i in order]})
    art = art_index({n["name"] for r in rows for n in r["nearest"]})
    for r in rows:
        for n in r["nearest"]:
            n.update(art.get(n["name"]) or {"scryfall": SCRYFALL_SEARCH.format(n["name"])})
        if r["plays_as"]:
            hit = [i for i, n in enumerate(r["nearest"]) if n["name"] == r["plays_as"]]
            r["plays_as_rank"] = hit[0] + 1 if hit else None
    payload = {"slug": slug, "space": "cardbert", "k": k,
               "checkpoint_epoch": notes["epoch"], "masked_fields": notes["masked"],
               "fresh_spans": notes["fresh_spans"], "cards": rows}
    sandbox.write_json(slug, "neighbors.json", payload)
    write_lists(slug, payload)
    return payload


def write_lists(slug: str, payload: dict) -> None:
    """The same join as a flat CSV (one row per pair) and a readable Markdown list."""
    import csv
    with open(sandbox.path(slug, "neighbors.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["num", "card", "plays_as", "rank", "real_card", "cosine", "artist",
                    "set", "art_crop", "image", "scryfall"])
        for r in payload["cards"]:
            for i, nb in enumerate(r["nearest"], 1):
                w.writerow([r["num"], r["name"], r["plays_as"], i, nb["name"], nb["cosine"],
                            nb.get("artist") or "", nb.get("set") or "", nb.get("art") or "",
                            nb.get("image") or "", nb.get("scryfall") or ""])
    lines = [f"# Nearest real cards in CardBERT space — {slug}", "",
             f"Cosine similarity, top {payload['k']} per card. Checkpoint epoch "
             f"{payload['checkpoint_epoch']}; EDHREC rank masked (a custom card has none).", ""]
    for r in payload["cards"]:
        head = f"## #{r['num']} {r['name']}" + (f" (plays as {r['plays_as']})" if r["plays_as"] else "")
        lines += [head, ""]
        for i, nb in enumerate(r["nearest"], 1):
            art = f" — [art]({nb['art']})" if nb.get("art") else ""
            by = f", {nb['artist']}" if nb.get("artist") else ""
            lines.append(f"{i}. [{nb['name']}]({nb.get('scryfall')}) {nb['cosine']:.3f}{by}{art}")
        lines.append("")
    sandbox.path(slug, "neighbors.md").write_text("\n".join(lines), encoding="utf-8")


def main(args) -> int:
    payload = neighbors(args.slug, args.k)
    rows = payload["cards"]
    reskins = [r for r in rows if r["plays_as"]]
    found = [r for r in reskins if r.get("plays_as_rank")]
    print(f"{args.slug}: {len(rows)} cards placed in CardBERT space "
          f"(checkpoint epoch {payload['checkpoint_epoch']}; {payload['fresh_spans']} ability "
          f"lines MiniLM-encoded fresh; masked: {', '.join(payload['masked_fields']) or 'none'})")
    print(f"  sanity: {len(found)}/{len(reskins)} reskins find their real card in their top {payload['k']}")
    for r in rows:
        top = ", ".join(f"{n['name']} ({n['cosine']:.2f})" for n in r["nearest"][:args.show])
        print(f"  #{r['num']:>3} {r['name']}: {top}")
    print(f"  -> {sandbox.path(args.slug, 'neighbors.json')}")
    return 0
