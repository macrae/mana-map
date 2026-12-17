"""Frozen host lists for goldfish model tests (`tests/fixtures/hosts/`).

    doc, targets = host("dragons")
    goldfish.run("dragons", doc=doc, _targets_doc=targets, iterations=1500, seed=7, quiet=True, _band=False)

A fresh copy each call, so a test may edit the cards it gets.
"""
from __future__ import annotations

import json
from pathlib import Path

HOSTS = Path(__file__).resolve().parent.parent / "fixtures" / "hosts"


def host(name: str):
    """`(cards doc, goldfish targets doc)` for the frozen list `name`."""
    base = HOSTS / name
    return (json.loads((base / "cards.json").read_text(encoding="utf-8")),
            json.loads((base / "goldfish_targets.json").read_text(encoding="utf-8")))


def run(name: str, doc, targets=None, **kw):
    """The goldfish on `doc`, declared as the host was. Quiet, no progress band."""
    from manamap.pilot import goldfish
    if targets is None:
        targets = host(name)[1]
    kw.setdefault("seed", 7)
    return goldfish.run(name, doc=doc, _targets_doc=targets, quiet=True, _band=False, **kw)


def swap(doc, out: str, in_: str):
    """`doc` with `in_` (shaped from the Scryfall dump, as `fetch-deck` shapes it) in `out`'s
    slot, so every other game keeps its seed. Skips when the dump is absent (CI's push job)."""
    import pytest
    from manamap import config
    from manamap.pilot import try_swap
    from manamap.ingest.common import dump_exists
    if not dump_exists(config.RAW_JSON_PATH):
        pytest.skip(f"putting {in_} in a host needs the Scryfall dump")
    rec = try_swap.corpus_card(in_)
    assert rec is not None, in_
    cards = doc["cards"]
    i = next(i for i, c in enumerate(cards) if c["name"] == out)
    cards[i] = dict(rec, quantity=1)
    return doc

