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
