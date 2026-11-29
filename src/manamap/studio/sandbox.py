"""Where a private set lives, and the one loader of its files."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from manamap.config import _REPO_ROOT

PRIVATE_ROOT = Path(os.environ.get("MANAMAP_PRIVATE_DIR", _REPO_ROOT / "private"))
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def set_dir(slug: str) -> Path:
    if not SLUG.match(slug or ""):
        raise ValueError(f"not a set slug: {slug!r}")
    return PRIVATE_ROOT / slug


def path(slug: str, name: str) -> Path:
    return set_dir(slug) / name


def load_set(slug: str) -> dict:
    """The normalised set (`set.json`, written by `studio ingest`)."""
    p = path(slug, "set.json")
    if not p.exists():
        raise FileNotFoundError(f"{p} — run `manamap studio ingest {slug} --from <csv>`")
    return json.loads(p.read_text())


def write_json(slug: str, name: str, payload) -> Path:
    p = path(slug, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return p
