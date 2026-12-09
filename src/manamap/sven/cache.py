"""The fact cache behind the MCP tools (`sven.api`), and the idea it rests on.

A cached answer that is WRONG is worse than no cache at all — this bench's whole
claim is that every figure is one you can re-derive, and an answer served from
before a decklist changed quietly breaks that. So both caches here are keyed on
a SIGNATURE OF THE FILES THE ANSWER DEPENDED ON, never on the question alone and
never on a clock.

**Coarse on purpose.** A tool that reads one file inside `data/decks/heliod/`
declares the whole directory as its dependency. That over-invalidates: editing
`heliod/log.jsonl` drops a cached answer about heliod's mana base, which did not
need dropping. It is the right direction to be wrong in, and `tests/conftest.py`
already made this exact call for the regenerate-and-compare cache:

    Inputs are named EXPLICITLY, never auto-discovered. Naming a directory
    over-invalidates and cannot be wrong; auto-discovery could silently serve a
    stale pass.

Tracing real reads (an `open()` audit hook, say) would be finer and would be a
second thing to keep correct, with a silent-staleness failure mode. Directory
signatures are boring and cannot lie.

ONE CACHE NOW: `FactCache` — in-process, unbounded within a signature, evicted on
change. Holds tool results for the MCP tools. Dies with the daemon. (The on-disk
answer cache went with `mm ask`, retired 2026-12-09: there are no answers to keep.)

It is dropped wholesale when `CACHE_VERSION` moves. Bump it whenever the shape of
what is stored changes.
"""

import hashlib
import json
from pathlib import Path


#: Bump to invalidate every cached fact and answer everywhere. The precedent is
#: `config.AGENT_CACHE_VERSION`, which exists for the same reason.
CACHE_VERSION = 1

#: Files whose churn must never invalidate an answer. `.agent-cache.json` moves
#: when an unrelated routine is recorded; `.DS_Store` is noise. Mirrors
#: `conftest._DIGEST_SKIP_FILES`, which learned this the same way.
_SKIP_FILES = frozenset({".agent-cache.json", ".DS_Store"})
_SKIP_DIRS = frozenset({"__pycache__", ".agent-out", ".pytest_cache", "logs"})


def _stat_sig(path):
    """`(mtime_ns, size)` for one file, or None if it is not there.

    Absence is part of the key: a tool that answered "there is no diagnosis for
    this deck" must be invalidated when one appears.
    """
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def signature(paths):
    """A digest over the current state of `paths` — files or directories.

    `logs/` is skipped inside a directory walk on purpose. A running Forge batch
    rewrites its logs continuously, and a signature that moved every few seconds
    would make every answer about that deck uncacheable for hours — exactly when
    the pilot is asking about it most.
    """
    parts = []
    for path in sorted({Path(p) for p in paths}, key=str):
        if path.is_dir():
            for child in sorted(path.rglob("*"), key=str):
                if child.is_dir():
                    continue
                if child.name in _SKIP_FILES:
                    continue
                if _SKIP_DIRS & set(child.relative_to(path).parts):
                    continue
                parts.append((str(child), _stat_sig(child)))
        else:
            parts.append((str(path), _stat_sig(path)))
    blob = json.dumps([CACHE_VERSION, parts], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class FactCache:
    """Tool results, in this process, keyed on what the tool read.

    Not an `lru_cache`: the key has to include a file signature that changes
    underneath us, and a stale entry must be REPLACED rather than accumulated —
    the same discipline as `common.mtime_memo`, and the reason
    `agent_cache._SHA_MEMO` is a known leak (it never evicts, and it is absent
    from `common.clear_memo`).
    """

    def __init__(self):
        self._store = {}
        self.hits = 0
        self.misses = 0

    def get_or_call(self, key, deps, build):
        """`build()`'s result, recomputed only when `deps` change on disk."""
        sig = signature(deps)
        hit = self._store.get(key)
        if hit is not None and hit[0] == sig:
            self.hits += 1
            return hit[1]
        self.misses += 1
        value = build()
        self._store[key] = (sig, value)
        return value

    def clear(self):
        self._store.clear()

    def stats(self):
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "rate": round(self.hits / total, 3) if total else None,
                "entries": len(self._store)}
