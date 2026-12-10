"""Step 14c: The public viewer's embedding -> the function space as bytes, for bonds inside any set.

`viewer_embedding.bin`: every card's function embedding as 128 signed bytes, in corpus order
(4.5 MB against the matrix's 17.9 MB).

WHY IT EXISTS. `neighbours.bin` holds each card's twelve nearest in the whole corpus, which
is enough to draw a card's starburst. To DRILL INTO an arbitrary set of cards (a search, a
filter, a release) the viewer has to say which cards are alike *inside that set*, and the
twelve nearest of a card are almost never in it. So the page carries the vectors and
measures the set itself.

WHAT IS LOST. Each row is L2-normalised, scaled by 127 and rounded. Measured on this corpus
that keeps 94% of each card's top twelve (64 dims kept 84%, 32 dims 65%, so the dims stay).
A cosine between two rows is `dot / (|a| |b|)`: the rows are near, not exactly, unit length
after rounding, so the page divides by the norms it computes.

ONE SPACE. The file is cut from the same matrix `neighbours.bin` was built from, and carries
the same sha256 in its header (`viz_index.embeddings_digest`). The viewer refuses a pair whose
stamps differ: bonds measured in one space beside neighbour lists from another would
contradict each other card by card.
"""
import struct

import numpy as np

from manamap import spaces
from manamap.config import VIEWER_EMBEDDING_PATH
from manamap.export.viz_index import embeddings_digest

MAGIC = b"MMVE"
VERSION = 1
HEADER_BYTES = 64
SCALE = 127


def quantise(matrix):
    """Rows to unit length, then to int8. A zero row stays zero."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
    return np.rint(unit * SCALE).astype(np.int8)


def pack(matrix, digest):
    """Header (magic, version, n, dims, the source matrix's sha256, the scale), then the rows."""
    rows = quantise(matrix)
    n, dims = rows.shape
    if len(digest) != 32:
        raise ValueError("the digest is a raw sha256: 32 bytes")
    header = struct.pack("<4sIIHH32sf", MAGIC, VERSION, n, dims, 0, digest, float(SCALE))
    return header.ljust(HEADER_BYTES, b"\0") + rows.tobytes()


def unpack(blob):
    """The header's fields and the int8 rows: what the viewer's decoder does."""
    magic, version, n, dims, _, digest, scale = struct.unpack_from("<4sIIHH32sf", blob)
    if magic != MAGIC or version != VERSION:
        raise ValueError("not a viewer embedding of this version")
    rows = np.frombuffer(blob, dtype=np.int8, count=n * dims, offset=HEADER_BYTES).reshape(n, dims)
    return {"n": n, "dims": dims, "digest": digest, "scale": scale, "rows": rows}


def recall(matrix, rows, k=12, sample=300, seed=0):
    """Share of each sampled card's true top-k that the quantised rows also rank top-k."""
    matrix = np.asarray(matrix, dtype=np.float32)
    unit = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    q = rows.astype(np.float32)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    pick = np.random.default_rng(seed).choice(len(unit), min(sample, len(unit)), replace=False)
    k = min(k, len(unit) - 1)
    true = np.argsort(-(unit[pick] @ unit.T), axis=1, kind="stable")[:, 1:k + 1]
    got = np.argsort(-(q[pick] @ q.T), axis=1, kind="stable")[:, 1:k + 1]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(true, got)]))


def main():
    space = spaces.get(spaces.DEFAULT)
    if not space.npy.exists():
        raise SystemExit(f"{space.npy} not found — run `manamap train-ability` first")
    matrix = np.load(space.npy)
    blob = pack(matrix, embeddings_digest(space.npy))
    VIEWER_EMBEDDING_PATH.write_bytes(blob)
    kept = recall(matrix, unpack(blob)["rows"])
    print(f"  {matrix.shape[0]:,} cards × {matrix.shape[1]} dims as int8; "
          f"keeps {kept:.0%} of each card's top twelve")
    print(f"  Wrote {VIEWER_EMBEDDING_PATH.name} ({VIEWER_EMBEDDING_PATH.stat().st_size / 1e6:.1f} MB; "
          f"the matrix is {space.npy.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
