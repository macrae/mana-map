"""The public viewer's embedding (`manamap viewer-embedding`, step 14c)."""
import numpy as np
import pytest

from manamap import config, spaces
from manamap.export import viewer_embedding, viz_index


def _matrix(n=400, dims=128, seed=3):
    """Clustered rows, so "nearest" means something: 20 centres with noise round each."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(20, dims))
    return (centres[rng.integers(0, 20, n)] + 0.35 * rng.normal(size=(n, dims))).astype(np.float32)


def test_rows_are_unit_vectors_as_bytes_and_a_zero_row_stays_zero():
    matrix = _matrix()
    matrix[7] = 0
    rows = viewer_embedding.quantise(matrix * 50)          # the scale of the input must not matter
    assert rows.dtype == np.int8 and rows.shape == matrix.shape
    assert np.array_equal(rows, viewer_embedding.quantise(matrix))
    lengths = np.linalg.norm(rows.astype(np.float32), axis=1) / viewer_embedding.SCALE
    assert lengths[7] == 0 and np.all(np.abs(np.delete(lengths, 7) - 1) < 0.03)


def test_the_file_round_trips_and_carries_its_stamp():
    matrix, digest = _matrix(), bytes(range(32))
    blob = viewer_embedding.pack(matrix, digest)
    assert len(blob) == viewer_embedding.HEADER_BYTES + matrix.size
    assert blob == viewer_embedding.pack(matrix, digest), "two builds of one matrix differ"
    got = viewer_embedding.unpack(blob)
    assert (got["n"], got["dims"], got["digest"], got["scale"]) == (400, 128, digest, 127.0)
    assert np.array_equal(got["rows"], viewer_embedding.quantise(matrix))
    with pytest.raises(ValueError):
        viewer_embedding.pack(matrix, b"short")
    with pytest.raises(ValueError):
        viewer_embedding.unpack(b"XXXX" + blob[4:])


def test_the_bytes_keep_the_neighbours():
    matrix = _matrix()
    rows = viewer_embedding.quantise(matrix)
    assert viewer_embedding.recall(matrix, rows) >= 0.9
    # The measure can fail: rows cut to their first two dims lose most neighbours.
    crushed = np.zeros_like(rows)
    crushed[:, :2] = rows[:, :2]
    assert viewer_embedding.recall(matrix, crushed) < 0.5


@pytest.mark.regression
def test_the_tracked_file_is_cut_from_the_matrix_the_neighbours_came_from():
    """Bonds measured in one space beside neighbour lists from another would contradict each
    other, so the two files carry one stamp, and the viewer refuses a pair that differs."""
    if not config.VIEWER_EMBEDDING_PATH.exists():
        pytest.skip("viewer_embedding.bin not generated (run `manamap viewer-embedding`)")
    blob = config.VIEWER_EMBEDDING_PATH.read_bytes()
    got = viewer_embedding.unpack(blob)
    neighbours = config.NEIGHBOURS_BIN_PATH.read_bytes()
    assert got["digest"] == neighbours[20:52], (
        "viewer_embedding.bin and neighbours.bin were built from different matrices — "
        "run `manamap viz-index` then `manamap viewer-embedding`")
    assert got["n"] == int.from_bytes(neighbours[8:12], "little") and got["dims"] == 128
    npy = spaces.get(spaces.DEFAULT).npy
    if not npy.exists():
        return                                   # the matrix is not tracked; the stamp is the gate without it
    matrix = np.load(npy)
    assert got["digest"] == viz_index.embeddings_digest(npy), "the file is stale — run `manamap viewer-embedding`"
    assert blob == viewer_embedding.pack(matrix, got["digest"])
    assert viewer_embedding.recall(matrix, got["rows"]) >= 0.9
