"""The discovery artifacts: `viz_index.json` and `neighbours.bin`.

These exist so the browser can land on a card and branch from it without fetching
the 12.9 MB projection or the 16.8 MB embedding matrix — 2.4 MB gzipped against
18.4 MB. That only holds if the tables say exactly what the embeddings say, so
most of this file is a round-trip: decode the binary, compare against a live
`top_k_similar` over `embeddings_ability.npy`.

The rest guards the two ways a precomputed artifact goes quietly wrong:

- **Staleness.** A table built from an older embedding still parses and still
  returns confident, wrong neighbours. The header carries a digest of the matrix
  it was derived from; `test_digest_matches_the_live_embeddings` is the alarm.
- **Re-sorting.** The stored similarities are quantised. Ordering lives in the
  array order and nothing may re-derive it — see the module docstring on
  `export/viz_index.py` for why (the space is a narrow cone; lossy values reorder
  the top-10 for most cards).
"""

import gzip
import json
import struct

import numpy as np
import pytest
from conftest import assert_corpus_count, requires_data

from manamap.analysis.common import top_k_similar
from manamap.config import (
    ABILITY_EMBEDDINGS_PATH,
    CARD_FLAGS_PATH,
    CARD_NAMES_PATH,
    LEGALITY_FORMATS,
    NEIGHBOURS_BIN_PATH,
    NEIGHBOURS_FORMAT_VERSION,
    NEIGHBOURS_HEADER_BYTES,
    NEIGHBOURS_K_OBSOLETE,
    NEIGHBOURS_K_SIMILAR,
    NEIGHBOURS_K_SYNERGY,
    NEIGHBOURS_MAGIC,
    NEIGHBOURS_NONE,
    NEIGHBOURS_NO_REASON,
    OUTPUT_CSV_PATH,
    SETS_PATH,
    VIZ_INDEX_PATH,
)
from manamap.export import viz_index as vi

requires_viz_index = pytest.mark.skipif(
    not NEIGHBOURS_BIN_PATH.exists(),
    reason="requires the discovery artifacts (run `manamap viz-index`)",
)

pytestmark = [requires_data, requires_viz_index]


def decode(blob):
    """Reference decoder — the shape the JS reader must mirror.

    Kept in the tests rather than in `export/viz_index.py` on purpose: the writer
    should not be able to satisfy the reader by construction. If this and the
    writer drift, that is exactly the bug worth failing on.
    """
    # unpack_from, not unpack: the fields occupy 60 bytes and the header is padded to
    # 64 so the uint16 blocks land aligned. `unpack` demands an exact-size buffer.
    magic, version, n, ks, ky, ko, _, digest, lo, hi, vocab_len = struct.unpack_from(
        "<4sIIHHHH32sffI", blob, 0
    )
    assert magic == NEIGHBOURS_MAGIC
    off = NEIGHBOURS_HEADER_BYTES

    def u16(k):
        nonlocal off
        a = np.frombuffer(blob, dtype="<u2", count=n * k, offset=off).reshape(n, k)
        off += n * k * 2
        return a

    sim_idx, syn_idx, obs_idx = u16(ks), u16(ky), u16(ko)
    sim_val = np.frombuffer(blob, dtype=np.uint8, count=n * ks, offset=off).reshape(n, ks)
    off += n * ks
    syn_reason = np.frombuffer(blob, dtype=np.uint8, count=n * ky, offset=off).reshape(n, ky)
    off += n * ky
    counts = np.frombuffer(blob, dtype=np.uint8, count=n * 3, offset=off).reshape(n, 3)
    off += n * 3
    vocab = json.loads(blob[off:off + vocab_len].decode("utf-8"))
    return {
        "version": version, "n": n, "digest": digest, "lo": lo, "hi": hi,
        "sim_idx": sim_idx, "sim_val": sim_val, "syn_idx": syn_idx,
        "syn_reason": syn_reason, "obs_idx": obs_idx, "counts": counts, "vocab": vocab,
    }


@pytest.fixture(scope="module")
def table():
    return decode(NEIGHBOURS_BIN_PATH.read_bytes())


@pytest.fixture(scope="module")
def index():
    with open(VIZ_INDEX_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# ── the binary decodes at all ───────────────────────────────────────────


@pytest.mark.regression
def test_header_is_wellformed(table):
    assert table["version"] == NEIGHBOURS_FORMAT_VERSION
    assert table["lo"] < table["hi"], "similarity range must be non-degenerate"


@pytest.mark.regression
def test_uint16_blocks_are_two_aligned(monkeypatch):
    """A misaligned `Uint16Array` view throws in JS at page load, far from the cause.

    Driven through the real packer, and the block offsets are FOUND IN THE BYTES
    rather than recomputed from the constants — a test that re-derives the layout
    would agree with any layout the writer chose.

    Every k is forced ODD here, which is the only setting that can tell the
    current layout (all uint16 blocks contiguous after the 64-byte header) apart
    from the tempting one (each uint8 block beside the uint16 block it
    annotates). At the production K_SIMILAR of 12 both layouts align, so this
    test would have been green through the whole bug.
    """
    from manamap.export import viz_index as vi

    n, ks, ky, ko = 3, 5, 3, 1
    monkeypatch.setattr(vi, "NEIGHBOURS_K_SIMILAR", ks)
    monkeypatch.setattr(vi, "NEIGHBOURS_K_SYNERGY", ky)
    monkeypatch.setattr(vi, "NEIGHBOURS_K_OBSOLETE", ko)

    # Each block gets its own byte pattern so its start can be located.
    blob = vi.pack(
        n, b"\xee" * 32,
        np.full((n, ks), 0x0101, dtype="<u2"), np.full((n, ks), 0x11, dtype=np.uint8),
        np.full((n, ky), 0x0202, dtype="<u2"), np.full((n, ky), 0x22, dtype=np.uint8),
        np.full((n, ko), 0x0303, dtype="<u2"), np.full((n, 3), 0x33, dtype=np.uint8),
        0.0, 1.0)

    assert NEIGHBOURS_HEADER_BYTES % 2 == 0, "the header itself must be 2-aligned"
    checked = 0
    for name, k, fill in (("similar", ks, 0x01), ("synergy", ky, 0x02),
                          ("obsolete", ko, 0x03)):
        block = bytes([fill]) * (n * k * 2)
        off = blob.find(block, NEIGHBOURS_HEADER_BYTES)
        assert off != -1, f"the {name} uint16 block is not in the file at all"
        assert off % 2 == 0, (
            f"the {name} uint16 block starts at byte {off}, which is odd — a "
            f"Uint16Array view on it throws in the browser at page load, and "
            f"the production K_SIMILAR of {NEIGHBOURS_K_SIMILAR} would hide it")
        checked += 1
    assert checked == 3

    # The reference reader must still agree about where all of it is.
    assert decode(blob)["sim_idx"].tolist() == [[0x0101] * ks] * n


@pytest.mark.regression
def test_row_ids_fit_the_sentinel(table):
    """34,322 < 65,535, which is what makes uint16 ids and 0xFFFF-as-empty safe."""
    assert table["n"] < NEIGHBOURS_NONE
    real = table["sim_idx"][table["sim_idx"] != NEIGHBOURS_NONE]
    assert real.max() < table["n"]


# ── it says what the embeddings say ─────────────────────────────────────


@pytest.mark.regression
@requires_data
def test_similar_neighbours_match_the_live_embeddings(table):
    """The round-trip. Anything else here is bookkeeping; this is the artifact."""
    embeddings = np.load(ABILITY_EMBEDDINGS_PATH)
    rng = np.random.default_rng(0)
    for row in rng.choice(table["n"], 120, replace=False):
        expected = [i for i, _ in top_k_similar(embeddings, int(row), NEIGHBOURS_K_SIMILAR)]
        stored = [int(i) for i in table["sim_idx"][row] if i != NEIGHBOURS_NONE]
        assert stored == expected, f"row {row} disagrees with the live embeddings"


@pytest.mark.regression
@requires_data
def test_stored_order_is_descending_by_true_similarity(table):
    """The pre-sorted guarantee, checked against real cosines rather than the
    quantised values — because the quantised values are exactly what a client must
    not sort by."""
    embeddings = np.load(ABILITY_EMBEDDINGS_PATH)
    rng = np.random.default_rng(1)
    # One float32 ULP of slack (~6e-8 at cosine ≈ 0.97): the exporter ranks via a
    # batched matmul and this test recomputes per-row dots, and the two summation
    # orders can round the last bit of a near-perfect tie differently. That is
    # not a mis-sort — the quantisation step clients see is ~4e-3, five orders
    # coarser. First tripped on the 2026-08-12 refresh (34,890 cards).
    EPS = 1e-6
    for row in rng.choice(table["n"], 60, replace=False):
        rows = [int(i) for i in table["sim_idx"][row] if i != NEIGHBOURS_NONE]
        sims = [float(embeddings[row] @ embeddings[r]) for r in rows]
        assert all(a >= b - EPS for a, b in zip(sims, sims[1:])), \
            f"row {row} is not pre-sorted (beyond fp tie tolerance)"


@pytest.mark.regression
@requires_data
def test_quantised_similarity_is_accurate_enough_for_edge_length(table):
    """uint8 over the header's range. Used for edge length only; the tolerance is
    what justifies halving the block instead of storing uint16."""
    embeddings = np.load(ABILITY_EMBEDDINGS_PATH)
    lo, hi = table["lo"], table["hi"]
    rng = np.random.default_rng(2)
    worst = 0.0
    for row in rng.choice(table["n"], 60, replace=False):
        for slot, other in enumerate(table["sim_idx"][row]):
            if other == NEIGHBOURS_NONE:
                continue
            decoded = table["sim_val"][row, slot] / 255.0 * (hi - lo) + lo
            worst = max(worst, abs(decoded - float(embeddings[row] @ embeddings[other])))
    assert worst < 0.01, f"quantisation error {worst:.5f} is too large for edge length"


@pytest.mark.regression
@requires_data
def test_digest_matches_the_live_embeddings(table):
    """Staleness alarm.

    A neighbour table built from a previous model parses cleanly and answers
    confidently — the failure mode the DATA_VERSION comment in mana-map.js already
    memorialises. Retraining without regenerating this file must fail loudly here.
    """
    assert table["digest"] == vi.embeddings_digest(ABILITY_EMBEDDINGS_PATH), (
        "neighbours.bin was built from a different embedding matrix — "
        "re-run `manamap viz-index`"
    )


# ── counts describe reality, so the UI can promise honestly ─────────────


@pytest.mark.regression
def test_counts_agree_with_the_slots(table):
    for name, key, k in (("similar", "sim_idx", NEIGHBOURS_K_SIMILAR),
                         ("synergy", "syn_idx", NEIGHBOURS_K_SYNERGY),
                         ("obsolete", "obs_idx", NEIGHBOURS_K_OBSOLETE)):
        col = {"similar": 0, "synergy": 1, "obsolete": 2}[name]
        filled = (table[key] != NEIGHBOURS_NONE).sum(axis=1)
        assert np.array_equal(filled, table["counts"][:, col]), f"{name} counts lie"


@pytest.mark.regression
def test_relation_coverage_matches_the_source_graphs(table):
    """The numbers the UI has to be honest about: everything has similar, three
    quarters have synergy, a fifth have an obsolescence entry, and a quarter have
    nothing but similar."""
    counts = table["counts"]
    n = table["n"]
    assert (counts[:, 0] > 0).all(), "every card must have similar neighbours"
    assert 0.70 < (counts[:, 1] > 0).sum() / n < 0.80
    assert 0.18 < (counts[:, 2] > 0).sum() / n < 0.28
    only_similar = ((counts[:, 1] == 0) & (counts[:, 2] == 0)).sum() / n
    assert 0.20 < only_similar < 0.28


@pytest.mark.regression
def test_synergy_is_a_capped_list_not_a_ranking(table):
    """Every card with any synergy has exactly 10 (min = median = max). The UI must
    not imply the first partner is the best one — the graph is rule-based."""
    have = table["counts"][:, 1]
    assert set(np.unique(have[have > 0]).tolist()) == {NEIGHBOURS_K_SYNERGY}


# ── viz_index ───────────────────────────────────────────────────────────


@pytest.mark.regression
def test_viz_index_is_row_aligned(index):
    """Fifth member of the index invariant. Positional, like everything else."""
    import pandas as pd

    names = pd.read_csv(OUTPUT_CSV_PATH, low_memory=False)["name"].tolist()
    assert len(index) == len(names)
    assert [r["n"] for r in index[:200]] == names[:200]
    assert [r["n"] for r in index[-200:]] == names[-200:]


@pytest.mark.regression
def test_viz_index_carries_what_the_landing_needs(index):
    """Enough to pick, filter and colour — and no oracle text, because the Scryfall
    card image already shows it and a local copy is weight nobody sees."""
    rec = index[0]
    assert set(rec) <= {"n", "s", "c", "r", "m", "e", "f", "g"}
    for key in ("n", "s", "c", "m"):
        assert key in rec
    assert not any("o" in r or "t" in r for r in index[:500]), "oracle text leaked in"


@pytest.mark.regression
def test_viz_index_supports_the_coarse_filters(index):
    """Type, colour and CMC are the filters the landing offers, so all three must be
    populated rather than mostly blank."""
    assert sum(1 for r in index if r["s"] == "Creature") > 15000
    assert len({r["c"] for r in index}) >= 7
    assert sum(1 for r in index if r["m"] > 0) > 25000


@pytest.mark.regression
def test_every_card_carries_its_set_code(index):
    """The set filter's key. A blank one is a card no set filter can ever show."""
    blank = [r["n"] for r in index if not r.get("e")]
    assert not blank, blank[:10]


@pytest.mark.regression
def test_first_release_is_the_cards_not_the_printings(index):
    """`f` must be the FIRST printing. Sol Ring's corpus printing is a 2026
    Commander reprint; if `f` followed the printing, a "first printed after 2026"
    filter would return it."""
    by_name = {r["n"]: r for r in index}
    assert by_name["Sol Ring"]["f"].startswith("1993")
    dated = [r for r in index if "f" in r]
    assert len(dated) >= len(index) * 0.999
    assert all(len(r["f"]) == 10 and r["f"][4] == "-" for r in dated)


@pytest.fixture(scope="module")
def sets():
    with open(SETS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.regression
def test_every_set_code_resolves_and_the_counts_agree(index, sets):
    """The alignment check for this pair: `sets.json` is regenerated with
    `viz_index.json`, so a code it cannot label or a count that disagrees means
    one of the two is stale."""
    from collections import Counter

    counts = Counter(r["e"] for r in index)
    assert set(counts) == set(sets)
    assert {code: v["count"] for code, v in sets.items()} == dict(counts)


@pytest.mark.regression
def test_sets_are_listed_newest_first(sets):
    """The picker takes the keys in order, so "show me the new set" is the top row."""
    dates = [v["released_at"] for v in sets.values()]
    assert dates == sorted(dates, reverse=True)
    assert all(v["name"] for v in sets.values())


@pytest.fixture(scope="module")
def flags():
    assert CARD_FLAGS_PATH.exists(), "run `manamap viz-index` — card_flags.json is written with sets.json"
    with open(CARD_FLAGS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.regression
def test_game_changers_agree_with_the_pilots_reading(flags):
    """The browser's list and `card_pool.card_flags()` must name the SAME cards:
    the bracket engine and the page read one `game_changer` column two ways, and
    this is where a drift between the two truthinesses would surface."""
    from manamap.pilot import card_pool

    pilot = {n for n, v in card_pool.card_flags().items() if v["game_changer"]}
    assert set(flags["game_changers"]) == pilot
    assert flags["game_changers"] == sorted(pilot)
    assert flags["counts"]["game_changers"] == len(pilot)
    assert_corpus_count(len(pilot), 59, "game changers")


@pytest.mark.regression
def test_the_card_names_file_holds_every_corpus_name():
    """The bench's automatic card links match against `card_names.json`; a name the
    corpus gained and the file lacks would never link. Written by `manamap viz-index`."""
    from manamap.pilot import card_pool

    assert CARD_NAMES_PATH.exists(), "run `manamap viz-index` — card_names.json is written with card_flags.json"
    doc = json.loads(CARD_NAMES_PATH.read_text(encoding="utf-8"))
    corpus = set(card_pool.card_flags())
    assert set(doc["names"]) == corpus and doc["names"] == sorted(corpus)
    assert all(doc["faces"][f] in corpus and doc["faces"][f].startswith(f + " // ")
               for f in doc["faces"])


@pytest.mark.regression
def test_banned_lists_agree_with_the_pilots_legality(flags):
    """`card_pool.legality` keys front faces too (decklists carry them), so the
    comparison is on the full-name keys the corpus itself carries — the form
    `viz_index.json`'s `n` uses, which is what the page resolves against."""
    from manamap.pilot import card_pool

    full_names = set(card_pool.card_flags())
    checked = 0
    for fmt in LEGALITY_FORMATS:
        pilot = {n for n, v in card_pool.legality(f"legal_{fmt}").items()
                 if v == "banned" and n in full_names}
        if not pilot:
            assert fmt not in flags["banned"], f"{fmt}: an empty list, not an absent key"
            continue
        checked += 1
        assert flags["banned"][fmt] == sorted(pilot), fmt
        assert flags["counts"]["banned"][fmt] == len(pilot), fmt
    assert checked >= 4
    assert set(flags["banned"]) == set(flags["counts"]["banned"])
    assert_corpus_count(flags["counts"]["banned"]["commander"], 83, "banned in Commander")


@pytest.mark.regression
def test_flags_describe_this_corpus(flags):
    """`counts.cards` is the row count of `cards.csv`, so a stale file — one
    built before a corpus refresh — reads as stale rather than as fewer bans."""
    import pandas as pd

    assert flags["counts"]["cards"] == len(pd.read_csv(OUTPUT_CSV_PATH, usecols=["name"]))
    assert len(flags["as_of"]) == 10 and flags["as_of"][4] == "-"
    assert set(flags) == {"as_of", "game_changers", "banned", "counts"}


@pytest.mark.regression
def test_boot_payload_stays_small():
    """The whole point. If this regresses, discovery has stopped being cheaper than
    the thing it replaced."""
    total = sum(
        len(gzip.compress(p.read_bytes(), 6))
        for p in (VIZ_INDEX_PATH, NEIGHBOURS_BIN_PATH)
    )
    assert total < 3 * 1024 * 1024, f"boot payload grew to {total / 1048576:.2f} MB gzipped"


# ── synergy reasons ─────────────────────────────────────────────────────


@pytest.mark.regression
def test_the_reason_vocabulary_travels_with_the_file(table):
    """A code is useless without the codebook, and a third fetch would be friction —
    so the vocabulary rides in the file's spare header bytes."""
    from manamap.config import SYNERGY_RULES

    assert table["vocab"] == [label for _, _, label in SYNERGY_RULES]
    assert len(table["vocab"]) < NEIGHBOURS_NO_REASON, "reasons no longer fit a uint8"


@pytest.mark.regression
def test_every_synergy_slot_carries_a_reason(table):
    """A filled synergy slot without a reason would be an edge the graph cannot
    explain, which is the entire point of the block."""
    filled = table["syn_idx"] != NEIGHBOURS_NONE
    reasons = table["syn_reason"][filled]
    assert len(reasons) > 100000, "suspiciously few synergy slots to check"
    assert (reasons != NEIGHBOURS_NO_REASON).all(), (
        f"{(reasons == NEIGHBOURS_NO_REASON).sum()} synergy partners have no reason"
    )
    assert reasons.max() < len(table["vocab"]), "a reason code points outside the vocabulary"


@pytest.mark.regression
def test_empty_synergy_slots_have_no_reason(table):
    """The sentinel has to mean what it says, or a reader will label a phantom edge."""
    empty = table["syn_idx"] == NEIGHBOURS_NONE
    assert (table["syn_reason"][empty] == NEIGHBOURS_NO_REASON).all()


@pytest.mark.regression
@requires_data
def test_reasons_match_the_synergy_graph(table):
    """Round-trip against the source. The block stores the FIRST reason per partner;
    anything else means the packing drifted from the graph it was built from."""
    import json as _json

    import pandas as pd

    from manamap.config import OUTPUT_CSV_PATH, SYNERGY_GRAPH_PATH

    names = pd.read_csv(OUTPUT_CSV_PATH, low_memory=False)["name"].tolist()
    with open(SYNERGY_GRAPH_PATH, encoding="utf-8") as fh:
        graph = _json.load(fh)
    name_row = {}
    for row, name in enumerate(names):
        name_row.setdefault(name, row)

    checked = 0
    for row, name in enumerate(names[:4000]):
        entries = [p for p in (graph.get(name) or []) if p["partner"] in name_row]
        for slot, entry in enumerate(entries[:table["syn_idx"].shape[1]]):
            assert table["syn_idx"][row, slot] == name_row[entry["partner"]]
            labels = entry.get("synergies") or []
            if not labels:
                continue
            got = table["vocab"][table["syn_reason"][row, slot]]
            assert got == labels[0], f"{name} -> {entry['partner']}: {got!r} vs {labels[0]!r}"
            checked += 1
    assert checked > 500, f"only {checked} reasons verified"


#: Scryfall's `set_type` vocabulary (https://scryfall.com/docs/api/sets), so a typo in
#: an extract, or a new type Scryfall adds, is a loud failure here rather than a lens
#: that quietly never lights.
SCRYFALL_SET_TYPES = {
    "core", "expansion", "masters", "alchemy", "masterpiece", "arsenal", "from_the_vault",
    "spellbook", "premium_deck", "duel_deck", "draft_innovation", "treasure_chest",
    "commander", "planechase", "archenemy", "vanguard", "funny", "starter", "box", "promo",
    "token", "memorabilia", "minigame", "eternal",
}


@pytest.mark.regression
def test_build_sets_carries_the_set_type_of_its_printings():
    """Driven through the real builder: the lens reads `set_type` off sets.json."""
    import pandas as pd

    from manamap.export.viz_index import build_sets

    df = pd.DataFrame([
        {"set_code": "fra", "set_name": "Reality Fracture", "released_at": "2026-10-02",
         "set_type": "expansion"},
        {"set_code": "fra", "set_name": "Reality Fracture", "released_at": "2026-10-02",
         "set_type": "expansion"},
        {"set_code": "slz", "set_name": "The Zeta Set", "released_at": "2026-09-02",
         "set_type": "box"},
    ])
    sets = build_sets(df)
    assert sets["fra"] == {"name": "Reality Fracture", "released_at": "2026-10-02",
                           "set_type": "expansion", "count": 2}
    assert sets["slz"]["set_type"] == "box"


@pytest.mark.regression
def test_every_set_carries_a_scryfall_set_type(sets):
    """`LENS_SET_TYPES` in mana-map.js picks the new set by this field, so every set
    must carry one Scryfall knows, and at least one release-class set must exist for
    the lens to have anything to light."""
    assert len(sets) > 100
    unknown = {code: v.get("set_type") for code, v in sets.items()
               if v.get("set_type") not in SCRYFALL_SET_TYPES}
    assert not unknown, unknown
    release = {"expansion", "core", "masters", "draft_innovation", "commander"}
    assert any(v["set_type"] in release for v in sets.values())
