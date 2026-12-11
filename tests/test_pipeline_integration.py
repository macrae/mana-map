"""Integration tests: validate that pipeline outputs are consistent."""

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from manamap.config import (
    ABILITY_EMBEDDINGS_BIN_PATH,
    ABILITY_EMBEDDINGS_PATH,
    ABILITY_MODEL_PATH,
    ABILITY_PROJECTION_PATH,
    CARD_FEATURES_PATH,
    CARD_METADATA_PATH,
    COMBO_DETAILS_PATH,
    COMBO_GRAPH_PATH,
    COMBO_INDEX_PATH,
    COLOR_VECTORS_PATH,
    EMBEDDINGS_BIN_PATH,
    EMBEDDINGS_PATH,
    MECHANICAL_TAG_DIM,
    MECHANICAL_TAGS_PATH,
    OBSOLESCENCE_INDEX_PATH,
    OUTPUT_CSV_PATH,
    PROJECTION_PATH,
    REGIONS_ABILITY_PATH,
    REGIONS_DEFAULT_PATH,
    SYNERGY_GRAPH_PATH,
    TEXT_EMBEDDINGS_PATH,
)


# ── Skip if pipeline hasn't been run ──


from conftest import requires_data


def requires_file(path):
    return pytest.mark.skipif(
        not Path(path).exists(),
        reason=f"{path} not found — run pipeline first"
    )


# ── Shared artifact parses ──
#
# The autouse fixtures below bind these to `self`; they used to do the reading
# themselves, at function scope. cards.csv is 24.7 MB and synergy_graph.json is
# 27.8 MB, so a nine-test class re-parsed the same 25 MB nine times — 7.3 s in a
# file whose assertions are all count checks. The fixtures stay autouse (they
# must, to populate `self`); only the parse is hoisted. Every consumer below is
# read-only — they filter and index, never mutate — so one shared object is safe.


@functools.lru_cache(maxsize=None)
def _read_csv_once(path):
    return pd.read_csv(path)


@functools.lru_cache(maxsize=None)
def _read_json_once(path):
    with open(path) as f:
        return json.load(f)


# ── Card count consistency ──


@requires_file(OUTPUT_CSV_PATH)
class TestCardCountConsistency:
    """All pipeline outputs should have the same card count."""

    @pytest.fixture(autouse=True)
    def load_card_count(self):
        self.df = _read_csv_once(OUTPUT_CSV_PATH)
        self.n = len(self.df)
        assert self.n > 0, "cards.csv is empty"

    @pytest.mark.regression
    @requires_file(TEXT_EMBEDDINGS_PATH)
    def test_text_embeddings_count(self):
        emb = np.load(TEXT_EMBEDDINGS_PATH)
        assert emb.shape[0] == self.n

    @pytest.mark.regression
    @requires_file(CARD_FEATURES_PATH)
    def test_card_features_count(self):
        features = dict(np.load(CARD_FEATURES_PATH))
        assert features["supertype"].shape[0] == self.n
        assert features["keywords"].shape[0] == self.n

    @pytest.mark.regression
    @requires_file(MECHANICAL_TAGS_PATH)
    def test_mechanical_tags_in_features(self):
        features = dict(np.load(CARD_FEATURES_PATH))
        assert "mechanical_tags" in features
        assert features["mechanical_tags"].shape == (self.n, MECHANICAL_TAG_DIM)

    @pytest.mark.regression
    @requires_file(MECHANICAL_TAGS_PATH)
    def test_mechanical_tags_file(self):
        tags = np.load(MECHANICAL_TAGS_PATH)
        assert tags.shape[0] == self.n
        assert tags.shape[1] == MECHANICAL_TAG_DIM

    @pytest.mark.regression
    @requires_file(COLOR_VECTORS_PATH)
    def test_color_vectors_count(self):
        vecs = np.load(COLOR_VECTORS_PATH)
        assert vecs.shape == (self.n, 5)

    @pytest.mark.regression
    @requires_file(EMBEDDINGS_PATH)
    def test_embeddings_count(self):
        emb = np.load(EMBEDDINGS_PATH)
        assert emb.shape == (self.n, 128)

    @pytest.mark.regression
    @requires_file(CARD_METADATA_PATH)
    def test_metadata_count(self):
        meta = pd.read_csv(CARD_METADATA_PATH)
        assert len(meta) == self.n

    @pytest.mark.regression
    @requires_file(PROJECTION_PATH)
    def test_projection_count(self):
        with open(PROJECTION_PATH, "r") as f:
            records = json.load(f)
        assert len(records) == self.n

    @pytest.mark.regression
    @requires_file(EMBEDDINGS_BIN_PATH)
    def test_embeddings_bin_size(self):
        expected = self.n * 128 * 4
        actual = EMBEDDINGS_BIN_PATH.stat().st_size
        assert actual == expected


# ── Mechanical tags quality ──


@requires_file(MECHANICAL_TAGS_PATH)
@requires_data
class TestMechanicalTagQuality:
    """Mechanical tags should cover >= 70% of non-land cards.

    MARKED ON THE CLASS, because the autouse fixture reads `cards.csv` — so
    without the corpus these came back as collection ERRORS from inside the
    fixture rather than as skips, which is the one thing a gate must not do.
    """

    @pytest.fixture(autouse=True)
    def load_data(self):
        self.df = _read_csv_once(OUTPUT_CSV_PATH)

    @pytest.mark.regression
    def test_mechanical_tags_column_exists(self):
        assert "mechanical_tags" in self.df.columns

    @pytest.mark.regression
    def test_tag_coverage_non_land(self):
        non_land = self.df[self.df["supertype"] != "Land"]
        tagged = non_land["mechanical_tags"].fillna("").str.len() > 0
        coverage = tagged.sum() / len(non_land)
        assert coverage >= 0.70, f"Tag coverage {coverage:.2%} < 70%"


# ── Ability model outputs ──


@requires_file(ABILITY_MODEL_PATH)
class TestAbilityModel:

    @pytest.mark.regression
    @requires_file(ABILITY_EMBEDDINGS_PATH)
    def test_ability_embeddings_shape(self):
        emb = np.load(ABILITY_EMBEDDINGS_PATH)
        default_emb = np.load(EMBEDDINGS_PATH)
        assert emb.shape == default_emb.shape

    @pytest.mark.regression
    @requires_file(ABILITY_PROJECTION_PATH)
    def test_ability_projection_exists(self):
        with open(ABILITY_PROJECTION_PATH, "r") as f:
            records = json.load(f)
        assert len(records) > 0

    @pytest.mark.regression
    @requires_file(ABILITY_EMBEDDINGS_BIN_PATH)
    def test_ability_bin_size(self):
        default_size = EMBEDDINGS_BIN_PATH.stat().st_size
        ability_size = ABILITY_EMBEDDINGS_BIN_PATH.stat().st_size
        assert ability_size == default_size


# ── Synergy graph ──


@requires_file(SYNERGY_GRAPH_PATH)
class TestSynergyGraph:

    @pytest.fixture(autouse=True)
    def load_graph(self):
        self.graph = _read_json_once(SYNERGY_GRAPH_PATH)

    @pytest.mark.regression
    def test_graph_not_empty(self):
        assert len(self.graph) > 0

    @pytest.mark.regression
    def test_entries_have_required_fields(self):
        for card_name, partners in list(self.graph.items())[:10]:
            assert isinstance(partners, list)
            for p in partners:
                assert "partner" in p
                assert "score" in p
                assert "synergies" in p
                assert isinstance(p["synergies"], list)
                assert p["score"] > 0

    @pytest.mark.regression
    def test_max_10_partners(self):
        for card_name, partners in self.graph.items():
            assert len(partners) <= 10


# ── Obsolescence index ──


@requires_file(OBSOLESCENCE_INDEX_PATH)
class TestObsolescenceIndex:

    @pytest.fixture(autouse=True)
    def load_index(self):
        self.index = _read_json_once(OBSOLESCENCE_INDEX_PATH)

    @pytest.mark.regression
    def test_index_not_empty(self):
        assert len(self.index) > 0

    @pytest.mark.regression
    def test_entries_have_required_fields(self):
        for card_name, data in list(self.index.items())[:10]:
            assert "compare_with" in data
            for rep in data["compare_with"]:
                assert "name" in rep
                assert "gains" in rep
                assert isinstance(rep["gains"], list)
                assert len(rep["gains"]) > 0

    @pytest.mark.regression
    def test_entries_have_similarity(self):
        """Obsolescence entries should include similarity scores."""
        for card_name, data in list(self.index.items())[:10]:
            for rep in data["compare_with"]:
                assert "similarity" in rep, f"Missing similarity for {card_name} -> {rep['name']}"
                assert 0.0 <= rep["similarity"] <= 1.0

    @pytest.mark.regression
    def test_count_bounds(self):
        """With similarity gate + tiered thresholds, expect 5,000-16,000 flagged cards."""
        count = len(self.index)
        assert count >= 5000, f"Too few flagged cards: {count}"
        assert count <= 16000, f"Too many flagged cards: {count}"


# ── Combo graph ──


@requires_file(COMBO_GRAPH_PATH)
class TestComboGraph:

    @pytest.mark.regression
    def test_combo_graph_structure(self):
        """The viz artifact carries partners only — details live in their own file."""
        with open(COMBO_GRAPH_PATH, "r") as f:
            graph = json.load(f)
        assert "partners" in graph
        assert "combos" not in graph
        assert len(graph["partners"]) > 0


@requires_file(COMBO_INDEX_PATH)
@requires_file(COMBO_DETAILS_PATH)
class TestComboIndex:
    """The browser-sized cut against the details it was cut from (step 8, 2026-10-08).

    Skips until step 8 is re-run: the index did not exist before and the tracked
    details carried no `id`, so the three artifacts only agree once regenerated
    together. A build that writes one without the others fails here.
    """

    @functools.cached_property
    def index(self):
        with open(COMBO_INDEX_PATH, "r") as f:
            return json.load(f)

    @functools.cached_property
    def details(self):
        with open(COMBO_DETAILS_PATH, "r") as f:
            return json.load(f)

    @pytest.mark.regression
    def test_every_index_id_resolves_in_details(self):
        detail_ids = {record.get("id") for record in self.details["combos"]}
        assert None not in detail_ids, "details predate the id-carrying step 8"
        index_ids = [row[0] for row in self.index["combos"]]
        assert len(index_ids) == len(set(index_ids))
        missing = [cid for cid in index_ids if cid not in detail_ids]
        assert not missing, missing[:10]

    @pytest.mark.regression
    def test_totals_are_the_details_totals_and_top_is_capped(self):
        per_card = self.index["meta"]["per_card"]
        assert per_card >= 1
        details_by_card = self.details["by_card"]
        checked = 0
        for name, entry in self.index["by_card"].items():
            assert entry["n"] == len(details_by_card[name]), name
            assert len(entry["top"]) <= per_card, name
            assert len(entry["top"]) <= entry["n"], name
            assert entry["inf"] <= entry["n"], name
            for row in entry["top"]:
                assert name in self.index["combos"][row][1], (name, row)
            checked += 1
        assert checked == len(details_by_card)
        assert self.index["meta"]["indexed"] == checked
        assert self.index["meta"]["combos"] == len(self.index["combos"])

    @pytest.mark.regression
    def test_source_meta_is_carried_by_all_three(self):
        with open(COMBO_GRAPH_PATH, "r") as f:
            graph = json.load(f)
        source = self.details["meta"]["source"]
        assert set(source) == {"timestamp", "version"}
        assert graph["meta"]["source_timestamp"] == source["timestamp"]
        assert self.index["meta"]["source_timestamp"] == source["timestamp"]


# ── All existing tests still pass ──


@pytest.mark.regression
@requires_file(OUTPUT_CSV_PATH)
def test_csv_has_base_required_columns():
    """Check columns that exist in the original pipeline."""
    df = pd.read_csv(OUTPUT_CSV_PATH)
    required = [
        "oracle_id", "name", "layout", "type_line", "supertype",
        "mana_cost", "cmc", "colors", "color_identity", "primary_color",
        "oracle_text", "keywords", "embedding_text", "game_changer",
    ]
    for col in required:
        assert col in df.columns, f"Missing column: {col}"


@pytest.mark.regression
@requires_file(OUTPUT_CSV_PATH)
def test_game_changers_are_commander_legal():
    """Game Changers are a power signal, not a ban list — every one stays legal."""
    df = pd.read_csv(OUTPUT_CSV_PATH)
    flagged = df[df["game_changer"]]
    assert len(flagged) > 0, "no Game Changers found — is the oracle dump stale?"
    assert (flagged["legal_commander"] == "legal").all()


@pytest.mark.regression
@requires_data
@requires_file(MECHANICAL_TAGS_PATH)
def test_csv_has_mechanical_tags_column():
    """Check mechanical_tags column exists (requires re-running extract.py)."""
    df = pd.read_csv(OUTPUT_CSV_PATH)
    assert "mechanical_tags" in df.columns


# ── Region clustering ──


@requires_file(REGIONS_DEFAULT_PATH)
class TestRegions:

    @pytest.fixture(autouse=True)
    def load_regions(self):
        self.default = _read_json_once(REGIONS_DEFAULT_PATH)
        if REGIONS_ABILITY_PATH.exists():
            self.ability = _read_json_once(REGIONS_ABILITY_PATH)
        else:
            self.ability = None

    @pytest.mark.regression
    def test_regions_not_empty(self):
        assert len(self.default["regions"]) > 0

    @pytest.mark.regression
    def test_l0_count_reasonable(self):
        l0 = self.default["meta"]["l0_count"]
        assert 5 <= l0 <= 25, f"L0 count {l0} outside expected range 5-25"

    @pytest.mark.regression
    def test_l1_count_reasonable(self):
        l1 = self.default["meta"]["l1_count"]
        # A sanity band against a degenerate clustering, not a pin: set in July at
        # ~33.7k cards, it read 119 at 34,955 (2026-10-02) and 127 at 34,964
        # (2026-10-10) — HDBSCAN on the colour+type layout, no longer a map the pages
        # show. A broken run reads a handful or thousands.
        assert 20 <= l1 <= 150, f"L1 count {l1} outside expected range 20-150"

    @pytest.mark.regression
    def test_required_fields(self):
        required = {"id", "level", "label", "short", "cx", "cy", "span", "count", "top_tags"}
        for r in self.default["regions"][:20]:
            missing = required - set(r.keys())
            assert not missing, f"Region {r.get('id')} missing fields: {missing}"

    @pytest.mark.regression
    def test_l1_has_parents(self):
        l1_regions = [r for r in self.default["regions"] if r["level"] == 1]
        assert len(l1_regions) > 0
        for r in l1_regions:
            assert "parent" in r, f"L1 region {r['id']} missing parent"
            assert r["parent"].startswith("l0_")
