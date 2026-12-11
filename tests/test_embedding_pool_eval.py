"""The candidate pool as an eval axis, and the interval on the difference.

Step 15 ranked every golden card against all 34,890 cards and reported the bare
difference between two spaces. Nothing in the product ranks that way — commander
search ranks against 79 candidates, Find Similar shows 12, `build-deck` ranks
within a colour identity and a pool — and a bare difference is not a finding.

MEASURED 2026-08-31, 28 test groups, paired bootstrap over groups:

    distractors   function    text      gap   95% CI on the difference
            100      0.964   0.819   +0.145   [+0.053, +0.235]  excludes 0
            500      0.794   0.629   +0.165   [+0.052, +0.289]  excludes 0
           2000      0.562   0.446   +0.115   [-0.018, +0.255]
          10000      0.363   0.311   +0.052   [-0.045, +0.162]
         34,890      0.227   0.240   -0.013   [-0.083, +0.058]  SPANS ZERO

So the `-0.012` that named issue #12 is a TIE, and at product pool sizes the
trained space wins at an interval excluding zero.

These tests gate the INSTRUMENT, not the reading. The numbers above will move
with any retrain and are not asserted here; what is asserted is that the
instrument cannot go back to answering the question the wrong way.
"""

import numpy as np
import pytest

from manamap.analysis import eval_embeddings as E
from conftest import requires_data


# ── the bootstrap ──


def test_identical_inputs_give_a_zero_gap_that_spans_zero():
    a = np.array([0.1, 0.5, 0.9, 0.3])
    stat = E.paired_bootstrap(a, a.copy())
    assert stat["gap"] == 0.0
    assert stat["lo"] <= 0.0 <= stat["hi"]
    assert not stat["excludes_zero"]


def test_a_large_consistent_difference_excludes_zero():
    a = np.array([0.9, 0.8, 0.95, 0.85, 0.9, 0.88])
    b = a - 0.4
    stat = E.paired_bootstrap(a, b)
    assert stat["gap"] == pytest.approx(0.4, abs=1e-9)
    assert stat["excludes_zero"] and stat["lo"] > 0


def test_a_small_noisy_difference_does_not_exclude_zero():
    """THE CASE THE EVAL EXISTED WITHOUT. `-0.012 recall@10` was printed as
    "Training is destroying information" for months. A difference that flips
    sign across the sample must not read as a finding."""
    rng = np.random.default_rng(0)
    a = rng.random(28)
    b = a + rng.normal(0, 0.3, 28)          # same centre, plenty of scatter
    assert not E.paired_bootstrap(a, b)["excludes_zero"]


def test_the_bootstrap_is_paired():
    """Both spaces are scored on the IDENTICAL groups, so the variance that
    matters is between groups, not between two independent samples. Shuffling
    one side destroys the pairing and must widen the interval."""
    rng = np.random.default_rng(7)
    a = rng.random(40)
    b = a - 0.15                            # a constant, perfectly paired offset
    paired = E.paired_bootstrap(a, b)
    shuffled = E.paired_bootstrap(a, rng.permutation(b))
    assert paired["hi"] - paired["lo"] < shuffled["hi"] - shuffled["lo"]
    # …and the perfectly-paired case has essentially no spread at all.
    assert paired["hi"] - paired["lo"] < 1e-9


def test_an_empty_or_ragged_sample_reports_nothing_rather_than_guessing():
    assert E.paired_bootstrap([], [])["n"] == 0
    assert not E.paired_bootstrap([0.1], [0.2, 0.3])["excludes_zero"]


# ── the pool ──


def _groups(n_groups=6, per=4, offset=0):
    return [{"id": f"g{i}", "split": "test",
             "rows": list(range(offset + i * per, offset + (i + 1) * per))}
            for i in range(n_groups)]


def _planted(n=400, per=4, n_groups=6, dim=8, seed=3):
    """A space where each group's rows genuinely cluster, so recall is nonzero."""
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(n, dim))
    for g in range(n_groups):
        centre = rng.normal(size=dim) * 5
        emb[g * per:(g + 1) * per] = centre + rng.normal(size=(per, dim)) * 0.01
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)


def test_recall_is_reported_per_group_not_per_query():
    """Queries inside a group ask about the same targets, so they are not
    independent. Pooling them would inflate the sample fourfold here and shrink
    every interval built on it."""
    emb = _planted()
    out = E.recall_by_group(emb, _groups(), np.arange(len(emb)), pool=None)
    assert len(out) == 6, "one number per GROUP"
    assert out.max() > 0, "the planted clusters should be findable"


def test_every_group_survives_every_pool_size():
    """THE DESIGN THAT MAKES THE COMPARISON HONEST, and the bug it replaced.

    Candidates are each group's own targets PLUS N distractors. The obvious
    alternative — restrict to the top-N most played and keep only groups that
    fit inside it — changes WHICH GROUPS QUALIFY as the pool narrows, so a
    selection effect reads as a pool effect. Tried first on the real data: it
    gave a clean monotonic +0.200 at pool 500, and holding the groups genuinely
    constant collapsed the sample to 5 test / 2 dev groups whose splits then
    disagreed in SIGN.
    """
    emb = _planted()
    order = np.arange(len(emb))
    groups = _groups(offset=300)            # rows far outside a small pool
    counts = {pool: len(E.recall_by_group(emb, groups, order, pool=pool))
              for pool in (10, 50, 400, None)}
    assert len(set(counts.values())) == 1, f"group count moved with the pool: {counts}"
    assert set(counts.values()) == {6}


def test_a_narrower_pool_cannot_lower_recall_for_the_same_space():
    """Removing distractors can only remove competitors for a top-k slot. If a
    narrower pool ever scored WORSE, the pool is not being applied as
    distractors and the axis means something else."""
    emb = _planted()
    order = np.arange(len(emb))
    groups = _groups()
    wide = E.recall_by_group(emb, groups, order, pool=None).mean()
    narrow = E.recall_by_group(emb, groups, order, pool=20).mean()
    assert narrow >= wide - 1e-12


def test_the_pool_axis_covers_more_than_the_whole_corpus():
    """A single-entry axis would be the old behaviour wearing a new name."""
    from manamap.config import EVAL_POOL_SIZES

    assert len(EVAL_POOL_SIZES) >= 3
    assert None in EVAL_POOL_SIZES, "the corpus-wide figure stays, for continuity"
    finite = [p for p in EVAL_POOL_SIZES if p is not None]
    assert min(finite) <= 500, "must reach the pool sizes the product actually uses"


def test_unranked_cards_sort_last():
    """`edhrec_rank` is missing for ~8% of the corpus, and those are by
    construction the cards nobody plays."""
    import pandas as pd

    frame = pd.DataFrame({"edhrec_rank": [500.0, np.nan, 1.0, np.nan, 50.0]})
    order = E.playability_order(frame)
    assert list(order[:3]) == [2, 4, 0]
    assert set(order[3:]) == {1, 3}


# ── the real corpus ──


@pytest.mark.slow
@requires_data
def test_the_report_carries_an_interval_on_every_gap():
    """The instrument, not the reading: whatever the numbers say, each row must
    carry an interval on the DIFFERENCE. That is the rule the eval broke."""
    text, curve = E.pool_section()
    if not text:
        pytest.skip("embedding artifacts not built")
    assert "95% CI on the difference" in text
    assert text.count("[") >= len(curve), "every pool row needs its interval"
    for pool, spaces in curve.items():
        stat = E.paired_bootstrap(spaces["function (ability)"],
                                  spaces["text baseline (frozen MiniLM)"])
        assert stat["n"] >= 20, f"pool {pool} scored only {stat['n']} groups"
        assert stat["lo"] <= stat["gap"] <= stat["hi"]


@pytest.mark.slow
@requires_data
def test_the_verdict_never_calls_an_overlapping_interval_a_finding():
    """Re-introducing the bug: the old code printed "Training is destroying
    information" off a bare `-0.012`. Any wording that declares a winner while
    the interval spans zero is the same defect."""
    import contextlib
    import io as _io

    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        E.main()
    out = buf.getvalue()
    if "CANDIDATE POOL" not in out:
        pytest.skip("embedding artifacts not built")
    _text, curve = E.pool_section()
    stat = E.paired_bootstrap(curve[None]["function (ability)"],
                              curve[None]["text baseline (frozen MiniLM)"])
    if not stat["excludes_zero"]:
        assert "INDISTINGUISHABLE" in out
        assert "destroying information" not in out


# ── theme: the second relation ──


@pytest.mark.regression
@requires_data
def test_theme_groups_are_objective_and_independent_of_training_supervision():
    """Issue #12's constraint: an eval mined from roles or tags measures only
    whether training memorised its own supervision. Tribe comes from the TYPE
    LINE, gated by whether EDHREC treats it as an archetype somebody builds —
    neither of which `train_ability` mines positives from."""
    import pandas as pd

    from manamap.config import MECHANICAL_TAG_NAMES, OUTPUT_CSV_PATH, ROLE_NAMES

    frame = pd.read_csv(OUTPUT_CSV_PATH, low_memory=False)
    groups = E.theme_groups(frame)
    if not groups:
        pytest.skip("EDHREC cache absent")
    assert len(groups) >= 40, f"only {len(groups)} tribes — the arm is underpowered"
    forbidden = {n.lower() for n in ROLE_NAMES} | {n.lower() for n in MECHANICAL_TAG_NAMES}
    for group in groups:
        tribe = group["id"].split(":", 1)[1].lower()
        assert tribe not in forbidden, f"{tribe} is training supervision, not a theme"


@pytest.mark.regression
@requires_data
def test_a_tribe_nobody_builds_is_not_a_theme_group():
    """The EDHREC gate is what stops this being 'shares a word in the type line'.
    Removing it lets body types and one-off subtypes in."""
    import pandas as pd

    from manamap.config import OUTPUT_CSV_PATH

    frame = pd.read_csv(OUTPUT_CSV_PATH, low_memory=False)
    gated = {g["id"] for g in E.theme_groups(frame)}
    if not gated:
        pytest.skip("EDHREC cache absent")
    ungated = {g["id"] for g in E.theme_groups(frame, slugs={"__match_everything__"}
                                               | {t.lower() for t in ("dragon",)})}
    assert gated != ungated, "the archetype gate changes nothing — it is not applied"
    assert E.theme_groups(frame, slugs=set()) == [], \
        "with no EDHREC cache it must report NOTHING, not a different relation"


@pytest.mark.regression
@requires_data
def test_the_theme_split_does_not_move_when_the_corpus_does():
    """Split is a hash of the tribe NAME, not of row indices, so a corpus refresh
    that changes every row cannot silently reshuffle dev and test."""
    import pandas as pd

    from manamap.config import OUTPUT_CSV_PATH

    frame = pd.read_csv(OUTPUT_CSV_PATH, low_memory=False)
    a = {g["id"]: g["split"] for g in E.theme_groups(frame)}
    shifted = frame.iloc[::-1].reset_index(drop=True)
    b = {g["id"]: g["split"] for g in E.theme_groups(shifted)}
    if not a:
        pytest.skip("EDHREC cache absent")
    shared = set(a) & set(b)
    assert len(shared) >= 40
    assert all(a[k] == b[k] for k in shared), "the split moved with the row order"


def test_centroid_collapse_detects_a_narrow_cone():
    """The number that explains commander search. A cone whose cards are already
    alike has nothing left after averaging; a spread-out space keeps headroom."""
    rng = np.random.default_rng(11)
    wide = rng.normal(size=(2000, 32))
    wide /= np.linalg.norm(wide, axis=1, keepdims=True)
    axis = rng.normal(size=32)
    cone = axis + rng.normal(size=(2000, 32)) * 0.05      # everything near one axis
    cone /= np.linalg.norm(cone, axis=1, keepdims=True)
    assert E.centroid_collapse(cone)["headroom"] < E.centroid_collapse(wide)["headroom"]
    assert E.centroid_collapse(cone)["centroid"] > 0.9


@pytest.mark.slow
@requires_data
def test_both_relations_are_reported_and_they_disagree():
    """THE POINT OF THE SECOND ARM. The function space WINS on 'same job' and
    LOSES on 'same theme' — measured -0.371 at pool 500, interval excluding zero
    over 55 groups. Reporting only the first is how a total failure on theme
    (0.005 top-1 on tribal commanders) stayed invisible."""
    fn_text, fn_curve = E.pool_section(relation="function")
    th_text, th_curve = E.pool_section(relation="theme")
    if not (fn_text and th_text):
        pytest.skip("artifacts or EDHREC cache absent")
    assert "relation: FUNCTION" in fn_text and "relation: THEME" in th_text
    at500 = lambda c: E.paired_bootstrap(c[500]["function (ability)"],
                                         c[500]["text baseline (frozen MiniLM)"])
    assert at500(th_curve)["n"] >= 40, "the theme arm should be the better-powered one"
    assert at500(th_curve)["gap"] < at500(fn_curve)["gap"], \
        "the two relations must be measured separately, not conflated"


# ── hard negatives: unlike things must stay apart ──


def test_only_accepted_pairs_are_scored():
    """RE-INTRODUCING THE BUG THIS FILE EXISTS TO PREVENT. Candidates were MINED
    and then judged by hand; scoring an unreviewed pair silently turns a
    hand-authored eval back into a mined one, which measures whether training
    memorised its own supervision."""
    import json
    import tempfile
    from pathlib import Path

    doc = {"pairs": [
        {"cards": ["A", "B"], "accepted": True, "kind": "inversion"},
        {"cards": ["C", "D"], "accepted": False, "kind": "cost"},
        {"cards": ["E", "F"], "accepted": None, "kind": "inversion"},
    ]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hn.json"
        path.write_text(json.dumps(doc))
        got = E.load_hard_negatives(path)
    assert [p["cards"] for p in got] == [["A", "B"]], "null or false must not score"


def test_a_missing_file_reports_nothing_rather_than_crashing():
    from pathlib import Path

    assert E.load_hard_negatives(Path("/nonexistent/hard_negatives.json")) == []


def test_separation_rewards_a_space_that_keeps_the_pair_apart():
    names = ["A", "B"]
    pairs = [{"cards": ["A", "B"], "kind": "inversion"}]
    same = np.array([[1.0, 0.0], [1.0, 0.0]])                 # identical: FAILS
    apart = np.array([[1.0, 0.0], [0.0, 1.0]])                # orthogonal: passes
    assert E.hard_negative_separation(same, names, pairs)["mean_separation"] < 0.01
    assert E.hard_negative_separation(apart, names, pairs)["mean_separation"] > 0.9


def test_the_worst_pair_is_reported_first():
    """Per-pair, not just a mean — the mean hides which distinction a space
    cannot make, and that is the actionable half."""
    names = ["A", "B", "C", "D"]
    pairs = [{"cards": ["A", "B"], "kind": "x"}, {"cards": ["C", "D"], "kind": "y"}]
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    out = E.hard_negative_separation(emb, names, pairs)
    assert out["pairs"][0]["cards"] == ["C", "D"], "worst first"


@pytest.mark.regression
@requires_data
def test_every_accepted_pair_resolves_and_a_rejected_one_keeps_its_reason():
    """The golden set's rule, applied here: a hand-edited file against a
    regenerated corpus must surface a renamed card, not shrink silently."""
    import json

    import pandas as pd

    from manamap.config import HARD_NEGATIVES_PATH, OUTPUT_CSV_PATH

    if not HARD_NEGATIVES_PATH.exists():
        pytest.skip("hard negatives not authored")
    doc = json.loads(HARD_NEGATIVES_PATH.read_text())
    names = set(pd.read_csv(OUTPUT_CSV_PATH, low_memory=False)["name"])
    accepted = [p for p in doc["pairs"] if p.get("accepted") is True]
    assert len(accepted) >= 10
    missing = [c for p in accepted for c in p["cards"] if c not in names]
    assert not missing, f"accepted pairs name cards not in the corpus: {missing}"
    for pair in doc["pairs"]:
        if pair.get("accepted") is False:
            assert pair.get("rejected_because"), \
                f"{pair['cards']} was rejected with no reason recorded"


@pytest.mark.regression
@requires_data
def test_the_arm_reports_and_no_space_currently_passes_it():
    """The baseline the replacement architecture has to beat, recorded as a
    measurement rather than a floor: mean 1-cos of 0.0133 (function), 0.0197
    (text), 0.0891 (layout) on 2026-08-31. Every space fails — the fastland /
    slowland pairs are separated by as little as 0.0000."""
    import pandas as pd

    from manamap.config import ABILITY_EMBEDDINGS_PATH, OUTPUT_CSV_PATH

    if not ABILITY_EMBEDDINGS_PATH.exists():
        pytest.skip("embeddings not built")
    names = pd.read_csv(OUTPUT_CSV_PATH, low_memory=False)["name"].tolist()
    out = E.hard_negative_separation(E._normalized(ABILITY_EMBEDDINGS_PATH), names)
    assert out["n"] >= 10, "the arm scored almost nothing"
    assert 0.0 <= out["mean_separation"] <= 1.0
    assert out["pairs"][0]["separation"] < 0.05, (
        "the anchor family no longer fails — if a retrain fixed it, update this "
        "test and the finding it guards rather than deleting it")
