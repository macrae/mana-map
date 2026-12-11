"""`scan-candidates`: one pass over the corpus along a deck's dimensions, every row
labelled with the predicate that admitted it, converters and two-card infinites FLAGGED
and sorted last rather than ranked away or dropped.

Driven on the real edgar-vampires deck against the real corpus, roles and combo index,
because every claim below is about those artifacts; the cards named are the ones the
drain-v1 plan and the 2026-09-30 recon argue about.
"""
import pytest

from manamap import config
from manamap.pilot import candidate_scan as cs
from manamap.pilot import validate_candidate_scan as vcs

from conftest import requires_corpus, requires_deck, requires_roles

pytestmark = [requires_corpus, requires_deck, requires_roles,
              pytest.mark.skipif(not (config.DECKS_DIR / "edgar-vampires" / "cards.json").exists(),
                                 reason="requires the edgar-vampires deck"),
              pytest.mark.skipif(not config.COMBO_DETAILS_PATH.exists(), reason="requires combo_details.json")]


@pytest.fixture(scope="module")
def doc():
    return cs.scan("edgar-vampires", limit=5000)


def _rows(doc, dim):
    return {r["name"]: r for r in doc["dimensions"][dim]["candidates"]}


@pytest.mark.regression
def test_a_card_in_the_99_and_a_game_changer_never_appear(doc):
    """The two exclusions that waste a reader's time or break the bracket."""
    from manamap.pilot.card_search import deck_names
    present = deck_names("edgar-vampires")
    for dim, block in doc["dimensions"].items():
        names = [r["name"] for r in block["candidates"]]
        assert not (set(names) & present), f"{dim}: a card already in the 99 surfaced"
        assert all(not r.get("game_changer") for r in block["candidates"])
    assert "Blood Artist" not in _rows(doc, "drain") and "Vito, Thorn of the Dusk Rose" not in _rows(doc, "drain")
    assert "Necropotence" not in _rows(doc, "draw") and "Necropotence" in doc["excluded"]["game_changer"]
    assert doc["excluded"]["in_99"] >= 90


@pytest.mark.regression
def test_converters_are_admitted_flagged_and_sorted_last_not_ranked_or_dropped(doc):
    """The bug this guards: a converter ranked by EDHREC like any drain — Exquisite Blood
    sits near the top of every drain list and is the one card bracket 3 forbids here."""
    drain = doc["dimensions"]["drain"]["candidates"]
    by = {r["name"]: r for r in drain}
    # Edgar v3.0.0 (2026-11-10) cut BOTH loss-to-gain halves (Exquisite Blood, Bloodthirsty
    # Conqueror) and kept the four gain-to-loss converters, so the subjects swap places: the
    # cut halves are candidates again, each flagged as a loop with all four, and sorted last.
    # (Before: Exquisite Blood in the 99 and Cliffhaven Vampire the flagged candidate.)
    halves = ["Enduring Tenacity", "Marauding Blight-Priest", "Sanguine Bond",
              "Vito, Thorn of the Dusk Rose"]
    for name in ("Exquisite Blood", "Bloodthirsty Conqueror"):
        assert by[name]["flags"]["converter"] == "converter_loss_to_gain", name
        assert by[name]["combos"]["infinite_with"] == halves, name
    # a gain-to-loss candidate with no loss-to-gain half in the 99 is a converter and no loop
    cliff = by["Cliffhaven Vampire"]
    assert cliff["flags"]["converter"] == "converter_gain_to_loss"
    assert cliff["combos"]["infinite_with"] == []
    first_flagged = next(i for i, r in enumerate(drain) if r["combos"]["infinite_with"])
    assert all(not r["combos"]["infinite_with"] for r in drain[:first_flagged])
    assert all(r["combos"]["infinite_with"] for r in drain[first_flagged:])
    assert doc["dimensions"]["drain"]["flagged_infinite"] == len(drain) - first_flagged >= 2
    # a plain death drain is unflagged and says why it is here (Zulaport Cutthroat was
    # this row until edgar v3.1.0 ran it, 2026-12-01)
    z = by["Falkenrath Noble"]
    assert z["flags"] == {"death_drain": True, "converter": None} and "wincon:drain" in z["matched"]["roles"]


@pytest.mark.regression
def test_death_draw_splits_on_the_word_nontoken(doc):
    """No source makes the distinction; the row does. Harvester of Souls and High-Society
    Hunter miss every eminence token; Species Specialist and Liliana's Standard Bearer do not.
    (Midnight Reaper and Grim Haruspex were these rows until edgar v3.0.0 ran them, 2026-11-10.)"""
    draw = _rows(doc, "draw")
    assert draw["Harvester of Souls"]["flags"] == {"trigger": "death", "nontoken": True, "costs_life": False}
    assert draw["High-Society Hunter"]["flags"]["nontoken"] is True
    assert draw["Species Specialist"]["flags"] == {"trigger": "death", "nontoken": False, "costs_life": False}
    assert draw["Liliana's Standard Bearer"]["flags"]["trigger"] == "death"
    assert draw["Dawn of Hope"]["flags"]["trigger"] == "gain" and draw["Well of Lost Dreams"]["flags"]["trigger"] == "gain"
    # (Phyrexian Arena and Twilight Prophet were these rows until edgar v2.0.0 ran them.)
    assert draw["Read the Bones"]["flags"] == {"trigger": "plain", "nontoken": False, "costs_life": True}
    assert "draw.put_into_hand" in draw["Dark Confidant"]["matched"]["oracle"]
    # admission by TAG alone (Taborax has no draw role; Midnight Reaper was this row until
    # v3.0.0 ran it) and by ORACLE alone. Standard
    # Bearer ("you draw X cards") was the oracle-only example until the 2026-10-29 tag sweep
    # taught `draw` that form; any row admitted by oracle alone proves the path still exists.
    assert draw["Taborax, Hope's Demise"]["matched"]["roles"] == [] and \
        draw["Taborax, Hope's Demise"]["matched"]["tags"] == ["draw"]
    assert draw["Liliana's Standard Bearer"]["matched"]["tags"] == ["draw"]
    oracle_only = [n for n, r in draw.items()
                   if r["matched"]["oracle"] and not r["matched"]["roles"] and not r["matched"]["tags"]]
    assert oracle_only, "no card admitted by its oracle text alone"


@pytest.mark.regression
def test_the_threat_dimension_reads_printed_power_and_keywords(doc):
    threat = _rows(doc, "threat")
    # Vein Ripper joined the 99, so it is (rightly) no longer a candidate;
    # Butcher of Malakir is the same shape — a flying Vampire with a death drain.
    vr = threat["Butcher of Malakir"]
    assert vr["power"] == 5 and vr["matched"]["keywords"] == ["Flying"] and vr["flags"]["typal"] and vr["flags"]["death_drain"]
    # (Malakir Bloodwitch was this row until edgar v3.1.0 ran it.)
    assert threat["Patron of the Vein"]["flags"]["typal"] is True
    assert "Twilight Prophet" not in threat, "a 2/4 is not big; it is a drain and draw card"
    assert all(r["power"] is not None and r["power"] >= cs.THREAT_MIN_POWER for r in threat.values())


@pytest.mark.regression
def test_every_row_names_what_admitted_it_and_the_sort_is_edhrec_rank(doc):
    from manamap.pilot.card_search import UNRANKED
    checked = 0
    for dim, block in doc["dimensions"].items():
        rows = block["candidates"]
        assert block["matched"] >= len(rows) and block["truncated"] == 0
        for r in rows:
            assert any(r["matched"].values()), f"{dim}: {r['name']} admitted by nothing"
            checked += 1
        unflagged = [r for r in rows if not r["combos"]["infinite_with"]]
        ranks = [r["edhrec_rank"] if r["edhrec_rank"] is not None else UNRANKED for r in unflagged]
        assert ranks == sorted(ranks), f"{dim}: not sorted by EDHREC rank"
    assert checked > 500


@pytest.mark.regression
def test_the_validator_passes_the_real_scan_and_fails_the_broken_shapes(doc):
    errors, warns = vcs.validate("edgar-vampires", doc)
    assert errors == [], errors
    import json
    bad = json.loads(json.dumps(doc))
    drain = bad["dimensions"]["drain"]["candidates"]
    drain[0]["name"] = "Not A Card"
    drain[1]["combos"]["infinite_with"] = ["Sol Ring"]              # no such two-card line
    drain.insert(0, drain[-1])                                       # a flagged row before unflagged ones
    bad["dimensions"]["threat"]["candidates"].append({"name": "Necropotence", "combos": {"infinite_with": []}})
    errs, _ = vcs.validate("edgar-vampires", bad)
    assert any("not in the corpus" in e for e in errs) and any("not a two-card infinite" in e for e in errs) \
        and any("sorts after a flagged row" in e for e in errs) and any("Game Changer" in e for e in errs)
    bad2 = json.loads(json.dumps(doc)); bad2["as_of"] = "yesterday"; bad2["dimensions"]["x"] = {"candidates": []}
    errs2, _ = vcs.validate("edgar-vampires", bad2)
    assert any("ISO date" in e for e in errs2) and any("not a known dimension" in e for e in errs2)


@pytest.mark.slow
def test_the_shortlist_joins_every_source_and_predicts_a_direction_not_a_number():
    """The Phase 3 join: scan dimensions + flags, the prescription's rank, the recon
    findings naming the card, the EDHREC page, assess's read, and a predicted direction
    per Forge axis read off the dimension — a rule stated in AXIS_PREDICTION, never a
    score. Twilight Prophet is the row that found the bug: in the tracked scan's top
    forty of drain and past the cut of draw, so a join over the tracked file read it as
    'not a draw card'; the join scans live."""
    # Twilight Prophet was this test's subject until edgar v2.0.0 (2026-10-06)
    # sleeved it: a card IN the 99 keeps its joined evidence but is scanned on no
    # dimension and predicts nothing — it is not a candidate any more.
    doc = cs.shortlist("edgar-vampires", ["Cliffhaven Vampire", "Twilight Prophet", "Not A Card"])
    rows = {r["name"]: r for r in doc["rows"]}
    cv = rows["Cliffhaven Vampire"]
    assert cv["dimensions"]["drain"]["converter"] == "converter_gain_to_loss"
    # v3.0.0 cut both loss-to-gain halves, so Cliffhaven loops with nothing in the 99 now.
    assert cv["infinite_with"] == []
    assert cv["predicted"]["forge.drain_dealt"] == "up" and cv["predicted"]["forge.life_gained"] == "up"
    assert cv["prescription"] and cv["prescription"]["as"] == "add"
    # THE RECON IS A DATED AGENT ARTIFACT, and this asserted its CONTENT: that the 2026-09-30
    # drain recon named Cliffhaven. The 2026-11-20 recon (threat-v1) names other cards, and
    # the test went red for a join that was correct. What the join owes is the SHAPE — every
    # recon row it returns carries the finding, its dimension and its confidence — not which
    # cards other people's lists happened to run on the day the doctor looked.
    assert all(f.get("finding") is not None and f.get("confidence") and "claim" in f for f in cv["recon"])
    assert doc["sources"]["recon"], "the join names the recon it read, dated"
    assert cv["assess"] and cv["assess"]["job"]
    tp = rows["Twilight Prophet"]
    assert tp["dimensions"] == {} and tp["predicted"] == {}
    assert tp["prescription"] and tp["edhrec"] and tp["edhrec"]["num_decks"] > 1000
    assert rows["Not A Card"]["in_scan"] is False and rows["Not A Card"]["predicted"] == {}
    assert doc["sources"]["assess"] == "ok" and doc["sources"]["recon"] and doc["sources"]["prescription"]
    assert all(v in ("up", "down") or v.startswith(("up", "down")) for r in doc["rows"] for v in r["predicted"].values())
