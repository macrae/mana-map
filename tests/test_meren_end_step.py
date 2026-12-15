"""Meren's end step, read (2026-12-14). The pilot: "a metric we should consider is how many
creatures she brings back, their mana cost, damage, etb's... associated with her bring back".
Each return is logged with what its entry did; the reading carries the series by turn and
net-change reads four of them beside the family. The same day's audit found Archon of
Cruelty's trigger unread, an entry drain unpaid on a free entry, and a recurring maker's
token made twice; each is held here."""
import pytest

from manamap.pilot import diagnostic, net_change
from manamap.pilot.goldfish_profiles import drain_profile, draw_profile

from conftest import requires_deck

ARCHON = {"name": "Archon of Cruelty", "type_line": "Creature — Archon",
          "oracle_text": "Flying\nWhenever Archon of Cruelty enters or attacks, target opponent "
                         "sacrifices a creature or planeswalker, discards a card, and loses 3 life. "
                         "You draw a card and gain 3 life."}


def _ret(turn, mv, to="battlefield", damage=0, tokens=0, cards=0, name="X"):
    return {"turn": turn, "name": name, "mv": mv, "to": to, "damage": damage,
            "tokens": tokens, "cards": cards}


def test_archons_enters_or_attacks_trigger_drains_and_draws_on_entry():
    """PROVED RED by deleting `_ENTERS_OR_ATTACKS_DRAIN_DRAW_RE`'s two reads (both zero)."""
    d, w = drain_profile(ARCHON), draw_profile(ARCHON)
    assert (d["drain_etb"], d["gain_etb"]) == (3, 3)
    assert w["etb_draw"] == 1 and not w.get("unmodelled")


def test_the_end_step_reading_counts_returns_their_mana_value_and_what_they_did():
    """PROVED RED by summing returns to hand into the battlefield series."""
    rows = [{"meren_return_log": [_ret(5, 2, tokens=1), _ret(6, 7, damage=3, cards=1),
                                  _ret(7, 5, to="hand"), _ret(9, 3)]},
            {"meren_return_log": []}]
    m = diagnostic.meren_end_step(rows)
    assert m["returns_by_turn"]["8"]["rate"] == 1.0          # (2 + 0) / 2
    assert m["to_hand_by_turn"]["8"]["rate"] == 0.5
    assert m["mv_returned_by_turn"]["8"]["rate"] == 4.5      # (2 + 7) / 2
    assert m["mv_returned_by_turn"]["10"]["rate"] == 6.0
    assert m["damage_by_turn"]["10"]["rate"] == 1.5 and m["value_by_turn"]["10"]["rate"] == 1.0
    assert diagnostic.meren_end_step([{"experience_by_turn": [0] * 10}]) is None


def test_the_end_step_rows_resolve_and_are_read_beside_the_family():
    rows = net_change.all_rows()
    assert rows["mana value Meren returned by T8"][1:4] == ("meren", "mv_returned_by_turn", "8")
    assert all(r[0] not in {x[0] for x in net_change.ROWS} for r in net_change.GATE_ROWS
               if r[1] == "meren")
    cell = lambda v: {"rate": v, "ci95": [v - .2, v + .2], "n": 4000, "sd": 4.0}
    a = {"meren": {"mv_returned_by_turn": {"8": cell(8.0)}}}
    b = {"meren": {"mv_returned_by_turn": {"8": cell(9.5)}}}
    got = {r["measure"]: r for r in net_change.gate_rows(a, b)}
    assert got["mana value Meren returned by T8"]["verdict"] == "better"
    assert got["mana value Meren returned by T8"]["role"] == "gate"


@pytest.mark.regression
@requires_deck
def test_on_meren_a_returned_archon_drains_and_draws_and_a_maker_makes_no_arrival_token():
    """PROVED RED by removing the free-entry drain (Archon's returns read 0 damage) and the
    maker guard (Bitterbloom Bearer's return read a token on arrival)."""
    from manamap.pilot import goldfish
    R = goldfish.run("meren-recursion", iterations=600, seed=20261214, with_results=True,
                     quiet=True, _band=False)["_results"]
    log = [e for r in R for e in r["meren_return_log"] if e["to"] == "battlefield"]
    archon = [e for e in log if e["name"] == "Archon of Cruelty"]
    bearer = [e for e in log if e["name"] in ("Bitterbloom Bearer", "Jadar, Ghoulcaller of Nephalia")]
    assert len(archon) >= 20 and len(bearer) >= 20
    assert all(e["damage"] == 3 and e["cards"] == 1 for e in archon)
    assert all(e["tokens"] == 0 for e in bearer)
