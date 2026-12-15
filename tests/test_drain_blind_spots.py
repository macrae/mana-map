"""Drains the goldfish did not read (2026-12-14, the curve-v1 pool): a target-opponent entry
drain (Vampire Sovereign), a devotion entry drain (Gray Merchant), a creature's own death drain
(Kokusho, Junji's drain mode), and the Meren pilot's Kokusho loop."""
import pytest

from manamap.pilot.goldfish_profiles import drain_profile, self_death_drain_profile

from conftest import requires_deck


def _c(name, text):
    return {"name": name, "type_line": "Creature — X", "oracle_text": text}


def test_a_target_opponent_entry_drain_reads_like_each_opponent():
    """PROVED RED by narrowing the entry regex back to `each opponent`."""
    d = drain_profile(_c("Vampire Sovereign", "Flying\nWhen this creature enters, target opponent "
                         "loses 3 life and you gain 3 life."))
    assert (d["drain_etb"], d["gain_etb"]) == (3, 3) and not d["unmodelled"]


def test_gray_merchant_drains_by_devotion_to_black():
    """PROVED RED by deleting `_ETB_DRAIN_DEVOTION_RE`'s read."""
    d = drain_profile(_c("Gray Merchant of Asphodel", "When this creature enters, each opponent "
                         "loses X life, where X is your devotion to black. You gain life equal to "
                         "the life lost this way."))
    assert d["drain_etb"] == 1 and d["devotion"] == frozenset({"B"})


def test_a_creatures_own_death_drain_is_read_and_another_creatures_is_not():
    """PROVED RED by removing `self_death_drain_profile` (Kokusho read None)."""
    assert self_death_drain_profile(_c("Kokusho, the Evening Star", "Flying\nWhen Kokusho dies, "
        "each opponent loses 5 life. You gain life equal to the life lost this way.")) == \
        {"drain": 5, "gain": 5}
    assert self_death_drain_profile(_c("Junji, the Midnight Sky", "When Junji dies, choose one — "
        "\n• Each opponent discards two cards and loses 2 life.\n• Put target non-Dragon creature "
        "card from a graveyard onto the battlefield under your control. You lose 2 life.")) == \
        {"drain": 2, "gain": 0}
    assert self_death_drain_profile(_c("Zulaport Cutthroat", "Whenever this creature or another "
        "creature you control dies, each opponent loses 1 life and you gain 1 life.")) is None
    assert self_death_drain_profile(_c("Faerie Bladecrafter", "When this creature dies, each "
        "opponent loses X life and you gain X life, where X is its power.")) is None


@pytest.mark.regression
@requires_deck
def test_meren_sacrifices_kokusho_when_she_can_return_it_tonight():
    """PROVED RED by removing `_pays_tonight`'s self-drain clause: Kokusho came back ~65 times in
    600 games, by mill alone."""
    from manamap.pilot import goldfish
    R = goldfish.run("meren-recursion", iterations=600, seed=20261214, with_results=True,
                     quiet=True, _band=False)["_results"]
    back = sum(1 for r in R for e in r["meren_return_log"] if e["name"].startswith("Kokusho"))
    assert back >= 150
