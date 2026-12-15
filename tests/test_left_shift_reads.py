"""What the left-v1 hunt found unread (2026-12-14): persist and undying, "you may mill N", and a
tap that mills (Skull Prophet), with its policy under Meren's declaration."""
import pytest

from manamap.pilot.goldfish_profiles import dies_back_profile, mill_profile

from conftest import requires_deck


def _c(name, text, tl="Creature — Wolf"):
    return {"name": name, "type_line": tl, "oracle_text": text}


def test_persist_and_undying_are_read_from_the_keyword_not_from_a_grant():
    """PROVED RED by a line-anchored pattern (the corpus stores text without line breaks)."""
    assert dies_back_profile(_c("Young Wolf", "Undying (When this creature dies, if it had no "
                                "+1/+1 counters on it, return it ...)")) == "undying"
    assert dies_back_profile(_c("Kitchen Finks", "When this creature enters, you gain 2 life. "
                                "Persist (When this creature dies, if it had no -1/-1 ...)")) == "persist"
    assert dies_back_profile(_c("Rattleblaze Scarecrow", "This creature has persist as long as you "
                                "control a black creature. (When this creature dies, if it had no")) is None
    assert dies_back_profile(_c("Cauldron Haze", "Choose any number of target creatures. Each of "
                                "those creatures gains persist until end of turn.", "Instant")) is None


def test_a_may_mill_and_a_tap_mill_are_read():
    """PROVED RED by dropping `(?:you may )?` and `_TAP_MILL_RE`."""
    assert mill_profile(_c("Circle of the Land Druid", "When this creature enters, you may mill four "
                           "cards."))[0]["n"] == 4
    got = mill_profile(_c("Skull Prophet", "{T}: Add {B} or {G}.\n{T}: Mill two cards."))
    assert [(m["when"], m["n"]) for m in got] == [("tap", 2)]


@pytest.mark.regression
@requires_deck
def test_on_left_v1_young_wolf_comes_back_once_per_life():
    """PROVED RED by removing the dies-back return (no Young Wolf returns)."""
    from manamap.pilot import goldfish
    R = goldfish.run("meren-recursion", iterations=600, seed=7, with_results=True, quiet=True,
                     _band=False, branch="left-v1")["_results"]
    assert sum(r["dies_back_returns"].count("Young Wolf") for r in R) >= 60
    assert all(r["dies_back_returns"].count("Young Wolf") <= 3 * 10 for r in R)
