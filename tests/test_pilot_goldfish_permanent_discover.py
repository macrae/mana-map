"""A permanent's discover (2026-12-08, gishath study 021): an entry's, Pantlaza's, Curator of
Sun's Creation's and a Hidden Cave's. Every behaviour test is PAIRED — the same hundred on the
same seeds, the card's own text live against the card blanked — and proved by removing the
line it tests: with the reader or the hook deleted, both arms read the same."""
import copy

import pytest

from manamap.pilot import goldfish
from manamap.pilot.goldfish_profiles import engine_profile

from conftest import requires_deck, requires_corpus

CARNOSAUR = ("Trample\nWhen this creature enters, discover 5.\n{2}{R}, Discard this card: It deals 3 "
             "damage to target creature or planeswalker.")
PANTLAZA = ("Whenever Pantlaza or another Dinosaur you control enters, you may discover X, where X "
            "is that creature's toughness. Do this only once each turn.")
CURATOR = ("Whenever you discover, discover again for the same value. This ability triggers only "
           "once each turn.")
NURSERY = ("This land enters tapped.\n{T}: Add {G}.\n{4}{G}, {T}, Sacrifice this land: Discover 4. "
           "Activate only as a sorcery. (Exile cards from the top of your library until you exile a "
           "nonland card with mana value 4 or less. Cast it without paying its mana cost or put it "
           "into your hand. Put the rest on the bottom in a random order.)")


def _eng(text, tl):
    return engine_profile({"oracle_text": text, "type_line": tl})


def test_the_four_shapes_are_read_and_a_death_is_not():
    assert _eng(CARNOSAUR, "Creature — Dinosaur")["etb_discover"] == {"n": 5, "cast_only": False}
    assert _eng("When this creature enters, if you cast it, discover 3.",
                "Creature — Human Artificer")["etb_discover"] == {"n": 3, "cast_only": True}
    assert _eng(PANTLAZA, "Legendary Creature — Dinosaur")["dino_enter_discover"] is True
    assert _eng(CURATOR, "Creature — Human Artificer")["discover_again"] is True
    cave = _eng(NURSERY, "Land — Cave")["cave_discover"]
    assert cave["n"] == 4 and cave["cost"] == 5 and cave["pips"] == [frozenset({"G"})]
    egg = _eng("Evolve\nWhen this creature dies, you may discover X, where X is its toughness.",
               "Creature — Dinosaur Egg")
    assert egg["etb_discover"] is None and not egg["dino_enter_discover"], "a death is dark"
    # a spell's discover keeps its own reader (`discover_n`), never this one
    assert _eng("Discover 4.", "Sorcery")["etb_discover"] is None


def _discovers(doc, **kw):
    fc = goldfish.run("gishath", doc=doc, iterations=800, seed=7, quiet=True, _band=False,
                      **kw)["metrics"].get("free_cast") or {}
    return fc.get("mean_free_casts", 0) + fc.get("mean_discover_to_hand", 0)


def _chimil():
    from manamap.pilot.common import load_deck_cards
    return copy.deepcopy(load_deck_cards("gishath", branch="chimil-v1"))


def _set_text(doc, name, text):
    hit = [c for c in doc["cards"] if c["name"] == name]
    assert hit, f"{name} left the list"
    for c in hit:
        c["oracle_text"] = text


def _swap_in(doc, out, card):
    from manamap.pilot import candidates
    assert any(c["name"] == out for c in doc["cards"]), f"{out} left the list"
    for c in doc["cards"]:
        if c["name"] == out:
            if int(c.get("quantity") or 1) > 1:
                c["quantity"] = int(c["quantity"]) - 1
            else:
                doc["cards"].remove(c)
            break
    doc["cards"].append(dict(candidates._resolve(card)))
    return doc


@pytest.mark.regression
@requires_deck
def test_an_entry_and_pantlaza_discover_off_the_deck_s_own_dinosaurs():
    """chimil-v1 runs Trumpeting Carnosaur and Pantlaza. Blank both: the discovers fall."""
    live = _chimil()
    off = _chimil()
    _set_text(off, "Trumpeting Carnosaur", "Trample")
    _set_text(off, "Pantlaza, Sun-Favored", "")
    assert _discovers(live) > _discovers(off) + 0.2, (_discovers(live), _discovers(off))


@pytest.mark.regression
@requires_deck
@requires_corpus
def test_curator_discovers_again():
    """Curator in for Knight of the Stampede on both arms; only its line differs."""
    live = _swap_in(_chimil(), "Knight of the Stampede", "Curator of Sun's Creation")
    off = copy.deepcopy(live)
    _set_text(off, "Curator of Sun's Creation", "")
    assert _discovers(live) > _discovers(off) + 0.05, (_discovers(live), _discovers(off))


@pytest.mark.regression
@requires_deck
@requires_corpus
def test_a_cave_is_sacrificed_for_a_discover_on_spare_mana():
    """Hidden Nursery in for a Forest on both arms; the blanked arm is a tapped Forest."""
    live = _swap_in(_chimil(), "Forest", "Hidden Nursery")
    off = copy.deepcopy(live)
    _set_text(off, "Hidden Nursery", "This land enters tapped.\n{T}: Add {G}.")
    assert _discovers(live) > _discovers(off), (_discovers(live), _discovers(off))
