"""Build — the map's deck mode, and its three load-bearing assumptions.

`viz/js/build.js` overlays a loaded deck's 99 onto the card map. It was Deck Lens until
Deck Lens and Build Deck merged: they were halves of one activity, so a published deck
could be inspected but not edited, and a deck under construction had no roles, no curve and
no verified lines. The lens half is what this file guards. It does no
computation beyond a name -> row-index lookup and a role histogram, which is the point:
every figure it shows comes from the same tracked artifacts the deck page and the dossier
read. But that cheapness rests on three assumptions the browser cannot check for itself,
because a lookup miss there is silent — a card simply fails to light up.

1. Every deck card name resolves in `projection_2d.json`. Today all seven decks match
   exactly. A Scryfall rename or a hand-edited decklist would break that quietly.
2. Every role family in `card_roles.json` has a colour in the lens. A new family added to
   `ROLE_PATTERNS` would otherwise paint silently grey and vanish into `unclassified`.
3. `viz/index.html` loads the script, and its cache-bust matches the other viz scripts —
   a stale `?v=` is how a shipped fix fails to reach anyone.
"""

import json
import re

import pytest
from conftest import requires_data, requires_deck, requires_roles

from manamap.config import CARD_ROLES_PATH, DATA_DIR, DECKS_DIR, VIZ_DIR

#: The map is the card viewer (2026-12-10): `viz/map.html` hands it a deck as names, and a
#: name the viewer's card file does not hold is dropped from the figure.
VIEWER_CARDS = DATA_DIR / "viewer_cards.json"


#: A deck built for a card the corpus does not hold yet. The map cannot draw
#: what the pipeline has never seen, and the fix is `refresh-corpus` after the
#: set releases — not a fuzzy fallback in the lens. Named with its expiry so
#: the exemption cannot quietly outlive the reason.
NOT_YET_IN_CORPUS = {
    # Empty since the 2026-10-02 refresh brought Ingris Stingerquill (Reality
    # Fracture) in. Keep the mechanism: the next preview-season deck needs it.
}


@requires_data
@requires_deck
def test_every_deck_card_resolves_on_the_map():
    """The viewer matches by name with no fuzzy fallback; a miss is a card left out of the figure."""
    known = set(json.loads(VIEWER_CARDS.read_text(encoding="utf-8"))["n"])

    manifest_path = DECKS_DIR / "index.json"
    if not manifest_path.exists():
        pytest.skip("no deck manifest (run `manamap pilot build-index`)")
    slugs = [d["slug"] for d in json.loads(manifest_path.read_text(encoding="utf-8"))["decks"]]

    unmatched: dict[str, list[str]] = {}
    for slug in slugs:
        cards_path = DECKS_DIR / slug / "cards.json"
        if not cards_path.exists():
            continue
        names = [c["name"] for c in json.loads(cards_path.read_text(encoding="utf-8"))["cards"]]
        missing = sorted(n for n in names if n not in known)
        if slug in NOT_YET_IN_CORPUS:
            # Only the named card may be missing; the other 99 must resolve.
            assert missing == [NOT_YET_IN_CORPUS[slug].split(",")[0]], (slug, missing)
            continue
        if missing:
            unmatched[slug] = missing

    assert not unmatched, f"deck cards absent from viewer_cards.json: {unmatched}"


@requires_data
@requires_deck
def test_every_deck_names_a_commander_the_map_knows():
    """The deck link stands on the commander; a miss lands on the card of the day instead."""
    known = set(json.loads(VIEWER_CARDS.read_text(encoding="utf-8"))["n"])

    manifest_path = DECKS_DIR / "index.json"
    if not manifest_path.exists():
        pytest.skip("no deck manifest (run `manamap pilot build-index`)")

    from manamap.pilot import formats

    checked = 0
    for deck in json.loads(manifest_path.read_text(encoding="utf-8"))["decks"]:
        if deck["slug"] in NOT_YET_IN_CORPUS:
            continue
        # A 60-card format has no commander (`commander: null` in the manifest), and
        # Build draws no star for it — there is nothing to anchor, by the rules.
        if not formats.get(deck.get("format")).commanders:
            assert deck["commander"] is None, deck["slug"]
            continue
        checked += 1
        assert deck["commander"] in known, (
            f"{deck['slug']}: commander {deck['commander']!r} is not on the map"
        )
    assert checked >= 1


def test_deck_html_busts_its_own_assets():
    """`deck.html` had NO test on its two `?v=` bumps — grep for `deck-view.js`
    across `tests/` returned zero before this.

    `index.html` has had one since the day a mismatched pair let `build.js` call a
    stale `mana-map.js`. The dossier is the page that just grew from nine artifact
    fetches to fifteen, including `info.json`, which is composed from every other
    artifact — the surface where a stale script serves a confidently wrong deck is
    now larger here than there.
    """
    import re
    from pathlib import Path

    html = (Path(__file__).resolve().parents[1] / "viz" / "deck.html").read_text()
    busts = dict(re.findall(r'(?:src|href)="(?:js|css)/([\w-]+)\.(?:js|css)\?v=(\d+)"', html))
    # `shell` joined when the navigation strip became shared across all three
    # surfaces. `session` joined when the library drawer did: the strip can COUNT
    # the library out of localStorage, but taking a card back out is a write, and
    # only Session may write. Both are dependency-free and carry no data.
    # `api` joined when the dossier gained the Measure buttons: a local server
    # can RUN the deterministic measurements, and a static host cannot — the
    # page has to know which one it is being. `page-state` joined with the beacon
    # that tells Jarvis which deck is open (PRD v2 Step 7).
    # `context-md` joined with the Deck Context panel (PRD v2), which renders through it.
    # `decklist` joined with "Copy for Moxfield": on a static host the page parses
    # `decklist.txt` and renders it as `deck-export` would.
    # `deck-edit` joined when Build's editing came to this page (2026-12-10).
    assert set(busts) == {"deck-view", "context-md", "tokens", "shell", "session", "api",
                          "page-state", "decklist", "printings", "deck-edit"}, busts
    assert all(int(v) > 0 for v in busts.values())


def test_deck_html_loads_the_dossier_script():
    from pathlib import Path
    html = (Path(__file__).resolve().parents[1] / "viz" / "deck.html").read_text()
    assert 'src="js/deck-view.js?v=' in html
    assert 'href="css/tokens.css?v=' in html


# ── The dossier's nine sections ──────────────────────────────────────────


def _dossier_array():
    """The `DOSSIER` literal out of `deck-view.js`, parsed as data."""
    import ast
    import re
    from pathlib import Path

    js = (Path(__file__).parent.parent / "viz/js/deck-view.js").read_text()
    m = re.search(r"var DOSSIER = (\[.*?\n  \]);", js, re.S)
    assert m, "the DOSSIER literal moved or changed shape"
    # The literal is deliberately plain data — arrays of strings, no
    # expressions, no concatenation — which is what makes it parseable at all.
    # `ast.literal_eval` reads JS single-quoted strings as Python ones.
    raw = re.sub(r"//[^\n]*", "", m.group(1))
    return [list(row) for row in ast.literal_eval(raw)]


def test_the_dossier_sections_match_the_python_registry():
    """PYTHON OWNS THE ORDER, and the browser transcribes it.

    The section order used to be an anonymous array literal inside `render()`
    with no statement of it anywhere — so "what sections does the deck page
    have, and why that order" was answerable only by reading the assembly line.
    It now lives in `page_spec.DOSSIER_SECTIONS` beside the manual's own
    registry, and this is what stops the transcription drifting: the same
    contract `decklist.js` lives under against the Python parser.
    """
    from manamap.pilot.page_spec import DOSSIER_SECTIONS

    js = _dossier_array()
    assert len(js) == len(DOSSIER_SECTIONS), (
        f"the browser has {len(js)} sections, Python has "
        f"{len(DOSSIER_SECTIONS)}")
    for got, want in zip(js, DOSSIER_SECTIONS):
        assert got[0] == want[0], f"order differs: {got[0]} vs {want[0]}"
        assert got[1] == want[1], f"{got[0]}: title differs"
        assert got[2] == want[2], f"{got[0]}: promise differs"
        assert list(got[3]) == list(want[3]), f"{got[0]}: tiers differ"


def test_the_brief_is_first_and_the_instruments_are_last():
    """The order is the argument, so it is asserted rather than assumed (2026-11-22):
    what the deck is and how it wins, then how to play it, then the cards, then the
    record, and the instruments last — they report, they never rule, and a page
    that opened on a goldfish figure said otherwise for a year."""
    from manamap.pilot.page_spec import DOSSIER_IDS

    assert DOSSIER_IDS[:2] == ["brief", "play"]
    assert DOSSIER_IDS[-1] == "instruments"
    assert DOSSIER_IDS.index("play") < DOSSIER_IDS.index("record") < DOSSIER_IDS.index("instruments")


def test_every_dossier_section_grants_a_tier_it_can_actually_mint():
    """`tiers` is what a section GRANTS, not what it mentions — `page_spec`'s
    own rule. A section that grants `verified` may mint a check-mark claim; one
    that does not may still discuss a verified line."""
    from manamap.pilot.page_spec import DOSSIER_SECTIONS

    known = {"verified", "data", "coach"}
    for sid, _title, promise, tiers in DOSSIER_SECTIONS:
        assert tiers, f"{sid} grants nothing — every section declares a tier"
        assert set(tiers) <= known, f"{sid}: {tiers}"
        assert len(promise) > 25, f"{sid} has no usable promise"
    grants = {s[0]: set(s[3]) for s in DOSSIER_SECTIONS}
    # The instruments report; nothing in that chapter is an opinion or a proof.
    assert grants["instruments"] == {"data"}
    # Only the cards chapter, where the verified lines live, may mint a check mark.
    assert [k for k, v in grants.items() if "verified" in v] == ["cards"]
    # The handbook chapter is coaching over data, never a proof.
    assert "verified" not in grants["play"] and "coach" in grants["play"]
