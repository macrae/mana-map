"""Browser behaviour: the public card viewer (viz/viewer/index.html).

What the viewer must DO, asserted from outside: boot on a card, keep looking apart from
travelling, draw a path, and talk to nobody but its own folder and Scryfall's pictures.
Wording, layout and timing are not tested here.
"""
from __future__ import annotations

from urllib.parse import urlparse

import pytest

pytestmark = pytest.mark.browser

CARD = "Blood Artist"


@pytest.fixture()
def viewer(browser, viz_server):
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors, hosts = [], set()
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: hosts.add(urlparse(r.url).netloc))
    # Card pictures are the one outside request; the test does not need them to arrive.
    page.route("**://*.scryfall.com/**", lambda route: route.abort())
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.goto(f"{viz_server}/viz/viewer/index.html?card={CARD.replace(' ', '%20')}")
    page.wait_for_function("document.getElementById('name').textContent.length > 0", timeout=30000)
    page.wait_for_selector("#list button[data-row]")
    page.errors, page.hosts, page.home = errors, hosts, urlparse(viz_server).netloc
    yield page
    page.close()


def _state(page):
    return page.evaluate("""() => ({
        name: document.getElementById('name').textContent,
        stand: new URLSearchParams(location.search).get('card'),
        steps: document.querySelectorAll('#trail button').length,
        row: document.querySelector('#list button[data-row]:nth-child(2) .nm').textContent })""")


def test_it_opens_on_the_card_in_the_address(viewer):
    got = _state(viewer)
    assert got["name"] == CARD and got["stand"] == CARD
    assert viewer.errors == []


def test_looking_at_a_neighbour_does_not_leave_the_card_you_stand_on(viewer):
    target = _state(viewer)["row"]
    viewer.click("#list button[data-row]:nth-child(2)")
    got = _state(viewer)
    assert got["name"] == target, "the drawer did not show the card that was clicked"
    assert got["stand"] == CARD and got["steps"] == 1, "one click moved the constellation"
    viewer.keyboard.press("Escape")
    assert _state(viewer)["name"] == CARD


def test_travelling_moves_and_adds_a_step_and_backspace_returns(viewer):
    target = _state(viewer)["row"]
    viewer.click("#list button[data-row]:nth-child(2)")
    viewer.keyboard.press("Enter")
    got = _state(viewer)
    assert got["stand"] == target and got["steps"] == 2
    viewer.keyboard.press("Backspace")
    got = _state(viewer)
    assert got["stand"] == CARD and got["steps"] == 1
    assert viewer.errors == []


def test_the_fan_note_and_the_mark_are_on_the_page_and_about_opens(viewer):
    assert viewer.is_visible("#made .mk") and viewer.is_visible("#fan")
    assert not viewer.is_visible("#about")
    viewer.click("#made .mk")
    assert "unofficial Fan Content" in viewer.inner_text("#about")
    viewer.keyboard.press("Escape")
    assert not viewer.is_visible("#about")
    assert _state(viewer)["stand"] == CARD, "closing About let go of the card"


def test_it_talks_only_to_its_own_folder_and_scryfall_and_keeps_nothing(viewer):
    viewer.click("[data-rel=combo]")
    viewer.wait_for_timeout(500)
    outside = {h for h in viewer.hosts if h != viewer.home}
    assert outside <= {"cards.scryfall.io"}, outside
    assert "cards.scryfall.io" in outside, "the card on screen asked for no picture"
    kept = viewer.evaluate("[localStorage.length, sessionStorage.length, document.cookie.length]")
    assert kept == [0, 0, 0]
