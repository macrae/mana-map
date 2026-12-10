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


# ── a phone: touch only, a narrow screen ────────────────────────────────


@pytest.fixture()
def phone(browser, viz_server):
    context = browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True,
                                  is_mobile=True, device_scale_factor=2)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.goto(f"{viz_server}/viz/viewer/index.html?card={CARD.replace(' ', '%20')}")
    page.wait_for_selector("#list button[data-row]")
    page.wait_for_timeout(1800)                      # the arrival flight ends
    page.errors = errors
    yield page
    context.close()


def _box(page, selector):
    return page.evaluate("s => { const r = document.querySelector(s).getBoundingClientRect();"
                         " return [r.left, r.top, r.right, r.bottom]; }", selector)


def test_on_a_phone_the_card_is_a_sheet_below_the_sky(phone):
    left, top, right, bottom = _box(phone, "#drawer")
    assert (left, right, bottom) == (0, 390, 844), "the sheet does not span the bottom of the screen"
    assert 350 < top < 520, "the sheet leaves no sky, or is not showing"
    # Nothing a thumb needs is underneath it: the two sky buttons ride above the sheet.
    assert _box(phone, "#ctl")[3] <= top
    phone.tap("#grip")
    phone.wait_for_timeout(600)
    assert _box(phone, "#drawer")[1] < 150, "the grip did not make the sheet taller"


def test_on_a_phone_a_tap_looks_and_the_button_travels(phone):
    target = _state(phone)["row"]
    phone.tap("#list button[data-row]:nth-child(2)")
    got = _state(phone)
    assert got["name"] == target and got["stand"] == CARD
    assert not phone.is_visible("#tip"), "a hover card showed for a finger"
    phone.tap("#travel")
    assert _state(phone)["stand"] == target
    phone.tap("#back")
    assert _state(phone)["stand"] == CARD
    assert phone.errors == []


def _touch(session, kind, points):
    session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [
        {"x": x, "y": y, "id": i} for i, (x, y) in enumerate(points)]})


def test_on_a_phone_two_fingers_zoom_and_one_finger_pans_without_picking(phone):
    session = phone.context.new_cdp_session(phone)
    zoom = lambda: float(phone.evaluate("document.getElementById('sky').dataset.zoom"))  # noqa: E731
    before, y = zoom(), 280
    _touch(session, "touchStart", [(170, y), (220, y)])
    for spread in (20, 50, 80, 110):
        _touch(session, "touchMove", [(170 - spread, y), (220 + spread, y)])
    _touch(session, "touchEnd", [])
    phone.wait_for_timeout(300)
    assert zoom() > before * 1.5, "spreading two fingers did not zoom the sky"
    stood = _state(phone)
    _touch(session, "touchStart", [(200, y)])
    for dx in (20, 50, 90):
        _touch(session, "touchMove", [(200 + dx, y)])
    _touch(session, "touchEnd", [])
    phone.wait_for_timeout(300)
    assert _state(phone) == stood, "a one-finger drag picked or let go of a card"
    assert phone.errors == []


# ── the card of the day ─────────────────────────────────────────────────


def _arrive(browser, viz_server, query=""):
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.goto(f"{viz_server}/viz/viewer/index.html{query}")
    page.wait_for_selector("#list button[data-row]")
    got = page.evaluate("[document.getElementById('name').textContent, location.search,"
                        " document.getElementById('via').innerText]")
    return page, got


def test_a_bare_address_arrives_on_the_card_of_the_day_and_stays_bare(browser, viz_server):
    page, (name, search, via) = _arrive(browser, viz_server)
    assert name and "card of the day" in via.lower()
    assert search == "", "the address was rewritten, so a bookmark would pin today's card for ever"
    # Wander off, then ask for it again.
    page.click("#list button[data-row]:nth-child(2)")
    page.keyboard.press("Enter")
    assert page.inner_text("#name") != name
    page.click("#today")
    assert page.inner_text("#name") == name
    assert page.evaluate("document.querySelectorAll('#trail button').length") == 1
    page.close()


def test_one_date_gives_one_card_and_other_dates_give_others(browser, viz_server):
    names = {}
    for day in ("2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27", "2026-12-28", "2026-12-25"):
        page, (name, search, _) = _arrive(browser, viz_server, f"?day={day}")
        assert search == f"?day={day}"
        assert names.setdefault(day, name) == name, f"{day} gave two different cards"
        page.close()
    assert len(set(names.values())) == 5, f"five dates in a row repeated a card: {names}"


def test_a_link_to_a_card_wins_over_the_card_of_the_day(browser, viz_server):
    page, (name, _, via) = _arrive(browser, viz_server, f"?card={CARD.replace(' ', '%20')}")
    assert name == CARD and "card of the day" not in via.lower()
    page.close()
