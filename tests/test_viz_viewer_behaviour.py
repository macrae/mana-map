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

# The page turns every flight, fade and layout animation off when the browser asks for
# reduced motion, so the tests ask for it and never sleep: a wait is `_settle`, which
# returns when no camera move is running, the figure's layout is at rest, and two frames
# have been drawn. (Fixed sleeps were wrong on a loaded machine and slow on a quiet one.)
STILL = {"reduced_motion": "reduce"}
_SETTLED = """() => new Promise(done => {
  const moving = () => !!d3.active(document.getElementById('sky'))
    || (typeof mol !== 'undefined' && mol && mol.sim && mol.sim.alpha() > mol.sim.alphaMin() && !matchMedia('(prefers-reduced-motion: reduce)').matches);
  const look = () => moving() ? setTimeout(look, 25)
    : requestAnimationFrame(() => requestAnimationFrame(() => done(true)));
  look();
})"""


def _settle(page):
    page.evaluate(_SETTLED)


@pytest.fixture()
def viewer(browser, viz_server):
    page = browser.new_page(viewport={"width": 1440, "height": 900}, **STILL)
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
    _settle(viewer)
    outside = {h for h in viewer.hosts if h != viewer.home}
    assert outside <= {"cards.scryfall.io"}, outside
    assert "cards.scryfall.io" in outside, "the card on screen asked for no picture"
    kept = viewer.evaluate("[localStorage.length, sessionStorage.length, document.cookie.length]")
    assert kept == [0, 0, 0]


# ── a phone: touch only, a narrow screen ────────────────────────────────


@pytest.fixture()
def phone(browser, viz_server):
    context = browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True,
                                  is_mobile=True, device_scale_factor=2, **STILL)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.goto(f"{viz_server}/viz/viewer/index.html?card={CARD.replace(' ', '%20')}")
    page.wait_for_selector("#list button[data-row]")
    _settle(page)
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
    _settle(phone)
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
    _settle(phone)
    assert zoom() > before * 1.5, "spreading two fingers did not zoom the sky"
    stood = _state(phone)
    _touch(session, "touchStart", [(200, y)])
    for dx in (20, 50, 90):
        _touch(session, "touchMove", [(200 + dx, y)])
    _touch(session, "touchEnd", [])
    _settle(phone)
    assert _state(phone) == stood, "a one-finger drag picked or let go of a card"
    assert phone.errors == []


# ── the card of the day ─────────────────────────────────────────────────


def _arrive(browser, viz_server, query=""):
    page = browser.new_page(viewport={"width": 1440, "height": 900}, **STILL)
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.goto(f"{viz_server}/viz/viewer/index.html{query}")
    page.wait_for_selector("#list button[data-row]")
    got = page.evaluate("[document.getElementById('name').textContent, location.search,"
                        " document.getElementById('via').innerText]")
    return page, got


def test_a_bare_address_opens_on_the_whole_sky_and_today_gives_the_days_card(browser, viz_server):
    """No card in the address: nothing is selected and the address stays bare. Today
    goes to the day's card, the same one each time it is asked, without pinning it in
    the address."""
    page = browser.new_page(viewport={"width": 1440, "height": 900}, **STILL)
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.goto(f"{viz_server}/viz/viewer/index.html")
    page.wait_for_function("document.getElementById('boot').classList.contains('out')")
    _settle(page)
    assert page.evaluate("document.body.classList.contains('held')") is False
    assert page.evaluate("document.getElementById('drawer').classList.contains('on')") is False
    assert page.evaluate("location.search") == ""
    page.click("#today")
    page.wait_for_selector("#list button[data-row]")
    name = page.inner_text("#name")
    assert name and page.evaluate("location.search") == ""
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


# ── the way between two cards ───────────────────────────────────────────

FAR = "Llanowar Elves"


def _reads_alike_graph():
    """The undirected "reads alike" graph, from the files the viewer loads."""
    import json

    import numpy as np

    from manamap import config
    names = json.loads(config.VIEWER_CARDS_PATH.read_text(encoding="utf-8"))["n"]
    buf = config.NEIGHBOURS_BIN_PATH.read_bytes()
    n, k = int.from_bytes(buf[8:12], "little"), int.from_bytes(buf[12:14], "little")
    sim = np.frombuffer(buf, dtype="<u2", count=n * k, offset=64).reshape(n, k)
    links = [set() for _ in range(n)]
    for i in range(n):
        for j in sim[i]:
            if j != 0xFFFF:
                links[i].add(int(j))
                links[int(j)].add(i)
    return {name: i for i, name in enumerate(names)}, links


def _hops(links, start, goal):
    from collections import deque
    seen, queue = {start: 0}, deque([start])
    while queue:
        u = queue.popleft()
        if u == goal:
            return seen[u]
        for v in links[u]:
            if v not in seen:
                seen[v] = seen[u] + 1
                queue.append(v)
    return None


def _trail(page):
    return page.evaluate("document.getElementById('sky').dataset.trail").split("|")


def _search(page, name):
    page.click("#q")
    page.keyboard.type(name)
    page.wait_for_function("document.querySelectorAll('#hits button').length > 0")
    page.keyboard.press("Enter")
    page.wait_for_function("n => document.getElementById('name').textContent === n", arg=name)


def test_the_way_is_a_shortest_chain_in_which_each_card_reads_like_the_next(viewer):
    _search(viewer, FAR)
    assert _trail(viewer) == [CARD, FAR], "a search is a jump until the way is asked for"
    viewer.click("#way")
    way = _trail(viewer)
    assert way[0] == CARD and way[-1] == FAR and len(way) > 2
    rows, links = _reads_alike_graph()
    for a, b in zip(way, way[1:]):
        assert rows[b] in links[rows[a]], f"{a} -> {b} is not a reads-alike line"
    assert len(way) - 1 == _hops(links, rows[CARD], rows[FAR]), "there is a shorter way"
    assert _state(viewer)["stand"] == FAR
    assert not viewer.is_visible("#way"), "the way is shown; there is no jump left to replace"
    # The route is a path like any other: it can be walked back a card at a time.
    viewer.keyboard.press("Backspace")
    assert _state(viewer)["stand"] == way[-2]
    assert viewer.errors == []


def _look_at_a_far_star(page):
    """Zoom out until the sky is dense, then click it: some card no line leads to."""
    page.mouse.move(420, 450)
    page.mouse.wheel(0, 3000)
    _settle(page)
    for x, y in ((420, 450), (520, 380), (360, 520), (600, 470), (300, 420)):
        page.mouse.click(x, y)
        if page.is_visible("#walk"):
            return page.inner_text("#name")
        page.keyboard.press("Escape") if page.is_visible("#travel") else None
    raise AssertionError("no click on the sky found a card to walk to")


def test_a_neighbour_is_travelled_to_and_a_far_card_is_walked_to_or_jumped_to(viewer):
    """Looking at a card, the main button goes along the line when one leads there, and by
    the route when none does; the jump is still offered."""
    viewer.click("#list button[data-row]:nth-child(2)")
    assert viewer.is_visible("#travel") and not viewer.is_visible("#walk")
    viewer.keyboard.press("Escape")
    far = _look_at_a_far_star(viewer)
    assert far != CARD and viewer.is_visible("#jump")
    assert _trail(viewer) == [CARD], "looking moved the path"
    viewer.click("#walk")
    way = _trail(viewer)
    rows, links = _reads_alike_graph()
    assert way[0] == CARD and way[-1] == far
    assert len(way) - 1 == _hops(links, rows[CARD], rows[far])
    for a, b in zip(way, way[1:]):
        assert rows[b] in links[rows[a]], f"{a} -> {b} is not a reads-alike line"
    assert viewer.errors == []


def test_jump_goes_straight_there(viewer):
    far = _look_at_a_far_star(viewer)
    viewer.click("#jump")
    assert _trail(viewer) == [CARD, far]
    assert viewer.is_visible("#way"), "a jump can still be replaced by the way"


# ── filters ─────────────────────────────────────────────────────────────


def _blue_instants():
    """Counted from the card file, not by the page: blue cards whose type line says Instant."""
    import json

    from manamap import config
    doc = json.loads(config.VIEWER_CARDS_PATH.read_text(encoding="utf-8"))
    return [n for n, c, t in zip(doc["n"], doc["c"], doc["t"]) if c == "U" and "Instant" in t.split(" — ")[0]]


def _matching(page):
    return int(page.evaluate("document.getElementById('sky').dataset.matching"))


def test_a_filter_counts_what_the_card_file_holds_and_rides_in_the_address(viewer):
    total = _matching(viewer)
    viewer.click("#filt")
    viewer.click("#fpanel [data-g=c] [data-v=U]")
    blue = _matching(viewer)
    viewer.click("#fpanel [data-g=t] [data-v=Instant]")
    want = _blue_instants()
    assert _matching(viewer) == len(want) and 0 < len(want) < blue < total
    assert "f=c.U_t.Instant" in viewer.evaluate("location.search")
    assert CARD.replace(" ", "+") in viewer.evaluate("location.search"), "the filter dropped the card from the address"
    # Two choices in one group widen; they do not narrow.
    viewer.click("#fpanel [data-g=t] [data-v=Sorcery]")
    assert _matching(viewer) > len(want)
    viewer.click("#fclear")
    assert _matching(viewer) == total and "f=" not in viewer.evaluate("location.search")
    assert viewer.errors == []


def test_under_a_filter_search_somewhere_and_a_click_reach_only_its_cards(browser, viz_server):
    page, (name, search, _) = _arrive(browser, viz_server, f"?card={CARD.replace(' ', '%20')}&f=c.U_t.Instant")
    want = _blue_instants()
    names = set(want)                      # a few joke cards share one name across several rows
    assert name == CARD, "a filter must not stop a link to a card outside it"
    assert _matching(page) == len(want), "the address's filter was not applied on arrival"
    # Search: a card outside the filter is not offered; one inside is.
    page.click("#q")
    page.keyboard.type("Llanowar Elves")
    page.wait_for_selector("#hits.on")
    assert page.evaluate("document.querySelectorAll('#hits button').length") == 0
    page.fill("#q", "Counterspell")
    page.wait_for_function("document.querySelectorAll('#hits button').length > 0")
    offered = page.evaluate("[...document.querySelectorAll('#hits .nm')].map(e => e.textContent)")
    assert offered and set(offered) <= names
    page.keyboard.press("Escape")
    # Take me somewhere, three times: always inside the filter.
    for _ in range(3):
        page.click("#lucky")
        assert page.inner_text("#name") in names
    # The whole sky, then clicks on it: whatever is picked is inside the filter.
    page.click("#home")
    _settle(page)
    picked = []
    for x, y in ((340, 200), (450, 590), (960, 120), (640, 240), (500, 500)):
        page.mouse.click(x, y)
        if page.evaluate("document.body.classList.contains('held')"):
            picked.append(page.inner_text("#name"))
            page.keyboard.press("Escape")
            page.keyboard.press("Escape")
    assert picked, "no click on the filtered sky picked a card"
    assert set(picked) <= names, f"a click picked a card outside the filter: {set(picked) - names}"
    page.close()


# ── the polish pass: shared names, copy link, framing, the kindest route ─


def test_a_link_reaches_each_card_that_shares_a_name(browser, viz_server):
    """A few dozen names belong to several cards. `~2` names the second; the address a card
    writes for itself opens that same card."""
    import json
    from collections import Counter

    from manamap import config
    doc = json.loads(config.VIEWER_CARDS_PATH.read_text(encoding="utf-8"))
    name = next(n for n, k in Counter(doc["n"]).items() if k > 1)
    texts = [o for n, o in zip(doc["n"], doc["o"]) if n == name]
    assert len(set(texts)) > 1, "the fixture needs same-named cards that read differently"
    seen = []
    for at in range(len(texts)):
        suffix = "" if at == 0 else f"~{at + 1}"
        page, (got, search, _) = _arrive(browser, viz_server, "?card=" + (name + suffix).replace(" ", "%20"))
        assert got == name
        seen.append(page.inner_text("#oracle"))
        again, (_, _, _) = _arrive(browser, viz_server, search)        # the address it wrote
        assert again.inner_text("#oracle") == seen[-1], "a card's own address opened a different card"
        page.close()
        again.close()
    assert seen == texts


def test_copy_link_copies_the_card_in_the_drawer_with_the_filter(browser, viz_server):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, **STILL)
    ctx.grant_permissions(["clipboard-read", "clipboard-write"])
    page = ctx.new_page()
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.goto(f"{viz_server}/viz/viewer/index.html?card={CARD.replace(' ', '%20')}&f=m.2")
    page.wait_for_selector("#list button[data-row]")
    page.click("#list button[data-row]:nth-child(2)")              # look at a neighbour
    looked = page.inner_text("#name")
    assert looked != CARD
    page.click("#share")
    page.wait_for_function("document.getElementById('share').textContent === 'Copied'")
    link = page.evaluate("navigator.clipboard.readText()")
    assert link.startswith(viz_server) and "f=m.2" in link
    opened = ctx.new_page()
    opened.route("**://*.scryfall.io/**", lambda route: route.abort())
    opened.goto(link)
    opened.wait_for_selector("#list button[data-row]")
    assert opened.inner_text("#name") == looked, "the link opened the card stood on, not the one shown"
    ctx.close()


@pytest.mark.parametrize("relation", ["similar", "synergy"])
def test_the_view_fits_everything_the_card_is_drawn_with(viewer, relation):
    """Standing on a card, the whole figure is in view, however far its partners sit:
    the view zooms out to fit them and none is left off the edge."""
    viewer.click(f"[data-rel={relation}]")
    _settle(viewer)
    assert viewer.locator("#list button[data-row]").count() >= 6, "the fixture card has too few partners"
    assert viewer.evaluate("document.getElementById('sky').dataset.off") == "0"


def test_a_clicked_combo_is_the_figure_drawn(viewer):
    import json

    from manamap import config
    doc = json.loads(config.COMBO_INDEX_PATH.read_text(encoding="utf-8"))
    tops = [doc["combos"][ix][1] for ix in doc["by_card"][CARD]["top"]]
    figure = "document.getElementById('sky').dataset.figure"
    viewer.click("[data-rel=combo]")
    viewer.wait_for_selector("#list .combo.on")
    viewer.wait_for_function("document.getElementById('sky').dataset.figure")
    assert set(viewer.evaluate(figure).split("|")) == set(tops[0]), "the first combo is drawn to begin with"
    at = next(i for i, c in enumerate(tops) if set(c) != set(tops[0]))
    viewer.click(f"#list .combo[data-c='{at}']", position={"x": 4, "y": 6})
    viewer.mouse.move(400, 450)                # off the list: the figure must stay, not only while hovered
    _settle(viewer)
    assert set(viewer.evaluate(figure).split("|")) == set(tops[at])
    assert viewer.evaluate("document.querySelector('#list .combo.on').dataset.c") == str(at)
    assert viewer.inner_text("#name") == CARD and _trail(viewer) == [CARD], "drawing a combo moved you"
    assert viewer.errors == []


def test_among_equally_short_ways_the_one_with_the_shortest_steps_is_taken(viewer):
    import json

    import numpy as np

    from manamap import config
    _search(viewer, FAR)
    viewer.click("#way")
    way = _trail(viewer)
    rows, links = _reads_alike_graph()
    xy = np.array(json.loads(config.SKY_PATH.read_text(encoding="utf-8"))["xy"]).reshape(-1, 2)
    step = lambda a, b: float(((xy[a] - xy[b]) ** 2).sum())                     # noqa: E731
    took = sum(step(rows[a], rows[b]) for a, b in zip(way, way[1:]))
    # The least possible, by levels out from the far end.
    goal, level, frontier = rows[FAR], {rows[FAR]: 0}, [rows[FAR]]
    best = {goal: 0.0}
    while rows[CARD] not in level:
        nxt = []
        for u in frontier:
            for v in links[u]:
                if v not in level:
                    level[v] = level[u] + 1
                    nxt.append(v)
        for v in nxt:
            best[v] = min(step(v, u) + best[u] for u in links[v] if level.get(u) == level[v] - 1)
        frontier = nxt
    assert took <= best[rows[CARD]] * 1.0001, f"a kinder way exists: {took:.1f} against {best[rows[CARD]]:.1f}"


def test_the_hover_card_is_as_large_as_the_drawer_card_and_clear_of_the_drawer(viewer):
    """Hovering a name in the list shows its card at reading size, beside the drawer."""
    viewer.hover("#list button[data-row]:nth-child(4)")
    viewer.wait_for_function("document.getElementById('tip').classList.contains('on')")
    name = viewer.inner_text("#list button[data-row]:nth-child(4) .nm")
    tip, art, drawer = viewer.evaluate("""['tip', 'art', 'drawer'].map(id => {
        const r = document.getElementById(id).getBoundingClientRect(); return [r.left, r.right, r.width, r.top, r.bottom]; })""")
    assert viewer.inner_text("#tip .nm") == name
    assert tip[2] >= art[2] * 0.95, f"the hover card is {tip[2]} wide beside a {art[2]} drawer card"
    assert tip[1] <= drawer[0], "the hover card covers the drawer"
    assert tip[0] >= 0 and tip[3] >= 0 and tip[4] <= 900, "the hover card runs off the window"
    assert viewer.inner_text("#name") == CARD, "hovering changed the card in the drawer"
    viewer.mouse.move(720, 40)                 # onto the search bar: off the list and off the sky
    viewer.wait_for_function("!document.getElementById('tip').classList.contains('on')")


# ── the web among a card's neighbours ───────────────────────────────────


def test_the_web_bonds_the_neighbours_that_list_each_other(viewer):
    """Beyond the spokes, two neighbours are bonded when either lists the other, and the
    bond is marked mutual when both do. Computed here from the file, not by the page."""
    import numpy as np

    from manamap import config
    buf = config.NEIGHBOURS_BIN_PATH.read_bytes()
    n, k = int.from_bytes(buf[8:12], "little"), int.from_bytes(buf[12:14], "little")
    sim = np.frombuffer(buf, dtype="<u2", count=n * k, offset=64).reshape(n, k)
    rows, _ = _reads_alike_graph()
    here = rows[CARD]
    lit = [int(j) for j in sim[here] if j != 0xFFFF]
    want = set()
    for i, a in enumerate(lit):
        for b in lit[i + 1:]:
            ab, ba = b in sim[a], a in sim[b]
            if ab or ba:
                want.add(f"{min(a, b)}-{max(a, b)}" + ("=" if ab and ba else ""))
    got = set(viewer.evaluate("document.getElementById('sky').dataset.web").split("|"))
    assert got == want and len(want) >= 10
    assert any(w.endswith("=") for w in want) and any(not w.endswith("=") for w in want)
    viewer.click("[data-rel=combo]")
    assert viewer.evaluate("document.getElementById('sky').dataset.web") == "", "the combo tab draws its own figure"


# ── the molecule: drilling into a set of cards ──────────────────────────


def _bonds_in_python(rows, k, tau):
    """The bond rule, from the embedding file: inside the set each card reaches for its k
    nearest, and a pair is bonded when either reached for the other and they are tau alike."""
    import numpy as np

    from manamap import config
    from manamap.export import viewer_embedding
    e = viewer_embedding.unpack(config.VIEWER_EMBEDDING_PATH.read_bytes())["rows"][rows].astype(np.float64)
    length = np.sqrt((e * e).sum(axis=1))
    cos = (e @ e.T) / np.outer(length, length)
    want = set()
    for i in range(len(rows)):
        order = sorted((j for j in range(len(rows)) if j != i), key=lambda j: (-cos[i, j], j))
        for j in order[:k]:
            if cos[i, j] < tau:
                break
            want.add(f"{min(rows[i], rows[j])}-{max(rows[i], rows[j])}")
    return want


def _mol(page, key):
    return page.evaluate(f"document.getElementById('mol').dataset.{key}")


def _drill(page):
    page.click("#drill")
    page.wait_for_function("document.getElementById('mol').dataset.bonds")


def _neighbour_rows(name, steps):
    rows, _ = _reads_alike_graph()
    import numpy as np

    from manamap import config
    buf = config.NEIGHBOURS_BIN_PATH.read_bytes()
    n, k = int.from_bytes(buf[8:12], "little"), int.from_bytes(buf[12:14], "little")
    sim = np.frombuffer(buf, dtype="<u2", count=n * k, offset=64).reshape(n, k)
    seen, edge = [rows[name]], [rows[name]]
    for _ in range(steps):
        nxt = []
        for r in edge:
            for j in sim[r]:
                if j != 0xFFFF and int(j) not in seen:
                    seen.append(int(j))
                    nxt.append(int(j))
        edge = nxt
    return seen


def test_drilling_into_a_card_bonds_its_neighbourhood_by_the_rule(viewer):
    fetched = []
    viewer.on("request", lambda r: fetched.append(r.url.rsplit("/", 1)[-1]))
    _drill(viewer)
    rows = [int(r) for r in _mol(viewer, "rows").split("|")]
    assert rows == _neighbour_rows(CARD, 1) and len(rows) == 13
    got = set(_mol(viewer, "bonds").split("|"))
    assert got == _bonds_in_python(rows, 3, 0.9) and len(got) >= 12
    assert [f for f in fetched if not f.endswith(".jpg") and "?" not in f] == ["viewer_embedding.bin"], (
        "drilling fetched more than the embedding")
    # The two controls. Fewer bonds per card, or a higher bar, only ever removes bonds.
    viewer.click("#molbar [data-c=k] [data-v='1']")
    one = set(_mol(viewer, "bonds").split("|"))
    assert one == _bonds_in_python(rows, 1, 0.9) and one < got
    viewer.click("#molbar [data-c=k] [data-v='6']")
    viewer.evaluate("""() => { const s = document.getElementById('moltau'); s.value = 0.96;
                               s.dispatchEvent(new Event('input', { bubbles: true })); }""")
    tight = set(filter(None, _mol(viewer, "bonds").split("|")))
    loose = _bonds_in_python(rows, 6, 0.9)
    assert tight == _bonds_in_python(rows, 6, 0.96) and tight < loose
    # Reach: their neighbours too.
    viewer.click("#molbar [data-c=reach] [data-v='2']")
    viewer.wait_for_function("document.getElementById('mol').dataset.rows.split('|').length > 13")
    wide = [int(r) for r in _mol(viewer, "rows").split("|")]
    assert wide == _neighbour_rows(CARD, 2)
    assert set(filter(None, _mol(viewer, "bonds").split("|"))) == _bonds_in_python(wide, 6, 0.96), (
        "changing the reach lost the controls")
    assert viewer.errors == []


def test_the_molecule_closes_back_to_the_sky_where_you_stood(viewer):
    _drill(viewer)
    assert viewer.evaluate("document.body.classList.contains('drilled')")
    viewer.keyboard.press("Escape")
    assert not viewer.evaluate("document.body.classList.contains('drilled')")
    assert viewer.inner_text("#name") == CARD and _trail(viewer) == [CARD], "Escape left the card"
    _drill(viewer)
    viewer.click("#molback")
    assert not viewer.evaluate("document.body.classList.contains('drilled')")


def test_in_the_molecule_a_click_looks_and_a_second_click_travels_out(viewer):
    _drill(viewer)
    _settle(viewer)
    found = None
    for y in range(110, 680, 14):
        for x in range(120, 1000, 14):
            viewer.mouse.move(x, y)
            if viewer.evaluate("document.getElementById('tip').classList.contains('on')"):
                found = (x, y, viewer.inner_text("#tip .nm"))
                break
        if found:
            break
    assert found, "no card of the molecule was found under the pointer"
    x, y, name = found
    assert name != CARD
    viewer.mouse.click(x, y)
    assert viewer.inner_text("#name") == name and _trail(viewer) == [CARD], "a click travelled"
    assert viewer.evaluate("document.body.classList.contains('drilled')")
    viewer.mouse.click(x, y)
    viewer.wait_for_function("!document.body.classList.contains('drilled')")
    assert _trail(viewer)[-1] == name and _trail(viewer)[0] == CARD
    assert viewer.errors == []


def test_an_embedding_from_another_matrix_is_refused(browser, viz_server):
    """Bonds from one space beside neighbour lists from another would contradict each other."""
    from manamap import config
    blob = bytearray(config.VIEWER_EMBEDDING_PATH.read_bytes())
    blob[16] ^= 0xFF                                               # one byte of the stamp
    page = browser.new_page(viewport={"width": 1440, "height": 900}, **STILL)
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.route("**/viewer_embedding.bin", lambda route: route.fulfill(body=bytes(blob), content_type="application/octet-stream"))
    page.goto(f"{viz_server}/viz/viewer/index.html?card={CARD.replace(' ', '%20')}")
    page.wait_for_selector("#list button[data-row]")
    with page.expect_response("**/viewer_embedding.bin"):
        page.click("#drill")
    _settle(page)
    assert not page.evaluate("document.body.classList.contains('drilled')"), "a mismatched embedding was drawn"
    page.close()


# ── anything that can be listed can be drilled ──────────────────────────


def _card_file():
    import json

    from manamap import config
    return json.loads(config.VIEWER_CARDS_PATH.read_text(encoding="utf-8"))


def _wait_drilled(page):
    page.wait_for_function("document.getElementById('mol').dataset.bonds")
    return [int(r) for r in _mol(page, "rows").split("|")]


def test_a_set_is_drilled_by_searching_its_name_and_its_link_reopens_it(browser, viz_server):
    doc = _card_file()
    from collections import Counter
    sizes = Counter(doc["s"])
    # The newest set of a workable size: a release, as a visitor would look for it.
    code = max((c for c in doc["meta"]["sets"] if 40 <= sizes[c] <= 300), key=lambda c: doc["meta"]["sets"][c][1])
    name = doc["meta"]["sets"][code][0]
    want = [i for i, s in enumerate(doc["s"]) if s == code]
    page, _ = _arrive(browser, viz_server, f"?card={CARD.replace(' ', '%20')}")
    page.click("#q")
    page.keyboard.type(name)
    act = page.locator(f"#hits button[data-drill='set:{code}']")
    act.wait_for()
    assert f"{len(want)} cards" in act.inner_text()
    assert f"{sum(doc['nw'][i] for i in want)} new" in act.inner_text()
    act.dispatch_event("mousedown")
    rows = _wait_drilled(page)
    assert sorted(rows) == want
    assert page.inner_text("#moltitle") == name
    assert set(_mol(page, "bonds").split("|")) == _bonds_in_python(rows, 3, 0.8), "a mixed set starts at the lower bar"
    assert page.inner_text("#name") == CARD, "drilling a set moved you off your card"
    link = page.evaluate("location.href")
    assert f"d=set%3A{code}" in link
    again = browser.new_page(viewport={"width": 1440, "height": 900}, **STILL)
    again.route("**://*.scryfall.io/**", lambda route: route.abort())
    again.goto(link)
    assert sorted(_wait_drilled(again)) == want, "the link did not reopen the drilled set"
    again.keyboard.press("Escape")
    assert "&d=" not in again.evaluate("location.search"), "closing left the drill in the address"
    page.close()
    again.close()


def test_the_filter_a_search_and_the_path_are_each_drilled(browser, viz_server):
    doc = _card_file()
    page, _ = _arrive(browser, viz_server, f"?card={CARD.replace(' ', '%20')}&f=c.U_t.Instant_m.1")
    want = [i for i, (c, t, m) in enumerate(zip(doc["c"], doc["t"], doc["m"]))
            if c == "U" and "Instant" in t.split(" — ")[0] and int(m or 0) == 1]
    assert 20 < len(want) <= 400, "the fixture filter must fit in one figure"
    page.click("#filt")
    page.click("#fdrill")
    assert sorted(_wait_drilled(page)) == want
    assert "d=filter" in page.evaluate("location.search")
    page.keyboard.press("Escape")
    page.click("#filt")
    page.click("#fclear")
    assert not page.is_visible("#fdrill"), "with no filter there is nothing to drill"
    page.keyboard.press("Escape")
    # A search by what cards say.
    page.click("#q")
    page.keyboard.type("exile target creature")
    act = page.locator("#hits button[data-drill^='q:']")
    act.wait_for()
    act.dispatch_event("mousedown")
    rows = _wait_drilled(page)
    assert len(rows) > 20
    for r in rows:
        text = (doc["o"][r] + " " + doc["t"][r]).lower()
        assert all(w in text for w in ("exile", "target", "creature")), doc["n"][r]
    page.keyboard.press("Escape")
    # The path walked: two steps, three cards.
    assert not page.is_visible("#trail [data-drill]"), "one card is not a path"
    for _ in range(2):                       # a neighbour not yet walked: stepping back would shorten the path
        fresh = page.evaluate("""() => { const been = document.getElementById('sky').dataset.trail.split('|');
            return [...document.querySelectorAll('#list button[data-row]')].findIndex(b => !been.includes(b.querySelector('.nm').textContent)) + 1; }""")
        page.click(f"#list button[data-row]:nth-child({fresh})")
        page.keyboard.press("Enter")
    walked = _trail(page)
    assert len(set(walked)) == 3
    page.click("#trail [data-drill]")
    rows = _wait_drilled(page)
    assert {doc["n"][r] for r in rows} == set(walked)
    assert "&d=" not in page.evaluate("location.search"), "a path lives in one visit and cannot be linked"
    page.close()


# ── the other two kinds of bond ─────────────────────────────────────────


def _bonds_from(score, rows, k, least, tie=None):
    """The one bond rule over any score table: each card's k strongest inside the set."""
    want = set()
    for i in range(len(rows)):
        order = sorted((j for j in range(len(rows)) if j != i),
                       key=lambda j: (-score[i][j], tie[j] if tie else 0, j))
        for j in order[:k]:
            if score[i][j] < least:
                break
            want.add(f"{min(rows[i], rows[j])}-{max(rows[i], rows[j])}")
    return want


def test_plays_with_and_combos_each_gather_their_own_cards_and_bond_them(viewer):
    """A card's look-alikes rarely combo with each other, so each kind of bond brings its own
    neighbourhood: the play partners, or the pieces of the card's combos."""
    import json

    import numpy as np

    from manamap import config
    from manamap.export import viewer_cards
    doc = _card_file()
    rows_of, _ = _reads_alike_graph()
    here = rows_of[CARD]
    # Drill in starts on the kind of the open tab.
    viewer.click("[data-rel=synergy]")
    _drill(viewer)
    assert _mol(viewer, "kind") == "plays"
    buf = config.NEIGHBOURS_BIN_PATH.read_bytes()
    n, ks, ky = (int.from_bytes(buf[8:12], "little"), int.from_bytes(buf[12:14], "little"),
                 int.from_bytes(buf[14:16], "little"))
    syn = np.frombuffer(buf, dtype="<u2", count=n * ky, offset=64 + n * ks * 2).reshape(n, ky)
    want_rows = [here] + [int(j) for j in syn[here] if j != 0xFFFF]
    rows = [int(r) for r in _mol(viewer, "rows").split("|")]
    assert rows == want_rows
    score = [[0 if a == b else viewer_cards.pair_score(doc["g"][a], doc["g"][b]) for b in rows] for a in rows]
    tie = [doc["er"][r] or 1e9 for r in rows]
    got = set(_mol(viewer, "bonds").split("|"))
    assert got == _bonds_from(score, rows, 3, 1, tie) and len(got) >= 10
    assert "b=plays" in viewer.evaluate("location.search")
    assert not viewer.is_visible("#moltau"), "how alike has no meaning for a plays-with bond"
    # Combos: the pieces of the card's listed combos.
    viewer.click("#molbar [data-c=kind] [data-v=combo]")
    viewer.wait_for_function("document.getElementById('mol').dataset.kind === 'combo'")
    combos = json.loads(config.COMBO_INDEX_PATH.read_text(encoding="utf-8"))
    first = {}
    for i, name in enumerate(doc["n"]):
        first.setdefault(name, i)
    want_rows = [here]
    for ix in combos["by_card"][CARD]["top"]:
        for name in combos["combos"][ix][1]:
            if name in first and first[name] not in want_rows:
                want_rows.append(first[name])
    rows = [int(r) for r in _mol(viewer, "rows").split("|")]
    assert rows == want_rows
    at = {doc["n"][r]: i for i, r in enumerate(rows)}
    score = [[0] * len(rows) for _ in rows]
    for _, names, *_ in combos["combos"]:
        inside = [at[x] for x in names if x in at]
        for p in range(len(inside)):
            for q in range(p + 1, len(inside)):
                if inside[p] != inside[q]:
                    score[inside[p]][inside[q]] += 1
                    score[inside[q]][inside[p]] += 1
    got = set(_mol(viewer, "bonds").split("|"))
    assert got == _bonds_from(score, rows, 3, 1) and len(got) >= 10
    assert viewer.errors == []


def test_a_list_keeps_its_cards_when_the_kind_of_bond_changes_and_the_link_says_which(browser, viz_server):
    doc = _card_file()
    from collections import Counter

    from manamap.export import viewer_cards
    sizes = Counter(doc["s"])
    code = max((c for c in doc["meta"]["sets"] if 40 <= sizes[c] <= 300), key=lambda c: doc["meta"]["sets"][c][1])
    page, _ = _arrive(browser, viz_server, f"?card={CARD.replace(' ', '%20')}&d=set:{code}&b=plays")
    rows = _wait_drilled(page)
    assert _mol(page, "kind") == "plays", "the link's kind of bond was not honoured"
    score = [[0 if a == b else viewer_cards.pair_score(doc["g"][a], doc["g"][b]) for b in rows] for a in rows]
    assert set(_mol(page, "bonds").split("|")) == _bonds_from(score, rows, 3, 1, [doc["er"][r] or 1e9 for r in rows])
    page.click("#molbar [data-c=kind] [data-v=reads]")
    page.wait_for_function("document.getElementById('mol').dataset.kind === 'reads'")
    assert [int(r) for r in _mol(page, "rows").split("|")] == rows, "a list's cards changed with the kind of bond"
    assert set(_mol(page, "bonds").split("|")) == _bonds_in_python(rows, 3, 0.8)
    assert "&b=" not in page.evaluate("location.search"), "reads alike is the default and is not written"
    page.close()


def test_on_a_phone_the_figure_sits_between_its_bar_and_the_sheet(phone):
    phone.tap("#drill")
    phone.wait_for_function("document.getElementById('mol').dataset.bonds")
    _settle(phone)
    bar, sheet = _box(phone, "#molbar"), _box(phone, "#drawer")
    assert bar[0] <= 14 and bar[2] >= 376, "the bar is not the width of the screen"
    assert bar[3] < 240, "the bar takes the figure's room"
    assert not phone.is_visible("#search") and not phone.is_visible("#filt"), "the search bar lies under the figure's bar"
    assert sheet[1] > 500, "the sheet did not drop to leave the figure the middle"
    x0, y0, x1, y1 = (int(v) for v in _mol(phone, "box").split("|"))
    assert bar[3] <= y0 and y1 <= sheet[1], f"the figure ({y0}-{y1}) runs under the bar ({bar[3]}) or the sheet ({sheet[1]})"
    assert 0 <= x0 and x1 <= 390 and x1 - x0 > 120, "the figure is off the screen or a dot"
    for button in ("#drill", "#share", "#molback"):
        left, _, right, _ = _box(phone, button)
        assert 0 <= left and right <= 390, f"{button} runs off the screen"
    phone.tap("#molback")
    assert not phone.is_visible("#mol") and phone.is_visible("#search")
    assert phone.errors == []


# ── a list of names in the address, and the bench's way in ─────────────


def test_a_list_of_names_in_the_address_is_drilled_and_the_link_keeps_it(browser, viz_server):
    doc = _card_file()
    names = ["Sol Ring", "Arcane Signet", "Blood Artist", "Zulaport Cutthroat", "Not A Real Card", "Sol Ring"]
    first = {}
    for i, n in enumerate(doc["n"]):
        first.setdefault(n, i)
    want = [first[n] for n in dict.fromkeys(names) if n in first]
    page, _ = _arrive(browser, viz_server, "?card=Sol%20Ring&d=list:" + "|".join(n.replace(" ", "%20") for n in names) + "&dn=My%20pile")
    rows = _wait_drilled(page)
    assert rows == want, "an unknown name was kept, or a repeat counted twice"
    assert page.inner_text("#moltitle") == "My pile"
    search = page.evaluate("location.search")
    assert "dn=My+pile" in search and "list%3ASol+Ring%7CArcane+Signet" in search
    page.close()


def test_the_bench_sends_a_deck_to_the_viewer_as_its_list(browser, viz_server):
    """map.html reads the deck on the bench and hands the viewer names; the viewer reads no deck data."""
    import json

    from manamap import config
    slug = "sharknado"
    deck = json.loads((config.DATA_DIR / "decks" / slug / "cards.json").read_text(encoding="utf-8"))
    doc = _card_file()
    held = set(doc["n"])
    page = browser.new_page(viewport={"width": 1440, "height": 900}, **STILL)
    asked = []
    page.on("request", lambda r: asked.append(r.url))
    page.route("**://*.scryfall.io/**", lambda route: route.abort())
    page.goto(f"{viz_server}/viz/map.html?deck={slug}")
    page.wait_for_url("**/viz/viewer/index.html?*")
    rows = _wait_drilled(page)
    assert {doc["n"][r] for r in rows} >= {c["name"] for c in deck["cards"] if c["name"] in held}
    assert len(rows) >= 60
    after = asked.index(next(u for u in asked if "/viz/viewer/index.html" in u))
    assert not any("/data/decks/" in u for u in asked[after:]), "the viewer itself asked for deck data"
    page.goto(f"{viz_server}/viz/map.html?cards=Blood%20Artist")
    page.wait_for_url("**/viz/viewer/index.html?card=Blood+Artist")
    page.close()
