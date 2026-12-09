"""The custom-card studio (src/manamap/studio): a PRIVATE set, never read by the pilot.

All inline data in tmp_path; the real private set is never touched.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from manamap.studio import art, ingest, sandbox, server, verify

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "manamap"

HEADER = ('"#","Card name","Group","Plays as (real card)","Mana cost","Mana value",'
          '"Supertype","Card type","Subtype","Rarity","P/T","Oracle text","Art direction"')


@pytest.fixture
def private(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "PRIVATE_ROOT", tmp_path)
    return tmp_path


def write_csv(path, rows):
    path.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


# --- the isolation guards -----------------------------------------------------------

def test_the_private_tree_is_gitignored_and_untracked():
    """The repo is public and Pages-served; a family set must never be tracked."""
    probe = subprocess.run(["git", "check-ignore", "-q", "private/anyset/cards.csv"],
                           cwd=REPO)
    assert probe.returncode == 0, "private/ is not gitignored"
    tracked = subprocess.run(["git", "ls-files", "private"], cwd=REPO,
                             capture_output=True, text=True).stdout.strip()
    assert tracked == "", f"tracked files under private/: {tracked}"


def studio_importers():
    """Every module outside manamap.studio that imports it (cli.py's dispatch excepted)."""
    out = []
    for py in SRC.rglob("*.py"):
        rel = py.relative_to(SRC)
        if rel.parts[0] == "studio" or rel == Path("cli.py"):
            continue
        for node in ast.walk(ast.parse(py.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            if any(m == "manamap.studio" or m.startswith("manamap.studio.") for m in mods):
                out.append(str(rel))
    return out


def test_nothing_outside_the_studio_reads_a_private_set():
    """One-way isolation: the pilot, card search and the builder never see custom cards."""
    assert studio_importers() == []


def test_the_isolation_guard_catches_an_importer(tmp_path, monkeypatch):
    """The guard above, proved red: a pilot module importing the sandbox is caught."""
    fake = tmp_path / "manamap"
    (fake / "pilot").mkdir(parents=True)
    (fake / "pilot" / "leak.py").write_text("from manamap.studio import sandbox\n")
    monkeypatch.setattr(sys.modules[__name__], "SRC", fake)
    assert studio_importers() == ["pilot/leak.py"]


# --- ingest -------------------------------------------------------------------------

def test_ingest_parses_costs_type_lines_and_flags_what_is_missing(private, tmp_path):
    src = write_csv(tmp_path / "in.csv", [
        '"1","Hero, the Brave","Custom","","{2}{W}{U/P}","4","Legendary","Creature",'
        '"Human Knight","Rare","2/2","Flying","A hero"',
        '"2","Wrong Sum","Custom","","{3}{G}","2","","Sorcery","","Common","","Draw.",""',
        '"3","No Body","Custom","","{1}","1","","Creature","","Common","","Hi","x"',
        '"4","Plains","Land","Plains","","","Basic","Land","Plains","Common","","","fields"',
    ])
    payload = ingest.ingest("demo", src)
    by = {c["num"]: c for c in payload["cards"]}
    assert by[1]["symbols"] == ["2", "W", "U/P"]
    assert by[1]["type_line"] == "Legendary Creature — Human Knight"
    assert by[1]["issues"] == []
    assert any("mana value 2" in i for i in by[2]["issues"])
    assert "no art direction" in by[2]["issues"]
    assert "creature with no P/T" in by[3]["issues"]
    assert by[4]["issues"] == []                       # a basic needs no oracle text
    assert (private / "demo" / "cards.csv").exists()
    assert json.loads((private / "demo" / "set.json").read_text())["count"] == 4


def test_a_set_slug_cannot_escape_the_private_root(private):
    with pytest.raises(ValueError):
        sandbox.set_dir("../data")


# --- verify -------------------------------------------------------------------------

def card(name, real, oracle, cost="{1}{B}", gc=False, ctype="Creature"):
    return {"num": 7, "name": name, "plays_as": real, "oracle": oracle,
            "mana_cost": cost, "game_changer": gc, "card_type": ctype}


def test_a_faithful_reskin_matches_across_names_and_self_reference():
    real = "Whenever this creature or another creature dies, target player loses 1 life."
    ours = card("Backyard Mosquito", "Blood Artist",
                "Whenever Backyard Mosquito or another creature dies, target player loses 1 life.")
    row = verify.check(ours, {"Blood Artist": real}, {})
    assert row["status"] == "match"


def test_an_ability_word_and_reminder_text_do_not_count_as_a_difference():
    real = "Vivid — {T}: Add one mana. (This is reminder text.)"
    ours = card("Tender", "Bloom Tender", "{T}: Add one mana.")
    assert verify.check(ours, {"Bloom Tender": real}, {})["status"] == "match"


def test_a_missing_ability_differs_and_proposes_the_real_text_renamed():
    real = "Sisay, Weatherlight Captain gets +1/+1. Sisay draws."
    ours = card("Auntie Maria, Family Organizer", "Sisay, Weatherlight Captain",
                "Auntie Maria, Family Organizer gets +1/+1.")
    row = verify.check(ours, {"Sisay, Weatherlight Captain": real},
                       {"Sisay, Weatherlight Captain": {"mana_cost": "{2}{W}",
                                                         "game_changer": True}})
    assert row["status"] == "differs"
    assert row["proposed"] == "Auntie Maria, Family Organizer gets +1/+1. Auntie Maria draws."
    assert row["cost"] == {"csv": "{1}{B}", "real": "{2}{W}"}
    assert row["game_changer"] == {"csv": False, "real": True}


def test_a_card_the_corpus_lacks_says_so():
    assert verify.check(card("X", "Nope", "t"), {}, {})["status"] == "not in corpus"


# --- feedback and art ---------------------------------------------------------------

def test_feedback_appends_and_refuses_an_empty_note(private):
    server.append_feedback("demo", {"num": 3, "kind": "art", "text": " bluer sky "})
    server.append_feedback("demo", {"num": 4, "text": "rename"})
    rows = server.read_feedback("demo")
    assert [(r["num"], r["kind"], r["text"], r["status"]) for r in rows] == [
        (3, "art", "bluer sky", "open"), (4, "note", "rename", "open")]
    with pytest.raises(ValueError):
        server.append_feedback("demo", {"num": 5, "text": "   "})


def test_art_selection_stays_inside_the_set(private):
    d = private / "demo" / "art" / "1"
    d.mkdir(parents=True)
    _png(d / "abc-0.png", size=(626, 457))
    assert art.select("demo", 1, "1/abc-0.png") == {"num": "1", "selected": "1/abc-0.png"}
    assert art.index("demo")["1"] == {"selected": "1/abc-0.png", "candidates": ["1/abc-0.png"]}
    (private / "secret.txt").write_text("x")
    with pytest.raises(ValueError):
        art.select("demo", 1, "../../secret.txt")


def test_the_prompt_is_stable_and_forbids_text_in_the_image(private):
    (private / "demo").mkdir()
    (private / "demo" / "style.md").write_text("Painterly.")
    c = {"name": "Hero", "type_line": "Creature — Human", "art_direction": "On a hill."}
    p1, p2 = art.prompt("demo", c), art.prompt("demo", dict(c))
    assert p1 == p2 and art.prompt_hash(p1) == art.prompt_hash(p2)
    assert p1.startswith("Painterly.") and "no text" in p1
    c2 = dict(c, art_direction="In a cave.")
    assert art.prompt_hash(art.prompt("demo", c2)) != art.prompt_hash(p1)


# --- the one CSV writer -------------------------------------------------------------

def test_an_edit_rewrites_one_field_keeps_the_rest_and_commits(private, tmp_path):
    from manamap.studio import edit
    src = write_csv(tmp_path / "in.csv", [
        '"1","Hero","Custom","","{1}{W}","2","","Creature","Human","Rare","2/2","Flying","A hill"',
        '"2","Other","Custom","","{G}","1","","Sorcery","","Common","","Grow.","A field"'])
    ingest.ingest("demo", src)
    d = private / "demo"
    subprocess.run(["git", "init", "-q"], cwd=d, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "x",
                    "--allow-empty"], cwd=d, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=d, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=d, check=True)
    out = edit.update("demo", {1: {"oracle": "Flying\nVigilance", "pt": "3/3"}}, "kid asked")
    assert sorted(x["field"] for x in out["changed"]) == ["oracle", "pt"] and out["commit"]
    cards = {c["num"]: c for c in sandbox.load_set("demo")["cards"]}
    assert cards[1]["oracle"] == "Flying\nVigilance" and cards[1]["pt"] == "3/3"
    assert cards[2]["oracle"] == "Grow." and cards[2]["art_direction"] == "A field"
    log = subprocess.run(["git", "log", "-1", "--format=%s"], cwd=d, capture_output=True,
                         text=True).stdout.strip()
    assert log == "kid asked"
    assert edit.update("demo", {1: {"pt": "3/3"}}, "again") == {"changed": [], "commit": None}
    with pytest.raises(ValueError):
        edit.update("demo", {1: {"num": "9"}}, "no")
    with pytest.raises(ValueError):
        edit.update("demo", {99: {"pt": "1/1"}}, "no")


def test_feedback_can_be_closed_and_reopened(private):
    row = server.append_feedback("demo", {"num": None, "kind": "note", "text": "deck too slow"})
    assert server.set_feedback_status("demo", row["ts"], None, "done")["status"] == "done"
    assert server.read_feedback("demo")[0]["status"] == "done"
    with pytest.raises(ValueError):
        server.set_feedback_status("demo", row["ts"], None, "maybe")


def test_prototypes_are_indexed_by_their_card_number(private):
    d = private / "demo" / "prototypes"
    d.mkdir(parents=True)
    for f in ("004-charlotte.png", "019-warp.png", "000-style.png", "notes.txt"):
        (d / f).write_bytes(b"x")
    assert server.prototypes("demo") == {"0": ["000-style.png"], "4": ["004-charlotte.png"],
                                         "19": ["019-warp.png"]}


def test_a_reskin_changed_on_purpose_is_not_a_mismatch():
    real = "Create two 1/1 colorless Spirit creature tokens."
    ours = card("Chinatown", "Sokenzan", "Create two 1/1 red Cat creature tokens.")
    assert verify.check(ours, {"Sokenzan": real}, {})["status"] == "differs"
    ours["text_source"] = "Modified: lion dancers are Cats"
    row = verify.check(ours, {"Sokenzan": real}, {})
    assert row["status"] == "modified by design" and row["proposed"] == real


# --- placing a custom card in CardBERT space --------------------------------------------

def test_colour_identity_follows_the_rules_not_the_designers_column():
    assert ingest.rules_identity("{2}{W}{U/P}", "") == "WU"
    assert ingest.rules_identity("", "{T}: Add one mana of any color in your commander's "
                                     "color identity.") == ""            # Command Tower
    assert ingest.rules_identity("", "({T}: Add {W} or {U}.)", "Plains Island") == "WU"
    assert ingest.rules_identity("", "({T}: Add {W} or {U}.)") == ""     # reminder alone
    assert ingest.rules_identity("{1}", "Channel — {2}{R}: deal 2.") == "R"


def test_the_encoder_reads_keywords_and_mana_the_way_scryfall_lists_them():
    from manamap.studio.neighbors import keywords, produced_mana
    vocab = {"Flying", "Trample", "Haste", "Equip", "Crew", "Landfall", "Eminence",
             "Double strike", "Menace", "Cumulative upkeep", "Ward"}
    assert keywords("Eminence — As long as\nFlying, trample, haste\nWhen it enters, draw.",
                    vocab) == ["Eminence", "Flying", "Haste", "Trample"]
    assert keywords("Equipped creature gets +1/+1.\nEquip {2}", vocab) == ["Equip"]
    assert keywords("Trample\nWhenever it attacks, scry 1.\nCrew 3", vocab) == ["Crew", "Trample"]
    assert keywords("Cumulative upkeep {1} (At the beginning…)", vocab) == ["Cumulative upkeep"]
    assert keywords("Whenever a creature with flying attacks, draw.", vocab) == []
    assert produced_mana("{T}: Add {C}.\n{T}: Add one mana of any color.") == list("BCGRUW")
    assert produced_mana("{T}: Add one mana of any type that a land you control could "
                         "produce.") == list("BGRUW")
    assert produced_mana("{T}: Add {R}.\nChannel — create two tokens.") == ["R"]
    assert produced_mana("Draw a card.") == []


def test_the_newest_flavor_proposal_is_the_one_the_viewer_reviews(private):
    d = private / "demo" / "proposals"
    d.mkdir(parents=True)
    assert server.flavor_proposal("demo") is None
    (d / "003-flavor.json").write_text('{"title": "old", "rows": []}')
    (d / "007-flavor.json").write_text('{"title": "new", "rows": [{"num": 1}]}')
    (d / "008-other.json").write_text('{"title": "not flavour"}')
    assert server.flavor_proposal("demo")["title"] == "new"


# --- generation: the style card, the references, the call ---------------------------

STYLE_CARD = """# Style card
## A. What the nearest real cards teach (never sent)
| A real card by A Real Artist | lesson |
## B. The style card (this is what feeds the prompt)
**Moment.** Dawn at the dojo, a rising kick.
---
## C. Fed back into the story
- the east doors
"""


def _set_with_card(private, tie="Levi"):
    root = private / "demo"
    (root / "art" / "5").mkdir(parents=True)
    (root / "style.md").write_text("Painterly.")
    (root / "art" / "5" / "style-card.md").write_text(STYLE_CARD)
    return {"num": 5, "name": "Levi", "type_line": "Legendary Creature — Human Monk",
            "art_direction": "A kick.", "tie": tie}


def _png(path, size=(40, 30)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (200, 30, 30)).save(path)
    return path


def test_only_the_style_cards_own_description_reaches_the_prompt(private):
    """The generator never sees real art or reads a real artist's name: section A (the study
    notes on real cards) and C stay home; B is the prompt. Put the whole file in and A leaks."""
    card = _set_with_card(private)
    p = art.prompt("demo", card)
    assert "Dawn at the dojo, a rising kick." in p and p.startswith("Painterly.")
    assert "A Real Artist" not in p and "real card" not in p and "east doors" not in p
    assert "no text" in p


def test_a_style_card_whose_section_b_is_lost_refuses_instead_of_sending_nothing(private):
    """2026-12-01: a '## B.' heading glued onto the end of a table row made style_card() find
    no section B, and the prompt silently fell back to the bare art direction: a paid round
    painted the house default. A style card that exists but has no B must refuse."""
    card = _set_with_card(private)
    sc = private / "demo" / "art" / "5" / "style-card.md"
    sc.write_text(STYLE_CARD.replace("\n## B.", " ## B.", 1))
    with pytest.raises(ValueError, match="no '## B.' section"):
        art.prompt("demo", card)


def test_references_are_base_images_then_the_tied_people_and_never_outside_the_set(private):
    card = _set_with_card(private, tie="Sean and Levi")
    root = private / "demo"
    base = _png(root / "art" / "5" / "base" / "mock.png")
    levi = _png(root / "photos" / "levi" / "face.jpg")
    sean = _png(root / "photos" / "sean" / "face.jpg")
    _png(root / "photos" / "alice" / "cat.jpg")                   # not tied to this card
    outside = _png(private / "style-refs" / "real-card-art.jpg")   # a real card's art
    (root / "photos" / "levi" / "sneaky.jpg").symlink_to(outside)
    got = art.references("demo", card)
    assert got[0] == base.resolve()
    assert set(got) == {base.resolve(), levi.resolve(), sean.resolve()}
    assert outside.resolve() not in got


def test_a_generation_writes_candidates_records_its_cost_and_never_pays_twice(private):
    import base64
    import io

    from PIL import Image
    card = _set_with_card(private)
    _png(private / "demo" / "photos" / "levi" / "face.jpg", size=(3000, 4000))
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, "PNG")
    sent = []

    class Resp:
        status_code = 200
        def json(self):
            return {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}] * 2,
                    "usage": {"input_tokens": 1500, "output_tokens": 6000,
                              "input_tokens_details": {"image_tokens": 1000,
                                                       "text_tokens": 500}}}

    def post(url, **kw):
        sent.append((url, kw))
        return Resp()

    rec = art.generate("demo", card, n=2, post=post, key="test")
    url, kw = sent[0]
    assert url.endswith("/images/edits") and kw["data"]["n"] == "2"
    from PIL import Image as I
    uploaded = I.open(io.BytesIO(kw["files"][0][1][1]))
    assert max(uploaded.size) <= art.MAX_EDGE and not uploaded.getexif()
    assert rec["written"] == [f"{rec['hash']}-1.png", f"{rec['hash']}-2.png"]
    assert rec["cost_usd"] == round((1000 * 8 + 500 * 5 + 6000 * 30) / 1e6, 4)
    d = private / "demo" / "art" / "5"
    assert (d / f"{rec['hash']}.prompt.txt").exists()
    with pytest.raises(SystemExit):
        art.generate("demo", card, n=2, post=post, key="test")
    assert len(sent) == 1
    again = art.generate("demo", card, n=2, post=post, key="test", again=True)
    assert again["written"] == [f"{rec['hash']}-3.png", f"{rec['hash']}-4.png"]
    assert len(json.loads((d / f"{rec['hash']}.calls.json").read_text())) == 2


def test_a_model_missing_from_the_checked_price_table_has_no_cost():
    assert art.cost({"output_tokens": 10}, "some-future-model") is None


def test_the_art_box_is_the_modern_frames_626_by_457_everywhere():
    """The generation size and the template's art window are one ratio in two places; a
    candidate composed for 4:3 is cropped on the card. A size off the ratio is refused, and
    card.css must carry the same aspect-ratio as art.ART_RATIO."""
    import re
    assert art.check_size(art.DEFAULT_SIZE) == "1536x1120"
    with pytest.raises(SystemExit):
        art.check_size("1536x1152")          # 4:3, the first round's size
    with pytest.raises(SystemExit):
        art.check_size("1530x1117")          # on the ratio, off the 16-pixel grid
    css = (SRC / "studio" / "static" / "card.css").read_text()
    m = re.search(r"\.mcard \.art \{[^}]*aspect-ratio:\s*(\d+)\s*/\s*(\d+)", css)
    assert m and int(m.group(1)) / int(m.group(2)) == art.ART_RATIO


def test_a_pick_is_cropped_to_the_art_box_exactly(private):
    """Round one was 1536x1152 (4:3); the card's window is 626:457. Selecting it writes a
    centre crop on the ratio and selects THAT, so the card and the print show the same
    window. Select without the crop and the pick keeps 4:3."""
    from PIL import Image
    d = private / "demo" / "art" / "5"
    _png(d / "h-1.png", size=(1536, 1152))
    got = art.select("demo", 5, "5/h-1.png")
    w, h = Image.open(private / "demo" / "art" / got["selected"]).size
    assert got["selected"] == "5/h-1.fit.png" and abs(w / h - art.ART_RATIO) < 0.002
    assert art.index("demo")["5"]["candidates"] == ["5/h-1.png"]


# --- the card pipeline: stages, sign-offs, polish, QA, print ---------------------------

def _pipeline_set(private):
    """A one-card set with a style bible, a style card, a candidate and a pick."""
    from manamap.studio import pipeline  # noqa: F401
    card = _set_with_card(private)                       # art/5/style-card.md, style.md
    _png(private / "demo" / "photos" / "levi" / "face.jpg")
    _png(private / "demo" / "art" / "5" / "h-1.png", size=(626, 457))
    return card


REGIONS = {"frame": {"x": 20, "y": 20, "w": 160, "h": 240},
           "crown": {"x": 40, "y": 10, "w": 120, "h": 20},
           "keep": [{"sel": ".art", "x": 40, "y": 60, "w": 120, "h": 80},
                    {"sel": ".info", "x": 25, "y": 262, "w": 150, "h": 14}]}


def test_the_stage_is_derived_from_disk_and_the_two_signoffs_are_seans(private):
    """Stage 6 and 9 move only on Sean's words: no pick, no art approval; no QA, no final."""
    from manamap.studio import pipeline
    card = _pipeline_set(private)
    assert pipeline.stage_of("demo", card)["stage"] == 6
    with pytest.raises(ValueError):
        pipeline.approve("demo", card, "art", "yes")          # nothing picked
    art.select("demo", 5, "5/h-1.png")
    with pytest.raises(ValueError):
        pipeline.approve("demo", card, "art", "   ")          # no words, no sign-off
    pipeline.approve("demo", card, "art", "yup, 1 it is")
    s = pipeline.stage_of("demo", card)
    assert s["stage"] == 7 and s["done"][6]
    with pytest.raises(ValueError):
        pipeline.approve("demo", card, "final", "ship it")    # not framed, not polished: QA fails
    assert pipeline.load("demo", card)["art_approved"]["words"] == "yup, 1 it is"


def test_the_polish_mask_opens_only_the_frame_and_the_crown(private):
    """The black border and every panel stay KEEP (opaque); the frame and the crown's own rect
    (which rises into the border) are open. Lock the crown out and its tip is clipped."""
    from manamap.studio import polish
    m = polish.mask(REGIONS, (200, 280))
    a = lambda x, y: m.getpixel((x, y))[3]
    assert a(5, 150) == 255                     # the black border
    assert a(30, 150) == 0                      # the frame
    assert a(100, 15) == 0                      # the crown, above the frame, inside the border
    assert a(100, 100) == 255                   # the art panel
    assert a(100, 268) == 255                   # the info line


def test_the_paste_back_keeps_every_protected_pixel_whatever_the_model_did(private):
    """The model scribbles over the whole card; after the paste-back the protected rects are the
    render's to the pixel and QA passes. Change one protected pixel and QA fails."""
    import base64
    import io

    from PIL import Image, ImageDraw

    from manamap.studio import pipeline, polish
    card = _pipeline_set(private)
    art.select("demo", 5, "5/h-1.png")
    pipeline.approve("demo", card, "art", "yes")
    d = private / "demo" / "art" / "5" / "final"
    d.mkdir(parents=True)
    framed = Image.new("RGB", (polish.WIDTH, polish.HEIGHT), (10, 10, 10))
    ImageDraw.Draw(framed).rectangle([200, 300, 800, 900], fill=(200, 160, 40))
    framed.save(d / "framed.png")
    regions = {"frame": {"x": 40, "y": 40, "w": 1000, "h": 1400}, "crown": None, "fs": 0.9,
               "keep": [{"sel": ".art", "x": 200, "y": 300, "w": 600, "h": 600}],
               "art": "5/h-1.fit.png" if (private / "demo/art/5/h-1.fit.png").exists() else "5/h-1.png",
               "sha": polish._sha(d / "framed.png")}
    (d / "regions.json").write_text(json.dumps(regions))
    scribble = Image.new("RGB", (polish.WIDTH, polish.HEIGHT), (255, 0, 255))
    buf = io.BytesIO()
    scribble.save(buf, "PNG")

    class Resp:
        status_code = 200
        def json(self):
            return {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}],
                    "usage": {"output_tokens": 100}}
    rec = polish.polish("demo", card, go=True, post=lambda *a, **k: Resp(), key="t")
    assert polish.qa("demo", card) == []
    pol = Image.open(d / rec["file"])
    assert pol.getpixel((500, 600)) == (200, 160, 40)          # protected: the render's
    assert pol.getpixel((60, 60)) == (255, 0, 255)             # the frame: the model's
    pol.putpixel((500, 600), (0, 0, 0))
    pol.save(d / rec["file"])
    assert any("protected pixels changed" in f for f in polish.qa("demo", card))
    with pytest.raises(SystemExit):
        polish.polish("demo", card, go=True, post=lambda *a, **k: Resp(), key="t")   # never paid twice


def test_qa_rules_fit_treats_no_rules_text_as_absent_not_zero():
    """A basic land has no rules text, so the frame records fs=None; QA failed Bodega Bay
    Marsh on it ("rules text shrank to Noneem"). Absent is not zero; a real shrink still fails."""
    from manamap.studio import polish
    assert polish.rules_fit_fails({"fs": None}) == []
    assert polish.rules_fit_fails({}) == []
    assert polish.rules_fit_fails({"fs": 0.9}) == []
    assert polish.rules_fit_fails({"fs": 0.5}) != []


def test_the_print_file_carries_an_eighth_inch_of_black_bleed(private):
    from PIL import Image

    from manamap.studio import polish
    card = {"num": 5, "name": "Levi"}
    d = private / "demo" / "art" / "5" / "final"
    d.mkdir(parents=True)
    Image.new("RGB", (polish.WIDTH, polish.HEIGHT), (200, 0, 0)).save(d / "framed.png")
    (d / "regions.json").write_text(json.dumps({"sha": polish._sha(d / "framed.png")}))
    Image.new("RGB", (polish.WIDTH, polish.HEIGHT), (200, 0, 0)).save(d / "polished-x.png")
    (d / "polishes.json").write_text(json.dumps([{"file": "polished-x.png",
                                                  "framed_sha": polish._sha(d / "framed.png")}]))
    r = polish.render_print("demo", card)
    pad = round(polish.BLEED_IN * polish.WIDTH / polish.CARD_IN)
    im = Image.open(r["png"])
    assert im.size == (polish.WIDTH + 2 * pad, polish.HEIGHT + 2 * pad) and r["bleed_px"] == pad
    assert im.getpixel((2, 2)) == (0, 0, 0) and im.getpixel((pad + 5, pad + 5)) == (200, 0, 0)
    assert Path(r["pdf"]).exists()


def test_imported_photos_carry_no_metadata(private, tmp_path):
    from PIL import Image
    src = tmp_path / "phone.jpg"
    im = Image.new("RGB", (40, 30), (1, 2, 3))
    exif = im.getexif()
    exif[0x0110] = "Phone Model X"                             # camera model
    im.save(src, "JPEG", exif=exif.tobytes())
    assert Image.open(src).getexif()
    (private / "demo").mkdir(exist_ok=True)
    got = art.import_photos("demo", [src], subject="Big Benji")
    assert got[0].parent.name == "big-benji" and not Image.open(got[0]).getexif()


def test_studio_photos_takes_a_subject_then_files_or_with_base_only_files():
    """`studio photos <set> --base 12 <file>` read the file as the subject and refused it."""
    import argparse

    from manamap.studio import cli
    root = argparse.ArgumentParser()
    cli.add_parser(root.add_subparsers(dest="command"))
    a = root.parse_args(["studio", "photos", "demo", "--base", "12", "x.jpg"])
    assert a.base == 12 and a.items == ["x.jpg"]
    b = root.parse_args(["studio", "photos", "demo", "levi", "a.jpg", "b.jpg"])
    assert b.base is None and b.items == ["levi", "a.jpg", "b.jpg"]


def test_the_polish_names_a_crown_only_on_a_legendary_card():
    """Recess (not legendary) was sent 'the ornamental crown above the name' -- an invitation to
    paint a crown on a card that has none. Two colours keep their split pinline."""
    from manamap.studio import polish
    plain = {"name": "Recess", "colors": "GW", "supertype": "", "card_type": "Sorcery"}
    legend = {"name": "Levi", "colors": "RWB", "supertype": "Legendary", "card_type": "Creature"}
    assert "crown above" not in polish.prompt(plain) and "filigree crown" not in polish.prompt(plain)
    assert "split half green and half white" in polish.prompt(plain)
    assert "crown above the name" in polish.prompt(legend)


def test_the_paste_back_restores_the_black_border_too(private):
    """Michelle's polish left a grey haze in the black border: only the panels were pasted back.
    Everything the mask keeps comes back from the render; QA fails on a changed border pixel."""
    from PIL import Image

    from manamap.studio import polish
    framed = Image.new("RGB", (200, 280), (0, 0, 0))
    scribble = Image.new("RGB", (200, 280), (120, 120, 120))
    out = polish.paste_back(scribble, framed, REGIONS)
    assert out.getpixel((5, 150)) == (0, 0, 0)            # the border: the render's
    assert out.getpixel((30, 150)) == (120, 120, 120)     # the frame: the model's
    assert not polish.kept_changed(out, framed, REGIONS)
    out.putpixel((5, 150), (90, 90, 90))
    assert polish.kept_changed(out, framed, REGIONS)


def test_the_crown_opens_along_its_own_silhouette_not_its_box(private):
    """The crown's bounding box rises into the black border; opened as a box, the model painted a
    grey haze across the border above the frame. With the render, only the crown's drawn pixels
    (and a small margin) open; the black around it stays the render's."""
    from PIL import Image, ImageDraw

    from manamap.studio import polish
    base = Image.new("RGB", (200, 280), (0, 0, 0))
    ImageDraw.Draw(base).rectangle([95, 12, 105, 28], fill=(220, 180, 60))   # a crown spike
    m = polish.mask(REGIONS, (200, 280), base)
    a = lambda x, y: m.getpixel((x, y))[3]
    assert a(100, 20) == 0            # the crown itself: open
    assert a(45, 12) == 255           # black inside the crown's box, in the border: kept
    assert a(30, 150) == 0            # the frame: open


def test_a_dual_lands_polish_keeps_its_two_colours():
    """Tilden Park (black/green) came back even bronze: the land prompt named no colours."""
    from manamap.studio import polish
    dual = {"name": "Tilden Park", "colors": "Colorless", "identity": "BG", "card_type": "Land"}
    one = {"name": "Chinatown", "colors": "Colorless", "identity": "R", "card_type": "Land"}
    assert "left half tinted black and the right half tinted green" in polish.prompt(dual)
    assert "tinted red" in polish.prompt(one)


def test_a_signoff_is_a_toggle_and_withdrawing_the_art_clears_the_final(private):
    """The viewer's Approve buttons toggle. Withdrawing the final leaves the art; withdrawing the
    art clears both (the finished card rests on the art). The CLI path still needs words."""
    from manamap.studio import pipeline
    card = _pipeline_set(private)
    art.select("demo", 5, "5/h-1.png")
    pipeline.approve("demo", card, "art", "yes")
    doc = pipeline.load("demo", card)
    doc["final_approved"] = {"at": "t", "words": "ship it", "polished": "x"}
    pipeline.save("demo", card, doc, "test: a final sign-off")
    pipeline.unapprove("demo", card, "final")
    doc = pipeline.load("demo", card)
    assert "final_approved" not in doc and doc["art_approved"]["words"] == "yes"
    doc["final_approved"] = {"at": "t", "words": "ship it", "polished": "x"}
    pipeline.save("demo", card, doc, "test: again")
    pipeline.unapprove("demo", card, "art")
    doc = pipeline.load("demo", card)
    assert "art_approved" not in doc and "final_approved" not in doc
    with pytest.raises(ValueError):
        pipeline.approve("demo", card, "art", "  ")
    pipeline.approve("demo", card, "art", "yup")
    assert pipeline.load("demo", card)["art_approved"]["words"] == "yup"


def test_each_style_card_states_its_treatment_and_the_collection_counts_them(private):
    """Style variety is a rule (Sean, 2026-11-30): section B opens with a Treatment, core or
    punctuation, and `collection` reads every card's so the next one is written against the set."""
    card = _pipeline_set(private)
    p = private / "demo" / "art" / "5" / "style-card.md"
    text = p.read_text()
    i = text.index("## B.")
    j = text.index("\n", i) + 1
    p.write_text(text[:j] + "\n**Treatment (punctuation).** A carved linocut,\nflat ink.\n\n" + text[j:])
    t = art.treatment("demo", 5)
    assert t == {"kind": "punctuation", "text": "A carved linocut, flat ink."}
    assert art.prompt("demo", card).index("carved linocut") < art.prompt("demo", card).index("Paint the")
    col = art.collection("demo", [card])
    assert col["counts"]["punctuation"] == 1 and col["rows"][0]["text"].startswith("A carved")
    p.write_text(text)                                         # no Treatment line: unstated
    assert art.treatment("demo", 5) is None and art.collection("demo", [card])["counts"]["unstated"] == 1


def test_a_touchup_repaints_only_its_boxes(private):
    """A masked fix to one candidate: the model may repaint only the boxes; every pixel outside
    them is the candidate's own (the fake model repaints EVERYTHING white to prove it)."""
    import base64
    import io

    from PIL import Image

    from manamap.studio import polish
    card = _pipeline_set(private)
    src = private / "demo" / "art" / "5" / "h-1.png"
    Image.new("RGB", (626, 457), (40, 80, 120)).save(src)

    class Fake:
        status_code = 200

        def json(self):
            b = io.BytesIO()
            Image.new("RGB", (626, 457), (255, 255, 255)).save(b, "PNG")
            return {"data": [{"b64_json": base64.b64encode(b.getvalue()).decode()}],
                    "usage": {"input_tokens": 10, "output_tokens": 10}}
    sent = {}

    def post(url, **kw):
        sent.update(kw)
        return Fake()
    box = (0.5, 0.5, 0.25, 0.25)
    dry = polish.touchup("demo", card, "h-1.png", [box], "fix the face")
    assert dry["dry_run"] and not sent
    rec = polish.touchup("demo", card, "h-1.png", [box], "fix the face", go=True, post=post, key="k")
    out = Image.open(private / "demo" / "art" / "5" / rec["out"]).convert("RGB")
    assert out.getpixel((10, 10)) == (40, 80, 120)            # outside: the candidate's own
    assert out.getpixel((313 - 2, 228 - 2)) == (40, 80, 120)  # just outside the box's corner
    assert out.getpixel((390, 285)) == (255, 255, 255)        # inside: repainted
    with pytest.raises(SystemExit):
        polish.touchup("demo", card, "h-1.png", [(0.9, 0.9, 0.5, 0.5)], "x")   # off the image


def test_a_touchup_that_comes_back_blank_is_refused_not_saved(private):
    """2026-12-05: the model returned a transparent box (read as black) and it was saved as a
    candidate. A blank box is refused, its cost still logged, and no file is written."""
    import base64
    import io

    from PIL import Image

    from manamap.studio import pipeline, polish
    card = _pipeline_set(private)
    d = private / "demo" / "art" / "5"
    Image.new("RGB", (626, 457), (40, 80, 120)).save(d / "h-1.png")

    class Fake:
        status_code = 200

        def json(self):
            b = io.BytesIO()
            Image.new("RGBA", (626, 457), (0, 0, 0, 0)).save(b, "PNG")   # all transparent
            return {"data": [{"b64_json": base64.b64encode(b.getvalue()).decode()}],
                    "usage": {"input_tokens": 10, "output_tokens": 10}}
    before = set(d.iterdir())
    with pytest.raises(SystemExit, match="blank"):
        polish.touchup("demo", card, "h-1.png", [(0.5, 0.5, 0.25, 0.25)], "fix",
                       go=True, post=lambda url, **kw: Fake(), key="k")
    assert not [p for p in set(d.iterdir()) - before if "touch" in p.name]
    calls = pipeline.load("demo", card).get("calls", [])
    assert calls and calls[-1].get("refused") == "blank"


def test_a_land_attaches_no_faces_by_default_whatever_its_tie():
    from manamap.studio import art
    assert art.people({"tie": "All five", "card_type": "Land"}) == []
    assert art.people({"tie": "Sean", "type_line": "Basic Land — Forest"}) == []
    assert art.people({"tie": "Sean and Levi", "card_type": "Creature"}) == ["sean", "levi"]
    assert len(art.people({"tie": "All five", "card_type": "Sorcery"})) == 5


# --- the print export and the card back ----------------------------------------------------

def _polished(private, num, colour):
    """A card polished on its current frame, as polish.latest() reads it."""
    from PIL import Image

    from manamap.studio import polish
    d = private / "demo" / "art" / str(num) / "final"
    d.mkdir(parents=True)
    im = Image.new("RGB", (polish.WIDTH, polish.HEIGHT), (0, 0, 0))
    im.paste(Image.new("RGB", (polish.WIDTH - 60, polish.HEIGHT - 60), colour), (30, 30))
    im.save(d / "framed.png")
    (d / "regions.json").write_text(json.dumps({"sha": polish._sha(d / "framed.png")}))
    im.save(d / "polished-x.png")
    (d / "polishes.json").write_text(json.dumps([{"file": "polished-x.png",
                                                  "framed_sha": polish._sha(d / "framed.png")}]))
    return {"num": num, "name": f"Card {num}"}


def test_the_export_is_the_exact_magic_card_shape_at_every_size(private, tmp_path):
    """MPC's template is 822x1122 at 300 dpi (2.5x3.5 in + 0.12 in of bleed), 1644x2244 at 600;
    the trimmed set is the card alone. Every file in a folder is the same size, the bleed is
    black, and the card's own colour survives the scale (no stretch, no shift)."""
    from PIL import Image

    from manamap.studio import export
    cards = [_polished(private, 1, (200, 0, 0)), _polished(private, 2, (0, 0, 200))]
    r = export.export("demo", tmp_path / "out", cards=cards)
    want = {"mpc300": (822, 1122), "hi600": (1644, 2244), "trim600": (1500, 2100)}
    checked = 0
    for key, (folder, dpi, bleed_in) in export.FOLDERS.items():
        files = sorted((tmp_path / "out" / folder).glob("*.png"))
        assert [f.name for f in files] == ["001 - Card 1.png", "002 - Card 2.png"]
        for f in files:
            im = Image.open(f)
            assert im.size == want[key] and r["folders"][key]["size"] == want[key]
            px = round(bleed_in * dpi)
            if px:
                assert im.getpixel((2, 2)) == export.BLACK          # the bleed
            assert im.getpixel((im.width // 2, im.height // 2)) in ((200, 0, 0), (0, 0, 200))
            checked += 1
    assert checked == 6
    assert (tmp_path / "out" / "README.txt").exists() and (tmp_path / "out" / "Contact sheet.jpg").exists()


def test_card_at_scales_uniformly_and_never_stretches():
    """A 63:88 master off by a pixel is cropped, not squeezed: a square drawn on the card stays
    square at the export size."""
    from PIL import Image, ImageDraw

    from manamap.studio import export
    im = Image.new("RGB", (1200, 1520), "white")                          # 8% too wide
    ImageDraw.Draw(im).rectangle((500, 660, 699, 859), fill="black")      # a 200px square
    out = export.card_at(im, 750, 1050)
    assert out.size == (750, 1050)
    g = out.convert("L")
    xs = [x for x in range(750) if g.getpixel((x, 525)) < 128]
    ys = [y for y in range(1050) if g.getpixel((375, y)) < 128]
    assert abs(len(xs) - len(ys)) <= 1                                  # still square


def test_the_export_refuses_a_card_not_polished_on_its_current_frame(private, tmp_path):
    from manamap.studio import export
    ok = _polished(private, 1, (200, 0, 0))
    with pytest.raises(SystemExit, match="#7"):
        export.export("demo", tmp_path / "out", cards=[ok, {"num": 7, "name": "Stale"}])


def test_the_card_back_gets_an_even_black_border_at_the_exact_card_shape():
    """The generator's own black edge is uneven (a thick band at the bottom here); the finished
    back is 1500x2100 with the same black border on all four sides, the painted frame inside."""
    from PIL import Image

    from manamap.studio import export
    src = Image.new("RGB", (1104, 1536), (8, 8, 8))
    src.paste(Image.new("RGB", (990, 1330), (150, 100, 50)), (57, 50))    # bottom band ~156px
    out = export.finish_back(src)
    b = round(export.BORDER_IN * 600)
    assert out.size == (1500, 2100)
    for x, y in ((b // 2, 1050), (1500 - b // 2, 1050), (750, b // 2), (750, 2100 - b // 2)):
        assert out.getpixel((x, y)) == export.BLACK
    for x, y in ((b + 3, 1050), (1500 - b - 4, 1050), (750, b + 3), (750, 2100 - b - 4)):
        assert out.getpixel((x, y)) == (150, 100, 50)


def test_the_card_back_is_a_dry_run_until_go(private):
    """A paid call: without go nothing is posted; with go the options land in art/back/."""
    import base64
    import io

    from PIL import Image

    from manamap.studio import export
    d = private / "demo" / "art" / "back"
    (d / "base").mkdir(parents=True)
    (d / "style-card.md").write_text("# Back\n\nnotes\n\n## Prompt\n\nA classic card back.\n")
    Image.new("RGB", (20, 28), (1, 2, 3)).save(d / "base" / "ref.jpg")
    calls = []

    def post(*a, **k):
        calls.append(k)
        buf = io.BytesIO()
        Image.new("RGB", (11, 15), (9, 9, 9)).save(buf, "PNG")

        class R:
            status_code = 200
            text = ""

            def json(self):
                return {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}],
                        "usage": {}}
        return R()

    plan = export.back("demo", n=1, post=post, key="t")
    assert plan["dry_run"] and plan["refs"] == ["ref.jpg"] and not calls
    assert export.back_prompt("demo") == "A classic card back."
    rec = export.back("demo", n=1, go=True, post=post, key="t")
    assert len(calls) == 1 and rec["written"] and (d / rec["written"][0]).exists()
