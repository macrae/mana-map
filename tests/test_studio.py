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
    (d / "abc-0.png").write_bytes(b"\x89PNG")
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
