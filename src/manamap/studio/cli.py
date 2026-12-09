"""`manamap studio …` — the custom-card studio's commands."""
from __future__ import annotations


def add_parser(subparsers) -> None:
    st = subparsers.add_parser(
        "studio", help="The custom-card studio: a PRIVATE set in private/<set>/ "
                       "(gitignored), never read by the pilot")
    sub = st.add_subparsers(dest="studio_command", required=True)

    ing = sub.add_parser("ingest", help="the designer's CSV -> set.json, with what is missing")
    ing.add_argument("slug")
    ing.add_argument("--from", dest="src", default=None,
                     help="copy this CSV in as the set's cards.csv first")

    ver = sub.add_parser("verify", help="each reskin's text against the real card")
    ver.add_argument("slug")
    ver.add_argument("--full", action="store_true", help="print both texts per mismatch")

    srv = sub.add_parser("serve", help="the set viewer + feedback, on its own port")
    srv.add_argument("slug")
    srv.add_argument("--port", type=int, default=8765)
    srv.add_argument("--no-open", action="store_true", help="do not open a browser")

    art = sub.add_parser("art", help="generate art candidates for cards (OpenAI)")
    art.add_argument("slug")
    art.add_argument("cards", nargs="*", help="card numbers or names (default: none)")
    art.add_argument("--n", type=int, default=1, help="candidates per card")
    art.add_argument("--dry-run", action="store_true", help="print the prompt, spend nothing")
    art.add_argument("--go", action="store_true",
                     help="actually call OpenAI (without it every run is a dry run)")
    art.add_argument("--again", action="store_true",
                     help="pay for a prompt that already has candidates")
    art.add_argument("--model", help="image model (default: art.DEFAULT_MODEL)")
    art.add_argument("--size", help="WxH, edges multiples of 16 (default: art.DEFAULT_SIZE)")
    art.add_argument("--quality", help="low|medium|high|xhigh|max (default: high)")

    # ── the card pipeline (studio/pipeline.py, studio/polish.py) ──
    stt = sub.add_parser("status", help="where each card stands in the nine stages")
    stt.add_argument("slug")
    stt.add_argument("cards", nargs="*", help="card numbers or names (default: all)")
    ph = sub.add_parser("photos", help="stage 1/2: import reference photos, metadata stripped")
    ph.add_argument("slug")
    ph.add_argument("items", nargs="+", metavar="SUBJECT FILE",
                    help="the subject (person, pet, place or thing; one folder each), then the "
                         "files -- or, with --base, only the files")
    ph.add_argument("--base", type=int, metavar="NUM", help="import as card NUM's base images")
    sj = sub.add_parser("subjects", help="who/what appears on a card (photos/<subject>/)")
    sj.add_argument("slug")
    sj.add_argument("card")
    sj.add_argument("subjects", nargs="+")
    sj.add_argument("--reason")
    co = sub.add_parser("collection", help="every style card's Treatment: core vs punctuation")
    co.add_argument("slug")
    sc = sub.add_parser("stylecard", help="stage 4: scaffold a card's style card from its refs")
    sc.add_argument("slug")
    sc.add_argument("card")
    ap = sub.add_parser("approve", help="Sean's sign-off: art (stage 6) or final (stage 9)")
    ap.add_argument("slug")
    ap.add_argument("card")
    ap.add_argument("which", choices=["art", "final"])
    ap.add_argument("--words", required=True, help="Sean's words, kept verbatim")
    for name, helptext in (("frame", "stage 7: render the card in the house frame"),
                           ("polish", "stage 8: OpenAI repaints the frame only (dry run unless --go)"),
                           ("qa", "stage 9: the checks before Sean's final sign-off"),
                           ("render", "the print file (1/8in bleed) and a home-test PDF")):
        x = sub.add_parser(name, help=helptext)
        x.add_argument("slug")
        x.add_argument("card")
        if name == "polish":
            x.add_argument("--go", action="store_true")
            x.add_argument("--again", action="store_true")

    tu = sub.add_parser("touchup", help="a masked fix to one candidate (dry run unless --go)")
    tu.add_argument("slug")
    tu.add_argument("card")
    tu.add_argument("src", help="the candidate file in art/<num>/, e.g. abc123-2.png")
    tu.add_argument("--box", action="append", required=True,
                    help="x,y,w,h as fractions of the image (repeatable): the only areas repainted")
    tu.add_argument("--ref", action="append", help="a reference image inside the set (repeatable)")
    tu.add_argument("--note", required=True, help="what to fix inside the boxes")
    tu.add_argument("--go", action="store_true")

    nb = sub.add_parser("neighbors", help="each card's nearest REAL cards in CardBERT space")
    nb.add_argument("slug")
    nb.add_argument("--k", type=int, default=8, help="neighbours kept per card (default 8)")
    nb.add_argument("--show", type=int, default=3, help="neighbours printed per card")

    ex = sub.add_parser("export", help="every polished card at the exact Magic card size: "
                        "MPC 300 dpi, 600 dpi, and trimmed (no bleed), plus the card back")
    ex.add_argument("slug")
    ex.add_argument("--out", help="output folder (default: export/ inside the private set)")

    bk = sub.add_parser("back", help="a custom card back: n options from art/back/style-card.md "
                        "(dry run unless --go); --pick FILE finishes one at exact card shape")
    bk.add_argument("slug")
    bk.add_argument("--n", type=int, default=4)
    bk.add_argument("--go", action="store_true")
    bk.add_argument("--pick", help="an option file in art/back/, e.g. abc123-3.png")



def main(args) -> int:
    cmd = args.studio_command
    if cmd == "ingest":
        from manamap.studio import ingest
        return ingest.main(args)
    if cmd == "verify":
        from manamap.studio import verify
        return verify.main(args)
    if cmd == "serve":
        from manamap.studio import server
        return server.main(args)
    if cmd in ("status", "approve", "subjects"):
        from manamap.studio import pipeline
        return {"status": pipeline.status_main, "approve": pipeline.approve_main,
                "subjects": pipeline.subjects_main}[cmd](args)
    if cmd in ("frame", "polish", "qa", "render", "touchup"):
        from manamap.studio import polish
        return {"frame": polish.frame_main, "polish": polish.polish_main, "qa": polish.qa_main,
                "render": polish.render_main, "touchup": polish.touchup_main}[cmd](args)
    if cmd == "photos":
        from manamap.studio import art
        subject, files = (None, args.items) if args.base is not None else (args.items[0], args.items[1:])
        if not files:
            raise SystemExit("no files given")
        got = art.import_photos(args.slug, files, subject=subject, base_of=args.base)
        for g in got:
            print(f"  {g.relative_to(g.parents[2])}  (metadata stripped)")
        return 0
    if cmd == "stylecard":
        from manamap.studio import art, sandbox
        card = art.find(sandbox.load_set(args.slug)["cards"], [args.card])[0]
        print(art.stylecard_scaffold(args.slug, card))
        return 0
    if cmd == "art":
        from manamap.studio import art
        return art.main(args)
    if cmd == "collection":
        from manamap.studio import art
        return art.collection_main(args)
    if cmd == "neighbors":
        from manamap.studio import neighbors
        return neighbors.main(args)
    if cmd == "export":
        from manamap.studio import export
        return export.export_main(args)
    if cmd == "back":
        from manamap.studio import export
        return export.back_main(args)
    raise SystemExit(f"unknown studio command {cmd}")
