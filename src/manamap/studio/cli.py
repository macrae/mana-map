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

    nb = sub.add_parser("neighbors", help="each card's nearest REAL cards in CardBERT space")
    nb.add_argument("slug")
    nb.add_argument("--k", type=int, default=8, help="neighbours kept per card (default 8)")
    nb.add_argument("--show", type=int, default=3, help="neighbours printed per card")

    ren = sub.add_parser("render", help="print-ready PNGs through the viewer's template")
    ren.add_argument("slug")
    ren.add_argument("cards", nargs="*", help="card numbers (default: all)")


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
    if cmd == "art":
        from manamap.studio import art
        return art.main(args)
    if cmd == "neighbors":
        from manamap.studio import neighbors
        return neighbors.main(args)
    if cmd == "render":
        from manamap.studio import render
        return render.main(args)
    raise SystemExit(f"unknown studio command {cmd}")
