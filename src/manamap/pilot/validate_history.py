"""`validate-history`: a deck's CHANGELOG.md equals what its merged branches render
(roadmap 4.10). Rendered, never hand-written; see `history.py`. Absent is absent."""

from manamap.pilot import history
from manamap.pilot.common import deck_dir, report_errors


def validate(slug):
    """[] when the file is what the record renders; else the reason."""
    path = deck_dir(slug) / history.ARTIFACT
    if path.read_text(encoding="utf-8") != history.render(slug):
        return [f"{history.ARTIFACT} is not what its branches render — `manamap pilot history "
                f"{slug} --write`; never hand-edit it"]
    return []


def main(args):
    path = deck_dir(args.slug) / history.ARTIFACT
    if not path.is_file():
        print(f"{args.slug}: no {history.ARTIFACT} (absent means absent) — "
              f"`manamap pilot history {args.slug} --write`")
        return
    report_errors(f"{args.slug} — {history.ARTIFACT}", validate(args.slug),
                  ok_line=f"OK   {args.slug} — {history.ARTIFACT}: "
                          f"{len(history._branches(args.slug))} merge(s)")
