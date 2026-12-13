"""Gate for `goldfish_read.json`: every citation is a finding beside it and every number
in the prose is one of a finding it cites. Freshness is a state the page shows, never a
failure here: a reading that moved makes the prose older, not wrong."""

from manamap.pilot import gf_read as gr
from manamap.pilot.common import report_errors


def main(args):
    doc = gr.read(args.slug)
    if doc is None:
        print(f"{args.slug}: no {gr.ARTIFACT}")
        return
    report_errors(f"{args.slug}: {gr.ARTIFACT}", gr.validate(doc))
    live = gr.with_prose(gr.skeleton(args.slug), doc)
    state = ("no prose" if not doc.get("prose") else "reviewed" if gr.reviewed(live)
             else "current, not reviewed" if gr.current(live) else "written for an older reading")
    print(f"{args.slug}: {gr.ARTIFACT}: {len(doc.get('findings') or [])} finding(s), {state}, OK")
