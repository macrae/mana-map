"""Gate for a branch's `branch_read.json`: every citation is a finding beside it, every
number in the prose is one of a finding it cites, the stored state is the derived one, and
the findings are the branch's measurement as it stands (`net-change --write` and
`branch-read --write` rewrite them; prose that the findings moved under is marked, not
refused)."""

from manamap.pilot import branch_read as br
from manamap.pilot.common import report_errors


def main(args):
    branch = getattr(args, "branch", None)
    if not branch:
        raise SystemExit(f"{br.ARTIFACT} lives on a branch: `--branch <name>`")
    doc = br.read(args.slug, branch)
    if doc is None:
        print(f"{args.slug}@{branch}: no {br.ARTIFACT}")
        return
    report_errors(f"{args.slug}@{branch}: {br.ARTIFACT}", br.validate(doc, args.slug, branch),
                  f"OK   {br.ARTIFACT} for {args.slug}@{branch}: "
                  f"{len(doc.get('findings') or [])} finding(s), {doc.get('state')}")
