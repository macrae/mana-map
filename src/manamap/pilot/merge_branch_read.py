"""Merge the branch-reader's prose (or, with `--verifier`, the skeptic's verdict) into a
branch's `branch_read.json`. The skeleton is recomputed; only whitelisted prose is taken."""

from manamap.pilot import branch_read as br


def main(args):
    branch = getattr(args, "branch", None)
    if not branch:
        raise SystemExit("`--branch <name>`")
    path, doc = br.merge(args.slug, branch, verifier=getattr(args, "verifier", False))
    what = f"the skeptic's verdict ({doc['review']['verdict']})" if args.verifier else "the prose"
    print(f"{args.slug}@{branch}: merged {what} -> {path} ({doc['state']})")
