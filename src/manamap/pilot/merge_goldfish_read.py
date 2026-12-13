"""Merge the goldfish-reader's prose (or, with `--verifier`, the skeptic's verdict) into
`goldfish_read.json`. The skeleton is recomputed; only whitelisted prose is taken."""

from manamap.pilot import gf_read as gr


def main(args):
    path, doc = gr.merge(args.slug, verifier=getattr(args, "verifier", False))
    what = f"the skeptic's verdict ({doc['review']['verdict']})" if args.verifier else "the prose"
    print(f"{args.slug}: merged {what} -> {path}")
