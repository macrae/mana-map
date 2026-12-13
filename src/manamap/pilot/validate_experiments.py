"""`validate-experiments`: a deck's goldfish log is well formed (2026-12-12). Every run has
its rows with a difference and what the run could resolve, names a thesis that was open
when it ran, and no thesis is opened twice or closed without a reason. Form only: a log
records what an instrument read, and nothing here judges the figures."""

from manamap.pilot import experiments
from manamap.pilot.common import deck_dir, report_errors


def validate(slug):
    errors, state = [], {}
    try:
        log = experiments.lines(slug)
    except ValueError as exc:
        return [f"{experiments.ARTIFACT} is not one JSON object a line: {exc}"]
    for i, ln in enumerate(log, 1):
        tag = f"line {i}"
        kind = ln.get("type")
        if kind == "thesis":
            tid = ln.get("id")
            if ln.get("event") == "open":
                if tid in state:
                    errors.append(f"{tag}: thesis {tid!r} opened twice")
                if not str(ln.get("question") or "").strip():
                    errors.append(f"{tag}: thesis {tid!r} has no question")
                state[tid] = "open"
            elif ln.get("event") == "close":
                if state.get(tid) != "open":
                    errors.append(f"{tag}: thesis {tid!r} closed while not open")
                if ln.get("state") not in experiments.STATES or not str(ln.get("why") or "").strip():
                    errors.append(f"{tag}: thesis {tid!r} closed without a state and a reason")
                state[tid] = ln.get("state")
            else:
                errors.append(f"{tag}: a thesis line is an open or a close")
        elif kind == "run":
            if ln.get("thesis") is not None and state.get(ln["thesis"]) != "open":
                errors.append(f"{tag}: run #{ln.get('n')} names thesis {ln['thesis']!r}, which "
                              f"was not open when it ran")
            if ln.get("group") is not None and ln.get("thesis") is None:
                errors.append(f"{tag}: run #{ln.get('n')} has a group and no thesis")
            if not ln.get("iterations") or not ln.get("model_version"):
                errors.append(f"{tag}: run #{ln.get('n')} does not say how many games or "
                              f"which model")
            for r in ln.get("rows") or []:
                if r.get("delta") is not None and r.get("mde") is None:
                    errors.append(f"{tag}: run #{ln.get('n')} row {r.get('row')!r} has a "
                                  f"difference and not what the run could resolve")
        elif kind == "baseline":
            if not ln.get("decklist_sha256") or not ln.get("model_version"):
                errors.append(f"{tag}: a baseline does not say which list or which model")
            if not ln.get("rows"):
                errors.append(f"{tag}: a baseline holds no rows")
            for r in ln.get("rows") or []:
                if r.get("rate") is None or len(r.get("ci95") or []) != 2 or not r.get("n"):
                    errors.append(f"{tag}: baseline row {r.get('row')!r} needs its figure, "
                                  f"its interval and its games")
        else:
            errors.append(f"{tag}: type {kind!r} is not a thesis, a run or a baseline")
    return errors


def main(args):
    if not (deck_dir(args.slug) / experiments.ARTIFACT).is_file():
        print(f"{args.slug}: no {experiments.ARTIFACT} (absent means absent)")
        return
    n = sum(1 for ln in experiments.lines(args.slug) if ln.get("type") == "run")
    report_errors(f"{args.slug} — {experiments.ARTIFACT}", validate(args.slug),
                  ok_line=f"OK   {args.slug} — {experiments.ARTIFACT}: {n} run(s)")
