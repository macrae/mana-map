"""`branch.json` — the form check on a branch, and on the decision to merge it.

**THE LAST TRACKED PILOT ARTIFACT WITH NO GATE.** Every other one on a branch —
`net_change.json`, `cards.json`, `deck_map.json`, the measurements — is validated
and freshness-tested; `branch.json`, which holds the objective the branch is
graded against and now the pilot's acceptance of it, was checked by nothing. The
rule it violated is `CLAUDE.md`'s: *a new tracked artifact needs a gate in the
same commit*. It shipped without one and the omission survived two development
cycles because branches were the newest thing in the repo and nothing had gone
wrong yet.

WHAT IT CHECKS is the discipline, not the figures. Nothing here re-measures:

  1. **AN OBJECTIVE NAMES A REAL AXIS, AND NOT AN AUTHORED ONE.** The
     `MEMBERSHIP_AXES` ban has lived as a loose test that walked every tracked
     `branch.json` — a gate is where it belongs, because the reason is permanent:
     `engine_online_*` asks whether the parts named in an AUTHORED file were
     drawn, so its sign can be flipped by an edit. Three declarations of one
     Ur-Dragon list gave +0.007, −0.036 and +0.014 over the same 10,000 games.

  2. **A PROPOSAL SAYS WHAT IT INTENDS TO BECOME.** Without `as_version` a
     proposal cannot be found to have been outrun by another merge, which is
     `PROPOSED · OUTRUN` and the whole reason `base_version` exists.

  3. **A PROPOSAL FREEZES BOTH SHAS.** `decklist_sha256` is the list the pilot
     accepted; `accepted_on.decklist_sha256` is the list the report measured. One
     without the other cannot answer "has this gone stale", and staleness is the
     only thing standing between a decision and a list that quietly moved under
     it.

  4. **A PROPOSAL RESTS ON A STUDY (2026-11-21).** `accepted_on.study` names the
     study id, `decided_by` is non-empty and the decision is `approve`; the
     instrument's read, if any, sits under `accepted_on.instrument` and gates
     nothing. The LEGACY shape (no `study`, a bare `state`) stays valid for the
     proposals written before this date, under its old rule: an acceptance over a
     `do not merge` read carries a `forced_reason`.

  5. **`merged` AND `proposal` DO NOT CONTRADICT.** A merged branch that still
     advertises an unfulfilled proposal reads as pending work that is already
     done.

  6. **`objective_history`, IF PRESENT, HAS A SHAPE.** It was hand-added to
     `eminence-v3` when that branch's objective moved off an authored axis, and
     since 2026-10-21 `deck_branch.reaim` writes it too (in this shape since
     2026-10-25; it first wrote one the gate refused). An ungated key is the shape
     a typo lives in forever, so it is either checked or it is deleted.

WHAT IT DELIBERATELY DOES NOT CHECK is whether the branch is BLOCKED, READY,
STALE or OUTRUN. Those are derived from the collection and from git on every
read — `deck_branch.branch_state` — and a gate that froze them would be asserting
a fact about cardboard that stops being true when a card lands in a box. Closure
is derived, never declared; the same rule `validate_pending` earned.
"""

import json

from manamap.pilot.common import deck_dir, report_errors

ARTIFACT = "branch.json"

#: The keys a v2+ file owes. `v1` predates the objective requirement and is
#: tolerated — the same allowance `deck_branch.new` documents — because a file
#: that loaded yesterday must load today.
REQUIRED = ("slug", "branch", "opened")

PROPOSAL_REQUIRED = ("at", "as_version", "base_version", "decklist_sha256",
                     "accepted_on")


def validate(doc, slug=None, branch=None):
    from manamap.pilot import candidates, deck_branch, deck_versions, net_change

    errors = []
    for key in REQUIRED:
        if not doc.get(key):
            errors.append(f"no {key!r}")
    if slug and doc.get("slug") not in (None, slug):
        errors.append(f"slug is {doc.get('slug')!r}, but it lives under {slug!r}")
    if branch and doc.get("branch") not in (None, branch):
        errors.append(f"branch is {doc.get('branch')!r}, but the directory is {branch!r}")

    # `base_sha256` (2026-10-10): the deck's list when the branch was cut, which
    # `deck_branch.base_moved` compares to the list on every read. Written by
    # `new()` only; absent on older branches, and that is allowed.
    base = doc.get("base_sha256")
    if base is not None and not (isinstance(base, str) and len(base) == 64
                                 and all(c in "0123456789abcdef" for c in base)):
        errors.append(f"base_sha256 is {base!r}, not a decklist sha256")

    # ── the record (2026-12-14, E-BR-1): absent on older branches, shaped when present ──
    if "hypothesis" in doc and not (isinstance(doc["hypothesis"], str) and doc["hypothesis"].strip()):
        errors.append("hypothesis is empty — leave it out to read the null")
    if "stage" in doc and doc["stage"] not in deck_branch.STAGES:
        errors.append(f"stage is {doc['stage']!r}, not one of {', '.join(deck_branch.STAGES)}")
    claims = doc.get("claims")
    if claims is not None:
        rows_known = net_change.all_rows()
        if not isinstance(claims, list):
            errors.append("claims is not a list")
            claims = []
        for i, c in enumerate(claims):
            if not isinstance(c, dict) or not (c.get("name") and c.get("row")):
                errors.append(f"claims[{i}] needs a name and a row")
                continue
            if c["row"] not in rows_known:
                errors.append(f"claims[{i}] ({c['name']}): {c['row']!r} is not a net-change row")
            if c.get("expect") not in deck_branch.CLAIM_EXPECT:
                errors.append(f"claims[{i}] ({c['name']}): expect {c.get('expect')!r} is not one "
                              f"of {deck_branch.CLAIM_EXPECT}")
    for key, need in (("open_slots", ("out", "at")), ("pile", ("name", "source", "at")),
                      ("overrides", ("card", "call", "why", "at"))):
        rows = doc.get(key)
        if rows is None:
            continue
        if not isinstance(rows, list):
            errors.append(f"{key} is not a list")
            continue
        for i, row in enumerate(rows):
            missing = [k for k in need if not (isinstance(row, dict) and row.get(k))]
            if missing:
                errors.append(f"{key}[{i}]: no {', '.join(missing)}")
            elif key == "overrides" and row["call"] not in deck_branch.CALLS:
                errors.append(f"overrides[{i}]: call {row['call']!r} is not accept or decline")

    # ── the objective ────────────────────────────────────────────────────
    # OPTIONAL since 2026-10-28 (the pilot): a branch is judged on its whole paired
    # profile, and an objective is a GUARD — one row written down before the run.
    # None is a branch with no guard; one that IS given must still be well formed.
    o = doc.get("objective")
    if o is not None:
        for key in ("axis", "op", "value"):
            if key not in o:
                errors.append(f"objective: no {key!r}")
        axis = o.get("axis")
        forge_axis = axis in candidates.FORGE_OBJECTIVE_AXES
        if axis and not forge_axis and axis not in candidates.OBJECTIVE_AXES:
            errors.append(f"objective: {axis!r} is not something the bench measures")
        # A Forge axis is a property of the list AT A TABLE; a goldfish axis has
        # no table. The grammar refuses both mismatches and the gate repeats it.
        if forge_axis and not o.get("pod"):
            errors.append(f"objective: {axis!r} is measured at a table and names no pod")
        if axis and not forge_axis and o.get("pod"):
            errors.append(f"objective: {axis!r} is a goldfish axis and carries a pod "
                          f"({o.get('pod')!r}) it cannot mean anything at")
        if forge_axis and o.get("pod"):
            from manamap.sim import pods
            if not (pods.PODS_DIR / f"{o['pod']}.json").is_file():
                errors.append(f"objective: pod {o['pod']!r} is not a table under data/pods/")
        if axis in deck_branch.MEMBERSHIP_AXES:
            errors.append(
                f"objective: {axis!r} asks whether the parts named in an AUTHORED "
                f"file were drawn — the same hand writes the declaration and reads "
                f"the verdict. Aim at an output the deck produces.")

    # ── objective_history: hand-written, so it owes a shape ──────────────
    hist = doc.get("objective_history")
    if hist is not None:
        if not isinstance(hist, list):
            errors.append("objective_history is not a list")
        else:
            for i, row in enumerate(hist):
                where = f"objective_history[{i}]"
                if not isinstance(row, dict):
                    errors.append(f"{where}: not an object")
                    continue
                for key in ("at", "was", "why_changed"):
                    if not row.get(key):
                        errors.append(f"{where}: no {key!r}")
                was = row.get("was") or {}
                if isinstance(was, dict) and was.get("axis") == o and o:
                    errors.append(f"{where}: records a change to the same axis")

    # ── the proposal ─────────────────────────────────────────────────────
    prop = doc.get("proposal")
    if prop is not None:
        if not isinstance(prop, dict):
            errors.append("proposal is not an object")
            prop = {}
        for key in PROPOSAL_REQUIRED:
            if prop.get(key) in (None, ""):
                errors.append(f"proposal: no {key!r}")
        as_v = prop.get("as_version")
        if as_v and not deck_versions._RELEASE_RE.match(as_v):
            errors.append(
                f"proposal: as_version {as_v!r} is not a release tag like v1.0.2")
        accepted = prop.get("accepted_on") or {}
        if not isinstance(accepted, dict):
            errors.append("proposal.accepted_on is not an object")
            accepted = {}
        if not accepted.get("decklist_sha256"):
            errors.append(
                "proposal.accepted_on: no 'decklist_sha256' — without the sha the "
                "report measured, nothing can say the list has moved since")
        known_states = set(net_change.STATES) | set(net_change.LEGACY_STATES)
        if accepted.get("study"):
            # THE STUDY SHAPE (2026-11-21): the decision names what decided it.
            if not str(accepted.get("study") or "").strip():
                errors.append("proposal.accepted_on.study is empty")
            if not (accepted.get("decided_by") or []):
                errors.append("proposal.accepted_on: a proposal rests on a study and the study "
                              "must say what decided it (decided_by is empty)")
            if accepted.get("decision") not in (None, "approve"):
                errors.append(f"proposal.accepted_on.decision {accepted.get('decision')!r} — only an "
                              f"approved study proposes")
            inst = accepted.get("instrument")
            if inst is not None and not isinstance(inst, dict):
                errors.append("proposal.accepted_on.instrument must be an object or null")
            istate = (inst or {}).get("state")
            if istate and istate not in known_states:
                errors.append(f"proposal.accepted_on.instrument: {istate!r} is not a net-change state")
        else:
            state = accepted.get("state")
            if state and state not in known_states:
                errors.append(f"proposal.accepted_on: {state!r} is not a net-change state")
            if state == "do not merge" and not prop.get("forced_reason"):
                errors.append(
                    "proposal: the net change said DO NOT MERGE and no 'forced_reason' "
                    "says why it was accepted anyway")
        # ── the revision record (#46) ────────────────────────────────────
        #
        # `propose` with the SAME `--as` amends rather than refusing, and pushes
        # the acceptance it replaces onto `history`. Before that the only way
        # back from `PROPOSED · STALE` was `withdraw` + re-propose, which
        # DISCARDED `accepted_on` — the objective, its grade and its reading at
        # the moment the pilot said yes — so a revised decision had no evidence
        # behind it at all.
        #
        # Every entry must still be a proposal-shaped record, or the history is
        # a place to put anything.
        history = prop.get("history")
        if history is not None:
            if not isinstance(history, list):
                errors.append("proposal.history must be a list of previous "
                              "acceptances, oldest first")
            else:
                for i, past in enumerate(history):
                    if not isinstance(past, dict):
                        errors.append(f"proposal.history[{i}] is not an object")
                        continue
                    if "history" in past:
                        errors.append(
                            f"proposal.history[{i}] contains its own history — "
                            f"the record is a flat list, not a chain")
                    for key in ("at", "as_version", "decklist_sha256"):
                        if not past.get(key):
                            errors.append(f"proposal.history[{i}]: no {key!r}")
                    if past.get("as_version") and as_v and past["as_version"] != as_v:
                        errors.append(
                            f"proposal.history[{i}]: as_version "
                            f"{past['as_version']!r} is not {as_v!r} — an amend "
                            f"keeps the version, so a different one in the "
                            f"history means two decisions were merged into one")

        proxy = prop.get("proxy")
        if proxy is not None and not isinstance(proxy, list):
            errors.append("proposal.proxy must be a list of card NAMES, never a "
                          "boolean — a decision about specific cardboard is "
                          "recorded as specific cardboard")
        proc = prop.get("procurement")
        if proc is not None:
            if not isinstance(proc, dict) or not proc.get("note"):
                errors.append("proposal.procurement: no 'note'")

    # ── merged vs proposal ───────────────────────────────────────────────
    merged = doc.get("merged")
    if merged is not None:
        if not isinstance(merged, dict) or not merged.get("at"):
            errors.append("merged: no 'at'")
        elif prop and prop.get("as_version"):
            # A merged branch may KEEP its proposal — that is the record of what
            # was decided and when — but it must not still be advertising work
            # that is done. The state machine reads `merged` first, so this is a
            # form check on the pair rather than a second opinion about it.
            if not merged.get("decklist_sha256"):
                errors.append("merged: no 'decklist_sha256'")

    # ── commits ──────────────────────────────────────────────────────────
    for i, c in enumerate(doc.get("commits") or []):
        for key in ("at", "decklist_sha256", "message"):
            if not (c or {}).get(key):
                errors.append(f"commits[{i}]: no {key!r}")
    return errors


def main(args):
    branch = getattr(args, "branch", None)
    if not branch:
        raise SystemExit(f"{ARTIFACT} lives on a branch — `--branch <name>`.")
    path = deck_dir(args.slug, branch) / ARTIFACT
    if not path.exists():
        raise SystemExit(
            f"{path} not found — `manamap pilot deck-branch {args.slug} new "
            f"{branch} --from <file> --objective \"…\"` first.")
    doc = json.loads(path.read_text())
    errors = validate(doc, slug=args.slug, branch=branch)

    from manamap.pilot import deck_branch
    state, _why = deck_branch.branch_state(args.slug, branch, doc=doc)
    prop = doc.get("proposal") or {}
    tail = f" as {prop['as_version']}" if prop.get("as_version") else ""
    report_errors(
        f"{ARTIFACT} for {args.slug}@{branch}", errors,
        f"OK   {ARTIFACT} for {args.slug}@{branch} — {state}{tail} ◆")


if __name__ == "__main__":
    raise SystemExit("Run via `manamap pilot validate-branch <slug> --branch <name>`.")
