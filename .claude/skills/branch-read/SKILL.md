---
name: branch-read
description: Write the agent commentary at the top of a branch's scorecard (viz/branch.html, the call chapter) — compute the findings from its net-change, claims, KPIs, bracket and pile, spawn branch-reader, merge (which refuses prose whose numbers are not a cited finding's), have branch-read-skeptic attack it, revise until it passes — producing data/decks/<slug>/branches/<b>/branch_read.json. Spends agent tokens, so it runs on Sean's word. Use when Sean asks for the read or commentary on a branch's net-change, or after a re-measure when the scorecard says the read was written for an older reading.
---

# The branch read (reader ⇄ skeptic)

The branch page's scorecard shows a hypothesis's claims, the deck's KPIs and guardrails,
the bracket and every row as cards and charts; this writes the short commentary above
them. The findings are computed (`manamap pilot branch-read`); the prose may cite only
them and quote only their figures; the page shows the read with its state (reviewed, not
reviewed, written for an older reading).

**It costs tokens:** one `branch-reader` run and one `branch-read-skeptic` run, and one
more of each per revision (at most two). Say the count before starting and never run it
unasked.

0. **Claims.** A hypothesis reads best with its claims named, each on one net-change row:
   `manamap pilot deck-branch <slug> hypothesis <b> --claim "NAME=ROW:better|hold|cost"`
   (repeatable, replaces them whole). Propose claims from the hypothesis's own words;
   set them only on Sean's word, or when he asked for the read and the hypothesis states
   them plainly (say which you set).
1. **Is there something to read, and is it current?**
   `.venv/bin/manamap pilot branch-read <slug> --branch <b>`. "Nothing to read" → the
   branch needs `net-change <slug> --branch <b> --write` first. A measurement on an older
   model or list → re-measure first. A read already `reviewed` → report it, do not spawn.
   `branch-read <slug> --branch <b> --write` refreshes the findings (after a claims change).
2. **Write.** Spawn `branch-reader` with `MODE: write`, the slug and the branch.
3. **Merge.** `.venv/bin/manamap pilot merge-branch-read <slug> --branch <b>`. A refusal
   goes back to the reader with the errors as `MODE: revise`; never hand-patch prose.
4. **Review.** Spawn `branch-read-skeptic` with the slug and branch, then
   `merge-branch-read <slug> --branch <b> --verifier`.
5. **`revise`?** Spawn `branch-reader` with `MODE: revise` and the objections file; go to
   3. At most two revisions; a third `revise` stops, the read stays marked not reviewed,
   and you report the standing objections.
6. **Gate.** `.venv/bin/manamap pilot validate-branch-read <slug> --branch <b>`.
7. **Report** the headline, the verdict and rounds, each open question with its
   `settled_by`, and the page: `viz/branch.html?deck=<slug>&branch=<b>`.
