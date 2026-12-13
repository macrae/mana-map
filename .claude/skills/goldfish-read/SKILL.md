---
name: goldfish-read
description: Write the agent commentary at the top of a deck's goldfish page — compute the findings, spawn goldfish-reader, merge (which refuses prose whose numbers are not a cited finding's), have goldfish-read-skeptic attack it, revise until it passes — producing data/decks/<slug>/goldfish_read.json. Spends agent tokens, so it runs on Sean's word. Use when Sean asks for the read or commentary on a deck's goldfish page, or after a re-read when the page says the read was written for an older reading.
---

# The goldfish read (reader ⇄ skeptic)

The goldfish page (`viz/goldfish.html?deck=<slug>`) shows figures; this writes the short
commentary above them. The findings are computed from the same dashboard the page draws;
the prose is a headline and two to four titled sections that follow one line of thought,
may cite only those findings and quote only their figures, a few at most; the page shows the read with
its state (reviewed, not reviewed, or written for an older reading).

**It costs tokens:** per deck, one `goldfish-reader` run and one `goldfish-read-skeptic`
run, and one more of each per revision (at most two revisions). Say the count before
starting ("3 decks = 6 to 18 agent runs") and never run it unasked.

1. **Is there something to read, and is it current?**
   `.venv/bin/manamap pilot goldfish-read <slug>`. "Nothing to read" → stop: the deck
   needs a profile or a reading first. If the dashboard's reading is on an older model
   or list, re-read the deck first (`regen --slug <slug>`), or the read is written for
   figures about to move. A read already `reviewed` → report it and do not spawn.
2. **Write.** Spawn `goldfish-reader` with `MODE: write` and the slug (by its own
   `subagent_type`). It returns a path.
3. **Merge.** `.venv/bin/manamap pilot merge-goldfish-read <slug>`. A refusal goes back
   to the reader with the errors, as `MODE: revise`; never hand-patch prose.
4. **Review.** Spawn `goldfish-read-skeptic` with the slug. Then
   `.venv/bin/manamap pilot merge-goldfish-read <slug> --verifier`.
5. **`revise`?** Spawn `goldfish-reader` with `MODE: revise` and the objections file's
   path; go to 3. At most two revisions. If the third verdict is still `revise`, stop:
   the read stays on the page marked not reviewed, and you report the standing objections.
6. **Gate.** `.venv/bin/manamap pilot validate-goldfish-read <slug>`.
7. **Report** the headline, the verdict and rounds, and each open question with its
   `settled_by`. Route none of them unasked. Several decks: one deck at a time is not
   required; the agents for different decks are independent and can run in parallel.

Decks in one run: those Sean named. "All" means the decks `manamap pilot experiments`
lists as profiled.
