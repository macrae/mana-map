---
name: build-pile
description: Build a dev branch's PILE from its hypothesis — break the hypothesis into angles, ask the sub-agents what each angle needs (strategist, rules-question, data-analyst), hunt every angle wide with card-scout (oracle phrasings, keyword features and the ability embedding), judge the pool with card-judge against the card each would replace, and write the better and situational ones into the branch's pile with a reason each. Never stages or merges. Spends agent tokens, so it runs on Sean's word. Use when Sean says "build a pile for <branch>", "find cards for this hypothesis", "work the slot", or opens a dev branch with a hypothesis and an open slot.
---

# Build a pile from a hypothesis (2026-12-14)

A dev branch is a hypothesis with a pile of cards to test it
(`docs/plans/workbench-next-phase-eng-2026-12.md`, E-BR-1). This skill fills the pile.
Every card it writes carries the angle it answers, why it is there, the card it would
replace and the judge's call. **Sean decides what goes into the list**: this skill never
stages, overrides, proposes or merges.

**It costs tokens.** One `card-scout` per angle (at most five), one `card-judge`, and at
most two question agents. Say the count before starting ("3 angles: 3 scouts, 1 judge,
1 strategist question"), and stop at the number Sean named if he named one.

## 0. Read the branch (free)

- `manamap pilot deck-branch <slug> list` and `deck-branch <slug> pile <branch>`: the
  hypothesis, the stage (refuse anything but `dev`), the OPEN SLOTS, and what is already
  in the pile (never hunt it again).
- `manamap pilot context <slug> --slice summary plays cards pilot`: what the deck does,
  in the pilot's words.
- `manamap pilot experiments <slug>`: the deck's gate and outcome rows. An angle names the
  row it should move, so the branch can be measured against it later.
- `data/decks/<slug>/protected.json` and his standing keeps (memory): a keep is never an
  incumbent.
- `manamap pilot deck-branch <slug> build-card <branch>`: the bracket and Game Changer
  allowance. A candidate past the allowance is not hunted for.

A branch on the null hypothesis: ask Sean for the hypothesis in one line, and stop.

## 1. Angles (free)

Break the hypothesis into **two to five angles**. Each is one job a card could do toward
it, written down before any search:

- **job**: in words ("a creature that turns each noncreature spell into a body").
- **phrasings**: two to four `--oracle` regexes for that job (what cards SAY, never
  `--type` alone: the pilot's rule, 2026-11-28).
- **seed**: the card in the list that does the job best, or the open slot's card, for the
  ability embedding (`--seed`, `similar-cards`).
- **incumbent**: the card a winner replaces: the open slot's card, or the weakest card in
  the list doing that job (say which and why).
- **row**: the goldfish row it should move ("killed by T10", "creatures cast by T6"), or
  "none — the goldfish cannot see this" when that is the truth (`model-coverage`).

Show Sean the angles, one line each, and go on without waiting.

## 2. Questions (at most two agents)

Ask only when an angle hangs on something the Context does not settle:

- strategy ("what does a creature-dense Heliod win with?") → `strategist`
- an interaction ("does a flickered Loran return before the end step?") → `rules-question`
- a figure ("how many creatures does the list cast by T6?") → `data-analyst`

Fold each answer into the angle it serves (a new phrasing, a different incumbent, an angle
dropped). Quote the answer's one deciding line in the report.

## 3. Hunt (one card-scout per angle, in parallel)

Spawn `card-scout` per angle with: the slug, the hypothesis, the angle's job, phrasings,
seed and incumbent, the Game Changer allowance, the cards already in the pile, and the hunt
name `<branch>-<angle-slug>`. Each must search the phrasings, the seed's neighbours in the
ability space (`--seed`, `similar-cards`) and at least one keyword-feature query
(`--role`, `--channel` or a keyword in `--oracle`). Score each with
`manamap pilot hunt <slug> --hunt <name>`; a NARROW hunt widens once.

## 4. Judge (one card-judge)

Spawn `card-judge` with the union of the pools (deduplicated, at most 40, the scouts'
off-path cards kept in), the hypothesis as the context, and per candidate its angle's job
and incumbent. Save its JSON and check it:
`manamap pilot validate-judgment <slug> --file <path>`. A failed check goes back to the
judge once with the errors.

## 5. Write the pile

Keep `better` and `situational`. Write a JSON list, one object per card:
`{"name", "why", "angle", "slot", "verdict", "against", "query"}` (`slot` is the open
slot it fills, if any; `against` is the incumbent; `why` is the judge's, verbatim, at most
400 characters; `query` the phrasing that found it). Then:

```bash
manamap pilot deck-branch <slug> pile <branch> --pile-json <file> --source "hunt:<branch>-<date>"
```

The pile prints with each card's verdict and reason. `worse` cards are not written; say
how many there were.

## 6. Report

- The angles, and the question answers that changed them.
- The pile, grouped by angle, better first: card, the card it replaces, one line of why,
  the row it should move.
- Hunt breadth (BROAD/NARROW per angle) and anything no scout could search for.
- The next step is Sean's: `deck-branch <slug> override <branch> --card X --accept --why
  "…"` fills a slot, or `stage --out A --in B`; then `net-change <slug> --branch <branch>`
  measures it. Offer `/branch-loop` to carry the branch from there.

## Never

- stage, override, propose or merge; write any file but the branch's pile (through the
  command) and your scratch JSON;
- put a keep up as an incumbent, or a card past the Game Changer allowance in the pile;
- rank by the goldfish: the judge argues a card the model cannot read in words.
