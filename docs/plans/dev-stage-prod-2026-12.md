# Dev, stage, prod: how a deck change is explored, formalized and sleeved (proposed 2026-12-13)

*Status: PROPOSED, not approved. Written after the pilot pinned the eight profiled decks
(2026-12-13) and asked to "tie the refactor back to iteration, exploration and measurement of
the science behind tuning your deck". Grounded in one real walkthrough (Meren's 36th land,
below). Nothing here is built.*

## The three stages (the pilot's words, 2026-12-13)

| | What it is | What it feels like | What it produces |
|---|---|---|---|
| **Dev** | Exploration: analysing, playing, moving cards around | fast, flexible, iterative, ephemeral | ad-hoc readings, nothing formal |
| **Stage** | A change moved from dev onto a feature branch | formal: KPIs set and assessed | a diff and a net change against prod |
| **Prod** | The sleeved deck | played | the pilot's notes, attached to the version |

**Dev has four entry points**:
1. an idea about a new deck, or an update or refactor of an existing one
2. a subset of cards to consider for a deck
3. a single card that may replace one in the deck
4. cards collected in the map for a deck

Jarvis and the agent network do the analysis at every stage.

## Where today's tools sit

| Stage | Exists | Missing or wrong |
|---|---|---|
| Dev | `try` (paired vs the list, writes nothing), `edit --dry-run`, `card-search`, `similar-cards`, Jarvis → card-scout ⇄ card-judge, `thesis open`, the map's library piles, Curate | **No workspace.** A `try` is gone once printed (unless `--log`); library piles live in browser `localStorage`, not with the deck; no page |
| Stage | `deck-branch new/stage`, `net-change --write`, `stress --branch`, the branch page, a study, `propose --study` | **Branches do dev's job** (Edgar has 17); a branch can sit staged and never measured; the package is assembled by hand |
| Prod | `deck-version paper`, merge, version tags, captain's log, Deck Context, the pinned baseline (`experiments --snapshot`) | Mostly right. Bench decks are edited in place (`edit`, the deck page's "Change it"), which is dev on prod |

**The diagnosis: dev has no home, so it leaks into stage (branch sprawl) and into prod
(in-place edits).**

## The walkthrough that grounds this: Meren's 36th land (2026-12-13)

- **The idea** (the deck doctor's `lean_into`): go to 36 lands with a fifth Swamp. On the
  sleeved list (V34) the slot is Ozox.
- **It collided with an open stage branch.** `hulk-v1` (opened 3 Dec, study 034: "yes, ozox
  out, stage it") already spends Ozox's slot on Protean Hulk, plus Blasting Station → Morbid
  Opportunist and Scute Swarm → Birds of Paradise.
- **One slot, two ideas, one decision.** Finding that meant reading the diagnosis, a study
  and a branch. Nothing held the two ideas side by side.
- **The old evidence was stale.** The diagnosis's `try` ran when the goldfish read Ozox as a
  plain 3/2; the 2026-12-13 release reads Jumblebones.

Re-run in dev:

| Swap | Result | Cost of getting it |
|---|---|---|
| Ozox → Swamp | Mana better: missed drop by T5 40.5% → 37.1% [−4.2, −2.6], mulligans 19.0% → 17.4%. Gate 0.598 → 0.601 and turn-8 kill 0.564 → 0.564 don't move. A combo line whole by T8 falls 2.3% → 1.4% | **74 s** on a cold cache; **85 lines** of output, with the deck's own gate and win at the bottom |
| Deadly Rollick → Swamp | Nothing: rows withheld because the goldfish cannot read Rollick | Dev gets no reading at all |

And at the stage end, `hulk-v1` had sat staged for ten days with no measurement behind it:
no net change, no KPI profile, no stress, no objective.

## The proposal

### Dev: a sandbox per idea

A **sandbox** is a named, uncommitted workspace on one deck. There can be several, and they
are cheap to throw away.

- **Where it lives:** `data/decks/<slug>/sandboxes/<name>/`, gitignored, so it survives a
  restart but never reaches a commit.
- **What it holds:**
  - the idea, in a sentence (entry point 1)
  - a **pile**: candidate cards, from a hunt, a library pile or typed in (entry points 2 and 4)
  - the **working delta**: cuts and adds against the deck's live list (entry point 3 is a
    one-card delta)
  - a **run log**: every reading the sandbox has taken
- **Measuring is ad hoc and fast.** Every change to the delta takes a **quick read**: about
  2,000 paired games, the deck's declared gate, win and guardrails only, a few seconds. A
  **full read** (10,000 games, every row) is one click away, and so is any single stress hit.
- **A blind card is shown, not refused.** Its rows are labelled CEILING (a blind add) or
  FLOOR (a blind cut); stage is where blindness is enforced.
- **Jarvis works inside it.** "Find me cheaper sac outlets" fills the pile; "try the best
  two" puts them in the delta and reads it.
- **Two sandboxes on one deck are visible together**, so a collision like the land against
  Hulk shows up as two deltas wanting one slot.

### Stage: promoting a sandbox to a branch

`promote` freezes the delta into a branch and builds **the package**, one diff against prod:

1. the card diff
2. coverage: what the goldfish cannot see of each changed card (the blind rule applies here)
3. the net change: the sixteen Holm-corrected rows, paired
4. the deck's KPI profile (gate, win, guardrails) on both lists, with the paired difference
5. every declared stress test on both lists, paired
6. a goldfish read of the difference (agent-written, on the pilot's word)
7. a study, only for a change bigger than a swap or two

**A branch says what its package is missing** until it is complete (`deck-status` and the
branch page), so a staged branch can no longer sit unmeasured. The package is evidence, never
a gate on the decision: the pilot decides, in a line in the pilot's own words.

### Prod: merging on the pilot's word

Merge does what it does today: the version, the tag, the paper lock. Added:
- `experiments --snapshot` runs at merge, so the new version's baseline is pinned as it
  ships.
- The captain's log, the Deck Context and the baseline all hang off that version, which is
  the across-versions history the goldfish page draws.

### One page per deck: "Tune"

Three lanes, left to right:
- **Dev:** open sandboxes, each with its idea, pile, delta and a live strip (gate, win,
  guardrails, with intervals against prod)
- **Stage:** branches, each with its package and what it still lacks
- **Prod:** the sleeved version, its pinned baseline, the pilot's latest notes

Two actions move a change rightward: **Promote** (dev → stage) and **Merge** (stage → prod,
on the pilot's word). It replaces the deck page's "Change it" panel as the place a deck is
changed.

## Decisions for the pilot

1. **Do bench and brewing decks skip stage?** Proposed: yes. A deck not yet sleeved goes
   dev → save as a version; stage becomes mandatory once a deck has a paper lock.
2. **How ephemeral is dev?** Proposed: on disk, gitignored, with a discard. The sandbox's run
   log reaches the experiment log only when promoted.
3. **What does a promotion need?** Proposed: one line of the pilot's why. The package is
   built after promotion; a study is optional for one or two swaps.
4. **What happens to today's 30-odd open and decided branches?** Proposed: decided ones stay
   as history; each open one is either re-entered as a sandbox or measured into a full
   package.

## Build slices (each a commit, tests proven red)

1. **KPI-first `try`.** The deck's declared gate, win and guardrails lead in about five
   lines; the sixteen rows fold behind them. Behaviour, not wording, is tested: the declared
   rows come first, a deck with no profile falls back to today's order.
2. **Quick read.** `try --quick` (about 2,000 games, declared rows only) with its intervals
   shown as they are (wider); timed against the 74 s cold run.
3. **Blind as a label in dev.** `try --quick` shows a blind card's rows as CEILING/FLOOR
   rather than withholding them; full `try` and stage keep today's refusal.
4. **The sandbox.** `manamap pilot sandbox <slug> new|add|cut|pile|read|list|discard`,
   gitignored storage, the run log; the library pile can be imported from the map.
5. **Promote and the package.** `sandbox promote` → branch + net change + profile + stress,
   one command; the branch reports what it lacks.
6. **The Tune page.** `viz/tune.html?deck=<slug>`, local only, over a `/api/tune` endpoint;
   the three lanes, Promote and Merge.
7. **Snapshot at merge.** `deck-branch merge` appends the baseline.

Slices 1–3 make dev feel like dev with no new concepts; 4–5 give it a home; 6 is the face.

## What the hulk-v1 package showed (2026-12-13)

Measured by hand (`net-change --branch hulk-v1 --write`, `stress --branch hulk-v1`, about seven
minutes together): the gate +0.020 and the turn-eight kill +0.016, all four guardrails held, 14
generic rows better and 1 worse; under every hit the branch keeps its edge but for the wipe,
where the lists are level. Two more gaps, both for slice 5:

- **Stress on a branch is not paired against prod.** It reports the branch clean against the
  branch hit; prod's figures come from a separate run, so there is no interval on the
  difference. The package needs each hit read on both lists, paired.
- **"Seen" can hide an unread trigger.** Protean Hulk reads as a 6/6 body; its death tutor is
  not modelled, yet `model-coverage` calls it seen (Sai is the same case). The package must
  say "body read, ability not" and treat such a card's rows as a floor.

## Open from the walkthrough

- **Meren:** the land and Hulk want one slot. Choices: (a) Swamp for Ozox on prod, Hulk
  dropped or rethought; (b) merge Hulk, then the Swamp takes Rollick's slot (blind to the
  goldfish); (c) Hulk and Swamp both, a different card out, a question for the card-judge.
  The `hulk-v1` package (net change and stress) is being measured to inform it.
