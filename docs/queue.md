# The hypothesis queue

**`data/queue.jsonl`** (PRD v2 Phase 2, 2026-10-07) turns pilot feedback into checked,
testable claims, and records what testing them found. It is one fleet-wide,
append-only file. "What's in the queue?" is a single read, and the queue stays small.
The module is `src/manamap/pilot/queue.py` and the skill is `/incubate`.

## The loop

```
pilot feedback ──► incubation-pod ──► challenger (ONE round) ──► promote / drop
                   (≤3 hypotheses)     promote | revise | drop     │
                                         └─ revise ─► one rebuttal ┘
promoted ──► Jarvis tests it with the lightest method ──► result ──► Sean decides
```

- **The pod proposes** at most three claims per run. Each is specific enough to be
  wrong, carries its expected effect, and names the lightest test that settles it:
  `context`, `argument`, `data`, `try`, `rules`, `strategy` or `scenario` (a Forge
  scenario slice: the `scenario-sim` agent builds the board, Sean OKs it, then
  `manamap pilot scenario-ab`; legal since 2026-10-08).
- **The Challenger argues once.** It asks four questions: is there a cheaper
  explanation, is it already answered, can the named test settle it, is it a
  duplicate. A `revise` gets one rebuttal from the pod, and a revision gets the
  Challenger's **second look**: `recheck` yes or no, once (Sean's call, 2026-10-07; it
  cannot ask for another revision). `queue apply` writes the promote or drop that
  follows from those lines itself, so the single round cannot be stretched.
- **Sean can add his own** (`queue add`): it enters as a hypothesis `by: sean`, held to
  the same rule as the pod's (a claim, its expected effect, the lightest test), and it
  still faces the Challenger. It skips the pod, never the round.
- **Jarvis tests a promoted item** only when Sean asks, writes a `result` (with its
  verdict, a one-line answer and the evidence), and hands Sean the call: `stage`,
  `drop`, `watch` or `more`.

## State is derived, never stored

| State | From the lines |
|---|---|
| INCUBATING | a hypothesis and nothing else |
| CHALLENGED | challenged, not yet settled (waiting for the rebuttal or the second look) |
| PROMOTED | promoted, untested; or `decide more` sent it back |
| DROPPED | dropped, with a reason (the Challenger's, or the pod withdrew it) |
| TESTED | a result, waiting for Sean |
| DECIDED | Sean decided |
| KILLED | Sean removed it |
| EXPIRED | live, but no line in 14 days; computed from the dates, and any new line revives it |

`queue.check(line, lines)` is the one statement of the legal transitions. `apply`,
Sean's verbs and `validate-queue` all call it. A draft with an illegal line writes
nothing at all.

## The factory (2026-12-16)

Sean: "hypothesis are formed, they are vetted and prioritized and then queued for
research and investigation... and the R&D results get logged! then the results are
either picked up and iterated on, merged (if they contain recommendations), or closed."

- **Capture, free.** An `idea` line is a raw question: no claim yet, no agent spent.
  State INBOX; TAKEN once a hypothesis names it in `from`; dropped or killed with a
  reason. An idea never expires. Sources: a Keeper pass (`context --install` captures
  every open question it ADDS, keyed by the question so a rewritten answer is not a
  new one), a map pile (`deck-branch pile --csv`), a study's open thread
  (`study call --capture "…"`), and Jarvis hearing Sean (`queue capture`).
- **Vet, on Sean's word.** "Vet the inbox" runs `/incubate`: the pod makes hypotheses
  from the ideas (`from`) or triages them (`{"kind": "triage"}` drops with a reason),
  then the Challenger's one round.
- **Research.** `CHEAP` methods (context, argument, rules, data) run straight after the
  vet; try, strategy and scenario wait for "work the queue N". A `result` must carry
  `evidence` and may carry `recommends`: `{kind: swap, out, in, [branch]}`,
  `{kind: context, text}` or `{kind: model, text}` (a goldfish blind spot).
- **The R&D log.** `queue log` lists every result newest first, with what it rests on,
  what it recommends and the call. The Jarvis board's R&D panel draws the same file.
- **Outcomes.** `decide … iterate --next "…"` (tested again; the next question is a
  child idea in the inbox), `merge` (only a result that recommends something: a swap
  opens a study that carries `queue` and cites the result as an `rnd` fact, and the
  decide line carries the study), `close`, `watch`. The old `more`, `stage` and `drop`
  still read as iterate, merge and close.

## Order

Sean's latest `rank` comes first. Then `priority`: the pilot's weight (2 when the
claim is his: his words, his log, or an idea of his) over the method's cost
(`METHOD_COST`: context and argument 1, rules and data 2, strategy and try 3,
scenario 5), shown with its parts. Then decks by how recently they were played (the
newest captain's-log entry), then age, oldest first. `list` shows the live items and
at most ten promoted ones.

## Commands

```bash
manamap pilot queue capture --deck S --source sean|log:<slug>/<id>|context:<slug>|study:<slug>/<NNN>|pile:<slug>/<b> "…"
manamap pilot queue inbox [--deck S] [--json]
manamap pilot queue log [--deck S] [--since YYYY-MM-DD] [--json]   # THE R&D LOG
manamap pilot queue list [--all] [--deck S] [--json]
manamap pilot queue waiting [--deck S]     # one line when a result waits for Sean or an item expired; else nothing
manamap pilot queue show Q007
manamap pilot queue add --deck <slug> --claim "…" --expect "…" --method try --how "…" [--why "…"]
manamap pilot queue apply data/decks/<slug>/.agent-out/<incubation-pod|challenger>.json
manamap pilot queue rank Q004 Q002
manamap pilot queue kill Q003 --reason "…"
manamap pilot queue decide Q007 iterate --next "…" | merge | close | watch [--note "…"]
manamap pilot validate-queue
```

Every write refreshes the affected deck's `CONTEXT.md`. Its `## Open questions`
section carries a generated `queue` block that lists the deck's live items. The block
does not apply expiry, so the rendering cannot change by itself overnight.

## Watch

A `data` result that is a list of cards, decided `watch`, becomes a set in that deck's
`watchlist.json` (`watchlist.add_set`), with the queue id as its `source`. Sean reviews it in
the Atlas's Build mode: pick the deck, pick the set, and a review grid under the map gives
Watch / Pass / Note per card (`manamap pilot watch <slug> list` is the terminal view).
