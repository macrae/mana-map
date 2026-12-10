# Write-up outlines for Jan 1, 2027

Three outlines for the posts the sprint ends on (`roadmap-2026-12.md`, Phase 5). The prose
waits for January (6.3). Each outline names the material it draws on, so the writing is
assembly and argument, not research. The figures quoted below are the source docs' own; check
them against those docs before publishing.

## 1. A card embedding that knows what a card does

- **The claim:** two small 128-dim nets over ~35,000 Scryfall cards. One space is for layout
  (colour, type) and one is for function. Similarity must follow function, never the map
  you are looking at.
- **The collapse and the rebuild:**
  - The function model used 5.97 of its 128 dimensions and lost to the frozen text model
    it was built from (r@10 0.093 against 0.187).
  - Three changes fixed it: in-batch InfoNCE in place of a triplet margin, positives mined
    rarest-role-first, and a fixed-weight text passthrough.
  - The result: 27.87 effective dims, r@10 0.245, median rank 995 → 78.
- **CardBERT:** BERT over typed fields. It wins on theme and loses on function, which is why
  the pages use it and the bench does not.
- **How we know:** `manamap eval-embeddings` against a hand-authored golden set, quoted on
  the test split only, never tuned on. Two eval traps would have invalidated it.
- **The honest limits:**
  - one gate is still failing on purpose (neighbour spread 0.0315 against 0.05);
  - "outclassed-by" shipped as a verdict and was 36.5% wrong.
- **Draws on:**
  - `docs/architecture.md`: the spaces table, the rebuild;
  - `docs/gotchas-viz.md`: two spaces, two jobs; the rebuild figures;
  - `data/eval/similarity_golden.json`, `tests/test_embedding_quality.py`;
  - the memory notes on CardBERT and the eval traps.
- **Figure:** the atlas (a screenshot of the arrival), and the spaces page's table.

## 2. "Outclassed by", checked by the rules, not by the embedding

- **The claim:** an embedding can nominate "B does what A does, better", but only a rules
  read can say so. The pipeline is two nominators, then a free screen, then a checker
  against a written rubric. Fails are kept so a pair is never checked twice. The card
  viewer shows passes only.
- **The arc in numbers:**
  - The first 20 checked: 0 passes. The index nominates near-misses (an extra cost, a
    narrower target, a missing keyword).
  - After the free screen: 1 of 20.
  - After the text-twin nominator: 5 of 20.
  - The rubric gained a fourth kind (more-for-same) on the pilot's word, and two held
    pairs then passed.
  - Today: 60 checked, 8 passed.
- **The rubric:** four kinds, three impact sizes, and two calls the pilot made. A pip
  turned generic is small; a number up by half is medium.
- **What it still misses:** classics worded differently (Murder → Infernal Grasp,
  Rampant Growth → Nature's Lore). That is a nomination-recall problem, not a checking
  problem.
- **Draws on:**
  - `docs/outclassed-rubric.md`;
  - `data/outclassed/records.jsonl` (passes and fails, with reasons);
  - `src/manamap/pilot/outclassed.py` (the screen, the twins, the queue);
  - `docs/gotchas-analysis.md` (the index publishes a measure, not a verdict).
- **Figure:** one pass and one fail side by side, each with its reason.

## 3. Adversarial stack resolution

- **The claim:** a combo line is a fact only when a resolver writes it step by step, every
  step cited to the comprehensive rules, and an adversarial checker fetches each cited rule
  and judges whether it supports the step. Form is gated by code first.
- **The loop:**
  - the resolver;
  - `validate-stack` (every quote a substring of real rule text);
  - `rules-checker`.
  - Only a `pass` publishes: the deck page's ✓ lines, the engine's solid edges.
- **The failure that shaped it:**
  - Two radagast lines passed every mechanical check while citing a stack that showed the
    opposite: Castle Garenbrig "paying" for Craterhoof in a stack that leaves it untapped.
  - A citation can NAME a line's cards without supporting the line. That is the critic's
    job, and string matching cannot do it.
- **Scale:** roughly a hundred stack files across the fleet. Count the passes before
  publishing.
- **Draws on:**
  - `docs/pilot.md`: the evidence contract, the citation contract, "what the gate cannot see";
  - `/resolve-stack`, `.claude/agents/{stack-resolver,rules-checker}.md`;
  - `docs/gotchas-evidence.md`;
  - `data/decks/*/stacks/`.
- **Figure:** one resolved stack, with its citations, on the deck page.
