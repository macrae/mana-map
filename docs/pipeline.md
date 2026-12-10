# Pipeline

Fifteen numbered steps (twenty registry entries — `train`/`train-ability` are 4a/4b, `cluster-regions`/`spread` 12/12b, `card-roles`/`interaction` 13/13b, `viz-index`/`viewer-cards`/`viewer-embedding` 14/14b/14c) orchestrated by `src/manamap/pipeline.py`; the count is derived at runtime by `cli.pipeline_step_count()`, so trust the table below over any prose number. Run everything with `manamap run`, resume with `manamap run --from STEP`, or run any single step with `manamap <step>` (see `manamap --help`).

| # | CLI step | Module | What it does | Output |
|---|----------|--------|--------------|--------|
| 1 | `download` | `ingest/download.py` | Fetches Scryfall oracle_cards bulk JSON (idempotent via `.download-meta.json` sidecar), then STREAMS `default_cards` (every printing, ~80 MB gz, never stored) and reduces it to the earliest paper `released_at` per oracle id (~10 s) | `data/oracle-cards.json.gz`, `data/first_printings.json` |
| 2 | `extract` | `ingest/extract.py` | Parses JSON → flat CSV (37 cols) with derived columns (supertype, primary_color, mechanical_tags, embedding_text, and `first_released_at` joined from step 1 — FATAL if that file is absent) and Scryfall's `game_changer` flag | `data/cards.csv` |
| 3 | `preprocess` | `ingest/preprocess.py` | Sentence embeddings (all-MiniLM-L6-v2, frozen), categorical encoding, keyword + tag multi-hot | `data/text_embeddings.npy`, `data/card_features.npz`, `data/color_vectors.npy`, `data/mechanical_tags.npy` |
| 4a | `train` | `training/train.py` | Triplet training — positives by (supertype, primary_color) | `data/model.pt` |
| 4b | `train-ability` | `training/train_ability.py` | **Symmetric in-batch InfoNCE** (τ = 0.05, batch 256) — positives mined by *rarest specific role first*, with ≥2 shared mechanical tags as the fallback and random as the last tier. The previous `TripletMarginLoss` over tag overlap was replaced because a margin loss stops producing gradient once satisfied | `data/model_ability.pt` |
| 5 | `embed` | `training/embed.py` | Runs all cards through both models, builds metadata CSV | `data/embeddings.npy`, `data/embeddings_ability.npy`, `data/card_metadata.csv` |
| 6 | `reduce` | `export/reduce.py` | PaCMAP 128D → 2D, both projections | `data/projection_2d.json`, `data/projection_2d_ability.json` |
| 7 | `download-combos` | `ingest/download_combos.py` | Streams Commander Spellbook's bulk `variants.json.gz` (`COMBOS_BULK_URL`, internet); idempotent via the `ETag`/`Last-Modified` in `.combos-meta.json` — a HEAD that matches skips, offline keeps the dump with a warning. `--force` re-downloads, `--paged` walks the old API (~2.5 min) | `data/combos_raw.json.gz`, `data/.combos-meta.json` |
| 8 | `process-combos` | `ingest/process_combos.py` | Reads either dump shape (bulk `{variants}` or the paged list); builds the partner adjacency map, the per-combo detail index (Spellbook `id`, bracket tag, mana value needed, popularity, `by_card`, `meta.source`) **and** the browser-sized `combo_index.json` (top `COMBO_INDEX_PER_CARD` per card by popularity, true totals). Prints the `status` distribution, filters on nothing | `data/combo_graph.json`, `data/combo_details.json`, `data/combo_index.json` |
| 9 | `export` | `export/export_embeddings.py` | Both embeddings → raw Float32 binary for JS | `data/embeddings.bin`, `data/embeddings_ability.bin` |
| 10 | `synergy` | `analysis/synergy.py` | Synergy partner graph from complementary tag rules | `data/synergy_graph.json` |
| 11 | `power-creep` | `analysis/power_creep.py` | Card comparison index (`strength` 0–1) | `data/obsolescence_index.json` |
| 12 | `cluster-regions` | `analysis/cluster_regions.py` | HDBSCAN named regions, both maps, 3 zoom levels (L2 nests inside L1) | `data/regions_default.json`, `data/regions_ability.json` |
| 12b | `spread` | `export/spread.py` | The function map spread into an even, wide sky for the public viewer: sliced optimal transport toward an ellipse, stopped part-way (`config.SKY_BLEND` 0.8, the pilot's choice by eye). Row for row with the projection; region names re-centred among their own members; membership untouched. Seeded, about 2 s. The sky in use goes 17% → 72% while a card's reads-alike neighbours stay within 2% of the sky's width (median) (2026-12-09) | `data/sky_ability.json` |
| 13 | `card-roles` | `analysis/card_roles.py` | Deckbuilding role taxonomy over type line + oracle text; reports its own coverage | `data/card_roles.json` |
| 13b | `interaction` | `analysis/interaction.py` | Every card's typed events from its Forge script (`pilot/ability_graph`, the engine graph's parser) → signature tokens; TF-IDF over tokens on ≥ 3 cards, seeded truncated SVD to 128, rows L2-normalised, corpus order. About 8 s. Without Forge the matrix is rebuilt from the committed `card_events.json` (2026-11-22; `docs/research/engine-model.md` §4) | `data/card_events.json` (tracked), `data/embeddings_interaction.npy` |
| 14 | `viz-index` | `export/viz_index.py` | Discovery index + precomputed neighbour tables (all three relations) | `data/viz_index.json`, `data/neighbours.bin` |
| 14b | `viewer-cards` | `export/viewer_cards.py` | The public viewer's card file: the eleven fields `viz/viewer/` draws (name, type line, mana cost, rules text, colour, mana value, the listed set and whether the card is new in it, its synergy tags as bits, EDHREC rank, and the address of the card's picture on Scryfall's file host, taken from the bulk dump) as parallel lists in corpus order, stamped with the same projection hash as the sky. Needs the Scryfall dump; about 3 s (2026-12-09) | `data/viewer_cards.json` |
| 14c | `viewer-embedding` | `export/viewer_embedding.py` | The public viewer's embedding: the function space as int8 (4.5 MB, keeps 94% of each card's top twelve), stamped with the same sha256 as `neighbours.bin`. What the viewer measures a drilled set with. ~2 s |
| 15 | `eval-embeddings` | `analysis/eval_embeddings.py` | Reports embedding quality against a hand-authored golden set | *(none — the only reporting step)* |

Steps 1 and 7 need internet. Every module also keeps a main-guard, so `python -m manamap.ingest.download` etc. works too.

## When to re-run what

- **New Scryfall data** (new sets): full `manamap run`. Card count changes invalidate *everything* downstream — the index-alignment invariant (`projection[i]` == `cards.csv[i]`) means partial re-runs on changed data produce inconsistent artifacts.
- **Changed `MECHANICAL_TAGS`**: retrain required — `manamap run --from preprocess`. Tag dim changes make `model_ability.pt` incompatible.
- **Changed `SYNERGY_RULES` / obsolescence thresholds / region params**: only steps 10–12 — `manamap synergy && manamap power-creep && manamap cluster-regions`. Fast (no retraining), but it invalidates the agent-cache routines that hash those graphs — `candidate-pool`, `deck-build` and `deck-diagnosis`. (`writer-prose`, `the-ten` and `issue-plan` were named here until 2026-09-12 and are magazine-era routines that no longer exist; `AGENT_ROUTINES` has 12.) Verified prose is usually still correct after a graph refresh, so re-bless (`cache-rebless`, never `cache-record`) rather than re-spawn; make it a stated decision.
- **Changed a `SKY_*` constant, or re-ran `reduce` or `cluster-regions`**: step 12b — `manamap spread` (~2 s), and after `reduce` also step 14b, `manamap viewer-cards`. The sky is computed from the function projection and places each region's name among its members, so it follows both; a regression test reds on a stale one.
- **Changed `config.ENGINE_EVENTS` or the parser**: only step 13b — `manamap interaction` (~8 s), then `engine-graph --write` per deck with a record.
- **Changed `ROLE_PATTERNS`**: only step 13 — `manamap card-roles` (~10 s, no retraining). Roles are deliberately *not* model-facing, so unlike `MECHANICAL_TAGS` they never force a retrain. Note this invalidates the three agent-cache routines that hash `card_roles.json` — `candidate-pool`, `deck-build` and `deck-diagnosis`.
- **Changed the embedding text, features, or training objective**: `manamap run --from preprocess` — *not* from `download`. Two reasons, and the agent cache is not one of them: card digests are computed over each deck's `cards.json`, not over `data/cards.csv`, so regenerating the corpus does not touch them. The reasons are (a) a new Scryfall dump changes the card *count*, which invalidates the index-alignment invariant for every downstream artifact at once, and (b) it confounds the before/after quality comparison — you can no longer tell an embedding improvement from a corpus change. The real cache cost of a retrain comes later in the run: regenerating `synergy_graph.json` and `obsolescence_index.json` MISSes the three routines listed above, which is the *previous* bullet's problem, and the same advice applies (re-bless rather than re-spawn when the prose is still correct).
- **Changed viz only**: nothing to re-run; bump the cache-bust `?v=` on the page you touched — `viz/index.html` (removed 2026-12-10) (map, whose nine busts move together) or `viz/deck.html` (dossier). The handbook's stylesheet (`manuals/page.css`) is content-addressed instead, so a change there means rebuilding every handbook: `make artifacts`.

## Approximate runtimes (Apple Silicon, MPS)

- Steps 1–2: ~1 min (download size ~200MB)
- Step 3: ~5–10 min (sentence embeddings for ~34K cards)
- Step 4a (layout): a few minutes — the task is nearly trivial and it early-stops around 7 epochs.
  **Step 4b (function): 4 min 41 s on MPS** at the 2026-10-02 refresh (34,955 cards, 37
  epochs to early stop, ~7.5 s each). The old "~1 h" was the triplet-loss model's figure and
  outlived the July switch to InfoNCE by two months.
- Step 5: ~1 min · Step 6: ~5 min (PaCMAP) · Steps 7–8: ~3 min
- Step 9: seconds · Step 10 (synergy): ~30 s · Step 11 (power-creep): ~5.5 min · Step 12 (regions): ~10 s · Step 13 (card-roles): ~10 s · Step 14 (viz-index): ~30 s · Step 15 (eval-embeddings): ~40 s

Training uses MPS on Apple Silicon, falling back to CUDA then CPU (`training/common.py:get_device`).
