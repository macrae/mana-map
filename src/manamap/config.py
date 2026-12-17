"""Every constant in the project, in one file on purpose.

Two things make a single module the right shape here, and both would be weakened
by splitting it behind a façade:

**The frozen/mutable boundary is a rule, not a filing system.** Changing
`MECHANICAL_TAGS` or any model-facing dimension invalidates `model_ability.pt`
and forces a retrain of steps 3-5. Those constants sit together under one loud
warning; spread across modules, the rule becomes something you have to remember
rather than something you read. `ROLE_PATTERNS` is a SEPARATE dict for exactly
this reason — roles change often, tags must not.

**Seventy modules import from here.** A façade would mean two files to keep in
sync forever, for no behaviour change.

Sections, in file order:

    paths            data artifacts, discovery bundle, eval, combo/deck data
    FROZEN — model   text encoder, vocab sizes, embedding dims, feature dims,
                     the function model's output split, fusion MLP, training
                     hyperparameters, MECHANICAL_TAGS, the InfoNCE objective
    rulebooks        SYNERGY_RULES (24), ROLE_PATTERNS and friends (53 roles in
                     19 families), power-creep criteria, region clustering
    pilot            rules DB, decks and their pages, Commander brackets, deck
                     construction, DECK_AXIS_TARGETS (the diagnosis substrate),
                     goldfish, strategy KB, AGENT_ROUTINES (the cache registry)

MAP OF THIS FILE (in order, by `# ──` banner):
  (top, no banner)  DATA_DIR, Scryfall dump paths + BULK_* types, first printings,
                    EXCLUDED_LAYOUTS / MULTI_FACE_LAYOUTS, SUPERTYPE_PRIORITY.
  Embedding Pipeline Paths / Discovery artifacts  model + projection paths;
                    VIZ_INDEX_PATH, NEIGHBOURS_* (the neighbours.bin format + K's).
  Embedding Quality Evaluation  EVAL_* (golden set, pools, bootstrap, seed).
  Combo / Deck Builder Data  COMBOS_*, COMBO_BRACKET_TAGS, COMBO_BANNED_TAG.
  FROZEN, model-facing: Text Encoder, Vocab Sizes, Embedding Dims, Feature Dims,
                    output split (TEXT_PASSTHROUGH_WEIGHT), Fusion MLP, Training
                    Hyperparameters, Mechanical Tags (MECHANICAL_TAGS), Ability
                    Model, the objective (INFONCE_TEMPERATURE, positive mining).
  Synergy Rules     SYNERGY_RULES.
  Deckbuilding Roles  ROLE_PATTERNS + ROLE_* fallbacks, mana, land, coverage floors.
  Power Creep / Obsolescence  OBSOLESCENCE_*, RESTRICTION_PATTERNS, TAG_VALENCE.
  Region Clustering  REGION_L0/L1/L2_* sizes, naming dominance + display names.
  Pilot: Comprehensive Rules / Scryfall rulings  CR_RULES_URL, RULES_*, RULINGS_*.
  Pilot: Decks & Manuals  DECKS_DIR, SCRYFALL_* fetch, RESOLVE_*.
  Pilot: Commander Brackets / Deck Construction  BRACKETS, DECK_ROLE_BUDGET.
  Pilot: Deck Audit  DECK_AXIS_TARGETS, archetype budgets, ENGINE_*, DECK_BUILD_*.
  Pilot: Goldfish Simulation  GOLDFISH_* (seed, iterations, mulligans,
                    GOLDFISH_OPPONENTS), TITHE_PAY_RATE, OPPONENT_HAND.
  Pilot: Strategy KB / prose corpora  STRATEGY_*, DOCS_*, CODE_*, CORPUS_*.
  Pilot: Agent Invocation Cache  AGENT_CACHE_*, AGENT_PROMPTS_DIR.
  Simulation        FORGE_*, SIM_* (default pod and games, clock), then the
                    cache's code inputs (DECK_AUDIT_PATH ..), AGENT_ROUTINES,
                    the stack/decision/prescription routines, PROSE_KEY_INPUTS.

Three source files and every agent charter are declared cache inputs
(`repo:DECK_AUDIT_PATH`). This
file is NOT one of them — editing it invalidates nothing by itself, but changing
a VALUE an artifact was derived from does.
"""

import os
from pathlib import Path

# Anchor all paths to the repo root (src/manamap/config.py → two levels up)
# so modules work regardless of CWD. Overridable for sandboxed runs.
_REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("MANAMAP_DATA_DIR", _REPO_ROOT / "data"))
# Raw dumps are stored gzipped: JSON compresses ~8.5x and these two are 600 MB
# uncompressed. `ingest/common.open_dump` reads either form, so an existing
# uncompressed file keeps working until the next download replaces it.
RAW_JSON_PATH = DATA_DIR / "oracle-cards.json.gz"
DOWNLOAD_META_PATH = DATA_DIR / ".download-meta.json"
OUTPUT_CSV_PATH = DATA_DIR / "cards.csv"

BULK_DATA_URL = "https://api.scryfall.com/bulk-data"
BULK_DATA_TYPE = "oracle_cards"
# The oracle dump holds ONE printing per card, and the one it picks skews recent:
# Sol Ring's corpus printing is a 2026 Commander reprint. "When did this card first
# exist" therefore needs EVERY printing — `default_cards`, ~80 MB gzipped — reduced
# at download time to {oracle_id: earliest released_at}. The bulk itself is streamed
# and never stored; only the reduction is, beside its own sidecar.
BULK_PRINTINGS_TYPE = "default_cards"
FIRST_PRINTINGS_PATH = DATA_DIR / "first_printings.json"
# Written by `viz-index`: {set code: {name, released_at, count}} over the corpus's
# OWN printings, so the set picker has labels and can sort newest-first.
SETS_PATH = DATA_DIR / "sets.json"
# Written by `viz-index` beside `sets.json`: the browser-side legality flags —
# every Game Changer and every banned card per format in LEGALITY_FORMATS, by
# full "A // B" name, with counts and the dump date they were read from. Small
# enough (~10 KB) to fetch whole; the truthiness of `game_changer` mirrors
# `pilot/card_pool.card_flags` so Python and the page agree card for card.
CARD_FLAGS_PATH = DATA_DIR / "card_flags.json"
# Every card name, for the bench pages' automatic card links (2026-12-14): a name
# in any prose on a bench page becomes a link to the map. Sorted full names, and a
# DFC's front face mapped to its full name. Written beside card_flags.json.
CARD_NAMES_PATH = DATA_DIR / "card_names.json"

EXCLUDED_LAYOUTS = {
    "token",
    "double_faced_token",
    "emblem",
    "planar",
    "scheme",
    "vanguard",
    "art_series",
}

MULTI_FACE_LAYOUTS = {
    "split",
    "flip",
    "transform",
    "modal_dfc",
    "adventure",
    "reversible_card",
    # Secrets of Strixhaven's "prepare" (a creature with a castable spell copy, e.g.
    # Bloodline Recollector // Ancestral Craving). Unlisted from the August refresh
    # to 2026-10-02, so 70 cards had NO oracle text — embedded from a type line,
    # invisible to `card-search --oracle` and to the goldfish. `extract` now
    # refuses an unlisted layout of this shape instead of writing it blank.
    "prepare",
}

SUPERTYPE_PRIORITY = [
    "Planeswalker",
    "Battle",
    "Land",           # Before Creature so "Land Creature" -> Land
    "Creature",
    "Instant",
    "Sorcery",
    "Enchantment",
    "Artifact",
]

LEGALITY_FORMATS = [
    "standard",
    "modern",
    "legacy",
    "vintage",
    "commander",
    "pioneer",
    "pauper",
    "historic",
]

USER_AGENT = "mana-map/1.0"

# ── Embedding Pipeline Paths ──────────────────────────────────────────────
TEXT_EMBEDDINGS_PATH = DATA_DIR / "text_embeddings.npy"
CARD_FEATURES_PATH = DATA_DIR / "card_features.npz"
COLOR_VECTORS_PATH = DATA_DIR / "color_vectors.npy"
MODEL_PATH = DATA_DIR / "model.pt"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
CARD_METADATA_PATH = DATA_DIR / "card_metadata.csv"
PROJECTION_PATH = DATA_DIR / "projection_2d.json"

# ── Discovery artifacts (the front door) ──────────────────────────────────
# Two small files that let the browser land on a card and branch from it without
# fetching the 12.9 MB projection or the 16.8 MB embedding matrix. Both are
# positionally aligned with cards.csv and belong to the same index invariant:
# regenerate them with the pipeline, never on their own.
VIZ_INDEX_PATH = DATA_DIR / "viz_index.json"
NEIGHBOURS_BIN_PATH = DATA_DIR / "neighbours.bin"

NEIGHBOURS_MAGIC = b"MMNB"
# v2 adds the synergy reason block and an appended vocabulary. The 64-byte header
# was already padded, so the vocabulary length fits in the spare 4 bytes and the
# file stays a single self-describing fetch.
NEIGHBOURS_FORMAT_VERSION = 2
NEIGHBOURS_HEADER_BYTES = 64
NEIGHBOURS_NONE = 0xFFFF  # slot sentinel; safe because 34,890 < 65,535
# Reason slots are uint8, so this is the "no reason" sentinel. 24 rules today, and
# the guard in build_tables fails loudly rather than wrapping if that ever passes 255.
NEIGHBOURS_NO_REASON = 0xFF

# How many of each relation to carry. Similar is the default click, so it gets the
# most room. Synergy is 10 because that is exactly what the graph holds for every
# card that has any (min = median = max = 10) — truncating would drop real entries
# for no saving. Obsolescence tops out at 5.
NEIGHBOURS_K_SIMILAR = 12
NEIGHBOURS_K_SYNERGY = 10
NEIGHBOURS_K_OBSOLETE = 5

# ── Embedding Quality Evaluation ──────────────────────────────────────────
# The golden set is hand-authored and must stay independent of every training
# signal — see the _comment block inside the file itself.
EVAL_DIR = DATA_DIR / "eval"
SIMILARITY_GOLDEN_PATH = EVAL_DIR / "similarity_golden.json"
# Sample size for the geometry statistics (effective dim, neighbour spread).
# The full 34K x 34K similarity matrix is 4.7 GB; a sample answers the same
# question for free. Seeded, so the numbers are comparable across runs.
EVAL_GEOMETRY_SAMPLE = 4000
#: THE CANDIDATE POOL IS AN AXIS, NOT A CONSTANT, and leaving it constant is how
#: this repo spent months believing a tie was a loss.
#:
#: `recall_metrics` ranks every golden card against all 34,890 cards. NOTHING IN
#: THE PRODUCT DOES THAT: commander search ranks against 79 candidates, Find
#: Similar shows 12 neighbours, `build-deck` ranks within a colour identity and a
#: pool. The corpus-wide figure is dominated by the ~30,000 cards nobody plays.
#:
#: MEASURED 2026-08-31, 28 test groups held constant at every pool size,
#: distractors drawn as the N most-played cards, paired bootstrap over GROUPS
#: (queries inside a group are correlated; groups are the unit of independence):
#:
#:     distractors   function    text      gap   95% CI on the difference
#:             100      0.964   0.819   +0.145   [+0.054, +0.233]  excludes 0
#:             500      0.794   0.629   +0.165   [+0.049, +0.286]  excludes 0
#:            2000      0.562   0.446   +0.115   [-0.018, +0.242]
#:           10000      0.363   0.311   +0.052   [-0.048, +0.156]
#:           34890      0.227   0.240   -0.013   [-0.088, +0.060]  SPANS ZERO
#:
#: Two readings. The `-0.012` this repo has treated as a finding is a TIE — the
#: interval on the difference spans zero, and `-0.013` had never carried one. And
#: at the pool sizes the product actually uses the trained space WINS, at an
#: interval excluding zero, with the margin growing as the pool narrows.
#:
#: THE DISTRACTOR DESIGN IS LOAD-BEARING. Candidates are the group's own targets
#: PLUS N distractors, so every group is present at every pool size. The obvious
#: alternative — restrict to the top-N and keep only groups that fit — changes
#: WHICH GROUPS QUALIFY as the pool narrows, which is a selection effect wearing
#: a pool effect's clothes. It was tried first: it produced a clean monotonic
#: +0.200 at pool 500, and holding the groups genuinely constant collapsed the
#: sample to 5 test / 2 dev groups whose splits then disagreed in SIGN.
EVAL_POOL_SIZES = (100, 500, 2000, 10000, None)   # None = the whole corpus

#: THEME IS A SECOND RELATION, AND NO EVAL MEASURED IT UNTIL 2026-08-31.
#:
#: The golden set asks "do these cards do the same job". `commander-search` —
#: the most-used similarity surface in the product — asks something else
#: entirely, and the function space fails it catastrophically. Measured over the
#: 73 frozen pool commanders that resolve, split by whether the commander shares
#: a creature subtype with >=15% of its own deck:
#:
#:     subset            function    text   layout   text - function
#:     tribal (20)          0.005   0.470    0.145            +0.465
#:     non-tribal (53)      0.058   0.179    0.028            +0.121
#:
#: The function space is at FLOOR on tribal — 0.005 — and even the layout space,
#: which knows only colour and type, beats it. That is not a training defect:
#: `train_ability` mines positives from ROLE_PATTERNS and MECHANICAL_TAGS, and
#: "Vampire" is neither. The space discards tribe BY DESIGN, and nothing measured
#: it, so the cost only showed up as an unexplained loss on one product surface.
#:
#: GROUPS ARE OBJECTIVE, not authored. A creature subtype from the type line,
#: kept only when EDHREC's own `tag_counts` treat that tribe as an archetype
#: somebody builds — so the relation is "a deck theme", not "shares a word".
#: 87 tribes qualify, against the golden set's 40 hand-authored groups.
#:
#: THE INFORMATION IS IN THE INPUT, deliberately. `embedding_text` carries the
#: type line, so a space CAN retain tribe. This measures whether it DOES.
#: HAND-AUTHORED HARD NEGATIVES — the one arm a model cannot memorise its way to.
#:
#: §6.3's stated failure mode: "cards with similar phrasing that do meaningfully
#: different things." The golden set and the theme groups both measure whether
#: like things are NEAR; nothing measured whether unlike things are APART, and a
#: reconstruction objective is exactly the kind that would make it worse.
#:
#: Candidates were mined (near-identical in BOTH spaces, then probed for a token
#: that inverts the card) and every pair was accepted or rejected by hand. That
#: split matters: an eval mined from the same regexes training uses would measure
#: only whether training memorised its own supervision.
#:
#: 15 accepted, 2 rejected. The anchor family is the fastland/slowland cycle —
#: "enters tapped unless you control two or FEWER other lands" against "two or
#: MORE", same colours, same template, opposite game stage. Both spaces score
#: every one of those ten pairs at 0.998.
#:
#: SCORED AS `1 - cosine`, per pair, higher is better. No group structure and no
#: threshold: a space that calls an inverted pair identical has failed, visibly,
#: and the per-pair figure says which one.
HARD_NEGATIVES_PATH = DATA_DIR / "eval" / "hard_negatives.json"

EVAL_THEME_MIN_MEMBERS = 40
EVAL_THEME_MAX_MEMBERS = 900      # above this a subtype is a body type, not a theme
EVAL_THEME_GROUP_SIZE = 12        # sampled per tribe, seeded, to bound runtime

#: Resamples for the paired bootstrap over groups. 4,000 is where the interval
#: endpoints stop moving in the third decimal on this sample size.
EVAL_BOOTSTRAP_RESAMPLES = 4000

EVAL_SPREAD_PROBES = 300
EVAL_SEED = 42
VIZ_DIR = Path(os.environ.get("MANAMAP_VIZ_DIR", _REPO_ROOT / "viz"))

# ── Combo / Deck Builder Data ────────────────────────────────────────────
COMBOS_API_URL = "https://backend.commanderspellbook.com/variants/"   # paged fallback
# The whole variant set in one gzipped file (`{timestamp, version, variants, aliases}`),
# the default since 2026-10-08; its ETag / Last-Modified is what makes step 7 idempotent.
COMBOS_BULK_URL = "https://json.commanderspellbook.com/variants.json.gz"
COMBOS_RAW_PATH = DATA_DIR / "combos_raw.json.gz"
COMBOS_META_PATH = DATA_DIR / ".combos-meta.json"
COMBO_GRAPH_PATH = DATA_DIR / "combo_graph.json"
COMBO_DETAILS_PATH = DATA_DIR / "combo_details.json"
# The browser-sized combo index: per card, the top COMBO_INDEX_PER_CARD combos by
# popularity, plus the true totals. `combo_details.json` stays Python-only.
COMBO_INDEX_PATH = DATA_DIR / "combo_index.json"
COMBO_INDEX_PER_CARD = 12
EMBEDDINGS_BIN_PATH = DATA_DIR / "embeddings.bin"

# Commander Spellbook classifies every combo variant by power, stored as a
# single letter (Variant.BracketTag in their backend). The letters map onto
# WotC's bracket ladder, which is what makes a computed bracket floor possible:
# a deck's floor is the highest-bracket combo it fully contains.
# "B" (Banned) is deliberately absent — those variants use Commander-banned
# cards and carry their own flag rather than a bracket.
# The letters were set against the ladder before 2026-12-14; the mapping onto
# numbers is OURS. On the new ladder "R" (Ruthless) still reads as High-Power (4),
# which allows two-card combos. Re-check it when Spellbook re-tags its variants.
COMBO_BRACKET_TAGS = {
    "E": 1,   # Exhibition
    "C": 2,   # Core
    "O": 2,   # Oddball
    "P": 3,   # Powerful
    "S": 3,   # Spicy
    "R": 4,   # Ruthless
}
COMBO_BANNED_TAG = "B"

# ── Text Encoder (frozen) ─────────────────────────────────────────────────
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
TEXT_EMBEDDING_DIM = 384

# ── Categorical Vocab Sizes (each includes +1 unknown bucket) ─────────────
SUPERTYPE_VOCAB_SIZE = 10
RARITY_VOCAB_SIZE = 7
COLOR_IDENTITY_VOCAB_SIZE = 33
LAYOUT_VOCAB_SIZE = 18  # 17 layouts + 1 unknown as of the 2026-08-12 dump ('front_card' and 'prepare' arrived); the preprocess guard fires exactly when this needs raising, and raising it means retrain

# ── Categorical Embedding Dims ────────────────────────────────────────────
SUPERTYPE_EMBEDDING_DIM = 16
RARITY_EMBEDDING_DIM = 8
COLOR_IDENTITY_EMBEDDING_DIM = 32
LAYOUT_EMBEDDING_DIM = 16

# ── Feature Dims ──────────────────────────────────────────────────────────
CONTINUOUS_DIM = 2
KEYWORD_DIM = 50
FINAL_EMBEDDING_DIM = 128

# Structured numeric features. Written by preprocess as separate arrays in
# card_features.npz; wired into the model when the training objective is
# replaced, so that model.py's input tuple changes exactly once.
POWER_TOUGHNESS_DIM = 3  # [power, toughness, has_stats]
MANA_PIPS_DIM = 6        # [W, U, B, R, G pip counts, generic]
COLOR_FEATURE_DIM = 6    # [W, U, B, R, G, colour count]
STRUCTURED_FEATURE_DIM = POWER_TOUGHNESS_DIM + MANA_PIPS_DIM + COLOR_FEATURE_DIM

# ── The function model's output split ─────────────────────────────────────
# The final 128 dims are two independently L2-normalized halves, weighted so
# their squared weights sum to 1. That makes the resulting cosine an exact
# convex combination:
#
#     sim(a, b) = (1 - W) * cos_learned(a, b) + W * cos_text(a, b)
#
# which is the point: the frozen text scores 0.244 recall@10 and the trained
# model scored 0.093, so a model free to discard the text did exactly that.
# This makes discarding it structurally impossible and the floor arithmetic
# rather than hope.
FUNCTION_TEXT_DIM = 32                   # dims carrying the projected frozen text
FUNCTION_LEARNED_DIM = FINAL_EMBEDDING_DIM - FUNCTION_TEXT_DIM
TEXT_PASSTHROUGH_WEIGHT = 0.3            # W above: text's share of the similarity

# Fixed scales, deliberately not derived from the data. A per-run min-max makes
# the same card's features differ between pipeline runs, so two runs' embeddings
# stop being comparable — which is what EDHREC rank used to do.
EDHREC_RANK_SCALE = 50_000   # ranks currently reach ~31,800
POWER_TOUGHNESS_SCALE = 15   # above this is a rounding error's worth of cards
PIP_COUNT_SCALE = 4          # {W}{W}{W}{W} is already extreme

# ── Fusion MLP ────────────────────────────────────────────────────────────
MLP_HIDDEN_DIM = 256
MLP_DROPOUT = 0.1

# ── Training Hyperparameters ──────────────────────────────────────────────
BATCH_SIZE = 256
NUM_EPOCHS = 40
LEARNING_RATE = 1e-3
TRIPLET_MARGIN = 0.3
VAL_SPLIT = 0.1
EARLY_STOPPING_PATIENCE = 5
ABILITY_NUM_EPOCHS = 100

# ── Mechanical Tags ─────────────────────────────────────────────────────
MECHANICAL_TAGS_PATH = DATA_DIR / "mechanical_tags.npy"

# Tag name → regex pattern (applied to oracle text, case-insensitive)
# Each pattern is compiled with re.IGNORECASE
MECHANICAL_TAGS = {
    # Triggers
    "etb": r"enters the battlefield|enters under your control|when .* enters",
    "death_trigger": r"when .* dies|whenever .* dies|whenever .* is put into a graveyard from the battlefield",
    "attack_trigger": r"whenever .* attacks",
    "damage_trigger": r"whenever .* deals (?:combat )?damage",
    "upkeep_trigger": r"at the beginning of (?:your |each )?upkeep",
    # Effects
    "sacrifice": r"sacrifice (?:a |an |another )",
    # draw / discard widened 2026-10-28 (corpus sweep: draw +535, discard +768, none
    # dropped). The old forms missed "draws", "draw X / that many / seven cards" and
    # "discard(s) your/their hand", so every wheel (Windfall, Wheel of Fortune, Magus of
    # the Wheel) carried neither tag and scored zero synergy. "Discard this card"
    # (Channel and kin, 558 cards) is excluded: a self-ability, not a loot or a wheel.
    "draw": r"\bdraws? (?:(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|x|\d+|"
            r"that many|half that many|up to (?:one|two|three|\d+)) )?(?:additional )?cards?\b",
    "removal": r"destroy (?:target |all |each )|(?:target |each ).*gets? [+-]\d+/-\d+|exile (?:target |all |each )",
    "bounce": r"return (?:target |a ).*to (?:its |their )?owner'?s hand",
    "counterspell": r"counter target spell",
    "blink": r"exile .*(?:then |, )return (?:it|that card|them) to the battlefield|flicker",
    "reanimate": r"return .*from (?:a |your )?graveyard to the battlefield|put .*from (?:a |your )?graveyard onto the battlefield",
    "tutor": r"search your library for",
    "discard": r"\bdiscards? (?:(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|x|\d+|"
               r"that many|that|those|any number of|up to (?:one|two|three|\d+)) )?"
               r"(?:(?!this\b)\w+ )?cards?\b"
               r"|\bdiscards? (?:their|your|his or her|its owner's|that player's) hands?\b",
    # Generators
    "tokens": r"create (?:a |an |two |three |four |five |ten |\d+ )?(?:\d+/\d+ )?\w+ \w+ (?:creature |artifact |enchantment )?tokens?|create (?:a |an |two |three |\d+ )?tokens?",
    "counters_plus": r"put (?:a |two |three |\d+ )?\+1/\+1 counters? on",
    "counters_minus": r"put (?:a |two |three |\d+ )?-1/-1 counters? on",
    "ramp": r"search your library for .*(?:land|forest|plains|island|swamp|mountain).*(?:put|onto)|add \{[WUBRGC]\}|adds? (?:\w+ )?mana",
    "lifegain": r"you gain (?:\d+ )?life|lifelink",
    "mill": r"mills? (?:\w+ )?cards?|put the top .* cards? of .* library into .* graveyard",
    # Modifiers
    "anthem": r"(?:other )?creatures you control get \+|creatures you control have",
    "cost_reduction": r"(?:spells?|abilities) .*costs? \{?\d\}? less|reduce the cost",
    "copy": r"copy (?:target |that |a |it|the )?(?:spell|instant|sorcery|creature|permanent|artifact|enchantment)|copies of",
    "protection": r"hexproof|shroud|indestructible|protection from",
    "evasion_flying": r"flying",
    "evasion_trample": r"trample",
    "evasion_menace": r"menace",
    "evasion_unblockable": r"unblockable|can't be blocked",
    # Permanents
    "equipment": r"equip \{|equip—|equipped creature",
    "aura": r"enchant (?:creature|permanent|player|land|artifact)",
    "tap_ability": r"\{T\}:",
    # Graveyard
    "graveyard_matters": r"(?:cards? in|from) (?:your |a )?graveyard|flashback|dredge|unearth|escape",
    # Storm
    "storm": r"\bstorm\b",
    # Payoffs (2026-10-29). `draw` and `discard` say a card DOES the thing; these say it
    # PAYS OFF when anyone does: Nekusar, Smothering Tithe, Psychosis Crawler, Waste Not,
    # Brallin, Archfiend of Ifnir. Without them every wheel's synergy partners were the
    # same tag-pair generic ten. Corpus sweep 2026-10-29: draw_payoff 135, discard_payoff
    # 81, samples read card by card; "whenever X, draw a card" (a card that draws) and
    # "if a player would draw" (a replacement) are deliberately not payoffs.
    "draw_payoff": r"\bwhenever (?:a player|an opponent|you|each player|another player|"
                   r"target player|that player|one or more (?:players|opponents)) draws? "
                   r"(?:a card|one or more cards|(?:a|your|their|his or her) \w+ card)",
    "discard_payoff": r"\bwhenever (?:a player|an opponent|you|each player|another player|"
                      r"target player|that player|one or more (?:players|opponents)) "
                      r"(?:cycles? or )?discards? (?:a|an|another|one or more|two or more) "
                      r"(?:\w+ )?cards?",
}

MECHANICAL_TAG_NAMES = sorted(MECHANICAL_TAGS.keys())
MECHANICAL_TAG_DIM = len(MECHANICAL_TAGS)

# ── Ability Model ────────────────────────────────────────────────────────
ABILITY_MODEL_PATH = DATA_DIR / "model_ability.pt"
ABILITY_EMBEDDINGS_PATH = DATA_DIR / "embeddings_ability.npy"
ABILITY_EMBEDDINGS_BIN_PATH = DATA_DIR / "embeddings_ability.bin"
ABILITY_PROJECTION_PATH = DATA_DIR / "projection_2d_ability.json"

ABILITY_CI_EMBEDDING_DIM = 8
ABILITY_KEYWORD_EMBEDDING_DIM = 32
ABILITY_MECHANICAL_TAG_EMBEDDING_DIM = 32
MIN_SHARED_TAGS_POSITIVE = 2

# ── The function model's objective ────────────────────────────────────────
# In-batch InfoNCE replaces TripletMarginLoss. The margin loss stopped producing
# gradient the moment it was satisfied — which for a task as easy as the old one
# was epoch 3 — so nothing pressured the model to preserve structure within a
# class. InfoNCE keeps ranking every anchor against all B-1 other positives in
# the batch, so it stays informative long after the easy cases are solved.
#
# Temperature on L2-normalized vectors: 0.05 is the sentence-transformers MNRL
# default (scale=20). Too high and everything blurs together (watch neighbour
# spread collapse); too low and it overfits the hardest pairs (watch val loss
# diverge while recall stalls).
INFONCE_TEMPERATURE = 0.05

# Positive mining. Roles beat mechanical tags on coverage — 72.6% of cards carry
# a *specific* role at 1.62 each, against 46.9% with the two tags the old rule
# demanded — so for most of the corpus the old positive was a fallback or a
# random card. ROLE_BODY_FALLBACK is excluded deliberately: it labels all 19,050
# creatures, so "shares threat:body" is barely narrower than "is a creature" and
# would rebuild the trivial task this work exists to escape.
#
# Rarest-role-first: two cards sharing `doubler:tokens` (11 cards) say far more
# about each other than two sharing `value:etb` (5,580). Searching the anchor's
# rarest role first spends the positive on its most specific claim.
#
# Deliberately NOT gated on text similarity. The output's text half already
# guarantees the frozen-text floor, so the learned half should capture what the
# text misses; selecting positives the text already scores highly would make the
# two halves redundant.
ROLE_POSITIVE_CANDIDATES = 50

# ── Synergy Rules ────────────────────────────────────────────────────────
SYNERGY_GRAPH_PATH = DATA_DIR / "synergy_graph.json"
SYNERGY_MAX_PARTNERS = 10

# Each rule: (tag_A, tag_B, label) — card with tag_A synergizes with card having tag_B.
# Rules are applied bidirectionally. Do NOT add reverse duplicates.
SYNERGY_RULES = [
    ("blink", "etb", "Blink + ETB"),
    ("sacrifice", "death_trigger", "Sac + Death Trigger"),
    ("tokens", "anthem", "Tokens + Anthem"),
    ("reanimate", "death_trigger", "Reanimate + Death Trigger"),
    ("tokens", "sacrifice", "Tokens + Sacrifice"),
    ("draw", "discard", "Draw + Discard"),
    ("mill", "graveyard_matters", "Mill + Graveyard"),
    ("counters_plus", "tokens", "Counters + Tokens"),
    ("copy", "etb", "Copy + ETB"),
    ("storm", "cost_reduction", "Storm + Cost Reduction"),
    ("sacrifice", "etb", "Sac + ETB"),
    ("reanimate", "etb", "Reanimate + ETB"),
    ("lifegain", "death_trigger", "Lifegain + Death Trigger"),
    ("bounce", "etb", "Bounce + ETB"),
    ("removal", "death_trigger", "Removal + Death Trigger"),
    ("counters_minus", "death_trigger", "-1/-1 + Death Trigger"),
    ("evasion_flying", "damage_trigger", "Flying + Damage Trigger"),
    ("evasion_unblockable", "damage_trigger", "Unblockable + Damage Trigger"),
    ("evasion_trample", "damage_trigger", "Trample + Damage Trigger"),
    ("attack_trigger", "tokens", "Attack Trigger + Tokens"),
    ("equipment", "attack_trigger", "Equipment + Attack Trigger"),
    ("aura", "protection", "Aura + Protection"),
    ("ramp", "cost_reduction", "Ramp + Cost Reduction"),
    ("counterspell", "draw", "Counterspell + Draw"),
    ("draw", "draw_payoff", "Draw + Draw Payoff"),
    ("discard", "discard_payoff", "Discard + Discard Payoff"),
]

# ── Deckbuilding Roles ───────────────────────────────────────────────────
# MECHANICAL_TAGS is a retrieval vocabulary — it answers "what is this card
# like". Deckbuilding needs a different question: "what job does this card do
# in a 99". The two overlap but are not interchangeable: `ramp` there is one
# regex covering rocks, dorks, land ramp and rituals, which is fatal for curve
# modeling. This dict is deliberately SEPARATE — editing MECHANICAL_TAGS
# invalidates model_ability.pt and forces a retrain, and roles change often.
CARD_ROLES_PATH = DATA_DIR / "card_roles.json"

# Roles that need the type line to disambiguate are resolved in card_roles.py;
# these patterns run against oracle text + keywords.
ROLE_PATTERNS = {
    # Card advantage
    "draw:engine": r"(?:whenever|at the beginning of).{0,80}?draws? (?:a |two |three |\d+ )?cards?",
    # "each player draws" is a shared draw, not a wheel: nothing leaves the hand.
    "draw:burst": r"draws? (?:two|three|four|five|six|seven|\d+) cards|each player draws",
    "draw:impulse": r"exile the top (?:\w+ )?cards?.{0,60}?(?:you may (?:play|cast)|until)",
    # Selection plus a replacement — Ponder, Opt, Preordain. Not card advantage
    # and not an engine: a cantrip smooths a draw step, which is a different job
    # from drawing two, and a curve model that files them together is wrong.
    "draw:cantrip": (
        r"(?:scry \d+|surveil \d+|look at the top [\w\s]{0,30}? of your library)"
        r"[\w\s,.—]{0,80}?draws? a card"
    ),
    # A WHEEL TAKES THE HAND AWAY: discards it, or shuffles it back. "each player draws"
    # also matched 42 cards that only share a draw (Temple Bell, Prosperity, Faerie
    # Mastermind's activation); those moved to `draw:burst`, swept 2026-11-04.
    "draw:wheel": (
        r"discards? (?:their|your) hand.{0,60}?draws?"
        r"|each player shuffles.{0,40}?hand.{0,160}?draws?"
    ),
    # Interaction
    # "exile all" must be scoped to permanents: Demonic Consultation says
    # "exile all cards from your library named that card" and is a tutor, not a
    # wrath. The -1/-1 clause catches Black Sun's Zenith, which sweeps without
    # ever using the word "destroy".
    "removal:sweeper": (
        r"destroy all|destroy each"
        r"|exile all (?:other )?(?:creature|permanent|nonland|artifact|enchantment)"
        # "Each NON-VAMPIRE creature gets -X/-X" — one-sided sweepers are the
        # typal deck's wrath, and requiring "each creature" adjacent missed
        # every one of them.
        r"|all [\w-]{0,20} ?creatures get -|each [\w-]{0,20} ?creature gets -"
        r"|put (?:x|\d+|a|two|three) -1/-1 counters? on each"
    ),
    # "nonland permanent" is the modern templating for unconditional exile
    # (Anguished Unmaking, Rite of Oblivion) and the bare alternation missed it,
    # because the type word no longer follows "target" directly.
    # A colour qualifier sits between "target" and the type word the same way
    # "nonland" does: Vanishing Verse ("exile target monocolored permanent") carried
    # NO role, so the bench counted it as no answer (2026-11-11, sweep +3, -0:
    # Vanishing Verse, Infernal Reckoning, Radiant Purge).
    "removal:spot": (
        r"destroy target"
        r"|exile target (?:nonland |monocolored |multicolored |colorless )?"
        r"(?:creature|permanent|artifact|enchantment|planeswalker|battle)"
    ),
    # Bounce is interaction, not recursion: battlefield -> hand, and the tell is
    # "owner's hand" where recursion says "your hand". Cyclonic Rift heads a
    # population of ~110 cards that carried no role at all.
    "removal:bounce": r"return (?:target|all|each)[\w\s,'-]{0,50}? to (?:its|their) owner'?s? hand",
    # Damage to PLAYERS is not removal. "each" alone read Ingris Stingerquill
    # ("deals 1 damage to each opponent"), Thermo-Alchemist and Slimefoot as
    # interaction and inflated every deck's answer count. "Each opponent/player"
    # counts only when the same sentence also hits creatures or planeswalkers
    # (Goblin Chainwhirler). 2026-11-11 corpus sweep: -219 (all player-only burn
    # or drain, read card by card in a sample and by a creature-damage grep), +0.
    "removal:damage": (
        r"deals? (?:\d+|x) damage to (?:target|any target"
        r"|each (?!opponent|player|other player|of your opponents)"
        r"|each (?:opponent|player|other player)[^.]{0,60}?(?:creature|planeswalker))"
    ),
    # Opponent-facing only. The bare "sacrifices a creature" pattern fired on
    # your own activated sacrifice *costs* — Viscera Seer, Ashnod's Altar,
    # Carrion Feeder — which made two thirds of the removal:edict population
    # sacrifice outlets rather than interaction, and inflated every deck's
    # apparent removal count.
    # The optional "other" is load-bearing: Grave Pact and Syphon Flesh say
    # "each OTHER player sacrifices", and requiring opponent/player to follow
    # each/target directly missed the format's canonical edict by two words.
    "removal:edict": r"(?:each|target) (?:other )?(?:opponent|player)[\w\s,']{0,40}? sacrifices?",
    "sac-cost": r"sacrifice (?:a|an|another)[\w\s]{0,20}?[:,]",
    "removal:tax": r"(?:spells?|abilities).{0,40}?costs? \{?\d+\}? more",
    "removal:fight": r"\bfights? (?:target|another)",
    # Half of Commander's counterspells name what they answer — "counter target
    # NONCREATURE spell", "counter target enchantment, instant, or sorcery
    # spell". Negate, Swan Song and Fierce Guardianship all missed the literal.
    "counterspell": r"counter target [\w\s,]{0,40}?(?:spell|ability)",
    # Consistency
    "tutor:unrestricted": r"search your library for a card",
    "tutor:narrow": r"search your library for (?:a|an|up to \w+) (?!card)[\w\s]{0,30}?cards?",
    # Reanimation has two templates and this pattern only knew one. "Put target
    # creature card from a graveyard ONTO THE BATTLEFIELD" (Reanimate) and
    # "return the chosen cards to the battlefield" (Victimize) both missed.
    "recursion": (
        r"return (?:target |a |another )?[\w\s]{0,30}?(?:card )?from (?:your|a) graveyard to (?:the battlefield|your hand)"
        r"|put target [\w\s]{0,40}?from (?:a|your|target opponent's) graveyard onto the battlefield"
        r"|return (?:the chosen|those) cards? to the battlefield"
    ),
    # Resilience
    # Phasing and blanket protection are the same job as a hexproof grant and
    # were invisible to the keyword alternation — Teferi's Protection, the
    # 107th most played card in the format, carried no role at all.
    "protection:self": (
        r"\b(?:hexproof|shroud|indestructible|ward)\b"
        r"|protection from everything|phases? out"
    ),
    # A fog is not protection granted to a permanent — it answers the whole
    # combat step. ~128 cards, headed by Fog, Darkness and Arachnogenesis.
    "protection:fog": r"prevents? all (?:combat )?damage|damage that would be dealt this turn is prevented",
    # The Swat/Bend cycle: it does not counter the spell, it points it back.
    # Functionally how a Commander deck saves its commander from a removal
    # spell, and there was no role that described it.
    "protection:redirect": r"choose new targets for target|changes? the target of",
    # The keyword rarely comes first. Akroma's Memorial reads "creatures you
    # control have flying, first strike, vigilance, trample, haste, and
    # protection from black" — requiring adjacency missed the whole anthem.
    "protection:granted": (
        r"(?:target |another target )?creatures? you control (?:gains?|have|has) "
        r"[\w\s,]{0,60}?(?:hexproof|indestructible|protection|shroud)"
    ),
    # Engines
    "sac-outlet": r"sacrifice (?:a|an|another) (?:creature|permanent|artifact|token)[^.]{0,20}?:",
    "stax": r"players? can't|can't be (?:activated|cast)|skip (?:your|their) |don't untap|enters? tapped and",
    # Finishers
    "wincon:alt": r"wins? the game|loses? the game",
    # The old pattern demanded a literal numeral and the word "each", so the two
    # halves of the format's most famous loop both missed: Sanguine Bond says
    # "target opponent loses THAT MUCH life" and Exquisite Blood says "whenever
    # AN opponent loses life". Blood Artist and Vito missed for the same reason.
    "wincon:drain": (
        r"each opponent loses (?:\d+|x) life"
        r"|each opponent (?:loses|sacrifices)"
        r"|(?:target |an? )?(?:opponent|player)s? loses? (?:that much|\d+|x) life"
        r"|whenever (?:an?|target) opponent loses life"
    ),
    "wincon:combat": r"\b(?:infect|double strike)\b|deals? double|can't be blocked",
    # Broad jobs. Most cards in a deck are not a tutor or a sweeper — they are
    # a body, an enters-trigger, or an activated ability, and a builder counts
    # those slots too.
    # The single largest hole the taxonomy had: 532 Commander-legal cards create
    # creature tokens and none of them carried a role for it. A token maker is a
    # threat generator — same family as a body, different mechanism — so this
    # needs no new family and no colour.
    "threat:tokens": r"creates? [\w\s,/\d'\-]{0,60}?creature tokens?",
    # Treasure is ramp, not a threat, and the distinction matters to a curve
    # model: a Treasure is a one-shot rock the deck can cash for colour.
    "ramp:treasure": r"creates? (?:a|an|two|three|four|x|\d+|that many)[\w\s]{0,20}?treasure tokens?",
    "value:etb": r"when(?:ever)? (?:this|[\w\s,']{0,30}?) enters",
    "utility:activated": r"\{T\}[,:]|\{\d+\}[,:].{0,40}?:",
    "removal:debuff": r"gets? -\d+/-\d+|gets? -\d+/-0|put (?:a|x|\d+|two|three) -1/-1 counters?",
    # Cards that trigger off counters rather than placing them. Whole archetypes
    # (Hapatra's -1/-1 payoffs: Nest of Scarabs, Flourishing Defenses) carried
    # no role at all before this, and absence of a role reads to a slot filler
    # as absence of a function.
    "payoff:counters": (
        r"(?:whenever|when).{0,40}?(?:you )?put (?:one or more|a|x|\d+|two|three)"
        r"(?: \+1/\+1| -1/-1)? counters?"
        r"|(?:\+1/\+1|-1/-1) counters? (?:is|are) put"
    ),
    # Voltron and combat-trick slots. An Aura that pumps and an Equipment that
    # pumps are the same job wearing different card types.
    "buff:attached": r"(?:enchanted|equipped) creature (?:gets?|has|have)|\bequip[\s—]|\benchant creature\b",
    # Modern typal templating drops the word "creatures" — "Other Vampires you
    # control get +1/+1". Requiring it made Legion Lieutenant, the best two-drop
    # in a Vampire deck, invisible to every automated signal in the repo.
    "buff:pump": (
        r"gets? \+\d+/\+\d+ until end of turn"
        r"|(?:other )?[\w\s]{0,20}?you control get \+\d+/\+\d+"
    ),
    "buff:counters": r"put (?:a|two|three|\d+|x) \+1/\+1 counters?",
    "hate:graveyard": r"exile[\w\s]{0,30}?from (?:a|target opponent's|each) (?:player's )?graveyard|graveyards? instead",
    # Typal payoffs almost never name the tribe: "as this enters, choose a
    # creature type". Herald's Horn, Vanquisher's Banner, Door of Destinies and
    # friends carried no role at all, so no text search for a tribe and no role
    # query could find them — a structural blind spot for every typal commander.
    "payoff:typal": r"choose a creature type|of the chosen type|creature type of your choice",
    # Multiplication is its own job and the taxonomy had no name for it. A
    # doubler is not a payoff and not a threat — it is a multiplier on whatever
    # the deck already does, which is why Doubling Season sits in a thousand
    # lists it has no other business in. Panharmonicon and Anointed Procession
    # carried no role at all; Mondrak was classified on its ward clause, i.e.
    # on the least interesting sentence on the card.
    # Two templates for the same effect. Parallel Lives says "would CREATE one
    # or more tokens"; Mondrak reverses it to "one or more TOKENS WOULD BE
    # created", which is why it was classified on its ward clause instead.
    "doubler:tokens": (
        r"would create (?:one or more )?tokens?[\w\s,'\-]{0,60}?(?:twice|that many plus)"
        r"|tokens? would be created[\w\s,'\-]{0,40}?(?:twice|that many plus)"
    ),
    "doubler:counters": (
        r"would put (?:one or more )?[\w\s+/\-]{0,20}?counters?"
        r"[\w\s,'\-]{0,70}?(?:twice|that many plus)"
    ),
    "doubler:triggers": r"(?:ability|abilities) triggers? an additional time",
}

# A creature with no other listed job is still doing one: attacking and
# blocking. `threat:body` is that fallback, applied by type line. It is
# reported separately from the specific roles so it can never flatter the
# coverage number — see ROLE_COVERAGE_TARGET.
ROLE_BODY_FALLBACK = "threat:body"

# Mana production is one regex plus the type line: an artifact that taps for
# mana is a rock, a creature is a dork, an instant is a ritual. v1's single
# `ramp` tag scored a Signet and a Dark Ritual identically.
ROLE_MANA_SOURCE = r"add \{|adds? (?:one|two|three|\d+) mana|add one mana"
ROLE_MANA_BY_SUPERTYPE = {
    "Artifact": "ramp:rock",
    "Creature": "ramp:dork",
    "Enchantment": "ramp:rock",
    "Instant": "ramp:ritual",
    "Sorcery": "ramp:ritual",
}
# Farseek and Nature's Lore name basic land *types*, never the word "land" —
# the same miss `land:fetch` already works around, applied to the spell side.
ROLE_LAND_RAMP = (
    r"search your library for (?:a|up to \w+)[\w\s]{0,30}?land"
    r"|search your library for a[\w\s,]{0,40}?(?:Plains|Island|Swamp|Mountain|Forest) card"
)
ROLE_COST_REDUCTION = r"costs? \{?\d+\}? less|spells? you cast cost"

# Land quality — lands never carry spell roles, so these are evaluated alone.
ROLE_LAND_PATTERNS = {
    # Fetchlands name basic land *types*, not "land card" — Windswept Heath
    # says "a Forest or Plains card" and would otherwise read as plain utility.
    "land:fetch": r"search your library for a[\w\s]{0,40}?(?:land card|Plains|Island|Swamp|Mountain|Forest)",
    "land:tapped": r"enters tapped|enters the battlefield tapped",
    # Channel lands are a spell stapled to a land, and lands never carry spell
    # roles by design — so Takenuma and Boseiju read as blank without this.
    "land:utility": r"\{T\},|\{T\}: (?!add)|draw a card|deals? \d+ damage|\bchannel\b",
    # Fixing is the job a three-colour deck actually buys a land for, and it was
    # unnamed: Reflecting Pool, Command Tower and Mana Confluence all produce
    # "any colour", while Urborg and Yavimaya rewrite every other land's types.
    "land:fixing": (
        r"mana of any (?:type|color|colour)"
        r"|each land is a|lands? you control are"
    ),
}

ROLE_NAMES = sorted(
    set(ROLE_PATTERNS) | set(ROLE_LAND_PATTERNS) | set(ROLE_MANA_BY_SUPERTYPE.values())
    | {"ramp:land", "ramp:cost-reduction", "land:untapped-dual", "land:mdfc",
       "land:basic", ROLE_BODY_FALLBACK}
)

# Coverage floors, asserted by the test suite. `COVERAGE` counts any role at
# all; `SPECIFIC` excludes cards carrying only the body fallback, because a
# classifier that labels every creature "threat:body" and stops has told the
# slot filler nothing.
#
# These are regression floors set just under what the classifier measured
# (86.3% / 67.6%), not aspirations. 100% is explicitly not the goal: the ~4.3K
# cards that stay unclassified are genuinely miscellaneous one-off effects
# (Aura Graft, Saheeli's Artistry, Theft of Dreams), and forcing them into a
# bucket with looser regexes would buy coverage with false positives — which
# is strictly worse for a slot filler than an honest null.
ROLE_COVERAGE_TARGET = 0.85
ROLE_SPECIFIC_COVERAGE_TARGET = 0.65

# ── Power Creep / Obsolescence ───────────────────────────────────────────
OBSOLESCENCE_INDEX_PATH = DATA_DIR / "obsolescence_index.json"
OBSOLESCENCE_SIMILARITY_THRESHOLD = 0.75
OBSOLESCENCE_SINGLE_TAG_THRESHOLD = 0.98
OBSOLESCENCE_MIN_TAGS = 1
OBSOLESCENCE_MAX_REPLACEMENTS = 5

# ── What the obsolescence comparison must READ, and could not ────────────
#
# A SEPARATE DICT, NOT AN ADDITION TO `MECHANICAL_TAGS`. That vocabulary is
# model-facing: touching it invalidates `model_ability.pt` and forces a retrain of
# steps 3-5. This is consumed only by `power_creep`, so it needs `regen-analysis`
# and nothing more — exactly the argument that made `ROLE_PATTERNS` its own dict.
#
# THE DEFECT IT REPAIRS. `MECHANICAL_TAGS`' trigger patterns are `when .* dies`,
# `whenever .* attacks`, `whenever .* deals damage` — and the `.*` sits precisely
# where the subject noun lives. So "whenever a Goblin you control dies" and
# "whenever a creature dies" produce byte-identical tag sets, `a.tags <= b.tags` is
# trivially true in both directions, and the index offered Boggart Mischief (drains
# only on a GOBLIN) as a replacement for Bastion of Remembrance (drains on any
# creature) in a box with almost no Goblins. **The gate was the substring the regex
# threw away.** Measured across the published index: 22.9% of replacements add a
# restriction the original does not have.
RESTRICTION_PATTERNS = {
    # "Activate only during your turn", "only any time you could cast a sorcery"
    "timing": r"only (?:during|as a sorcery|any time you could|on your turn)",
    # "as long as you control", "only if you have", "unless" that is NOT free
    "conditional": r"\bas long as\b|\bonly if\b",
    "additional cost": r"as an additional cost",
    "sacrifice cost": r"sacrifice (?:a|an|another|two|three)\b",
    "discard cost": r"discard (?:a|an|two|three|\d+)\b",
    "life cost": r"pay \d+ life",
    "exile cost": r"exile (?:a|another|two|\d+)[^.]{0,30}?(?:from your hand|you control)",
}

#: THE SIGN OF A TAG, which `MECHANICAL_TAGS` does not carry. The index reported
#: every tag B has and A lacks as `Additional: <tag>` and called it an ADVANTAGE —
#: so "discard a card for hexproof" read as an upgrade over unconditional hexproof
#: (Soul of the Rapids -> Prognostic Sphinx), and 15.5% of published pairs counted
#: a price as a gain.
#:
#: `context` is the honest default and the largest bucket: whether `tokens` or
#: `mill` is a gain depends on the deck. A context tag is reported as a DIFFERENCE
#: and never as an advantage — the same absent-is-absent discipline the goldfish
#: keeps, applied to a comparison.
TAG_VALENCE = {
    # Unambiguously a price the card charges you.
    "discard": "cost", "sacrifice": "cost", "counters_minus": "cost",
    # Unambiguously something the card gives you.
    "draw": "gain", "lifegain": "gain", "ramp": "gain", "protection": "gain",
    "cost_reduction": "gain", "evasion_flying": "gain", "evasion_trample": "gain",
    "evasion_menace": "gain", "evasion_unblockable": "gain", "anthem": "gain",
    "removal": "gain", "counterspell": "gain", "tutor": "gain", "copy": "gain",
    "counters_plus": "gain", "etb": "gain",
    # Everything else is context: `mill` is a wincon or a drawback, `tokens` is a
    # payoff or noise, `tap_ability` is a rate or a restriction.
}
DEFAULT_TAG_VALENCE = "context"

# ── Region Clustering ──────────────────────────────────────────────────
REGIONS_DEFAULT_PATH = DATA_DIR / "regions_default.json"
REGIONS_ABILITY_PATH = DATA_DIR / "regions_ability.json"

# ── The sky: the public viewer's layout (export/spread.py, 2026-12-09) ──
# The function map slid toward an even, wide ellipse and stopped part-way. The pilot
# chose 0.8 by eye over 0.5 and 0.65: "the night sky is lit up and voluminous" and a
# card's neighbours read as a starburst. Measured on the 34,964-card corpus, the sky in
# use goes 17% -> 72% and the median distance to a reads-alike neighbour 0.6% -> 2.0% of
# the sky's width. None of this is model-facing: changing it needs only `manamap spread`.
SKY_PATH = DATA_DIR / "sky_ability.json"
# The public viewer's card file (export/viewer_cards.py): the six fields it draws.
VIEWER_CARDS_PATH = DATA_DIR / "viewer_cards.json"
#: The public viewer's embedding: the function space as int8, for bonds inside any set of cards.
VIEWER_EMBEDDING_PATH = DATA_DIR / "viewer_embedding.bin"
SKY_BLEND = 0.8          # 0 = PaCMAP's own shape, 1 = a perfectly even ellipse
SKY_ASPECT = 1.5         # the target ellipse's width over its height: a wide screen
SKY_ITERS = 400          # slides; the layout stops changing visibly well before this
SKY_SEED = 7
SKY_HALF_HEIGHT = 16.0   # all but the outermost 0.5% of cards sit within this of y = 0

REGION_L0_MIN_CLUSTER_SIZE = 800
REGION_L0_MIN_SAMPLES = 50
REGION_L1_MIN_CLUSTER_SIZE = 100
REGION_L1_MIN_SAMPLES = 15
# L2 — neighbourhoods. Clustered WITHIN each L1 rather than globally, so nesting is a
# property of the construction instead of something to check afterwards. The two global
# passes above nest by luck: measured on the 2026-07-31 map, zero of 106 L1 clusters
# straddled an L0 boundary, but nothing prevents it.
REGION_L2_MIN_CLUSTER_SIZE = 25
REGION_L2_MIN_SAMPLES = 5
# Below this an L1 region is already a neighbourhood and is not subdivided.
REGION_L2_MIN_PARENT_SIZE = 120
# Hand-authored region names, keyed by content signature. Tracked, human-editable.
REGION_NAMES_PATH = DATA_DIR / "region_names.json"

REGION_COLOR_DOMINANCE = 0.40
REGION_TYPE_DOMINANCE = 0.30
REGION_MIN_TAG_PRESENCE = 0.10  # Tag must be in >=10% of cluster to be used in naming

REGION_TAG_DISPLAY_NAMES = {
    "etb": "ETB",
    "death_trigger": "Death Triggers",
    "tokens": "Token Makers",
    "sacrifice": "Sacrifice",
    "draw": "Card Draw",
    "removal": "Removal",
    "blink": "Blink",
    "reanimate": "Reanimation",
    "bounce": "Bounce",
    "counterspell": "Counterspells",
    "tutor": "Tutors",
    "discard": "Discard",
    "ramp": "Mana Ramp",
    "lifegain": "Lifegain",
    "mill": "Mill",
    "anthem": "Anthems",
    "cost_reduction": "Cost Reduction",
    "copy": "Copy Effects",
    "protection": "Protection",
    "equipment": "Equipment",
    "aura": "Auras",
    "tap_ability": "Tap Abilities",
    "graveyard_matters": "Graveyard",
    "storm": "Storm",
    "counters_plus": "+1/+1 Counters",
    "counters_minus": "-1/-1 Counters",
    "attack_trigger": "Attack Triggers",
    "damage_trigger": "Damage Triggers",
    "upkeep_trigger": "Upkeep",
    "evasion_flying": "Flyers",
    "evasion_trample": "Tramplers",
    "evasion_menace": "Menace",
    "evasion_unblockable": "Unblockable",
    "draw_payoff": "Draw Payoffs",
    "discard_payoff": "Discard Payoffs",
}

REGION_COLOR_DISPLAY_NAMES = {
    "W": "White",
    "U": "Blue",
    "B": "Black",
    "R": "Red",
    "G": "Green",
    "Colorless": "Colorless",
    "Multicolor": "Gold",
}

REGION_GUILD_NAMES = {
    frozenset(["W", "U"]): "Azorius",
    frozenset(["U", "B"]): "Dimir",
    frozenset(["B", "R"]): "Rakdos",
    frozenset(["R", "G"]): "Gruul",
    frozenset(["G", "W"]): "Selesnya",
    frozenset(["W", "B"]): "Orzhov",
    frozenset(["U", "R"]): "Izzet",
    frozenset(["B", "G"]): "Golgari",
    frozenset(["R", "W"]): "Boros",
    frozenset(["G", "U"]): "Simic",
}

# ── Pilot: Comprehensive Rules ───────────────────────────────────────────
RULES_DIR = DATA_DIR / "rules"
# Update per set release — current link lives at https://magic.wizards.com/en/rules
CR_RULES_URL = "https://media.wizards.com/2026/downloads/MagicCompRules%2020260619.txt"
CR_RULES_PATH = RULES_DIR / "comprehensive_rules.txt"
CR_RULES_META_PATH = RULES_DIR / ".rules-meta.json"
RULES_INDEX_PATH = RULES_DIR / "rules_index.json"
RULES_EMBEDDINGS_PATH = RULES_DIR / "rules_embeddings.npy"
RULES_DB_META_PATH = RULES_DIR / ".rules-db-meta.json"
RULES_QUERY_TOP_K = 8

# ── Pilot: Scryfall card rulings — INPUT to the resolve loop, never a citation ──
# The official (WotC / Gatherer) rulings for every card, from Scryfall's bulk
# `rulings` file: gzipped JSONL keyed by `oracle_id`. Same shape as `data/rules/`:
# gitignored, re-downloadable in seconds. A ruling tells an agent which CR rule
# to look for; `citations[].rule` stays a CR id. The sidecar records Scryfall's
# `updated_at` (which moves DAILY whether or not a ruling changed) AND a sha over
# the decompressed content, which is what decides whether the file is rewritten.
RULINGS_DIR = DATA_DIR / "rulings"
RULINGS_PATH = RULINGS_DIR / "rulings.jsonl.gz"
RULINGS_META_PATH = RULINGS_DIR / ".rulings-meta.json"
BULK_RULINGS_TYPE = "rulings"

# ── Pilot: Decks & Manuals ───────────────────────────────────────────────
DECKS_DIR = DATA_DIR / "decks"
#: THE RENDERED HANDBOOK IS RETIRED (2026-11-22): `manuals/` and `build-poh` are gone
#: and the deck page is the one place a deck is read. These are the decks that went to
#: press under it — a published deck is a record and cannot be deleted, only archived
#: (`deck_manifest.is_published`).
PRESSED_DECKS = frozenset({
    "edgar-vampires", "elves", "emiel-blink", "gishath", "goblin-storm", "hapatra",
    "heliod", "ingris-infect", "keen-engineering", "meren-recursion", "radagast",
    "sharknado", "sisay", "ur-dragon", "yawgmoth-swarm", "zur-enchantress"})

# No card-ownership constant lives here any more (2026-11-22): the bench has no
# notion of a box, a buy or a bill. What survives of the physical card is the
# paper lock (`deck_versions.paper`), a pinned printing on a checked-in list,
# `prices` as dated evidence, and `order` / `proxies` as pastes. The URL below is
# Scryfall's bulk-lookup endpoint, unrelated to the deleted layer.
SCRYFALL_COLLECTION_URL = "https://api.scryfall.com/cards/collection"
SCRYFALL_BATCH_SIZE = 75
SCRYFALL_REQUEST_DELAY_S = 0.1
# Transient 429/5xx/dropped-socket retries, linear backoff (`net.request`, the one
# HTTP client since 2026-10-09; docs/integrations.md). Read at CALL time, so the
# unit tier can zero the wait. The Scryfall names are the values' first home —
# a fetch is all-or-nothing across batches, so one 503 on batch 2 of 3 used to
# discard the two that succeeded — and stay as aliases.
NET_MAX_RETRIES = 4
NET_BACKOFF_S = 1.0
SCRYFALL_MAX_RETRIES = NET_MAX_RETRIES
SCRYFALL_RETRY_BACKOFF_S = NET_BACKOFF_S
# ── Mana Pool, the price source (`pilot/prices.py`, docs/integrations.md) ──
# VERIFIED 2026-10-09 against the official OpenAPI spec
# (https://manapool.com/api/docs/v1/openapi.json). `GET prices/singles` is PUBLIC —
# no security on the operation, and it answered 200 without a token: every in-stock
# single (~104k rows, ~52 MB, `{meta: {as_of}, data: [...]}`), each row carrying
# `scryfall_id`, `set_code`, `number`, `price_cents_nm` / `_lp_plus` / `_nm_foil`,
# `url` and `available_quantity`. The token is needed only for accounts, orders,
# `POST deck` and seller inventory, none of which the bench calls. A 400/404 on
# the feed still falls back to Scryfall's `prices.usd` with a printed line.
MANAPOOL_API_BASE = "https://manapool.com/api/v1/"
MANAPOOL_PRICES_PATH = "prices/singles"      # GET, public
MANAPOOL_CARD_INFO_PATH = "card_info"        # POST, public; unused until a caller needs it
MANAPOOL_TOKEN_HEADER = "X-ManaPool-Access-Token"
MANAPOOL_EMAIL_HEADER = "X-ManaPool-Email"
MANAPOOL_FEED_TTL_S = 6 * 3600               # the feed moves daily; six hours is plenty
SCRYFALL_PRICES_TTL_S = 24 * 3600            # Scryfall refreshes `prices` once a day

# ── DeckCheck (`pilot/deck_link.py`, `pilot/deckcheck.py`; docs/integrations.md) ──
# A READ-ONLY public API (2026-10-17, https://deckcheck.co/docs/api): `GET deck`
# by `deck_id` or `deck_url` returns the deck's boards and its Threat Index (DTI)
# as JSON, no key needed, rate-limited by IP; an optional key raises the limit.
# There is no write endpoint, so publishing stays a paste (`deck-export`, then
# `deck-link`), and this client only ever READS a deck back to compare it.
DECKCHECK_API_BASE = "https://deckcheck.co/api/external/"
DECKCHECK_DECK_PATH = "deck"                 # GET ?deck_id=<id> | ?deck_url=<url>
DECKCHECK_TOKEN_ENV = "DECKCHECK_API_KEY"    # optional; `X-Api-Key`, by email from DeckCheck
DECKCHECK_TOKEN_HEADER = "X-Api-Key"
DECKCHECK_TTL_S = 15 * 60                    # one deck document; the pilot re-pastes rarely
RESOLVE_MAX_ITERATIONS = 3

# Scope budget for one stack artifact — advisory, and unlike the bound above it is
# actually imported (validate_stack.py).
#
# Citation count predicts iteration count, measured across the first three published
# decks. Every artifact at <= 32 citations passed in one or two rounds (goblin-storm,
# 5 of 5); every artifact at >= 59 needed four rounds or failed outright (hapatra 59
# @4, sisay 84 fail, 82 fail, 116 @3). The checker's verdict is atomic over the whole
# artifact, so each citation is an independent chance to be judged unsupported and the
# probability of a clean pass falls off a cliff as the artifact grows.
#
# The fix is authoring discipline, not a bigger bound: one rules domain per scenario.
# Sisay 003's answers (a)-(d) were verified correct in all three passes and were
# discarded because sub-question (e) failed in the same file.
RESOLVE_SCOPE_BUDGET = {
    "max_steps": 12,
    "max_citations": 40,
    "max_subquestions": 3,
}

# ── Pilot: Commander Brackets ────────────────────────────────────────────
# WotC's bracket ladder, AS OF THE 2026-12-14 BRACKETS BETA UPDATE (`BRACKET_LADDER`).
# The restrictions here are the ones we can check mechanically; the system is
# explicitly NOT a calculator, so bracket.py reports what a deck *contains* and
# the floor that implies. It never tells a player what bracket their deck is.
#
# 2026-12-14: the old Brackets 4 (Optimized) and 5 (cEDH) merged into Bracket 5,
# Unlimited, and a new Bracket 4, High-Power, opened between it and Bracket 3. Core
# became Battlecruiser and Upgraded became Clash. Clash allows no Permanent Fast
# Mana Game Changer and no two-card combo AT ANY TURN (the "before turn six" wording
# is gone); High-Power allows six Game Changers, at most three of them fast mana,
# and still bars mass land denial. A report written before this date was read on
# the old ladder: `bracket_report.json` carries `ladder`, and one without it is old.
#
# `game_changers` / `fast_mana_game_changers` / `two_card_infinites` /
# `extra_turn_cards` are counts (None = unlimited). `extra_turn_cards` is WotC's
# heuristic for "do you intend to take more than one additional turn?": more than
# one extra-turn card in the deck. `expected_turns` matches WotC's published copy.
#
# There is deliberately no tutor field. WotC *removed* the tutor restriction
# outright on 2025-10-21, because "not all Tutors are created equal", and relies
# on Game Changers membership to catch the efficient ones (fifteen of the 59 are
# tutors). bracket.py still reports tutor density as information.
BRACKET_LADDER = "2026-12-14"
BRACKET_LADDER_SOURCE = (
    "https://magic.wizards.com/en/news/announcements/commander-brackets-beta-update-december-14-2026")
BRACKETS = {
    1: {"name": "Exhibition", "game_changers": 0, "fast_mana_game_changers": 0,
        "two_card_infinites": 0, "extra_turn_cards": 1,
        "mass_land_denial": False, "expected_turns": "9+"},
    2: {"name": "Battlecruiser", "game_changers": 0, "fast_mana_game_changers": 0,
        "two_card_infinites": 0, "extra_turn_cards": 1,
        "mass_land_denial": False, "expected_turns": "8+"},
    3: {"name": "Clash", "game_changers": 3, "fast_mana_game_changers": 0,
        "two_card_infinites": 0, "extra_turn_cards": 1,
        "mass_land_denial": False, "expected_turns": "7+"},
    4: {"name": "High-Power", "game_changers": 6, "fast_mana_game_changers": 3,
        "two_card_infinites": None, "extra_turn_cards": None,
        "mass_land_denial": False, "expected_turns": "5+"},
    5: {"name": "Unlimited", "game_changers": None, "fast_mana_game_changers": None,
        "two_card_infinites": None, "extra_turn_cards": None,
        "mass_land_denial": True, "expected_turns": "any"},
}
#: The names the brackets had before 2026-12-14, for reading what was written then:
#: a captain's-log entry, a study or a report saying "B4" meant Optimized. History
#: is labelled with these, never rewritten.
BRACKET_NAMES_BEFORE_2026_12_14 = {1: "Exhibition", 2: "Core", 3: "Upgraded",
                                   4: "Optimized", 5: "cEDH"}

# THE GAME CHANGERS LIST, AS PUBLISHED (2026-12-14, the brackets page above). WotC's
# list is the authority; Scryfall's `game_changer` flag in cards.csv is a copy of
# it that is only as current as the last corpus refresh. `card_pool.card_flags`
# reads THIS list, and `bracket-check` names any card where the corpus disagrees,
# so a stale corpus can never move a floor silently. Five categories, as the page
# groups them; Tainted Pact sits in two. Only Permanent Fast Mana changes a floor
# (Clash allows none, High-Power three); the other four are information.
GAME_CHANGERS_AS_OF = "2026-12-14"
GAME_CHANGER_CATEGORIES = {
    "Permanent Fast Mana": frozenset({
        "Ancient Tomb", "Chrome Mox", "Gaea's Cradle", "Gemstone Caverns", "Grim Monolith",
        "Lion's Eye Diamond", "Mana Vault", "Mishra's Workshop", "Mox Amber", "Mox Diamond",
        "Mox Opal", "Serra's Sanctum"}),
    "Tutors": frozenset({
        "Crop Rotation", "Demonic Consultation", "Demonic Tutor", "Enlightened Tutor", "Entomb",
        "Gamble", "Gifts Ungiven", "Imperial Seal", "Intuition", "Mystical Tutor",
        "Natural Order", "Survival of the Fittest", "Tainted Pact", "Vampiric Tutor",
        "Worldly Tutor"}),
    "Disruption": frozenset({
        "Aura Shards", "Braids, Cabal Minion", "Cyclonic Rift", "Drannith Magistrate",
        "Farewell", "Fierce Guardianship", "Force of Will", "Glacial Chasm",
        "Grand Arbiter Augustin IV", "Humility", "Narset, Parter of Veils", "Notion Thief",
        "Opposition Agent", "Orcish Bowmasters", "Teferi's Protection",
        "Tergrid, God of Fright", "The Tabernacle at Pendrell Vale"}),
    "Resource Advantage": frozenset({
        "Bolas's Citadel", "Field of the Dead", "Griselbrand", "Jeska's Will", "Mana Drain",
        "Necropotence", "Rhystic Study", "Seedborn Muse", "Smothering Tithe",
        "Sylvan Primordial", "The One Ring"}),
    "Combo Pieces": frozenset({
        "Ad Nauseam", "Displacer Kitten", "Tainted Pact", "Thassa's Oracle",
        "Underworld Breach"}),
}
GAME_CHANGERS = frozenset().union(*GAME_CHANGER_CATEGORIES.values())

# UNBANNED IN COMMANDER on 2026-12-14 (WotC's announcement; docs/plans/commander-update-2026-12-14.md),
# read over the corpus's `legal_commander` until a corpus refresh carries it (the pilot chose this
# narrow override over a refresh, 2026-12-14). Both are Game Changers (above). Once the refresh is
# in, cards.csv says "legal" itself and this set changes nothing; delete it then.
COMMANDER_UNBANNED = {"Griselbrand": "2026-12-14", "Sylvan Primordial": "2026-12-14"}
FAST_MANA_CATEGORY = "Permanent Fast Mana"

# When WotC next looks at the format (the 2026-12-14 announcement). `findings`
# raises "a Commander update is due" from each date until GAME_CHANGERS_AS_OF
# catches up with it.
COMMANDER_CHECKINS = ("2027-03-08", "2027-06-21", "2027-10-04", "2027-12-13")

BRACKET_DEFAULT = 3
BRACKET_MAX = 5

# INFORMATION SINCE 2026-12-14, NO LONGER A RULE. WotC used to state the Bracket 3
# combo guardrail as a turn ("you don't expect to win or lose before turn six"),
# and this was our mana-value proxy for it. Clash now bars two-card combos at any
# turn, so the floor no longer reads this; the report still counts how many of a
# deck's two-card lines assemble at or under it, because how early a line can
# come is still worth knowing.
BRACKET_EARLY_COMBO_MANA = 6

# `deck-combos`: how many one-card-short lines the report keeps. The uncapped
# total rides beside them (`summary.near_total`), so a reader can tell "50
# shown" from "50 exist" — a cap that hid its own size would read as a count.
DECK_COMBOS_NEAR_LIMIT = 50

# Curated and deliberately conservative — this is the one bracket signal that
# isn't derived from data, so it is incomplete by construction and bracket.py
# says so in its report rather than implying the check is exhaustive.
MASS_LAND_DENIAL = frozenset({
    "Armageddon", "Ravages of War", "Catastrophe", "Decree of Annihilation",
    "Jokulhaups", "Obliterate", "Wildfire", "Burning of Xinye", "Sunder",
    "Cataclysm", "Global Ruin", "Ruination", "Mana Vortex", "Fall of the Thran",
    "Death Cloud", "Realm Razer", "Worldfire", "Devastation", "Epicenter",
    "Keldon Firebombers", "Impending Disaster", "Boom // Bust", "Tectonic Break",
    "Winter Moon", "Bend or Break", "Numot, the Devastator",
})

# ── Pilot: Deck Construction ─────────────────────────────────────────────
# The deterministic builder. Every constant here has a home so it can be
# tested and tuned — the browser prototype's equivalents were JS literals with
# no derivation, no tests, and no way to reason about them.
# DECK_SIZE lives in `pilot/formats.py` now, with the rest of what makes a deck
# LEGAL — size, singleton, commander count, colour identity. It is not a tuning
# knob and it was one of four places that independently said "100". The
# constants below stay here because they are the opposite kind of number: how a
# deck should be SHAPED, which is judgement rather than rules. `config` cannot
# import `formats` (everything imports `config`, including `pilot`), and that
# layering is what settles which of the two owns a constant.
DECK_BUILD_ALTERNATES = 3
DECK_BUILD_MAX_BRACKET_PASSES = 10
DECK_BUILD_MAX_ITERATIONS = 3      # architect ⇄ critic, mirrors RESOLVE_MAX_ITERATIONS

# Slot budget for the 99. PROVISIONAL: these are conventional Commander ratios
# and they are the one part of the builder not yet grounded in a citable
# source. The strategy:deckbuilding.ratios research pass (M0) replaces them
# with numbers the architect can cite; until then the plan reports them as
# uncited and `validate_build` does not treat them as evidence.
DECK_ROLE_BUDGET = {
    "lands": 36,
    "ramp": 10,
    "draw": 10,
    "removal": 8,
    "sweeper": 3,
    "protection": 3,
    "recursion": 2,
    "tutor": 2,
    "wincon": 3,
    "flex": 22,
}

# Which classifier roles satisfy each budget line. `flex` takes anything and is
# what makes the deck feel like the commander rather than a checklist.
DECK_ROLE_GROUPS = {
    # ramp:treasure was missing until deck-audit counted a Treasure maker as
    # `flex`. It is a real classifier role on 364 cards (4 of them in
    # yawgmoth-swarm) and it accelerates mana, which is the only question this
    # group asks.
    "ramp": ("ramp:rock", "ramp:dork", "ramp:ritual", "ramp:land",
             "ramp:cost-reduction", "ramp:treasure"),
    "draw": ("draw:engine", "draw:burst", "draw:impulse", "draw:wheel", "draw:cantrip"),
    "removal": ("removal:spot", "removal:damage", "removal:edict", "removal:fight",
                "removal:debuff", "removal:bounce", "counterspell"),
    "sweeper": ("removal:sweeper",),
    # protection:redirect likewise — a card that redirects a removal spell is
    # protection by any reading, and it was falling to flex.
    "protection": ("protection:self", "protection:granted", "protection:fog",
                   "protection:redirect"),
    "recursion": ("recursion",),
    "tutor": ("tutor:unrestricted", "tutor:narrow"),
    "wincon": ("wincon:alt", "wincon:drain", "wincon:combat"),
    # Engine payoffs and multipliers are the deck, not filler. A doubler files
    # here rather than under wincon: it multiplies whatever the deck already
    # does instead of being a way to win on its own.
    "flex": ("payoff:counters", "payoff:typal", "sac-cost",
             "doubler:tokens", "doubler:counters", "doubler:triggers"),
}

# ── Pilot: Deck Audit (the diagnosis substrate) ──────────────────────────
# `deck-audit` joins deck-facts, mana_analysis, goldfish, bracket_report and
# card_roles into one axis table. Every axis carries a target the corpus can
# actually support, so an agent reading the audit can cite the number instead
# of inventing it — the failure mode DECK_ROLE_BUDGET was built to have.
#
# `quote` is a VERBATIM span of the named section (whitespace-normalized at
# comparison, the same gate validate_stack.validate_citations applies).
# tests/test_pilot_deck_audit.py fails if the doc drifts away from any of
# them — which is the point: a target nobody can quote is not a target.
#
# `low`/`high` are inclusive; `None` means the corpus states no bound in that
# direction. Draw has no ceiling in the literature and this does not invent one.
DECK_AXIS_TARGETS = {
    "mana-base": {
        # LAND copies against the format's conventional band. Burgess's formula
        # lives on `mana-sources` below, not here: it budgets sources and counts
        # 0-mana rocks as lands, so applying it to the land count alone asks a
        # 5-colour deck with a 9-mana commander for 45 lands.
        "low": 36, "high": 38,
        "source": "strategy:deckbuilding.ratios",
        "quote": ("36–38 lands, 10–12 ramp, 10 card draw, 10–12 targeted "
                  "removal, 3–4 board wipes"),
    },
    "mana-sources": {
        # "Budget mana *sources*, not lands" is the section's first sentence, and
        # this is that instruction made literal: lands plus the PERSISTENT
        # producers (rocks, dorks, land ramp). Rituals and Treasures are one-shot
        # and are deliberately not sources.
        "low": None, "high": None, "formula": "burgess",
        "source": "strategy:deckbuilding.mana-base",
        "quote": ("lands = 31 + colours in the commander's identity + the "
                  "commander's mana value, counting 0-mana rocks as lands"),
    },
    "creatures": {
        # No base target — the corpus sets a creature count only per archetype
        # (aggro 26-32), so unarchetyped decks get the number reported, not judged.
        "low": None, "high": None,
        "source": "strategy:deckbuilding.archetype-selection",
        "quote": ("aggro 26-32 creatures / 5-6 removal / 34-36 lands, control "
                  "12-15 removal / 5-7 wipes / 37-39 lands, combo 4-8 tutors and "
                  "4-6 protection, Voltron 12-16 equipment and auras"),
    },
    "taplands": {
        "low": None, "high": 8,
        "source": "strategy:deckbuilding.mana-base",
        "quote": ("around eight taplands is comfortable in a slow deck, near "
                  "zero in an aggressive one"),
    },
    "colour-sources": {
        # Target is per colour, computed by manabase.source_targets from the
        # deck's own pip load. The quote is the yardstick that produces it.
        "low": None, "high": None, "formula": "karsten",
        "source": "strategy:deckbuilding.mana-base.color-sources",
        "quote": ('his 99-card column assumes 40 lands, on the play, casting '
                  'on curve, "consistently" ≈ 90%'),
    },
    "ramp": {
        "low": 10, "high": 12,
        "source": "strategy:deckbuilding.ratios",
        "quote": ("36–38 lands, 10–12 ramp, 10 card draw, 10–12 targeted "
                  "removal, 3–4 board wipes"),
    },
    "card-advantage": {
        "low": 10, "high": None,
        "source": "strategy:deckbuilding.ratios",
        "quote": ("36–38 lands, 10–12 ramp, 10 card draw, 10–12 targeted "
                  "removal, 3–4 board wipes"),
    },
    "interaction": {
        "low": 8, "high": None,
        "source": "strategy:deckbuilding.interaction-suite",
        "quote": ('Walser\'s baseline is "at least 8-10 removal spells" inside '
                  'a "15- to 20-card interactive suite"'),
    },
    "interaction-breadth": {
        # Five permanent classes; the measure is how many are answered at all.
        "low": 5, "high": None,
        "source": "strategy:deckbuilding.interaction-suite",
        "quote": ("cover the classes — creature, artifact, enchantment, "
                  "graveyard, land — before doubling any"),
    },
    "sweepers": {
        "low": 1, "high": 3,
        "source": "strategy:deckbuilding.interaction-suite",
        "quote": 'wipes "one or two max" (Zupke caps at 3)',
    },
    "protection": {
        "low": 5, "high": 7,
        "source": "strategy:deckbuilding.threat-density",
        "quote": ('3-5 finishers, "at least 3 finishers in your deck", 5-7 '
                  "protection slots, 20-25 flexible strategy cards"),
    },
    "threat-density": {
        "low": 3, "high": None,
        "source": "strategy:deckbuilding.threat-density",
        "quote": ('Countable floor, Zupke\'s structure: 3-5 finishers, "at '
                  'least 3 finishers in your deck"'),
    },
    "consistency": {
        # Roach goldfished 100 real decks; the complement of his 26% miss rate
        # is the only turn-3 bound the corpus actually states. Engine redundancy
        # is reported separately, per component, under ENGINE_REDUNDANCY_CITATION
        # — one number for "does the deck function" and one for "does the engine".
        "low": 0.74, "high": None, "unit": "rate",
        "source": "strategy:deckbuilding.mana-base",
        "quote": ("had 26% miss the turn-3 land drop with no mana source at all"),
    },
    "curve": {
        "low": None, "high": None, "formula": "modal-two",
        "source": "strategy:deckbuilding.curve",
        "quote": ("puts the modal mana value at 2, with 15.7 two-drops and "
                  "15.4 three-drops in the average deck and only ~1.5 cards at "
                  "mana value 8+"),
    },
    "tutors": {
        # No base bound, deliberately. WotC removed the tutor restriction on
        # 2025-10-21 and bracket.py reports tutor density without scoring it; the
        # corpus gives a count only inside the combo archetype's spread. An axis
        # with no number to cite gets none rather than an invented one.
        "low": None, "high": None,
        "source": "strategy:deckbuilding.archetype-selection",
        "quote": ("aggro 26-32 creatures / 5-6 removal / 34-36 lands, control "
                  "12-15 removal / 5-7 wipes / 37-39 lands, combo 4-8 tutors and "
                  "4-6 protection, Voltron 12-16 equipment and auras"),
    },
    "power": {
        # Reported, never scored: the bracket engine computes a floor and WotC
        # is explicit that contents are not a verdict.
        "low": None, "high": None,
        "source": "strategy:deckbuilding.power-level",
        "quote": "Contents give a floor, never a verdict.",
    },
}

# ── The 60-card constructed targets (2026-10-09) ──────────────────────────
# One table for Standard, Modern, Pioneer and Pauper: the four share a shape
# (one opponent at 20 life, four-ofs, a fifteen-card sideboard) and the corpus
# — `strategy:sixty-card` and its children — writes its targets for that
# shape, not per format. Every `quote` is VERBATIM from the section's
# "Quotable target" sentence, held by the same test as the Commander table.
#
# THE TABLE HOLDS ONLY WHAT THE CORPUS CAN CITE. A Commander axis with no
# 60-card sentence behind it is not here, and `deck-audit` reports it under
# `not_measured` with the reason below — absent with a reason, never zero.
#
# The base band is MIDRANGE where the sentence gives three (aggro / midrange /
# control). `DECK_ARCHETYPE_BUDGETS` stays Commander-only, so a 60-card deck
# is read against the midrange band and the audit says so; the aggro and
# control bands travel inside each quote for the reader.
DECK_AXIS_TARGETS_CONSTRUCTED = {
    "mana-base": {
        "low": 24, "high": 26,
        "source": "strategy:sixty-card.curve.lands",
        "quote": ("an aggressive 60-card deck runs 20 to 24 lands, a midrange "
                  "deck 24 to 26, a control deck 26 to 28, and the count is set "
                  "by the turn the deck must hit on time, not by the average "
                  "mana value alone"),
    },
    "colour-sources": {
        # Per colour, computed by manabase.source_targets over a 60-card
        # library (`mana_analysis.analyze` passes `spec.library_size`). The
        # quote is the 60-card column of the same yardstick.
        "low": None, "high": None, "formula": "karsten", "deck_size": 60,
        "source": "strategy:deckbuilding.mana-base.color-sources",
        "quote": ("60-card equivalents for {C} / {C}{C} / {C}{C}{C}: 14 / 20 / 23"),
    },
    "interaction": {
        "low": 10, "high": 14,
        "source": "strategy:sixty-card.interaction",
        "quote": ("an aggressive 60-card deck runs 8 to 12 cheap interactive "
                  "spells, a midrange deck 10 to 14, and a control deck 16 to 22 "
                  "counting counterspells, removal and sweepers together"),
    },
    "creatures": {
        "low": 12, "high": 18,
        "source": "strategy:sixty-card.creatures",
        "quote": ("an aggressive 60-card deck runs 24 to 30 creatures, 16 to 24 "
                  "of them at one or two mana; a midrange deck 12 to 18 creatures "
                  "plus noncreature threats; a control deck 0 to 4"),
    },
    "threat-density": {
        # The section's unit is BODIES — the second wave after a sweeper — and
        # its only count is aggro's, so the base row reports and does not judge.
        "low": None, "high": None,
        "source": "strategy:sixty-card.threat-density",
        "quote": ("an aggressive 60-card deck must keep a clock after one "
                  "sweeper — enough creatures that two waves of two or three "
                  "threats are in hand by the midgame, a count in the "
                  "mid-twenties, not the teens"),
    },
    "curve": {
        "low": None, "high": None, "formula": "fundamental-turn",
        "source": "strategy:sixty-card.curve",
        "quote": ("an aggressive 60-card deck puts 16 to 24 cards at one or two "
                  "mana and nothing above four; a midrange deck centres on two "
                  "to four with a top end of five or six; a control deck runs "
                  "its interaction at one to three and its finishers above its "
                  "opponent's FT"),
    },
    "taplands": {
        "low": None, "high": 8,
        "source": "strategy:sixty-card.taplands",
        "quote": ("an aggressive 60-card deck runs zero to four lands that enter "
                  "tapped, a midrange deck four to eight, a control deck eight "
                  "to twelve, and each one is a turn of the opponent's clock "
                  "that twenty life does not refund"),
    },
    "interaction-breadth": {
        # Reported, never scored: one opponent is one board, and the fifteen
        # buy the breadth the sixty do not carry.
        "low": None, "high": None,
        "source": "strategy:sixty-card",
        "quote": ("one opponent, answers without breadth; 20 life, a tapped "
                  "land is a real tax; a sideboard, the sixty need not answer "
                  "everything"),
    },
    "sideboard": {
        "low": 0, "high": 15,
        "source": "strategy:sixty-card.sideboard",
        "quote": ('The sideboard is "at most fifteen cards" brought in "to '
                  'tailor their deck toward winning the next game" (Duke) — '
                  "answers to the metagame, not more maindeck"),
    },
}

_CONSTRUCTED_FORMAT_KEYS = ("standard", "modern", "pioneer", "pauper")

# The table per format, keyed the way `formats.format_key` spells a format:
# `None` is the default (Commander) and "commander" maps to the same table so a
# caller holding either spelling lands in the same place.
DECK_AXIS_TARGETS_BY_FORMAT = {
    None: DECK_AXIS_TARGETS,
    "commander": DECK_AXIS_TARGETS,
    **{key: DECK_AXIS_TARGETS_CONSTRUCTED for key in _CONSTRUCTED_FORMAT_KEYS},
}

# Commander axes a 60-card audit does NOT emit, each with the one honest reason.
# A key here must be absent from that format's table and present in
# Commander's (a test holds both); `deck-audit` prints the map under the axes.
_NOT_MEASURED_CONSTRUCTED = {
    "mana-sources": ("Burgess's formula budgets a commander's mana value against "
                     "a 99-card base"),
    "ramp": ("the 60-card corpus sets the land count by the turn the deck must "
             "hit on time and states no ramp count"),
    "sweepers": ("the 60-card corpus counts sweepers inside the interaction "
                 "total, counterspells, removal and sweepers together, and "
                 "states no separate wipe count"),
    "power": "the bracket is a Commander construct",
    "consistency": "the goldfish is Commander-only",
    "tutors": ("the corpus gives a tutor count only inside Commander's combo "
               "archetype"),
    "card-advantage": "the corpus states no card-draw count for a 60-card deck",
    "protection": ("the corpus states no protection count for a 60-card deck; "
                   "Zupke's 5-7 slots are a Commander structure"),
}
DECK_AXIS_NOT_MEASURED = {
    key: _NOT_MEASURED_CONSTRUCTED for key in _CONSTRUCTED_FORMAT_KEYS
}

# Per-archetype overrides on the axis targets above. `strategy:deckbuilding.ratios`
# ends by saying templates are "counts of *functions*, not cards" and that the
# right move is to "derive the counts from the deck's actual failure modes";
# `.archetype-selection` is where the corpus actually varies them, so these are
# its numbers and nothing else. An archetype with no entry keeps the base targets
# and the audit says so rather than guessing.
# NOTE aggro's 26-32 lands on `creatures`, not on `threat-density`: it is a
# creature count, and threat-density counts wincon:* roles. Comparing the two
# told edgar-vampires it was thirteen finishers short of an aggro deck.
DECK_ARCHETYPE_BUDGETS = {
    "aggro":   {"mana-base": (34, 36), "interaction": (5, 6), "creatures": (26, 32)},
    "control": {"mana-base": (37, 39), "interaction": (12, 15), "sweepers": (5, 7)},
    "combo":   {"tutors": (4, 8), "protection": (4, 6)},
    "voltron": {"protection": (6, 8)},
}
DECK_ARCHETYPE_BUDGET_CITATION = {
    "rule": "strategy:deckbuilding.archetype-selection",
    "quote": ("aggro 26-32 creatures / 5-6 removal / 34-36 lands, control 12-15 "
              "removal / 5-7 wipes / 37-39 lands, combo 4-8 tutors and 4-6 "
              "protection, Voltron 12-16 equipment and auras"),
}

# The engine block reads each goldfish target's `any_of` groups as the engine's
# components and prices their size through the hypergeometric. The computed odds
# REPRODUCE this quote (5 -> 0.312, 7 -> 0.412, 10 -> 0.537 in an opening seven),
# which is why the corpus line is carried as corroboration rather than as the
# source of the numbers — a test asserts they still agree.
ENGINE_REDUNDANCY_CITATION = {
    "rule": "strategy:deckbuilding.redundancy-vs-tutors",
    "quote": ("5 copies is 31% of openers, 7 is 41% (WitchPHD's 7-of, the "
              "singleton 4-of, 41.1%), 10 is 54%"),
}

# An `any_of` group this small is a single point of failure worth naming. Not a
# probability threshold on purpose: the odds are reported per group and the
# reader can see them, but "one card" and "two cards" are the cases where a
# closer is worth looking for at all.
ENGINE_THIN_GROUP = 3
# Closers are ranked lists, not exhaustive ones — the whole pool is one
# the pool brief away.
ENGINE_MAX_CLOSERS = 8

# How stale a `deck_recon.json` may be before the diagnose loop re-runs it.
# Enforced by the SKILL, not by deck_audit: the audit is deterministic and
# never reads the clock, so it reports `as_of` verbatim and the caller judges.
RECON_MAX_AGE_DAYS = 120
# How old a DeckCheck Threat Index reading may be before the READ path says so
# (`deck-info`'s next line, the deck page). Thirty, because the free tier is one
# hand-run scan a day and a sleeved list moves on a merge. Applied by the read
# path only, never by a gate — the same rule as `RECON_MAX_AGE_DAYS`.
DECKCHECK_MAX_AGE_DAYS = 30

# The diagnose loop's bound — doctor ⇄ skeptic, mirroring RESOLVE_MAX_ITERATIONS
# and DECK_BUILD_MAX_ITERATIONS. A diagnosis that cannot satisfy the skeptic in
# three passes is a finding about the deck's artifacts, not a reason to keep paying.
ENGINE_MAX_ITERATIONS = 3
DIAGNOSE_MAX_ITERATIONS = 3

# Scoring weights. Sum to 1.0. Three deliberate departures from the prototype:
# EDHREC rank is log-scaled and bracket-damped (a uniform global popularity
# rank pushes every deck toward the same staples, which is wrong for a synergy
# deck and wrong for a low bracket); curve is scored, so a 13-drop no longer
# competes with a two-drop for a ramp slot; and castability measures pip
# intensity rather than colour legality, which the pool filter already
# guarantees.
DECK_BUILD_WEIGHTS = {
    "similarity": 0.30,
    "synergy": 0.22,
    "combo": 0.12,
    "curve": 0.16,
    "edhrec": 0.10,
    "castability": 0.10,
}

# Curve scoring. Commander is not a format where a 13-mana card is a ramp
# payoff, and the prototype's hardcoded 7-bucket target had no derivation.
# How many combo completions the builder may swap in. The scorer sees cards, not
# pairs, so a commander whose plan IS a two-card line got 23 partners and zero
# completions; this is bounded because a deck that is only combo pieces is a
# different failure from a deck that has none.
DECK_BUILD_COMBO_COMPLETIONS = 4

DECK_CURVE_SWEET_SPOT = 3
DECK_CURVE_TOLERANCE = 5.0

# EDHREC's contribution is scaled by bracket: at Exhibition the format's
# most-played cards are the least appropriate answer.
DECK_BUILD_EDHREC_BY_BRACKET = {1: 0.2, 2: 0.5, 3: 1.0, 4: 1.0, 5: 1.0}

# ── Pilot: Goldfish Simulation ───────────────────────────────────────────
GOLDFISH_SEED = 42
GOLDFISH_ITERATIONS = 10000
GOLDFISH_MAX_TURN = 10
GOLDFISH_MULLIGAN_MIN_LANDS = 2
GOLDFISH_MULLIGAN_MAX_LANDS = 5
GOLDFISH_MAX_MULLIGANS = 2
# Combat model (opt-in per deck via `model_combat` in goldfish_targets.json).
# ONE opponent, because a goldfish kill clock answers "how fast could this board
# finish a seat", not "how fast does it win a four-player game" — summing three
# opponents' life would invent a number the model cannot support.
GOLDFISH_OPPONENT_LIFE = 40
#: THE SEATS AT THE TABLE, for OUR side of the opponents' events (2026-10-04). The
#: kill clock above stays one seat — "each opponent loses 1" is already per seat —
#: but a payoff that rewards US whenever AN opponent draws (Faerie Mastermind,
#: Consecrated Sphinx, a Blood made per opponent) fires for every opponent at a
#: Commander table, and counting one seat undercounted it threefold.
GOLDFISH_OPPONENTS = 3
#: SMOTHERING TITHE'S TAX, AN AUTHORED ASSUMPTION — labelled as one, never a
#: measurement. "That player may pay {2}": how often an opponent pays depends on the
#: table, and nothing here can measure it. Half is the stated middle; `try` and
#: MODEL_ASSUMPTIONS print it, so any figure resting on it says so.
TITHE_PAY_RATE = 0.5
#: FORCED FRUITION'S TABLE, AN AUTHORED ASSUMPTION (the pilot's choice, 2026-11-23): how many
#: spells each opponent casts on their own turn once Forced Fruition is out ("whenever an
#: opponent casts a spell, that player draws seven cards"). Nothing here plays an opponent's
#: turn, so the number is stated, not measured; it sizes Heliod's discount on their turns
#: (`model_commander_flash_discount`), and the window report names it.
FRUITION_OPPONENT_SPELLS_PER_TURN = 1
#: AUTHORED (2026-11-04). What share of an opponent's casts are noncreature spells, for "whenever
#: an opponent casts a noncreature spell" (Mystic Remora). Nothing in the pod logs splits a cast by
#: type yet, so it is the stated middle. `OPPONENT_CASTS_PER_TURN` below is the measured half.
OPPONENT_NONCREATURE_SHARE = 0.5
#: AUTHORED (2026-11-04). The age at which a pilot stops paying cumulative upkeep: Remora at age
#: four costs four a turn, and the deck has better uses for it. A guess at the sensible point.
CUMULATIVE_UPKEEP_MAX_AGE = 3
#: AUTHORED (2026-11-04). The mana a deck must still have after sacrificing a rock or a land for a
#: card (Mind Stone, Fiery Islet). Below this the mana is worth more than the card.
ROCK_SAC_MIN_MANA = 7
#: AUTHORED (2026-12-08, gishath study 021). The mana a deck must still make after sacrificing a
#: Hidden Cave for its discover 4 ("{4}{C}, {T}, Sacrifice this land: Discover 4"). Lower than
#: ROCK_SAC_MIN_MANA because the Cave buys a free SPELL of mana value 4 or less, not one card: a
#: pilot cracks it with six lands and the mana spare. Under ROCK_SAC_MIN_MANA it fired 3 times in
#: 800 games on chimil-v1 -- a Cave that is never cracked is a channel placed where it cannot fire.
CAVE_SAC_MIN_MANA = 5
#: A DRAW THE SIZE OF THE HAND (Live Long and Prosper, 2026-11-27) is cast only with at least this
#: many other cards held. AUTHORED: a pilot holds a seven-mana "draw your hand" for a full grip.
DRAW_HAND_MIN = 4
# AUTHORED (2026-11-04). The cards a pilot leaves in the library when a may-pay draw chain
# could run it out (Well of Lost Dreams with Shabraz): he chooses when to stop, and decking
# himself on purpose is not a line. A guess at the sensible margin, not a measure.
LIFE_CHAIN_LIBRARY_FLOOR = 10
#: A DRAW PAID WITH LIFE (2026-12-14, Griselbrand's "Pay 7 life: Draw seven cards", Erebos,
#: Greed). AUTHORED, a pilot's stated policy, not a measurement: our life starts at
#: GOLDFISH_OPPONENT_LIFE and nothing in the goldfish attacks us, so life paid is the only
#: life lost and every figure it buys is a CEILING. He stops paying at LIFE_PAID_FLOOR, and a
#: refill of three or more cards is spent only once the hand is down to LIFE_REFILL_HAND_MAX
#: ("by the time you can cast him, I am probably running out of steam").
LIFE_PAID_FLOOR = 15
LIFE_REFILL_HAND_MAX = 2
#: HOW MANY SPELLS AN OPPONENT CASTS ON THEIR TURN — MEASURED, not authored
#: (2026-10-11). `sim/pod_behaviour.POD["casts_per_turn"]`, read from 137,717
#: logged opponent turns at the standard tables; a test holds the two equal so
#: this moves with its evidence. It drives "whenever an opponent casts a spell"
#: (Rhystic Study), whose tax is then decided at TITHE_PAY_RATE above.
OPPONENT_CASTS_PER_TURN = 1.264
#: TWO MORE AUTHORED RATES, for the rituals that read the OPPONENTS' state, which
#: this model does not have (2026-10-05, the pilot's call). Labelled like the
#: Tithe rate: stated here, in MODEL_ASSUMPTIONS, and by `try`.
#:   Mana Geyser — "{R} for each tapped land your opponents control": an opponent's
#:   lands tapped on their own turn stay tapped through ours; this is the share.
GEYSER_TAPPED_SHARE = 0.5
#:   Jeska's Will / Rousing Refrain — cards in the target opponent's hand on our
#:   turn: OPPONENT_HAND normally, a full seven on a turn a wheel refilled them.
OPPONENT_HAND = 4
#: Ten poison counters lose the game (CR 704.5c); the goldfish's second clock.
GOLDFISH_POISON_TO_LOSE = 10

# ── Pilot: Strategy Knowledge Base ───────────────────────────────────────
STRATEGY_DIR = DATA_DIR / "strategy"
STRATEGY_DOC_PATH = STRATEGY_DIR / "strategy.md"
STRATEGY_CHANGELOG_PATH = STRATEGY_DIR / "CHANGELOG.md"
STRATEGY_INDEX_PATH = STRATEGY_DIR / "strategy_index.json"
STRATEGY_EMBEDDINGS_PATH = STRATEGY_DIR / "strategy_embeddings.npy"
STRATEGY_DB_META_PATH = STRATEGY_DIR / ".strategy-db-meta.json"
STRATEGY_QUERY_TOP_K = 6

# ── The prose corpora Sven reads: this repo's own docs, and its own source ────
#
# Both are BUILT FROM THE WORKING TREE and both are gitignored, for the same
# reason `data/rules/` is: they are regenerable from files already in the repo,
# and a stale committed copy would answer questions about code that has changed.
#
# `docs/` is the interesting one. About 7,500 lines, of which `gotchas-bench.md`
# alone is 121 KB of measurements this project has already paid for — and until
# now the only way to find any of it was to remember it existed. That is the
# corpus that answers "why did we do it this way", which is the question a
# newcomer to a file asks and the one nothing indexed.
DOCS_DIR = DATA_DIR / "docs_index"
DOCS_INDEX_PATH = DOCS_DIR / "docs_index.json"
DOCS_EMBEDDINGS_PATH = DOCS_DIR / "docs_embeddings.npy"
DOCS_QUERY_TOP_K = 6

CODE_DIR = DATA_DIR / "code_index"
CODE_INDEX_PATH = CODE_DIR / "code_index.json"
CODE_EMBEDDINGS_PATH = CODE_DIR / "code_embeddings.npy"
CODE_QUERY_TOP_K = 6

#: Chunking. A section under this many characters is folded into its neighbour —
#: a lone heading embeds to noise and crowds out the passage that answers the
#: question. Over the cap, a section is split on paragraph boundaries so a chunk
#: is never cut mid-sentence.
CORPUS_MIN_CHARS = 120
CORPUS_MAX_CHARS = 2000
STRATEGY_RESEARCH_MAX_ITERATIONS = 3
STRATEGY_SECTION_WARN_CHARS = 1200

# ── Pilot: Agent Invocation Cache ────────────────────────────────────────
# Subagent spawns are the only real cost in this subsystem (the renderer is
# free and deterministic). A routine is one agent invocation whose output is a
# tracked artifact; if none of its declared inputs changed, the skill reuses
# the artifact instead of paying for the spawn. See docs/agent-cost.md.
AGENT_CACHE_VERSION = 1        # bump to invalidate every routine everywhere
# ...and be sure you mean it: a bump produces no *input* changes, so it can never
# be STALE_OK and `rebless` cannot rescue it. Every routine on every deck becomes
# a real spawn. There is no partial setting. Use CARD_REFS_VERSION below instead
# whenever the question is "which cards does this artifact reference", which is
# the only thing most changes to this machinery actually alter.
AGENT_CACHE_FILENAME = ".agent-cache.json"

# Bumped when the card-reference EXTRACTION changes (what counts as a mention),
# not when a deck changes. Refs ride outside the fingerprint — they refine
# invalidation without defining a HIT — so bumping this invalidates NOTHING. It
# only tells `rebless` that existing records carry refs computed under older
# rules and should be re-seeded, which is a pure re-fingerprint with no spawn.
# Without it, a fix to the extractor is inert on every already-recorded routine:
# rebless skips any HIT that merely *has* refs, however stale their derivation.
CARD_REFS_VERSION = 2
AGENT_PROMPTS_DIR = _REPO_ROOT / ".claude" / "agents"
# The contract every charter opens by reading. Hashed with EVERY agent prompt
# (agent_cache.agent_prompt_sha256), so an edit here invalidates every routine —
# which is the point: it replaced ~1,000 lines pasted into twelve charters, and
# an edit to the pasted copy invalidated exactly as much. It sits BESIDE
# `agents/`, not inside, because Claude Code loads `.claude/agents/*.md` as agent
# definitions.
AGENT_COMMON_PROMPT = _REPO_ROOT / ".claude" / "agents-common.md"

# ── Simulation (docs/simulation.md) ──────────────────────────────────────
# Forge is the rules engine; it lives OUTSIDE the repo (~470 MB, its own licence).
# The harness finds the jar under FORGE_HOME and writes .dck files where Forge's
# sim mode actually looks — the documented `-D` override did not take effect in
# the spike, so the userdata Commander folder is the contract. Both are env-
# overridable for another machine or a CI box with Forge installed elsewhere.
FORGE_HOME = Path(os.environ.get("MANAMAP_FORGE_HOME", Path.home() / ".mana-map" / "forge"))
FORGE_DECKS_DIR = Path(os.environ.get(
    "MANAMAP_FORGE_DECKS_DIR",
    Path.home() / "Library" / "Application Support" / "Forge" / "decks" / "commander"))
FORGE_JVM_ARGS = ["-Xmx4096m", "-Dio.netty.tryReflectionSetAccessible=true",
                  "-Dfile.encoding=UTF-8"]
SIM_DIR = "sim"                       # data/decks/<slug>/sim/<run-id>.json (tracked) + logs/ (ignored)
SIM_DEFAULT_GAMES = 20
#: THE DEFAULT TABLE. `simulate --pod` takes a name; the handbook and the
#: deck page need to know which table a figure is read against when the pilot
#: did not say — `standard-v3` since 2026-09-10 (CLAUDE.md's `simulate` entry
#: has the calibration). Named here rather than restated in prose.
SIM_DEFAULT_POD = "standard-v3"
# Forge's `-c`: WALL-CLOCK SECONDS PER GAME, and a game past it is a draw with no
# winner. Forge has no turn limit, so this is the only thing that ends a stalled
# game — and because it is wall time rather than turns, how many games it
# truncates depends on how loaded the machine is, not only on the decks.
#
# RAISED 300 -> 600 on 2026-09-02, on the distribution rather than a guess. Across
# 1023 games: median 111 s, p75 173 s, p90 227 s, p95 257 s — and then 12.6% piled
# up AT the 300 s wall, against 6.4% in the 60 s bucket before it. A wall that
# truncates twice the mass of the bucket preceding it is cutting through a second
# population, not the tail of the first, so 300 s was reporting some genuinely
# long games as draws. 600 s clears the whole of the first population with room
# over; what remains at the wall is the games that were never going to end.
SIM_GAME_CLOCK_SECONDS = 600

# The clock EVERY RECORD ON DISK BEFORE 2026-09-02 was run at. Frozen forever,
# and it is not the default any more — it exists so `run_id` can tag a run whose
# clock differs from the historical one. Without it, raising the default would
# have made a 600 s run produce byte-identical ids to the 300 s records already
# filed, which is the silent overwrite `profile_tag` was written to stop.
SIM_CLOCK_ID_BASELINE = 300
SIM_DECK_PREFIX = "mm-"               # our .dck files in Forge's folder carry this so they never
                                      # clobber a deck the pilot built in Forge itself
# The audit's CODE, for the same reason deck-diagnosis declares bracket_report and
# mana_analysis: a diagnosis must carry deck-audit's figures, so a change to the
# regexes that compute them can flip a recorded diagnosis from true to false. Fixing
# the land-class false positives moved edgar's interaction-breadth 5 -> 4 while the
# cache still read HIT, which is the "green board over a stale document" this
# registry exists to prevent — the data inputs were declared and the measurer was not.
DECK_AUDIT_PATH = _REPO_ROOT / "src" / "manamap" / "pilot" / "deck_audit.py"
# The captain's-log vocabulary — `SECTION_KEYS`, `READ_KEYS`, `LOG_KINDS` and the
# night grouping. Declared as a routine input because editing any of them changes
# what the agent may write, and a green board over a stale vocabulary is what
# that mechanism is for. It named `STATIONS` and `stardate()` until the ship's
# register was retired; the mechanism is why that rewrite invalidated all five
# rendered decks automatically instead of needing a list of them.
CAPTAINS_LOG_PATH = _REPO_ROOT / "src" / "manamap" / "pilot" / "captains_log.py"
# The handbook's section registry and closed vocabularies. Declared for the same
# reason: editing EMERGENCY_CONDITIONS or NORMAL_PHASES changes what the
# procedures agent may write.
POH_SPEC_PATH = _REPO_ROOT / "src" / "manamap" / "pilot" / "poh_spec.py"

# Input tokens resolved by agent_cache.resolve_inputs():
#   deck:<name>[?]     file under data/decks/<slug>/ ('?' = optional; absence
#                      is still hashed, so an input appearing invalidates)
#   stacks:passing     every stacks/*.json with checker.verdict == "pass"
#   decisions:all      every decisions/*.json
#   sim:runs           every sim/*.json run record (the doctor's table evidence)
#   global:<CONST>     repo-level artifact named by a config constant
#   repo:<CONST>       tracked source file named by a config constant
#   prompt:self        the {prompt} slice of a prescription — the authored
#                      question, never the doctor's answer
#   scenario:self      the {title, scenario} slice of the routine's own
#                      artifact — so the resolution/checker blocks the loop
#                      writes back never self-invalidate
#   strategy:doc       strategy.md bytes via common.strategy_doc_sha256();
#                      never the derived index, so build-strategy-db is free
#   rules:version      effective_date from data/rules/.rules-meta.json
#: THE PROVENANCE STAMP IS NOT AN INPUT TO WHETHER THE PROSE IS STILL TRUE, and
#: this is the most expensive line in the file. `goldfish.model_version()` is a
#: sha over the WHOLE of goldfish.py, so a comment edit there moves
#: `meta.model_version` in every deck's goldfish_metrics.json, which moves the
#: file's digest, which hard-MISSes every routine below that declares it:
#: strategic-frame, pilot-notes, tutor-guide, deck-diagnosis, every decision and
#: every prescription. At 200k-300k tokens for a diagnosis alone that is roughly
#: 500k per deck, 6-9M across the fleet, FOR A COMMENT.
#:
#: MEASURED over four real goldfish commits: 45 deck-artifacts were stamped
#: stale and only 31 had a `metrics` block that actually moved — 31% of the
#: spend bought nothing. `deb711e` changed ONE docstring line and invalidated
#: everybody. 25 commits touched goldfish.py in 60 days.
#:
#: Excluding the stamp is exactly safe, and the reason is arithmetic rather than
#: judgement: if the model change moved a figure, the `metrics` block moved with
#: it and the digest MISSes anyway. If it moved no figure, there is nothing for
#: an agent to say differently. `meta.model_assumptions` goes with it for the
#: same reason — it is prose describing the model, and it changes either when a
#: flag changes (which moves metrics) or when somebody rewords it (which should
#: not cost 6M tokens).
#:
#: The stamp STAYS IN THE ARTIFACT. `model_staleness.note` still reports it, and
#: the three prose validators still print it. It just stops being a cache input.
AGENT_ROUTINES = {
    "strategic-frame": {
        "agent": "strategy-researcher",
        "artifact": "strategic_frame.json",
        "inputs": ["cards:semantic", "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions",
                   "stacks:passing", "strategy:doc"],
    },
    # One writer since 2026-08-19 (docs/history/agent-audit-2026-08-19.md): pilot-notes
    # replaced manual-writer (six keys) + pilot-coach (two) and owns FIVE. The
    # three it does not own — card_roles, mana_base, upgrades — were retired with
    # the magazine and survive on the published decks as frozen legacy copy that
    # no routine owns and merge-prose never touches. The graphs are gone from the
    # inputs because only card_roles/upgrades read them; deck:engine.json? is new
    # because the notes argue in the engine's stage labels.
    "pilot-notes": {
        "agent": "pilot-notes",
        "artifact": "manual_prose.json",
        "artifact_keys": ["how_it_wins", "mulligan", "combo_lines",
                          "threat_assessment", "matchups"],
        "inputs": ["cards:semantic", "stacks:passing", "deck:strategic_frame.json?",
                   "deck:engine.json?",
                   "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions", "strategy:doc"],
    },
    # (`the-ten`, the Short List's routine, was retired 2026-08-19 — its rule lives
    # in prescriptions. Its artifact, considering.json, is frozen on the published
    # decks and is deliberately NOT an input to pilot-notes: the legacy renderer reads
    # it directly, so the coupling stays one-way.)
    "deck-engine": {
        "agent": "deck-engineer+engine-critic",
        "artifact": "engine.json",
        # THE READING OVER A COMPUTED RECORD (2026-11-22). The routine owns ONLY the
        # `reading` block of engine.json: `artifact_keys` makes the cache digest that
        # block alone, so `engine-graph --write` recomputing the record never reads as
        # a hand edit, and `deck:engine.json!reading` makes the computed record the
        # engineer's input — a list change or a parser change MISSes the routine
        # through it. `stacks:passing` stays: a newly passing stack stamps a line.
        "artifact_keys": ["reading"],
        "inputs": ["cards:semantic", "stacks:passing", "deck:engine.json!reading",
                   "deck:goldfish_targets.json", "deck:strategic_frame.json?"],
    },
    "deck-map-names": {
        "agent": "deck-cartographer",
        "artifact": "deck_map.json",
        # Names only. Membership is a MEASUREMENT this routine may not touch, so the
        # merge writes `label`/`gloss` and nothing else (see pilot/merge_deck_map.py).
        #
        # `deck:deck_map.json` is the input rather than `cards:semantic`: a decklist
        # edit changes the clusters, but so does a retrain, and the map is the thing
        # that actually moved. Hashing the map catches both and nothing else — a
        # re-render or a prose pass leaves these names alone, which is the point of
        # naming places rather than describing contents.
        "inputs": ["deck:deck_map.json", "deck:strategic_frame.json?"],
    },
    # The tutor guide — one wish per tutor; written by pilot-notes.
    # N/A for decks with zero library-search tutors in the 99 (the renderer
    # prints standing copy instead; see agent_cache applicability).
    "tutor-guide": {
        "agent": "pilot-notes",
        "artifact": "tutor_guide.json",
        "inputs": ["cards:semantic", "stacks:passing", "deck:strategic_frame.json?",
                   "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions", "strategy:doc"],
    },
    # The captain's log. `deck:log.jsonl` is the load-bearing input — a new game
    # logged MUST re-open the debrief, and a scoped spawn annotates only the new
    # ids while merge-debrief carries the rest. cards:semantic because the
    # validator holds every named card to the 99; stacks:passing because a line
    # the pilot saw at the table is `verified` only if a checker already said so;
    # engine.json? because the annotation may file a game under the stage it
    # exposed. N/A for a deck with nothing logged (agent_cache applicability).
    "debrief": {
        "agent": "debrief",
        "artifact": "log_annotations.json",
        "inputs": ["deck:log.jsonl", "cards:semantic", "stacks:passing",
                   "deck:engine.json?"],
    },
    # THE SIM DEBRIEF — the simulated counterpart. Its input is the computed
    # skeleton itself: the findings the agent may cite are the whole brief,
    # and the run records behind them change the skeleton, not the agent.
    "sim-debrief": {
        "agent": "sim-debrief",
        "artifact": "sim_findings.json",
        "inputs": ["deck:sim_findings.json", "deck:engine.json?",
                   "deck:poh_procedures.json?"],
    },
    # THE CAPTAIN'S LOG — the language layer over the same notes the debrief
    # reads. The two are not alternatives: the debrief is the machine-readable
    # reading that `open_questions` routes from and the doctor consults; this is
    # a RENDERING for a human to read.
    #
    # `cards:semantic` IS DELIBERATELY ABSENT, and this is the one routine in
    # the registry where that is true for a reason about the WORLD rather than
    # about cost. Every other artifact describes the deck as it stands and rots
    # the moment a card is swapped. A log records a night that happened, and a
    # swap on Tuesday does not make Saturday's log wrong. Declaring the corpus
    # would MISS every deck's entire log history on every decklist edit, at
    # agent cost, to rewrite prose that was already correct.
    #
    # Same reasoning gives it no `deck_status.STAGES` row and no freshness
    # stamp. `repo:CAPTAINS_LOG_PATH` is declared for the OPPOSITE reason: a
    # change to the station vocabulary or the stardate is a fleet-wide re-spawn,
    # not a re-bless, because it changes what the agent is allowed to write.
    # THE AUTHORED HALF OF THE HANDBOOK. Unlike the captain's log, this one DOES
    # go stale on a decklist edit — a procedure naming a card the deck no longer
    # runs is a procedure that fails at the table — so `cards:semantic` is
    # declared and a swap MISSes it.
    "poh-procedures": {
        "agent": "poh-procedures",
        "artifact": "poh_procedures.json",
        "inputs": ["cards:semantic", "deck:engine.json?", "deck:audit.json?",
                   "deck:diagnosis.json?", "deck:log.jsonl?",
                   "deck:log_causes.json?", "repo:POH_SPEC_PATH"],
    },
    "captains-log": {
        "agent": "captains-log",
        "artifact": "captains_log.json",
        "inputs": ["deck:log.jsonl", "deck:log_causes.json?",
                   "deck:log_annotations.json?", "repo:CAPTAINS_LOG_PATH"],
    },
    # The diagnosis loop. `deck-recon` is the one routine in this registry whose
    # staleness is TIME rather than inputs: a decklist edit does not change what
    # strong lists for this commander run, so hashing cards.json here would MISS a
    # web pass on every swap and cost a research round for nothing. Its declared
    # input is the brief (commander + target bracket — the only things that change
    # what recon should look for); age is judged by the SKILL against
    # RECON_MAX_AGE_DAYS, because deck_audit is deterministic and never reads the
    # clock. Deliberately NOT an input to deck-diagnosis's siblings: a recon
    # refresh should cost one diagnosis, not a manual regeneration.
    # ^ deck-diagnosis: `sim:runs` (2026-08-19) — a simulation run record is evidence
    # about the deck at a table, read with its interval and its AI caveat.
    "deck-recon": {
        "agent": "deck-doctor",
        "artifact": "deck_recon.json",
        "inputs": ["deck:brief.json?"],
    },
    # THE RATING (2026-10-18): the judgment slice of rating.json. rating.json itself
    # is declared with its agent-owned keys EXCLUDED so a merged judgment does not
    # invalidate its own routine; the fleet artifact and the scorecard module are
    # declared so a rebuilt fleet or an edited weight MISSes every deck's rating.
    "deck-rating": {
        "agent": "deck-rater+rating-skeptic",
        "artifact": "rating.json",
        "artifact_keys": ["judgment", "open_questions", "verifier"],
        "inputs": ["deck:rating.json!judgment,open_questions,verifier,iterations",
                   "global:FLEET_ANALYTICS_PATH", "repo:RATING_PATH", "repo:RATING_MC_PATH",
                   "deck:bracket_report.json", "deck:benchmark.json",
                   "deck:log.jsonl?", "deck:log_causes.json?", "deck:log_annotations.json?",
                   "deck:captains_log.json?", "deck:CONTEXT.md?", "deck:engine.json?",
                   "deck:diagnosis.json?", "deck:diagnostic.json?", "deck:deckcheck.json?",
                   "deck:decisions.jsonl?", "stacks:passing", "strategy:doc"],
    },
    "deck-diagnosis": {
        "agent": "deck-doctor+deck-skeptic",
        "artifact": "diagnosis.json",
        # bracket_report and mana_analysis are declared because the audit reads
        # them for the power and mana axes — re-running either must MISS this
        # routine rather than flip a recorded diagnosis from true to false in
        # silence. Same reasoning validate-build's bracket_report input carries.
        "inputs": ["cards:semantic", "stacks:passing",
                   "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions",
                   "deck:goldfish_targets.json?", "deck:bracket_report.json?",
                   "deck:mana_analysis.json?", "deck:strategic_frame.json?",
                   "deck:deck_recon.json?", "deck:pilot_feedback.md?",
                   # The captain's log, debriefed: what happened at the table is
                   # evidence the doctor reads (2026-08-19). Optional, because a
                   # deck nobody has played yet still gets a diagnosis.
                   "deck:log_annotations.json?", "sim:runs",
                   "repo:DECK_AUDIT_PATH",
                   "global:CARD_ROLES_PATH", "global:COMBO_DETAILS_PATH",
                   "global:OBSOLESCENCE_INDEX_PATH", "strategy:doc"],
    },
    # Deck construction. Note none of these take `cards:semantic` — it digests a
    # cards.json that by definition does not exist before a build, and would
    # raise MissingInput -> exit 2 -> "stop, don't spawn". The authored brief is
    # the root input instead.
    "candidate-pool": {
        "agent": "deck-analyst",
        "artifact": "candidate_pool.json",
        # COMBO_GRAPH_PATH as the invalidation proxy for combo_details — same
        # reasoning as the retired writer-prose: process_combos writes both in one
        # step, and the 4.5 MB graph hashes for a tenth of the 25.7 MB details.
        "inputs": ["deck:brief.json", "global:CARD_ROLES_PATH",
                   "global:COMBO_GRAPH_PATH", "global:SYNERGY_GRAPH_PATH",
                   "global:OBSOLESCENCE_INDEX_PATH"],
    },
    "deck-build": {
        "agent": "deck-architect+deck-critic",
        "artifact": "build_plan.json",
        "artifact_keys": ["archetype", "gameplan", "role_budget",
                          "role_budget_citations", "swaps", "engines", "keep",
                          "gaps", "critic"],
        # bracket_report.json is declared because validate-build cross-checks
        # the plan's floor against it — re-running bracket-check must MISS this
        # routine, not flip a recorded plan from valid to invalid in silence.
        "inputs": ["deck:brief.json", "deck:candidate_pool.json",
                   "deck:bracket_report.json?",
                   "global:CARD_ROLES_PATH", "global:COMBO_GRAPH_PATH",
                   "global:SYNERGY_GRAPH_PATH", "strategy:doc"],
    },
}

# Dynamic routines (stack:NNN / decision:NNN) — resolved per artifact.
AGENT_ROUTINE_STACK_AGENT = "stack-resolver+rules-checker"
AGENT_ROUTINE_STACK_INPUTS = ["scenario:self", "cards:semantic", "rules:version",
                              # The named cards' official rulings, digested per
                              # scenario — NOT the dump's daily stamp, which would
                              # MISS the fleet on a refresh that changed nothing.
                              "rulings:scenario"]
AGENT_ROUTINE_DECISION_AGENT = "pilot-notes"
AGENT_ROUTINE_DECISION_INPUTS = ["scenario:self", "cards:semantic",
                                 "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions",
                                 "deck:strategic_frame.json?", "strategy:doc"]
# prescription:<id> — one question to the doctor, answered by the doctor ⇄ skeptic
# loop (pilot/prescribe.py). `prompt:self` digests only the authored question, the
# way `scenario:self` digests only a stack's scenario, so merging the answer never
# self-invalidates. The rest mirrors deck-diagnosis: a prescription is a diagnosis
# scoped to a question, and it reaches a decklist the same way.
AGENT_ROUTINE_PRESCRIPTION_AGENT = "deck-doctor+deck-skeptic"
AGENT_ROUTINE_PRESCRIPTION_INPUTS = [
    "prompt:self", "cards:semantic", "stacks:passing",
    "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions",
    "deck:goldfish_targets.json?", "deck:bracket_report.json?",
    "deck:mana_analysis.json?", "deck:strategic_frame.json?",
    "deck:deck_recon.json?", "deck:diagnosis.json?", "deck:log_annotations.json?",
    "sim:runs", "repo:DECK_AUDIT_PATH",
    "global:CARD_ROLES_PATH", "global:COMBO_DETAILS_PATH",
    "global:OBSOLESCENCE_INDEX_PATH", "strategy:doc"]

# What each manual_prose key ACTUALLY depends on — the per-key refinement of
# the owning routine's input list. A routine-level MISS consults this to name
# which keys are stale, so a scoped re-spawn regenerates only those; the
# routine-level fingerprint is untouched (these ride outside it). A key not
# listed here falls back to whole-routine staleness.
PROSE_KEY_INPUTS = {
    # pilot-notes (the five it owns; the retired legacy keys are listed nowhere)
    "combo_lines": ["stacks:passing"],
    "how_it_wins": ["cards:semantic", "deck:strategic_frame.json?", "deck:engine.json?",
                    "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions", "stacks:passing"],
    "mulligan": ["cards:semantic", "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions"],
    "threat_assessment": ["cards:semantic", "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions",
                          "stacks:passing", "deck:strategic_frame.json?", "deck:engine.json?",
                          "strategy:doc"],
    "matchups": ["cards:semantic", "deck:goldfish_metrics.json!meta.decklist_sha256,meta.model_version,meta.model_assumptions",
                 "stacks:passing", "deck:strategic_frame.json?", "deck:engine.json?",
                 "strategy:doc"],
}

# ── THE PILOT'S SURVEY (2026-10-18) ───────────────────────────────────────
# Five 1-5 scores the pilot MAY give a logged game (`deck-notes add --feel
# power=4`), stored on the log entry itself. AUTHORED: a feel is the pilot's own
# number, never derived, never a band member in the fleet artifact, and never a
# mood an agent infers from prose (the debrief charter's "No mood field" stands).
# A closed vocabulary for the same reason `deck_notes.CAUSES` is one: two spellings
# of a key would split the mean in half while looking fine.
PILOT_FEEL_KEYS = {
    "power": "how strong the deck felt at this table, 1 (outclassed) to 5 (dominant)",
    "resilience": "how it took removal, wipes and counterplay, 1 (folded) to 5 (shrugged)",
    "consistency": "did it do its thing — mana, engine, draws — 1 (stumbled) to 5 (on rails)",
    "fun": "how much you enjoyed piloting it tonight, 1 to 5",
    "interaction": "how much it answered what the table did, 1 (none) to 5 (every threat)",
}
PILOT_FEEL_RANGE = (1, 5)

# ── THE PILOT'S MARKS (2026-10-21) ────────────────────────────────────────
# Per-game COUNTS the pilot writes after a game (`deck-notes <slug> add … --mark
# first_wheel_turn=6`, or `deck-notes <slug> mark <id> --mark …` later), kept in the
# sidecar `log_marks.json` like the causes. They exist because the goldfish cannot
# see the table and the pilot does not trust it to ("fuck the goldfish"): the turn
# the commanders landed, when the first wheel fired and onto what, what the kept
# seven held, what removal hit. AUTHORED, never derived, never inferred from prose;
# each key names what it counts and its range, and a 0 means "never" where the
# definition says so. A closed vocabulary for the same reason the feel keys are one.
PILOT_MARK_KEYS = {
    "commander_turn": ("the turn the FIRST commander resolved (0 = never)", 0, 30),
    "both_turn": ("the turn BOTH commanders were on the battlefield (0 = never)", 0, 30),
    "first_wheel_turn": ("the turn the first wheel resolved (0 = never)", 0, 30),
    "wheel_with_commander": ("1 if a commander was on the battlefield when the first wheel resolved, else 0", 0, 1),
    "kept_wheels": ("wheels in the kept seven", 0, 7),
    "kept_bodies": ("creatures and ramp pieces in the kept seven", 0, 7),
    "commander_removed": ("times a commander left the battlefield to an opponent's card", 0, 20),
    "game_turns": ("the game's length in your own turns", 1, 40),
    # THE GOLDFISH AGAINST THE TABLE (2026-12-13): the gate the deck's goldfish page
    # names, and the two hits every profile declares, as they happened at a real table.
    "gate_cleared": ("1 if the deck's gate (as its goldfish page names it) was met by "
                     "its turn, else 0", 0, 1),
    "wiped_turn": ("the turn of yours a board wipe first took your creatures (0 = never)", 0, 30),
    "commander_removed_turn": ("the turn of yours a commander first left to an opponent's "
                               "card (0 = never)", 0, 30),
}

# ── THE FLEET ARTIFACT (2026-10-18) ───────────────────────────────────────
# `manamap pilot fleet-analytics --write` -> one tracked file of profiles, bands
# and comparisons across every live deck (never a score; `fleet_analytics.py`).
# A group of fewer than FLEET_MIN_GROUP decks has no band: three numbers are the
# smallest set a min / median / max can honestly describe.
FLEET_DIR = DATA_DIR / "fleet"
FLEET_ANALYTICS_PATH = FLEET_DIR / "analytics.json"
FLEET_MIN_GROUP = 3

# ── THE RATING (2026-10-18) ───────────────────────────────────────────────
# `rating.py`'s scorecard constants are hashed into its own spec sha; this path
# is declared as a cache input (`repo:RATING_PATH`) so a weight edit MISSes the
# `deck-rating` routine on every deck, as a `deck_audit.py` edit does the
# diagnosis. The loop is capped like the others.
RATING_PATH = _REPO_ROOT / "src" / "manamap" / "pilot" / "rating.py"
RATING_MC_PATH = _REPO_ROOT / "src" / "manamap" / "pilot" / "rating_mc.py"   # its priors and sampler (v2)
RATING_MAX_ITERATIONS = 3

# ── THE ENGINE AS TYPED EVENTS (2026-11-22; docs/research/engine-model.md) ──
# ONE HOME for the vocabulary the computed engine graph speaks. Each kind names
# the Forge trigger Modes that CONSUME it, the Forge effect APIs that PRODUCE it,
# the replacement events that SCALE it, the cost words that consume a stock and
# produce it, and the goldfish channel (`model_coverage.CHANNELS`) that reads it
# — so the goldfish's channels and the graph's events are one vocabulary. A
# matcher is a bare Forge name or `(name, {param: value})` where every value must
# appear in the script's parameter. Anything outside this table is reported as
# UNMAPPED with its Forge name, never guessed (`ability_graph`). `channel` is one
# goldfish channel or a list of them.
ABILITY_GRAPH_VERSION = "1"
ENGINE_EVENTS = {
    "CAST": {"triggers": ["SpellCast", "SpellCastOrCopy", "AbilityCast", "SpellAbilityCast"],
             "effects": ["Play", "CopySpellAbility"], "replacements": [], "channel": None},
    "ETB": {"triggers": [("ChangesZone", {"Destination": "Battlefield"}),
                         ("ChangesZoneAll", {"Destination": "Battlefield"})],
            "effects": [("ChangeZone", {"Destination": "Battlefield"}),
                        ("ChangeZoneAll", {"Destination": "Battlefield"}),
                        "Token", "CopyPermanent", "Clone", "Amass", "Investigate"],
            "replacements": [], "channel": "bodies"},    # `Moved` is enters-tapped, not a doubler
    "DIES": {"triggers": [("ChangesZone", {"Origin": "Battlefield", "Destination": "Graveyard"}),
                          ("ChangesZoneAll", {"Origin": "Battlefield", "Destination": "Graveyard"}),
                          "Sacrificed", "Exploited", "Destroyed"],
             "effects": ["Destroy", "DestroyAll", "Sacrifice", "SacrificeAll"],
             "costs": ["Sac"], "replacements": [], "channel": "sacrifice"},
    "LTB": {"triggers": [("ChangesZone", {"Origin": "Battlefield"})],
            "effects": [("ChangeZone", {"Origin": "Battlefield"})], "replacements": [], "channel": None},
    "TOKEN": {"triggers": ["TokenCreated", ("ChangesZone", {"Destination": "Battlefield", "ValidCard": "token"})],
              "effects": ["Token", "Amass", "Investigate"], "replacements": ["CreateToken"], "channel": "bodies"},
    "TREASURE": {"triggers": [], "effects": [("Token", {"TokenScript": "treasure"})],
                 "replacements": [], "channel": "treasure"},
    "DRAW": {"triggers": ["Drawn"], "effects": ["Draw", "Dig"], "replacements": ["Draw"], "channel": "draw"},
    "DISCARD": {"triggers": ["Discarded", "DiscardedAll"], "effects": ["Discard"],
                "costs": ["Discard"], "replacements": ["Discard"], "channel": "discard"},
    "CYCLE": {"triggers": ["Cycled"], "effects": [], "keywords": ["Cycling"], "replacements": [], "channel": "discard"},
    "MILL": {"triggers": [("ChangesZone", {"Origin": "Library", "Destination": "Graveyard"})],
             "effects": ["Mill", "Surveil"], "replacements": [], "channel": "recursion"},
    "RECURSION": {"triggers": [("ChangesZone", {"Origin": "Graveyard"})],
                  "effects": [("ChangeZone", {"Origin": "Graveyard"})], "replacements": [], "channel": "recursion"},
    "LIFE_GAIN": {"triggers": ["LifeGained"], "effects": ["GainLife"], "keywords": ["Lifelink"],
                  "replacements": ["GainLife"], "channel": "drain"},
    "LIFE_LOSS": {"triggers": ["LifeLost"], "effects": ["LoseLife"], "replacements": ["LifeReduced"],
                  "channel": "drain", "terminal": True},
    "DAMAGE": {"triggers": ["DamageDone", "DamageDoneOnce", "DamageDealtOnce", "DamageAll", "ExcessDamage"],
               "effects": ["DealDamage", "DamageAll", "Fight"], "replacements": ["DamageDone"],
               "channel": "combat", "terminal": True},
    "COMBAT_DAMAGE": {"triggers": [("DamageDone", {"CombatDamage": "True"})], "effects": [],
                      "replacements": [], "channel": "combat", "terminal": True},
    "ATTACK": {"triggers": ["Attacks", "AttackersDeclared", "AttackerBlocked", "AttackerUnblocked",
                            "AttackerBlockedOnce", "AttackerUnblockedOnce"],
               "effects": ["AddPhase"], "keywords": ["Haste"], "replacements": [],
               "channel": ["combat", "attack_enabler"]},
    "BLOCK": {"triggers": ["Blocks", "BlockersDeclared"], "effects": [], "replacements": [], "channel": None},
    "POISON": {"triggers": [], "effects": ["Poison"], "keywords": ["Infect", "Toxic"],
               "replacements": [], "channel": "combat", "terminal": True},
    "COUNTER_ADD": {"triggers": ["CounterAdded", "CounterAddedOnce"],
                    "effects": ["PutCounter", "PutCounterAll", "Proliferate", "MultiplyCounter"],
                    "replacements": ["AddCounter"], "channel": None},
    "COUNTER_REMOVE": {"triggers": ["CounterRemoved", "CounterRemovedOnce"], "effects": ["RemoveCounter"],
                       "replacements": [], "channel": None},
    "LAND_DROP": {"triggers": ["LandPlayed"], "effects": [("ChangeZone", {"ChangeType": "Land", "Destination": "Battlefield"})],
                  "replacements": [], "channel": "mana"},
    "MANA": {"triggers": ["TapsForMana", "ManaExpend"], "effects": ["Mana", "ManaReflected"],
             "replacements": ["ProduceMana"], "channel": "mana"},
    "COST_REDUCTION": {"triggers": [], "effects": [], "statics": ["ReduceCost", "AlternativeCost"],
                       "replacements": [], "channel": "mana"},
    "TAP": {"triggers": ["Taps"], "effects": ["Tap", "TapAll"], "costs": ["T"], "replacements": [], "channel": None},
    "UNTAP": {"triggers": ["Untaps"], "effects": ["Untap", "UntapAll"], "replacements": ["Untap"], "channel": None},
    "TUTOR": {"triggers": ["SearchedLibrary"],
              "effects": [("ChangeZone", {"Origin": "Library"}), "Dig", "DigUntil", "Seek"],
              "replacements": [], "channel": "tutor"},
    "DISCOVER": {"triggers": [], "effects": ["Discover"], "keywords": ["Discover"], "replacements": [],
                 "channel": "discover"},
    "CASCADE": {"triggers": [], "effects": [], "keywords": ["Cascade"], "replacements": [], "channel": "cascade"},
    "SELECTION": {"triggers": ["Scry"], "effects": ["Scry"], "replacements": [], "channel": "tutor"},
    "REMOVAL": {"triggers": [], "effects": [("ChangeZone", {"Destination": "Exile"}), "Destroy", "DestroyAll",
                                            ("ChangeZone", {"Origin": "Battlefield", "Destination": "Hand"}),
                                            ("ChangeZoneAll", {"Origin": "Battlefield"})],
                "replacements": [], "channel": None},
    "DENIAL": {"triggers": [], "effects": [],
               "statics": ["CantAttackUnless", "CantAttack", "CantBlock", "CantBeCast", "CantBeActivated",
                           "CantTarget", "MustAttack"],
               "replacements": [], "channel": None},
    "COUNTERSPELL": {"triggers": ["Countered", "BecomesTarget"], "effects": ["Counter"],
                     "replacements": ["Counter"], "channel": None},
    # NO MAXIMUM HAND SIZE (2026-11-25): Library of Leng, Reliquary Tower, Thought Vessel. The
    # goldfish's draw loop casts it under `model_hand_limit`; `model_coverage`'s always-on
    # `hand_limit` channel reports it, and this row is that channel's event in the one vocabulary.
    "HAND_SIZE": {"triggers": [], "effects": [],
                  "statics": [("Continuous", {"SetMaxHandSize": "Unlimited"})],
                  "replacements": [], "channel": "hand_limit"},
    # A LAND PLAYED FROM ANOTHER ZONE (2026-12-17, Glarb): the top of the library (Courser,
    # Oracle, Glarb) or the graveyard (Crucible, Ramunap, Muldrotha's land). The goldfish's
    # `lands` channel (`model_lands`) is the graveyard half; the top is always read.
    "PLAY_LAND": {"triggers": [], "effects": [],
                  "statics": [("Continuous", {"Affected": "Land.", "MayPlay": "True"})],
                  "replacements": [], "channel": "lands"},
    "PUMP": {"triggers": [], "effects": ["Pump", "PumpAll", "Animate", "AnimateAll"],
             "statics": ["Continuous"], "replacements": [], "channel": "combat"},
    "COPY": {"triggers": ["SpellCopy"], "effects": ["CopyPermanent", "CopySpellAbility", "Clone"],
             "replacements": [], "channel": None},
    "TURN_PHASE": {"triggers": ["Phase", "NewGame"], "effects": [], "replacements": ["BeginPhase"], "channel": None},
    # The goldfish plays two alternate wins: Approach of the Second Sun (`model_approach`,
    # 2026-11-23) and Call the Spirit Dragons (`spirit_dragons`, always on, 2026-11-27).
    "ALT_WIN": {"triggers": [], "effects": ["WinsGame"], "replacements": [],
                "channel": ["approach", "flash_window", "spirit_dragons"], "terminal": True},
    "GAME_LOSS": {"triggers": ["LosesGame"], "effects": ["LosesGame"], "replacements": ["GameLoss"], "channel": None},
}
#: Events that end the game when aimed at an opponent; a node that produces one is
#: an OUTPUT, and a line ends there.
ENGINE_TERMINALS = tuple(k for k, v in ENGINE_EVENTS.items() if v.get("terminal"))
#: The stage rules in the order they are tried; the first that matches is the card's
#: stage and the rest are its `also[]` (memo rule 11). `engine_graph._stage_of` is
#: the one home of each rule's test; `poh_spec.STAGE_ORDER` keeps the page's order.
ENGINE_STAGE_RULES = ("mana", "protection", "wincon", "ignition", "conversion", "fuel", "fodder", "output")
#: A line is a simple path ignition -> terminal of at most this many hops, and the
#: record keeps at most ENGINE_MAX_LINES of them, verified first.
ENGINE_LINE_MAX_DEPTH = 5
ENGINE_MAX_LINES = 40
#: The filter properties the parser turns into predicates. A property outside this
#: list leaves the filter UNPARSED and the edge it would make unproven.
ENGINE_FILTER_PROPERTIES = (
    "Self", "Other", "YouCtrl", "OppCtrl", "YouOwn", "OppOwn", "token", "nonToken",
    "nonCreature", "nonLand", "nonBasic", "attacking", "blocking", "tapped", "untapped",
    "IsCommander", "inZoneBattlefield", "White", "Blue", "Black", "Red", "Green",
    "Colorless", "MultiColor", "MonoColor", "EquippedBy", "StrictlySelf",
)
#: Card types the filter grammar treats as a TYPE; any other head word is a subtype
#: (Vampire, Human, Shark) or a player word.
ENGINE_CARD_TYPES = ("Card", "Permanent", "Spell", "Creature", "Artifact", "Enchantment",
                     "Land", "Planeswalker", "Instant", "Sorcery", "Battle", "Kindred", "Token")
