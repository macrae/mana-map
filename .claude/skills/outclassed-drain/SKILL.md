---
name: outclassed-drain
description: Drain the outclassed-by queue by N pairs (default 10) — take the highest-priority nominated pairs (cards in decks under construction first), have the outclassed-checker judge them against the rubric in batches of five, record every verdict (fails too, never rechecked), and re-export what the card viewer shows. Spends agent tokens, so it runs on Sean's word with a stated cap per run. Use when Sean says "check some outclassed pairs", "drain the queue", or names a card to check first.
---

# Drain the outclassed-by queue (roadmap 5.1–5.3; 2026-12-09)

The embedding proposes; the rules check decides. Every pass becomes a record the card
viewer shows; every fail is kept so it is never checked twice.

**It costs tokens:** one `outclassed-checker` spawn per five pairs. Say the count before
starting ("10 pairs = 2 checker runs"), and never go past the number Sean named (default
10, at most 50 in one run).

1. `manamap pilot outclassed status`: checked, passed, failed, queued by tier, and what
   the free screen holds back (it costs nothing; `next` only offers pairs that survive it).
   To check a card first: `manamap pilot outclassed pin --card "<name>"`.
2. `manamap pilot outclassed next -n <N> --json > <scratch>/packets.json`: the packets.
3. Split them into batches of five. For each batch spawn `outclassed-checker` with the
   five packets verbatim and the line "apply docs/outclassed-rubric.md". Batches are
   independent: spawn them in parallel.
4. Save each checker's JSON block to `<scratch>/verdicts-<n>.json` exactly as returned
   (never edit a verdict to make it pass), then
   `manamap pilot outclassed record --file <scratch>/verdicts-<n>.json --model <model>`.
   A refused batch writes nothing: re-ask the checker for that batch, once.
5. `manamap pilot outclassed export`, then `manamap pilot validate-outclassed`.
6. Report: N checked, how many passed (each `A → B, kind, impact`), how many failed and
   the commonest fail reason, and what is still queued in the top tier.

Never record a verdict the checker did not return, and never pass a pair yourself.
