---
name: branch-loop
description: Carry an open branch round by round until the stopping rule fires — hunt (from the intent, the KPIs that fell, the cards outclassed inside the list, what the last change opened up), judge each candidate against the card it would replace, size the change to its lane, pitch the case for and against, stage only on Sean's yes, re-measure, record the round. Never merges. Use when Sean opens a branch with an intent, says "keep improving it" / "work the branch", or asks what a staged branch still needs.
---

# The branch loop (roadmap 4.1–4.3, 4.6, 4.8; 2026-12-09)

Jarvis carries the work on an OPEN branch; Sean decides every change and the merge.
Every number comes from a command; every call goes into a study.

## Before the first round

1. `manamap pilot deck-branch <slug> show <name>` and `build-card <name>`: the kind, the
   intent (`--intent` or `--from-log`), the build card. A branch with no kind or intent:
   ask Sean for the intent in one line; nothing else.
2. `manamap pilot deck-branch <slug> rounds <name>`: where the loop stands. A branch with
   no round and staged swaps: `net-change <slug> --branch <name> --write`, then
   `deck-branch <slug> round <name>` to record round 1.

## Each round

1. **Hunt (4.1, 4.3, 4.8)** — spawn `card-scout` with the slug, the branch's intent, and
   the round's status: on **FIX**, the KPIs that fell are the job; otherwise the intent.
   Add what the list itself offers:
   - `manamap pilot outclassed show --card "<card>"` for the list's cards: the RULES-CHECKED
     outclassed-by records (Epic 5), each a real upgrade with its kind and impact;
   - `manamap pilot upgrades <slug> --branch <name>`: cards in the list that a cheaper
     card outclasses (the index's nomination, a candidate list, not a verdict);
   - `manamap pilot deck-combos <slug> --branch <name>`: the near misses the last change
     opened up (a line one card short).
   Size the proposals to the intent: one card to an engine of six to twelve.
2. **Judge** — spawn `card-judge` with the pool and the slot's job; keep only `better`
   and `situational` verdicts; `validate-judgment` before relaying.
3. **Size** — `manamap pilot lane <slug> --out … --in …` for the set you will pitch: a
   single swap is judgment (no simulation); a package is tested as one unit.
4. **Pitch** — to Sean, at most five changes, each with the case FOR and AGAINST, the rule
   or fact that decides it, and the lane. Open a study per pitched change
   (`study <slug> new "…" --branch <name> --out A --in B`). **Stage nothing without his
   yes.**
5. **Stage on yes** — `deck-branch <slug> stage <name> --out A --in B --why "<his words>"`
   (the build card prints; a Game Changer past the allowance is refused). Record each call
   in its study (`study call … --pilot-words "…"`).
6. **Re-measure (4.6)** — after the round's stages, `net-change <slug> --branch <name>
   --write` (KPI rows first, coverage printed first), then `deck-branch <slug> round <name>
   -m "<what was staged>"`. Report the round line as printed: FIX / CLEAR WIN / FLAT,
   the KPI deltas with their MDE, and `continue` or `STOP`.

## The stopping rule (4.8)

The `round` command owns it: the cap (six rounds), or the KPIs unmoved by their MDE for
two rounds. On STOP, relay its recommendation verbatim: a clear win (the call is Sean's),
"needs a larger overhaul", or "not achievable in this style". Do not start another round
after STOP unless Sean asks.

## Never

- merge, propose, or mana-tune unasked: at Sean's word, `deck-branch mana-tune`, then a
  study, then `propose --study NNN`; `/release-branch` takes it from there;
- stage a card he has not said yes to, or cut a keep (`protected.json`, his standing keeps);
- read a goldfish row as the verdict: KPIs are directional, a blind card is argued in words.
