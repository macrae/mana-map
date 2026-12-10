# Outclassed by: the rubric the rules check applies (2026-12-09, roadmap 5.4)

The card embedding and the obsolescence index only **nominate** a pair: card A, and a
card B that may outclass it. A pair becomes a record in the outclassed-by database only
after the `outclassed-checker` agent passes it against this page. Fails are kept too,
so no pair is checked twice. The verdict is judged across the whole set of Magic cards,
not inside one deck.

## Who nominates

Two sources, merged and de-duplicated in `outclassed next`:

- **Text twins** (`outclassed.twins`, ranked first in each priority tier): the same card
  types and the same rules text once the card's own name and reminder text are stripped
  (`twin:exact`), or the same text with the numbers free and B's no smaller
  (`twin:numbers`), with B in A's colours, Commander-legal, no dearer and better
  somewhere. Added 2026-12-09 because the index never offered Cancel → Counterspell or
  Shock → Lightning Bolt: it nominates only a NEWER card, and the classics run backwards.
- **The obsolescence index** (`power_creep`): embedding similarity plus a tag superset.

## Before the checker: the free screen

The first 20 checks (2026-12-09) failed 20 of 20, nearly all on facts the card data
already holds. So `outclassed next` offers a pair only if it survives a screen that costs
nothing (`outclassed.screen`): both cards readable and B Commander-legal; a creature
against a creature, or otherwise the same card types; no cost, narrowing or different
function listed by the index; no keyword of A's that B lacks (flash, haste, hexproof,
trample, vigilance, flying and the rest of `KEYWORDS`, from Scryfall's own list, plus
"can't be countered"); and B no more than `MAX_GAP` = 2 mana cheaper. A screened pair is
**held back, never recorded**: the screen is not a verdict, and changing it brings the
pair forward again. `outclassed status` counts what it holds and why.

## The four kinds

### `same-for-less`: the same effect for less mana
B does everything A does, for the same targets, at the same timing, with no new
drawback, and costs strictly less mana in total (or the same total with fewer coloured
pips). Different wording is fine if the rules result is identical.

### `similar-for-less`: a very similar effect for less mana
B costs strictly less, and its effect differs from A's only within these limits:
- **the same job:** the same kind of effect on the same kind of target (destroy vs exile
  a creature, draw two vs draw two then discard one);
- **at most one small difference in B's disfavour**, and it must not change when or how
  the card is played. For example: a slightly smaller number (+1/+1 vs +2/+2 is NOT
  small), sorcery speed vs instant on a card that is rarely cast in response, or one
  narrower target class that rarely matters;
- **no new cost:** no extra sacrifice, discard, life payment, or "an opponent may" escape.

A difference outside those limits **fails** the pair, whatever the embedding says.

### `more-for-cost`: a more expensive card that gives far more
B costs more mana, but gives clearly more for the difference: at least one whole extra
effect of A's own kind (two removal targets, not one), or A's effect plus a second,
independent effect, so that at B's cost A is never the better pick except on mana alone.

### `more-for-same`: the same cost, and B does more (added 2026-12-09, the pilot's word)
B costs the same total mana with the same or fewer coloured pips, does everything A does
for the same targets at the same timing with no new drawback, and does it bigger: a
larger number (3 damage, not 2), a bigger body, a wider target, or a small extra effect.
Shock -> Lightning Bolt and Quench -> Mana Leak are the cases that showed the gap: the
three kinds above all need B to cost less or more, so the textbook outclass failed.

## A pair fails when

- the cards do different jobs (a mana dork and a ramp spell; a wrath and spot removal);
- B carries a cost, restriction or condition A does not and the kind's limits do not allow it;
- B is not legal in Commander, or A is legal where B is not;
- the effect only matches in a narrow deck (a tribal payoff vs a generic card): that is
  synergy, not outclassing;
- the check cannot read the cards' rules precisely (a split, a modal or a DFC face it
  cannot settle): **fail with that reason**, never pass on a guess.

Every fail names one of these reasons in a sentence.

## Impact size

The impact size says how much better B is. It is measured on what changes when you swap
A for B. Mana is the main factor:

| impact | what it means |
|---|---|
| `small` | `same-for-less` saving one generic mana, or the same total with a coloured pip turned generic (the pilot's call, 2026-12-09); `similar-for-less` with its one allowed difference; `more-for-same` with a number up by less than half (4 -> 5) |
| `medium` | `same-for-less` saving one coloured mana outright (the total drops) or two or more mana; `more-for-cost` adding one whole effect; `more-for-same` with a number up by half or more (2 -> 3 is medium: the pilot's call, 2026-12-09), or a small extra effect |
| `large` | `same-for-less` saving two or more mana on a card played on curve; `more-for-cost` adding an effect at least as large as A's whole card; `more-for-same` adding a whole second effect |

## What a record carries

The pair, the verdict, the kind (for a pass), the impact (for a pass), a reason of one
to three sentences grounded in both cards' text, and, where an interaction decides the
verdict, the comprehensive-rules numbers that settle it. `manamap pilot outclassed
record` refuses anything else.
