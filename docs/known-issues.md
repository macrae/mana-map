# Known issues — the inventory

**The board of what is red and why.** Each row says what it is measuring, why it
fails, and **who or what unblocks it**. A row leaves this page when the test is
green, never because the test was changed to suit the artifact.

Last verified **2026-10-05**: `make test` and `make test-fleet` (now `make regression`) green locally, and CI
green on both jobs for `e0fab704` (runtimes and counts: `docs/testing.md`). This page was
last AUDITED section by section on 2026-09-21; sections dated since were added one at a
time, and §20–§22 were re-checked on 2026-10-05.

## THE SUITE IS GREEN, both tiers, and so is CI.

**CI, as of 2026-10-05.** The `tests` workflow has two jobs and they mean
different things:

| job | state | |
|---|---|---|
| `test` (every push) | **GREEN** — runs `make test` AND `make test-fleet` since 2026-10-05; the unit / isolation / regression split replaced them the same day | must stay green — this is the signal |
| `corpus-gates` (weekly, and on push) | **GREEN** since the Reality Fracture refresh (§9c) — a red here is a real finding | |

The fleet tier carries one STRICT xfail, the axis-independence gate (§9b), which is a
decision for the pilot and fails loudly the day it is made.

The `test` job went green on 2026-09-22 for the first time since **2026-08-25**,
and the byte-diff determinism gate ran for the first time in that whole period —
it had been short-circuited by the failing `Test` step, exactly as its own
comment predicted. It caught the suite writing into `data/decks/` on every run
(`docs/testing.md`).

## The gaps on this page are the ones no test fails on.

That is a change of kind, not of degree, and it is why this page was almost
entirely wrong when it was audited on 2026-09-21. **Every red it listed had been
fixed and it still said "`make test` does not pass on `main`."** A page that
inventories failures has no signal when there are none, and it drifts fastest
exactly when the board is clean, because nothing forces anybody to open it.

So the sections below are now in two groups, and the second is the real content:

- **What FAILS** — currently nothing in `make test`. Four archived decks fail
  their own validator (§5) and `deck-status --all` exits non-zero on them.
- **What no test can see** — staleness nothing stamps (§6), engine models
  nobody criticised (§7), open questions nobody dispatched (§8), sleeved decks
  no simulation describes (§13), and the debt list.

**VERIFY WITH `test-fresh`, NEVER WITH `make test`.** The two still disagree, and
this audit re-confirmed it with a fresh instance: warm, `make test` reported
3,216 passing and served 481 from the regenerate-and-compare cache; uncached, the
same commit failed on **five heliod branch `goldfish_metrics.json`** that the
cache had served as passing. The cause is the one filed as **#49** — the cache
keys a branch's case on the branch's own inputs, and a branch has **no
`goldfish_targets.json` of its own** (see `docs/gotchas-bench.md`), so editing
the DECK's declaration stales every branch under it while looking like a no-op.
Until #49 is fixed, a warm run cannot establish this page.

### Cleared since the last sweep

| was | what actually closed it |
|---|---|
| ur-dragon's three artifacts describing a list nobody checked in (§1) | the pilot checked the paper list in; V6 is sleeved as v1.3.0 and `validate-engine ur-dragon` is OK |
| the arrival channel depending on `model_combat` (§3b) | re-derived 2026-09-10 — the remaining gap is the cast-token channel and is legitimate; the threshold moved 0.7 → 0.4 |
| two artifacts held by retired agents (§11) | the magazine renderer was deleted 2026-09-13, so nothing gates them; `ISSUE_XFAIL` does not exist, and `STALE_XFAIL` holds one entry since 2026-10-05 — edgar's `diagnosis.json`, staled by the transform-land model fix and awaiting a re-diagnosis |
| two sleeved engine models failing their critic (§2) | heliod passed in round 5 and ur-dragon in round 4 (2026-10-30); every sleeved deck passes |
| `model_colors` conflating a constraint with a bonus (#35) | fixed 2026-09-13 — see §3c, which is kept for the mechanism |
| the sacrifice runaway guard firing on edgar (#34) | fixed 2026-09-13 — see §3a |

---

## 1. ur-dragon: THREE artifacts describe a deck that is not on disk — **RESOLVED 2026-09-20**

*The pilot checked the paper list in. V6 is sleeved as v1.3.0
(`decklist_sha256` `99419d5b91…`, built 2026-09-20), the artifact chain was
rebuilt against it, and `validate-engine ur-dragon` now reports
`OK — 7 stage(s), 97 card(s) placed, 0 unassigned, 5/8 line(s) verified`. All
three tests below are green. Kept for the rule it demonstrates, which held:
**the engineer pass sitting unmerged in `.agent-out/` was deliberately not
applied** until a human confirmed the list, and that is why nothing was
published under a guess.*

*Below is the state as it stood.*

*Corrected 2026-09-12. This grouped FIVE tests and was wrong about two of them.
`versions_json_matches_a_fresh_run` and `poh::a_rebuild_is_byte_identical` had
nothing to do with the phantom cards: the version file was missing the paper
block and the handbook's revision line read `UNBOUND — no version tag` instead
of `Applies to the sleeved list, v1.2.1`. Both were `adfad9e5` setting the lock
without regenerating what derives from it, both were cleared by `make manuals`,
and neither needed a check-in or an agent. Grouping them here made the check-in
look like it would fix five things when it fixes three.*

| test | measuring |
|---|---|
| `test_pilot_tracked_artifacts_validate[ur-dragon/engine.json]` | every card the engine model names is in the 99 |
| `test_pilot_agent_stamps::test_no_agent_artifact_names_a_card_the_deck_does_not_run` | the same claim, swept across every sleeved deck |
| `test_pilot_poh::test_a_procedure_page_names_only_cards_the_deck_runs` | the procedures name only cards in the 99 |

**Cause.** `validate-engine ur-dragon` reports it exactly:

```
stages[0]: names 'Shivan Reef', which is not in the 99
stages[0]: names 'Stormcarved Coast', which is not in the 99
2 card(s) in the 99 appear in no stage and in no unassigned entry:
  Sunbaked Canyon, Turbulent Springs
```

Two of those four are the 2026-09-03 patch (Plateau and Volcanic Island, sleeved
as proxies, swapped for Turbulent Springs and Sunbaked Canyon). **The other two
are not.** Shivan Reef and Stormcarved Coast are named by the engine model and
are in no version of the list — which is why the pilot's own read is that *the
deck definition is in question*, and why the paper lock was withdrawn (`22e3743`).

**What unblocks it.** The pilot checks the paper list in — `check-in ur-dragon
--from <file>` — and only then does the artifact chain get rebuilt against it.
A `deck-engineer` pass is already sitting unmerged in `.agent-out/` and is
**deliberately not applied**: regenerating the engine model against a list
nobody has confirmed would put a fresh byline under an unverified deck, which is
this repo's oldest rule.

Fixing these before the check-in would have meant writing artifacts that
describe a guess. (The correction note above says the grouping "fixes three",
and this sentence said "these five" — the two never agreed, which is its own
small lesson about editing a page in layers.)

---

## 2. Every sleeved engine model passes its critic — **RESOLVED 2026-10-30**

*Closed 2026-10-30. heliod passed in round 5, ur-dragon in round 4, and both are
cache-recorded. That makes all seven sleeved decks pass (edgar-vampires, gishath,
goblin-storm, heliod, keen-engineering, sharknado, ur-dragon). The tripwire
`test_every_sleeved_deck_has_a_criticised_engine` fired on CI as designed and is
deleted. A rebuilt `engine.json` still drops its critic block, and nothing
re-runs the critic: that mechanism is unchanged, and the next rebuild reopens this.
The record below is kept.*

### The record (2026-09-22)

*Two rounds run 2026-09-22. This section opened the day saying four sleeved
decks had NO critic at all.*

| deck | round 1 | round 2 | recorded |
|---|---|---|---|
| edgar-vampires | — | `pass` 18 (iter 2, 2026-09-16) | yes |
| goblin-storm | — | `pass` 9 | yes |
| gishath | `fail` 24 | **`pass` 20** | yes |
| sharknado | `fail` 19 | **`pass` 16** | yes |
| ur-dragon | `fail` 30 | `fail` 18 | no |
| heliod | `fail` 23 | `fail` 19 | no |

The two passes are cache-recorded; the two fails are SAVED and not recorded,
which is the contract — a `fail` documents what could not be grounded, and
recording it would say the opposite. The handbooks render the verdict in
`6.0 Assessment`, so the page states the state.

**Four for four failing round 1 was a finding about the LOOP, not about four
unlucky decks.** Every one of those models was written, passed
`validate-engine`, and shipped without a critic — three because a rebuild for a
new sleeved version dropped the critic block, sharknado because it was never
criticised at all. The gate they passed checks FORM. `validate-engine`'s own
docstring says it cannot check that a cited stack SUPPORTS its line, and that is
where most of the 96 findings lived.

**Round 2 is the part worth reading.** No engineer rebutted a finding as wrong —
sharknado's phrasing was "arguing would have been costume" — but the loop
corrected itself twice in the other direction:

- ur-dragon's critic found that TWO of its own round-1 findings were errors the
  engineer had adopted in good faith (stack 008 has seven non-supported checker
  findings, not one; only 6 of 11 taplands are shocks).
- heliod's critic WITHDREW a finding because the engineer rebutted it correctly.

And sharknado's re-aimed `lines[7]` survived the same counterfactual that killed
it in round 1: remove the via card from stack 002's board and see if the
quantity moves. For `output` it did not — that is what broke it. For `ignition`
it does.

**What is left on the two fails is different in kind.** Several surviving
findings are CROSS-ARTIFACT CONTRADICTIONS rather than unsupported claims — a
model that is now right while a neighbouring artifact still carries the
superseded sentence. A third engineer pass cannot fix an artifact it does not
own. See §9e, which is where that work went.

**What unblocks the two fails.** A round-3 revision each, then a third critique
(the loop allows three). Both are now failing on much smaller ground than they
started: 30 → 18 and 23 → 19, with every round-1 finding answered.

**What unblocks it.** An engineer revision per deck answering the findings, then
a second critic round (the loop allows three). Tell the engineer to REBUT rather
than weaken: a model that defends a claim with evidence, or withdraws it
outright, is worth more than one softened until nobody objects.

*Below is the state as it stood before the critics ran.*

## 2a. Four sleeved decks had no criticised engine model

*Retitled and re-measured 2026-09-21. It named one deck and reported a `fail`
verdict; **heliod's critic block is now GONE**, not failing — `engine.json` was
rebuilt for v1.4.0 and the critic never re-ran over it. Losing a `fail` is not
an improvement: a saved `fail` documents what could not be grounded, and absence
documents nothing.*

**The live state**, from `(engine.json).critic.verdict` across the six sleeved
decks:

| deck | critic | findings |
|---|---|---:|
| edgar-vampires | `pass` | 18 |
| goblin-storm | `pass` | 9 |
| **gishath** | **absent** | 0 |
| **heliod** | **absent** | 0 |
| **sharknado** | **absent** | 0 |
| **ur-dragon** | **absent** | 0 |

Four of six, and three of those four are the decks whose models were rebuilt
this month — gishath v1.1.0, heliod v1.4.0, ur-dragon v1.3.0, plus sharknado
which was modelled and never criticised at all. **Rebuilding an engine model
drops its critic block, and nothing re-runs the critic.** That is the mechanism
worth naming: the `/analyze-engine` loop ends at the critic, so a regeneration
that stops after `validate-engine` passes leaves the model uncriticised and the
board looks the same as one that was never modelled.

**The test that watches this is weaker than its docstring claims.**
`test_every_sleeved_deck_has_a_criticised_engine` says it is
`xfail(strict=True)` and so "goes red the moment the fleet is clean and somebody
has to delete this". **There is no marker.** It calls `pytest.xfail()`
imperatively inside `if uncriticised:` — so a clean fleet makes it pass silently
and nobody is ever told. Its guard, `assert len(uncriticised) < 5`, is at **4**:
one more deck and it fails with the message "no sleeved deck has a passing
engine critic — has the key moved?", which would be wrong.

Nothing here is cache-recorded. A `fail` model is kept because it documents what
could not be grounded, and recording it would say the opposite.

**The finding worth reading even if you never touch the engine model.** The model
implied Heliod's flip carries the deck. Cross-tabbing
`per_seat.heliod.commander_transformed_turn` against `winner` over the 120-game
standard-pod run says the reverse, and it re-derives exactly:

| | games | wins | rate | Approach wins |
|---|---:|---:|---:|---:|
| Heliod NEVER flipped | 85 | 23 | 0.271 | 18 |
| Heliod flipped | 35 | 4 | 0.114 | 2 |

> **RETRACTED 2026-09-09. This did not replicate and was never a finding.** A
> fresh 120-game run on v1.2.1 reads 0.165 against 0.171 — flat, difference
> +0.007 with a 95% interval of [−0.123, +0.175]. The engineer and the doctor
> found the non-replication independently, and so did a direct re-derivation.
>
> It was "verified" at the time by re-deriving the cross-tab from the same run's
> logs, which proves the ARITHMETIC and cannot prove the finding — a number
> re-derived from the run that produced it agrees with itself by construction.
> No interval was ever put on the split, in a commit that quoted the rule that
> every rate carries one. Four wins in thirty-five games has an interval about
> twenty points wide.
>
> Kept on the page rather than deleted, because a retraction that removes the
> claim removes the lesson with it. See `docs/gotchas-bench.md`, "re-deriving a
> number is not replicating a finding".

The critic's instruction is to rebut rather than weaken, and this is what that
looks like: the correction makes the model's own thesis stronger, not softer.
Whether flipping is *causally* bad or merely marks the longer games it survives
into is open — the split is a fact, the mechanism is not.

Four other figures a reader would take as measured are wrong: the "four gift
pieces" enumeration is six inside the stage and more outside it; a proposed
goldfish edit argues for dropping two Medallions that were already removed at
`c879dcd`, the very commit that shipped this `engine.json`, so its cited 0.823
is a pre-edit rate against a live 0.732; a roleless-card count reads five where
six is right; and "whose every threat flies" is 30 of 32.

**What unblocks it.** An `engine-critic` run on each of gishath, heliod,
sharknado and ur-dragon — the `/analyze-engine` loop, after `validate-engine`
passes, which it does on all four. edgar-vampires and goblin-storm are done.

*A note on the test.* It names heliod. Four tests were repointed this month for
naming a deck and inheriting its decisions, and this one is a candidate — but
not yet: the deck it names is genuinely unverified, so the test is currently
right for the right reason. Repoint it only once heliod is green, and give it
`deck_status`'s sleeved set rather than another single slug.

---

## 3. Three goldfish fidelity findings — real, unowned, and each worth a session

These are model bugs, not stale artifacts. Every one of them was found by a test
written for a *different* defect, which is the only reason they are known at all.
None is fixed by regeneration.

### 3a. The runaway guard fires on a real deck — **FIXED 2026-09-13**

The guard asserted zero and read 0.001–0.007 on edgar-vampires. The advice at
the time was right — "do not raise the cap; find which games hit it and what the
board looked like" — and the board turned out to be the answer.

**IT WAS GUARDING BOARD WIDTH AND CALLING THAT A LOOP.** The check was
`n_sac >= SAC_LIMIT_PER_TURN` with the limit at twenty, so a turn converting
more than twenty tokens was TRUNCATED and the truncation counted as a runaway.
Edgar reaches that under eminence with Anointed Procession and Mondrak: measured,
a busy game converts **thirty-one on turn ten**.

There was no loop to guard. The sweep iterates a SNAPSHOT of a list it never
appends to, and no death payoff creates a battlefield entry — they drain, draw
and make Treasure. Lifting the cap entirely took the hit rate to zero with the
per-turn series unchanged, which is what proved the cap was guarding nothing.

**A SECOND DEFECT HID THE FIRST.** `sacrifices_by_turn` was appended BEFORE the
combat step that does the sacrificing, so the series was shifted one turn and
the final turn's sacrifices were never recorded at all. That is how a game could
report

```
sac_cap_hits: 1   beside   sacrifices_by_turn: [0,0,0,0,0,0,0,0,0,0]
```

— the board went wide and converted on turn ten, and the only field that could
have shown it had already been written. Anyone looking at the series would have
concluded the sacrifice channel was not firing at all.

**The fix.** `SAC_LIMIT_PER_TURN` is retired. The guard now asserts the
battlefield does not GROW during the sweep, which is the loop stated as itself:
if a death payoff ever starts creating a creature, that is caught by what it
actually is rather than by a number somebody tuned. The series is recorded at
the end of the turn.

**What moved, and only on edgar** — the one deck that declares `model_sacrifice`:

| figure | was | now |
|---|---:|---:|
| `mean_sacrifices_by_turn["10"]` | 1.996 | 2.966 |
| `sac_cap_hit_rate` | 0.001 | 0.0 |
| `combat.mean_board_power_by_turn["10"]` | 21.469 | 21.467 |

The sacrifice figure was understating by half because the busiest turn was both
truncated and unrecorded. The test is fleet-scoped now rather than named on the
one deck that happened to trip it.

### 3b. The arrival channel depends on a flag it should not — **RESOLVED 2026-09-10**

*Resolved three days BEFORE this page's previous "last verified" date, and the
page still carried it as open and unowned. The gap that remains is legitimate
and was re-derived rather than fixed: the cast-token channel (`9d2efd9`) rides
on `model_combat`, and on edgar that is eminence — a body on every other Vampire
cast, each a real arrival that fires the arrival draws. So combat-on reads 2.671
against 1.325 draw-only and the difference IS the tokens. The threshold moved
0.7 → 0.4 with that reasoning recorded in the test. The original defect — every
call to `creature_entered` sitting inside `if model_combat:` — is fixed.*

*Below is the state as it stood.*

```
test_..._the_arrival_channel_does_not_secretly_require_the_combat_model
  draw-only reads 1.325 against 2.671 with combat
  assert 1.325 > (2.671 * 0.7)
```

Bodies arriving on the battlefield is not a combat question, so the arrival
count must not halve when `model_combat` is off. It does — it reads **half**.
Something in the arrival path is gated behind the combat flag, which means every
draw-only deck's board figures are understated by a factor near two, and two
decks measured under different flags are not comparable on board at all.

This is the `model_combat` sibling of the class `model_coverage.never_cast` was
built for: an effect the model computes and then does not apply.

### 3c. Colour screw does not bite a five-colour deck — **FIXED 2026-09-13**

`model_colors` is supposed to make a five-colour manabase *worse* than a
colour-blind one. On ur-dragon it made it **better** — 0.319 against 0.219, a
move of +0.100 against an SE of 0.022, so z ≈ 4.5 and not noise. A mono-colour
deck was correctly indifferent.

**THE FLAG WAS NOT A CONSTRAINT. It added a penalty and unlocked a bonus at the
same time.** `sources` — the colours on the battlefield — was appended to only
under the flag:

```python
if model_colors:
    sources.append(played["colors"])     # playing a land
```

and colour-scaling producers READ it, in both arms, to size their own output:

```python
if card["scales_with_colors"]:
    colors = frozenset().union(*sources) if sources else frozenset()
    made = max(1, min(len(colors), 5))
```

So with the flag off `sources` was empty, and every `scales_with_colors`
producer fell to `max(1, 0)` — **one mana instead of up to five**. Bloom Tender
and Faeburrow Elder are both in ur-dragon. On a mono deck the bonus is worth
nothing and the constraint is nearly free, which is why only the five-colour
half of the test failed.

`sources` is tracked unconditionally now and read only under the flag — which
is what `goldfish_library.classify`'s own comment had claimed all along:
"both ride along always and are READ only under `model_colors`". The turn loop
broke that rule and the comment was the tell.

**Measured after, on the same seed:**

| deck | flag on | flag off | delta |
|---|---:|---:|---:|
| goblin-storm (mono-ish) | 0.904 | 0.905 | −0.001 |
| heliod (two colours) | 0.892 | 0.931 | −0.039 |
| ur-dragon (five colours) | 0.324 | 0.357 | −0.033 |

A constraint on all three, and indifferent on mono.

**NO PUBLISHED FIGURE WAS EVER WRONG.** `model_colors` defaults to TRUE and no
deck declares it false, so the defect lived entirely in the CONTROL arm — the
one the test and any blind-arm sweep uses. The fleet re-measured byte-identical
apart from `meta.model_version`. The land-colour reader, this section's first
suspect, was not involved.

---

## 4. The parser drops 88% of all noncombat damage — **the owner map is FIXED; the naming split is not**

*Header corrected 2026-09-12: it said "unfixed" while this section's own update
at the end recorded the owner map landing in `parse.py:257-285`. What remains is
the naming split, and it is filed.*

Found 2026-09-08 by following up a finding from heliod's engine critic, which
claimed 1,002 noncombat damage from three cards against a record reporting 202.
The first read was that the critic had counted pings at creatures alongside
pings at players. **That was wrong.** All of it is damage to players.

Measured over the 120-game standard-pod run
(`giada-angels-vs-baylen-tokens-vs-abaddon-n120-996adb84`):

| | |
|---|---:|
| noncombat damage to players **in the logs** | 4,420 |
| **attributed to a seat by the record** | 521 |
| dropped — source permanent has no owner | **3,901 (88%)** |

**Cause.** `parse.py` learns its `owner` map from exactly three line kinds:
`land` (line 244), `attack` (263) and `block` (269). A permanent that is neither
a land nor ever attacks or blocks **never enters the map**. At line 510
`src_seat = owner.get(src_id)` is then `None`, and line 524's guard —
`elif ev["noncombat"] and src_seat in per:` — drops the damage in silence.

So every artifact and enchantment that deals damage is invisible to the seat
tallies. The largest unattributed sources in that one run:

    Descent into Avernus   880     Impact Tremors        333
    Warleader's Call       697     Viseling              265
    Iron Maiden            381     Delayed Blast Fireball 250

**What it costs.** heliod's punisher axis — Viseling, Iron Maiden, Ebony Owl
Netsuke, 1,003 damage between them — reads as 202. That is the deck's entire
secondary win condition understated FIVE-FOLD, in the artifact the engine model
and the dossier both quote. It is not a heliod problem: any deck whose damage
comes off noncreature permanents is understated, and the four seats in this pod
are wrong by different factors, so seats are not comparable on the axis either.

**Why it is not fixed yet.** The fix is to teach the owner map from the lines
that put a permanent onto the battlefield, not just the three that happen to
name a controller. That changes `analyze` output for every stored run, and
`validate-sim` re-derives `analysis` from the logs — so every tracked sim record
must be re-derived in the same commit, and every figure quoted from one
re-checked. It is a parser change with a fleet-wide blast radius and wants its
own session, its own corpus sweep over the log grammar, and a test that fails
first on a stored log.

**And what survives the drop is pointed the wrong way.** Re-derived over the
same run, the 201 the record *does* credit heliod breaks down as:

    Viseling         117      (of its true 382)
    Adarkar Wastes    82      aimed at HELIOD'S OWN SEAT
    Walking Ballista   2

**41% of the deck's measured "noncombat damage dealt to players" is a painland
hurting its own controller.** That is not a coding error — Adarkar Wastes really
does deal noncombat damage to a player, and the metric never said *to opponents*
— but every consumer reads the figure as offence, and on this deck it is closer
to a tax than a threat. Found independently by `deck-engineer` in round 2 and by
this repo's own re-derivation; the two agree on the mechanism.

So the metric is wrong twice over: it misses seven-eighths of what the table
deals, and a large minority of the remainder is self-inflicted. Fixing the owner
map addresses the first. The second needs a decision — either split the figure
by whether the target is an opponent, or rename it so it stops being read as
damage the deck *did to someone else*.

**UPDATED 2026-09-09, and the case is now much stronger.** With the three
punishers cut in skies-v1, heliod's v1.2.1 run reads:

    at ITSELF    128   Adarkar Wastes 83 · Talisman of Progress 43 · two more
    at OTHERS     20   Walking Ballista, all of it

**Eighty-six percent of the deck's measured "noncombat damage dealt to players"
is the deck hurting itself**, and twenty points across 120 games is what reaches
an opponent. The figure is now not merely polluted — for this deck it is
predominantly a measure of its own manabase.

That also settles which fix matters more. The owner-map bug was the bigger
number and it is fixed; the naming decision is the one still doing damage,
because the metric's current definition makes a painland indistinguishable from
a win condition. The two candidates remain: split by whether the target is an
opponent, or rename it so it stops being read as offence.

**Do not quote a `noncombat_damage_dealt_to_players` figure until both land.**

---

# The rest of the inventory

Sections 1–4 are the red tests and the one confirmed engine bug. Everything
below is a real gap that **no test is currently failing on**, which is why it
needs writing down: a problem nothing asserts is a problem nobody is reminded of.

Taken 2026-09-08 by sweeping `deck-status` across the live fleet, the strict-
xfail registries, the engine models' `open_questions`, the branch states, and
the captain's logs.

*Dated table, not re-swept. **`zur-enchantress` was broken down on 2026-09-10**
as a failed experiment, so its row describes a deck that is now a pile — the
same status as radagast and sisay below. `sharknado` and `ingris-infect`, the
two decks on the bench, were never in this sweep.*

## 5. Fleet artifact state — four archived decks fail their own validator

*Re-measured 2026-09-21. The old table listed 8 of what are now 14 decks, showed
ur-dragon at 4 STALE when the fleet is at ZERO, and named two FAILs when there
are four. Its stated CAUSE was also wrong — see below.*

`deck-status --all`: **14 decks, 0 stale, 4 failing their own gate, 1 queued
change.** The four are the same artifact on the same axis:

| deck | lifecycle | `diagnosis.json` axes[3] (colour-sources) |
|---|---|---|
| hapatra | `broken-down` | says 15, audit computes 11 |
| radagast | `broken-down` | says 9, audit computes 8 |
| sisay | `retired` | says −15, audit computes −8 |
| yawgmoth-swarm | `broken-down` | says 2, audit computes 1 |

**THE OLD DIAGNOSIS OF THE CAUSE WAS WRONG, and it is worth saying how.** This
page argued: *"A negative colour-source count is not a plausible measurement, so
this is one bug in one place rather than two decks drifting."* But negative is
the axis's own unit. `deck-audit` reports
`"unit": "sources above target (worst colour)"`, so sisay's −8 means **eight
sources SHORT on its worst colour** (B: 28 have against 36 target) — a perfectly
plausible measurement of a deck that is short on black.

What is actually wrong is simpler and less interesting: **each diagnosis carries
a figure from an older audit**, and `validate-diagnosis` re-derives the axis and
compares. Four stale numbers in four archived artifacts, not one bug.

That reading was reached by looking at a number and finding it implausible
rather than by reading the unit printed beside it — the same shape as a mean
read as a rate, which `docs/gotchas-bench.md` already records twice.

**All four decks are archived** (three `broken-down`, one `retired`). The rule
about not manufacturing artifacts for a pile of cards applies to fixing these as
much as to regenerating them: a wrong figure in an archived deck's diagnosis is
a published error and stays on this page, but it is below everything else here.

## 6. Staleness is undecidable on 26 artifacts

*Re-counted 2026-09-21: 19 across six decks has become **26 across ten**, which
is the direction this goes on its own — every new deck and every agent artifact
adds to it.*

`unstamped — staleness cannot be checked` appears **26 times across ten decks**:
goblin-storm, radagast, sisay, hapatra and yawgmoth-swarm at 4 each, gishath 2,
and edgar-vampires, heliod, sharknado and ur-dragon at 1.
An agent-authored artifact that carries no decklist sha cannot be told from a
current one, so the gate reports OK and means "no opinion". The decks nearest zero are the ones most recently rebuilt; the archived ones
are worst, because nothing has regenerated them since stamping shipped.

This is the quiet version of the staleness problem the `meta.model_version`
stamp was introduced to solve for computed figures. The authored side never got
it. Until it does, "OK" on those rows is not evidence.

## 7. Engine models nobody criticised — **MERGED INTO §2**

*This said `critic` is null on edgar-vampires and ur-dragon with heliod at
`fail`. Every part of that has moved: edgar now PASSES, heliod's block is GONE
rather than failing, and the real set is four decks. §2 carries the live table,
the mechanism (a rebuilt model drops its critic block and nothing re-runs it),
and the defect in the test that watches it.*

## 8. Sixty open questions, and no queue

*Re-counted 2026-09-21: fifty has become **sixty**, which is the whole point of
the section — nothing dispatches them, so they only ever go up.*

The engine models carry **60 `open_questions`**, routed `resolve-stack` 37,
`goldfish` 13, `research-strategy` 10. By deck: hapatra 9, heliod 8, sharknado
8, radagast 7, and 5 each on edgar-vampires, gishath, goblin-storm and
ur-dragon, 4 each on sisay and yawgmoth-swarm. `analyze-engine`
step 7 says the orchestrator dispatches these, because subagents cannot spawn
subagents. Nothing tracks which have been dispatched. They accumulate.

The `resolve-stack` thirty-seven are the cheapest real evidence available: the fleet's
verified-line counts are as thin as 1-of-11 (heliod), and each of those thirty
is a scenario waiting to be written.

## 9. Eleven games logged, zero debriefed — **RESOLVED 2026-09-11**

| deck | logged | annotated |
|---|---:|---:|
| ur-dragon | 6 | 6 |
| edgar-vampires | 4 | 4 |
| goblin-storm | 2 | 2 |
| heliod | 2 | 2 |
| gishath | 1 | 1 |

**Fifteen games, every one annotated.** The `log_annotations.json` files were
written 2026-09-11. Kept as a row rather than deleted because the argument
survives the fix: the captain's log is still the only artifact in the bench
sourced from a real table rather than a simulation, so it is the one that
silently stops being read.

What is still open is the other half of **#39** — Edgar's direction change is
recorded in the log and has not been built.

## 9a. A model change stales the bench, `regen` will not touch it, and a test fails on it

*Found 2026-09-21 by changing the goldfish and running the suite.*

Three behaviours that each make sense alone and disagree with each other:

| | |
|---|---|
| `regen` (fleet pass) | covers **sleeved decks only** — 33 goldfish targets across the six with a paper lock |
| `regen --slug <bench deck>` | works fine, finds the targets, regenerates them |
| `test_goldfish_metrics_match_a_fresh_run` | covers **every non-archived deck**, bench included |

So a model-version bump stales `emiel-blink` and `meren-recursion`, the fleet
regen deliberately skips them, and the suite goes red on two decks the
documented workflow says not to rebuild automatically.

**The rule the fleet pass follows is right** (CLAUDE.md: *"Building it
automatically would manufacture artifacts for a list that will be different
tomorrow"*) — but it does not fit this case. These artifacts **already exist**;
regenerating one is not manufacturing it, and the test's own premise is that a
tracked artifact must match a fresh run. The archived decks are handled
correctly and consistently: `regen` skips them AND the freshness test skips them.
Bench decks are the gap — skipped by one and not the other.

Two honest fixes, and it is a policy call rather than a bug:

1. **Fleet regen covers an artifact that already exists**, wherever it lives,
   and keeps `BOOTSTRAP` (creating a missing one) restricted to sleeved decks.
   That is already the distinction `regen.is_pinned` was written to draw.
2. **The freshness test skips bench decks** the way it skips archived ones,
   accepting that a bench deck's figures may be stale.

(1) is the better answer — a stale tracked artifact is a published error whether
or not the deck is sleeved. Until it is decided, **regenerate bench decks by hand
after any model change**: `regen --slug emiel-blink --slug meren-recursion`.

## 9b. The axis-independence gate is failing, and it is not in the default suite

*Found 2026-09-21 by running the suite with the `fleet` marker included.*

`test_metric_hygiene.test_no_two_axes_measure_the_same_thing` is the check
CLAUDE.md describes — *"Adding a metric requires re-running the independence
check. Three magnitude axes shipped that were one axis at r = 0.92–0.98."* It
is over the line again on two pairs, against a `MAX_AXIS_CORRELATION` of 0.90:

```
damage_8 ~ hoard_10:  r=+0.91
hoard_10 ~ hoard_6:   r=+0.96
```

**Nothing has been reporting this.** `pyproject.toml` sets
`addopts = "-m 'not browser and not forge and not fleet'"`, so the gate is
excluded from `make test` AND from CI, by design and for time — the test's own
docstring says *"this is a gate you must ask for"*. Nobody has asked.

`hoard_6 ~ hoard_10` at 0.96 is the easy one to read: the same measure at two
turns is one measure, and a branch aimed at both gets two confirmations of one
fact. `damage_8 ~ hoard_10` at 0.91 is the interesting one and is the shape the
original finding had.

**This is a judgement about the metrics catalog, not a test fix.** Raising the
threshold would defeat the check; deleting an axis is a decision about what a
pilot may aim a branch at. `candidates.OBJECTIVE_AXES` currently offers 18, and
O3 above argues for ADDING one (drain) — which should be weighed against this.

Run it with `pytest -m fleet`.

**2026-10-05: one pair left, and the test is a STRICT xfail.** Re-read the day the
fleet tier (`make test-fleet`, `slow or fleet`) joined `prepush` and CI:
`hoard_10 ~ hoard_6` r=+0.93 (+0.96 on the code before Smothering Tithe's Treasure
was read); `damage_8 ~ hoard_10` is under the line. The xfail keeps the tier green
without hiding the finding — the day the catalog is decided and the pair separates,
the XPASS fails and this entry is closed with it.

## 9c. ~~`corpus-gates` is RED ON PURPOSE until Reality Fracture~~ — RESOLVED 2026-10-02

**Resolved by the Reality Fracture refresh, 2026-10-02.** The corpus went to
**34,955**, not the 35,156 below: Scryfall had since DROPPED 216 Alchemy `A-`
rebalances from its oracle bulk, and FRA added 268 new cards rather than the 461
its set page lists (that figure counts printings). Every tracked matrix, CardBERT's
included, was rebuilt at 34,955. The rest of this entry is the record as written.

*Decided 2026-09-22. Revisit after FRA releases 2026-10-02.*

The weekly `corpus-gates` job downloads a FRESH Scryfall corpus and runs the
gates a per-push job cannot reach. It is failing, and **all four failures are
one fact**: the corpus has moved and the tracked artifacts have not.

```
TestCardCountConsistency.test_projection_count      assert 34890 == 35156
TestCardCountConsistency.test_embeddings_bin_size   assert 17863680 == 17999872
…is_unit_norm_and_the_right_length[cardbert]        expected 35156 x 128 x 4
…is_unit_norm_and_the_right_length[function]        expected 35156 x 128 x 4
```

Every tracked matrix is at **34,890** — `projection_2d.json`, `embeddings.bin`,
`embeddings_ability.bin`, `embeddings_cardbert.bin`, all 17,863,680 bytes —
against a live Scryfall at **35,156**. Exactly 266 cards behind, and the other
3,239 tests in that job pass.

**This is the gate working.** It is not a bug in the artifacts, the pipeline or
the tests: it is the index-alignment invariant (`projection[i] == cards.csv[i]
== embeddings[i]`) correctly reporting that the corpus has drifted from what was
trained on.

### Why it is not being fixed today

**Reality Fracture releases 2026-10-02**, ten days out, and the standing rule is
*refresh after a set release, never during a Forge run*. A refresh now means a
retrain — the ability model is ~1h on MPS — and it would be superseded almost
immediately by FRA. So the honest move is to refresh once, after FRA, and take
the alignment forward in one step. `.claude/skills/refresh-corpus/SKILL.md` is
the runbook.

### THE RISK THIS ENTRY EXISTS TO MANAGE

A deliberate red is one bad habit away from an ignored red, and **this repo has
just spent four weeks proving it.** The `tests` workflow failed on every push
from 2026-08-25 to 2026-09-22 — 143 failures against 21 successes over its life
— and in that time the byte-diff determinism gate never ran once, because the
`Test` step short-circuited it. When it finally ran it caught the suite writing
into `data/decks/` on every run (see `docs/testing.md`). Nobody decided to
ignore CI; it just stopped meaning anything, one push at a time.

So this red is **scoped, dated and owned**, and it has a closing condition:

- **Scope.** ONLY `corpus-gates`, and only these four card-count assertions. The
  per-push `test` job is green and must stay green — that is the signal.
- **Close it by:** `manamap run --from download` after 2026-10-02, then commit
  the refreshed artifacts. The four assertions go green on their own; nothing
  needs editing.
- **If a FIFTH failure appears in this job, that is a real finding** and does not
  belong under this entry.

Do not raise the thresholds, do not mark the tests xfail, and do not add
`corpus-gates` to a list of jobs that are allowed to be red. The count check is
the only thing standing between a retrain and a silently misaligned index.

## 9d. The cache SAW every one of these and nobody was listening

*Filed 2026-09-22, and **corrected the same day**. The first version of this
entry said "no gate can see it" and proposed adding `goldfish_targets.json` to
the `deck-engine` cache inputs. **Both halves were wrong.** It is already an
input — `config.py`'s `deck-engine` block lists `deck:goldfish_targets.json`,
not optional — and the cache reports the edit correctly. Proved by experiment on
a deck sitting at HIT:*

```
$ # append " (probe)" to one target label, then:
$ manamap pilot cache-status gishath --routine deck-engine
MISS   deck-engine      deck-engineer+engine-critic engine.json
       inputs changed
       ~ data/decks/gishath/goldfish_targets.json modified
```

*I wrote a diagnosis from a symptom without testing the mechanism, which is the
failure this whole page exists to catch. The symptom was real; the cause was
not.*

### What is actually wrong

heliod's `engine.json` quoted two rates its own artifact no longer held —
0.733/0.520 against a live 0.785/0.571 — for a day. The declaration was repaired
on 2026-09-21 (`a38371a3`), fifteen hours after the model was written.

**And `cache-status` said MISS the entire time.** So did gishath's, sharknado's
and ur-dragon's, every one of them, for as long as anyone cares to look back.
The four were re-criticised on 2026-09-22 only because somebody read §2 and
decided to, not because anything escalated.

**A MISS IS ADVISORY, AND A STALE AGENT ARTIFACT LOOKS EXACTLY LIKE A FRESH
ONE.** That is the whole gap, and it is a reader problem rather than a detection
problem:

- A COMPUTED artifact stamps `meta.decklist_sha256` and `meta.model_version`,
  and `test_pilot_artifact_freshness.py` regenerates it and compares. Stale is
  a test failure.
- An AGENT artifact stamps nothing a reader sees. `engine.json` carries no
  freshness field at all. `deck-status` reports the cache's opinion only if you
  run it and read the routine rows; the deck page, the handbook and
  `engine-facts` all render the prose with no mark on it.

So the honest statement of the class is: **the bench detects agent-artifact
staleness and reports it in a place nobody is obliged to look**, exactly as CI
detected four weeks of failures and reported them in a place nobody was reading
(see this page's header).

### The fix I proposed is DEAD, and the measurement is the finding

The obvious move is "make the MISS a gate — if the cache says stale and the
artifact is tracked, fail". **Measured across the whole fleet before proposing
it, per this repo's oldest rule about validators, and it is not viable:**

```
        MISS  195
        N/A    43
        HIT    10
```

A gate on MISS fires **195 times** — one per deck-and-routine pair, out of the
14 static routines crossed with 14 decks. Every deck misses `deck-recon`,
`strategic-frame`, `pilot-notes`, `poh-procedures` and `deck-diagnosis`;
radagast alone misses eighteen. Most of it is legitimate and inert — charter
consolidations, decks that are broken down, prompt edits — and
`docs/agent-cost.md` already records the board as deliberately red fleet-wide
since 2026-08-19, clearing only as each routine next really spawns.

**So the signal is saturated, and that is the actual defect.** heliod's engine
model quoting superseded rates was a real staleness sitting inside 195 other
MISSes, indistinguishable from all of them. The cache was not silent; it was
shouting the same word about everything.

That also kills the softer version — surfacing the MISS on the handbook page —
because nearly every page would carry the warning, which is how a warning stops
being read. See this page's header for the four weeks of CI that proves it.

### What would actually help

- **Separate "an input this artifact QUOTES moved" from "a charter changed".**
  The cache already knows which input moved — it prints `~ <path> modified`. A
  MISS caused by `goldfish_targets.json` or `cards.json` is a content change the
  prose may now contradict; a MISS caused by `.claude/agents/*.md` is a process
  change that says nothing about whether the prose is still true. Only the first
  kind is worth a reader's attention, and it is a small fraction of 195.
- **Leave the cache alone.** It is correct, it is precise about causes, and the
  problem is entirely in how its output is aggregated and read.

### The one thing that genuinely has no detection

A figure quoted in one artifact that contradicts a NEIGHBOUR is not a staleness
problem and no sha can catch it. heliod's `strategic_frame.json` still carries
two sentences the engine model withdrew; sharknado's `notes[8]` contradicts its
own declaration's label, quoted inside the same file. Both were found by a
critic reading across artifacts, which is the only thing that does find them.
See §9e.

## 9e. A claim copied between artifacts, where only a reader can tell it is wrong

*Found 2026-09-22 by the engine critics. One instance FIXED at its root; the
class has no detection and probably cannot have one.*

### The instance, because it shows the shape

heliod's declaration carried this target label:

> *A body that can block a FLIER (39 of 53 eliminations came from the air;
> Kefnet needs seven cards in hand to block)*

**It was never a flying attribution.** The run record holds two separate fields:

```
eliminated_by  {giada-angels: 39, abaddon: 6, baylen-tokens: 8}   <- WHO
eliminated_how {damage: 53}                                        <- HOW
```

39 and 53 were read out of different fields and joined into a claim about
evasion. No seat's `eliminated_how` holds anything but `damage`, and the string
`flying` appears **zero times across all four of this deck's sim records**.

It had reached SEVEN artifacts, and the propagation path is worth knowing:
`goldfish_metrics.json`, `audit.json` and `info.json` copy the target label
VERBATIM, so one wrong label becomes four wrong artifacts the moment anything
regenerates. `strategic_frame.json` and `tutor_guide.json` then quote the label
in their own prose, and `engine.json` quoted it too.

**Fixed at the root.** The label now reads *"A body that can block the SEAT THAT
KILLS US (giada-angels took 39 of heliod's 53 damage eliminations in run
996adb84…)"*, with the correction and its evidence recorded in
`_label_corrections` inside the declaration. Verified first that a label edit is
figure-neutral — `any_of` drives the measurement, and re-running the goldfish
with the label altered returns byte-identical figures. `regen` then carried the
correction into all three derived artifacts.

### The misread has a TEMPLATE, and was applied twice

Not a one-off slip. The same splice was performed on a second run, and
`tutor_guide.json` reports the result as a correction to the first:

```
run 996adb84   eliminated_by[giada-angels] 39   eliminated_how {damage: 53}   -> "39 of 53 ... from the air"
run b0f44e4a   eliminated_by[giada-angels] 43   eliminated_how {damage: 61}   -> "43 of 61"
```

The recipe is `eliminated_by[<the seat that killed us most>]` over
`sum(eliminated_how.values())`, reported as an evasion rate. Whoever wrote the
second one was CORRECTING the first for staleness and reproduced the error
exactly, because the shape looked like a figure.

**The `eliminated_how` field is not broken and does work** — a third run on this
deck reads `{damage: 8, "life loss": 5}`, so it distinguishes causes properly.
It has simply never once said "flying", on any deck, in any run.

### The class, measured

A declaration label is prose that DERIVED ARTIFACTS COPY AND AUTHORED ONES
QUOTE. Swept across the fleet: **16 labels on 6 decks** carry a parenthetical
claim that also appears in an artifact no regeneration will fix —
`engine.json`, `strategic_frame.json`, `diagnosis.json`, `manual_prose.json`,
`poh_procedures.json`, `tutor_guide.json`, `log_annotations.json`.

Most are references rather than figures ("stack 004", "the turn-5-Ur-Dragon
hand") and are fine. The dangerous ones are numeric claims about a measurement,
because those read as evidence.

### Why no gate can catch this

Every staleness mechanism in the bench answers *"has an input changed?"* This
class is *"was the sentence ever true?"* — and the label, the derived copies and
the quoting prose all agreed with each other perfectly. Nothing was stale.
Everything was consistent. It was consistently wrong, from the first writing.

**The only thing that found it was a critic reading one artifact against
another**, which is exactly what `validate_engine.py`'s docstring says the
mechanical gate cannot do, and why the engineer ⇄ critic loop is not a
formality.

### What to do instead

- **Fix at the ROOT.** A label is the upstream copy; correcting the prose that
  quotes it while leaving the label alone guarantees the claim comes back on the
  next regeneration.
- **Record the correction where the claim lived.** `_label_corrections` in the
  declaration, naming what was wrong and the evidence. The next reader to meet
  the old sentence in an un-regenerated artifact can then resolve it.
- **A figure in a LABEL is a figure, and carries the same obligation as one in a
  report** — it must name where it was measured. This one said "the Forge
  record" and pointed at two fields that do not say what it claimed.

### Merged decision records: APPENDED TO, never rewritten

`archangel-v1` and `splendor-v2` are MERGED branches whose objectives cite the
false premise. A merged `branch.json` is a frozen decision — which list, which
report, which grade, accepted on a stated date — so rewriting the reasoning
would falsify the record of what was decided and why. That is a different act
from correcting a live claim.

Both now carry a `premise_corrections` entry beside the untouched decision: the
claim, the correction, the evidence, and whether the decision stands. A
programmatic check confirmed nothing but the new key moved, and
`validate-branch` passes on both.

The decisions do stand, and for reasons worth recording:

- **archangel-v1** — the card is sleeved and the case never rested on the
  premise. The objective's own text says the tax *"works whether or not the
  attacker flies"*, which is why it was argued as a third Propaganda beside
  Ghostly Prison. The seat fact that survives — giada-angels is what kills this
  deck — still points at the same card.
- **splendor-v2** — the premise supports a card that costs the branch NOTHING
  (Kefnet is already in the 99), so nothing was bought or cut on it. The
  objective is interaction affordability and is untouched.

`objective_history` was the wrong key for this and the validator says so: it
records a CHANGE of objective and errors on an entry naming the same axis.
Nothing changed here, which is the point.

### Still open on heliod

`strategic_frame.json` carries the flier claim twice as live prose and "all
twelve won" twice — both withdrawn from the engine model on evidence. It is
agent-authored, so hand-patching it would put a fresh claim under an old byline;
it needs a `strategy-researcher` MODE consult re-spawn. `engine-facts` surfaces
that prose to the deck page, so until then the page still renders both.

## 10. Branch hygiene

**Thirty-nine** branch directories exist (twenty-five when this was written).
**Eight are MERGED and still on disk**, unchanged — seven on zur-enchantress,
one on heliod (`archangel-v1`, merged into v1.2.1).

Every merged branch records its target as **`into_version_before: null`**, which
is why `branch_state` prints "merged … into the list after **VNone**" for all
eight. `base_version` is written correctly (9 on archangel-v1); the merge record
simply never fills the field it prints. Cosmetic today, wrong in an artifact
that exists to say what a change was measured against.

## 11. Two artifacts are held by retired agents — **RESOLVED 2026-09-13**

*`ISSUE_XFAIL` does not exist; `STALE_XFAIL` was EMPTY until 2026-10-05 and now holds edgar's `diagnosis.json` (stale by a model fix, not a defect). The magazine
renderer and its validators were deleted on 2026-09-13, so `considering.json`
and `issue.json` are no longer gated by anything and an xfail has nothing to
attach to. The permanent-xfail question this section posed — "a decision
deferred rather than made" — was answered by deleting the renderer, which is
the decision.*

*Below is the state as it stood.*

`STALE_XFAIL` and `ISSUE_XFAIL` in `tests/test_pilot_tracked_artifacts_validate.py`
carry three entries between them, all strict:

- `heliod/considering.json` — the Short List, part of the frozen magazine
  renderer whose editor was retired 2026-08-19
- `edgar-vampires/issue.json` — prose predating THE LOCK's 12 swaps
- `ur-dragon/issue.json` — quotes "31 lands" where the deck runs 36 copies;
  the copies-vs-entries defect, live in tracked prose

**There is no agent left to re-run for any of them.** The honest options are to
delete the artifacts or leave them marked. They are marked, which keeps the gate
live for the other seven decks — but it is a permanent xfail, and a permanent
xfail is a decision deferred rather than made.

Note that **both heliod entries came OFF this list on 2026-09-08** when the
rebuilt `engine.json` and `tutor_guide.json` XPASSed — the strict marker working
exactly as designed.

## 12. Fixed since the last sweep — do not re-investigate

Six bugs recorded during the PRD exploration were checked again today and five
are gone: `experiment`'s `KeyError: 'ci95_a'` on the final print; `experiment`
running a different pod profile from `simulate` (it reads `STANDARD_POD_PROFILE`
now); `_run_arm` having no timeout (it passes `per_job_cap`); the `manuals/p/`
three-writer collision (`build_page` was DELETED with the magazine renderer on
2026-09-13, so `poh` owns the path outright — this said "has no default output
any more", which was the state for eleven days); and `mulligan` being parsed then discarded (`mulligans_taken` and
`mulligan_kept` are both aggregated, with the London-mulligan derivation
recorded).

**One is still live:** `experiment` does not rotate seats. Both arms sit at
`Ai(1)` (`src/manamap/sim/experiment.py:416-417` — re-verified 2026-09-21), while `forge.py` rotates per job for
`simulate` and is careful to rotate the AI profiles alongside the decks. So an
A/B carries whatever seat-1 bias the table has, and the two commands are still
not measuring under the same conditions — a narrower version of the pod-profile
bug that was fixed.

## 13. Every Forge figure describes a deck that was replaced — **THE READER EXISTS (2026-09-29); the runs are still to be made**

*Resolved as a READER on 2026-09-29.* `deck-status`'s `sim` row now reads `N run(s), M on
the current list` and warns when M is zero (`deck_status.sim_run_describes`); `deck-info`
prints "measured on V10; deck is V12"; `simulate --list` labels each run with its version
and `NOT the current list`; `net-change` names the versions on both sides of a mismatch.
The condition itself — five sleeved decks with no run on the sleeved list — is not a
reader's to fix: it closes when the current-list campaign runs (the plan's Phase F). What
follows is the record of how it was found and reopened.


**Marked RESOLVED on 2026-09-12 for heliod, and the condition came straight
back — on five of the six sleeved decks.** That is the finding: this is not a
heliod problem that was fixed, it is what happens to every deck every time it is
sleeved at a new version, and nothing notices.

Measured 2026-09-21, each deck's `cards.json` sha against
`seats[0].decklist_sha256` on every run under `sim/`:

| deck | sleeved | runs | runs describing the sleeved list |
|---|---|---:|---:|
| goblin-storm | V1 | 4 | **4** |
| edgar-vampires | v1.1.1 | 9 | **0** |
| gishath | v1.1.0 | 3 | **0** |
| heliod | v1.4.0 | 4 | **0** |
| sharknado | v1.0.1 | 1 | **0** |
| ur-dragon | v1.3.0 | 4 | **0** |

Twenty-one Forge runs on the fleet, and **only goblin-storm's four describe the
list in its sleeves** — because goblin-storm is the one deck that has not
changed since V1. Every figure quoted for the other five is a true statement
about a list nobody is holding.

**Nothing here is wrong and nothing warns.** Each record names the list it
played (`seats[0].decklist_sha256`), which is exactly the honesty this bench is
built on; what is missing is a READER that joins the two. `deck-status` reports
stale ARTIFACTS and has no notion of a stale RUN, so a dossier prints a win rate
beside a version it does not belong to and says nothing.

**This is cheap to close and has been open twice.** The join is one comparison —
`sim_record.seats[0].decklist_sha256` against `cards.json`'s — and it has the
same shape as the freshness stamp every computed artifact already carries. Until
it exists, the rule from the first time round stands and is now fleet-wide: **a
Forge figure quoted for any deck but goblin-storm needs the version said out
loud beside it.**

*Below is the original heliod-only section, kept for the lesson and for how it
was found.*

The 120-game standard-pod run is dated 2026-09-07. `skies-v1` and
`archangel-v1` both merged on **2026-09-08**. The run's own record says which
list it played — `seats[0].decklist_sha256` is `decc32b0…` against a current
`214af30…` — and **Viseling, Iron Maiden and Ebony Owl Netsuke were all cut**
in that merge.

So the entire punisher axis argued over in two rounds of the engine loop, the
1,003-against-202 damage discrepancy, the 45% commander-removal rate, the
39-of-53 eliminations from the air, and the flip cross-tab
(23/85 against 4/35 — since RETRACTED, see §2) all describe **v1.0.0**, not the v1.2.1
list that is sleeved. `engine.json`, `diagnosis.json` and `strategic_frame.json`
all quote from it.

Nothing here is *wrong* — every figure is a true statement about the list it
measured, and the record names that list. What is missing is a reader who knows
that. The parser defect the punisher argument uncovered is entirely unaffected:
it is about attribution, not about which cards were in the deck, and it was
measured across 33 runs and 1,943 games.

**What unblocks it:** a Forge run on v1.2.1. Until then, a Forge figure quoted
for heliod needs the version said out loud beside it.

*How it was found:* the pilot, reading a claim about his own deck — "viseling was
pulled from the recent deck list". Two agent rounds and a fleet-wide parser sweep
had all reasoned about those three cards without one of them checking the list.

---

# Debt, gaps and opportunities

Not red, not blocking, and worth writing down before they are rediscovered.
Sections 1–14 above are things that FAIL; these are things that are merely
wrong, wasteful, or half-built. Added 2026-09-09 while rewriting the captain's
log — most were found by reading code adjacent to the change rather than by
looking for them, which is the usual way.

| # | what | where | why it matters |
|---|---|---|---|
| D1 | **A backfilled game is stamped with TODAY's decklist** | `deck_notes.append_entry` — `--at` overrides the date, never the sha | ur-dragon entry 004 was played 3 Sep on V3 and joins to V4. The log-to-version join is by sha, so a correctly-logged game attaches to the wrong list. Now VISIBLE in `captains_log.read_meta`, which is how it was confirmed |
| D1a | **A backfilled entry can claim a list it was never played on — and gishath proves it** | `deck_notes.append_entry`; `data/decks/gishath/log.jsonl` entry 001 | The game was played 2026-08-28 and logged on 09-01, so `--at` set the date and stamped the CURRENT sha. That sha **matches `decklist.txt` exactly today**, and the note says the game was won by drawing **Enlarge — which has never appeared in any committed version of the list.** So the entry asserts it was played on a deck it demonstrably was not. Found by the `debrief` agent, not by any check. **CONFIRMED BY THE PILOT 2026-09-09: the paper deck has Enlarge and he won with it.** So the tracked 99 differs from the sleeved deck by at least one card in each direction — the repo list is 100 cards WITHOUT Enlarge, so something in it is not in paper either. Every artifact under `gishath/` is computed against a list he does not play. Needs `check-in`, exactly like ur-dragon |
| D2 | **`supplementals` is silently dropped by the merge** | `merge_captains_log._sections` whitelists `SECTION_KEYS`, which never contained it | The validator and the renderer both handle the key; the merge cannot deliver it. Latent — no deck has a second game by one deck on one night yet |
| ~~D3~~ | ~~`stations_for_deck` is built, tested, and consumed by nothing~~ **DELETED 2026-09-09** with the register that needed it | `captains_log.py:254`, `STATION_ROLES`, `UNSTATIONED_ROLES` | Its docstring promises "the validator holds it to this roster" and no code calls it. The equivalent guard IS implemented for `validate_debrief`. Dead weight or an unfinished check — decide which |
| D4 | **Two POH sections are registered with no renderer** | `poh_spec.SECTIONS` declares **TEN** (§0–§9); `poh.RENDERERS` holds **seven**, and §0 front-matter renders through the page shell, so **eight of ten** appear | §8 `matchups` and §9 `appendices` have never rendered on any deck since the book shipped 2026-09-02, and `validate-poh` has printed `NOTE section(s) not rendered: 8, 9` on every deck ever since. "Seven of nine" was wrong in both numbers. **It is a RENDERER gap, not a data gap** — edgar has a full `matchups` key in `manual_prose.json` and eleven passing stacks, and still stops at §7; that distinction cost an hour on 2026-09-21 when the missing pages were read as missing prose and agent passes were nearly spent refreshing copy that would render nowhere |
| D5 | **`compose` computes the log-to-version join and discards it** | `deck_info.compose` calls `deck_versions.report(slug)` and keeps only `current_version` and a count | Per-version records exist inside that call. `info.record` is a flat all-time roll-up, so the dossier cannot say "3–1 on the current list" without recomputing |
| D6 | **Game-derived prose renders with no version predicate** | `deck-view.js logPanel`, and `build_page.render_debrief` in the frozen renderer | Every night renders regardless of which list it was played on, while versions, diagnoses, sims and experiments all carry staleness. The join (`versionOfSha`) is right there and unused |
| D7 | **`agent_cache._SHA_MEMO` never evicts** | `agent_cache.py:64` — keyed `(path, mtime, size)`, `if key not in _SHA_MEMO` | Fine in a CLI process that exits in seconds; an unbounded leak in `manamap serve`, which Sven now keeps alive for days. Every other memo in the repo replaces on signature change |
| ~~D8~~ | ~~CLAUDE.md's deck-page section order is stale~~ **FIXED 2026-09-09** | `CLAUDE.md` ~line 155 | It listed "case file / log / next / status …" against a page that had been reorganised into the nine-section dossier. Now names the nine and notes that a test locks the JS to `page_spec` — the prose was the only unlocked copy |

## The thing that worked: the paper lock refused to lie

Worth recording beside D1a, because it is the system behaving correctly under a
condition nobody designed for.

gishath's tracked decklist does not match the deck the pilot owns. Twenty-odd
artifacts are computed from it. And yet nothing in the repo *claims* the two
match — because `deck_versions.paper` is absent on gishath, and the paper lock
is the ONE assertion that the tracked 99 is the cardboard 99. Nobody had made
it, so nothing was lying.

`docs/data-artifacts.md` says why the lock exists: it "is a fact about cardboard"
that "no artifact can derive". This is the case that proves it. The lock is not
a convenience for the rack; it is the only place the repo can be wrong about
reality, which is exactly why it is authored and why `deck-state` withdraws it
rather than letting it drift.

What DID assert something false was the log entry's `decklist_sha256`, stamped
by a backfill — see D1a. The difference between the two is instructive: the lock
is a claim a human makes on purpose, and the sha is a claim a command makes on
that human's behalf, silently, at the wrong moment.

## O2 — A pod deck's best cards are graded at one-third, and no axis grades them at all

Found on zur-enchantress 2026-09-09, while trying to settle its list.

**The under-credit.** `goldfish` tracks ONE opponent at 40 life, and says so at
`goldfish.py:1123`: *"'target opponent loses that much' credits the full amount
and 'each opponent loses N' credits N — the other seats' losses are real but do
not help kill the one being tracked."* That is honest and deliberate. The
consequence for CARD CHOICE is not recorded anywhere, and it is sharp:

| clause | model credits | worth at the pilot's four-player table |
|---|---|---|
| `target opponent loses that much life` | full | full, against ONE seat |
| `each opponent loses N life` | N | **3N** |

zur-enchantress runs **eight** each-opponent drain sources (Balemurk Leech,
Bastion of Remembrance, Grim Guardian, Marauding Blight-Priest, Northern Air
Temple, Sanctum of Stone Fangs, The Meathook Massacre, Underworld Coinsmith)
against **two** target-opponent ones (Vito, Enduring Tenacity). The deck is
already four-fifths built on the kind that scales to a pod, and every one of
those eight is graded at a third of its table value. A branch that trades an
each-opponent source for anything else measures as neutral-or-better when it is
strictly worse at the table — `oil-v1` does exactly that, cutting Sanctum of
Stone Fangs and Northern Air Temple for mana rocks.

This is the same SHAPE as the bug the drain pillar already fixed once. The
comment at `goldfish.py:1118` records it: `kill_by_turn_rate` was combat-only,
so *"any change trading a body for a drain effect could ONLY ever measure as a
loss"*. The pillar is read now; its POD SCALING still is not.

**Not proposing a 3x multiplier.** An authored constant applied to a headline is
exactly what the engine-lift deletion was about. The honest fix is to REPORT the
split — how much of `mean_cumulative_drain_by_turn` comes from each-opponent
sources — and let the pilot read the pair, the same way `commander_ability_band`
reports a ceiling and a floor rather than picking one.

**And the corpus says there is no card-shaped way out.** A sweep of all 34,900
oracle cards for `each opponent loses that much life` returns THREE: Vizkopa
Guildmage, Caustic Bronco, Lulu. Only the Guildmage ties it to lifegain, and it
is an ACTIVATION — which `simulate` shows this deck's pilot never presses
(median 0 activations across 60 games). Sanguine Bond, Vito and Defiant
Bloodlord all read `target opponent`. Full-amount table-wide lifegain drain
essentially does not exist, so a pod drain plan is built by COUNTING
each-opponent triggers, not by finding a better payoff.

## O3 — The deck's own win condition has no objective axis

`candidates.OBJECTIVE_AXES` offers 13 axes: combat (`kill_by_*`, `damage_8`,
`board_power_6`), mana, steam and treasure. **There is no drain axis**, and
`diagnostic.run()`'s `output` block carries no drain series for one to read.

So on a deck whose drain is 16.77 of ~37 damage by turn ten and fires in 84.7%
of games, every branch objective has to be stated in combat. Twenty-two branches
on zur-enchantress were, and `simulate` says that deck deals a MEDIAN OF 2
combat damage and has never once reached 21 commander damage in 39 games.

`candidates.py` already argues the case for adding this, for `extra_cards_8`:
*"a correlated measure is a perfectly good thing to aim at even when it is a
useless thing to sort by... the pilot says 'draw more cards' and means it."* The
pilot says "drain the table" and means it. An axis is AIMABLE without being
RANKABLE, and this one would live in `OBJECTIVE_AXES` alone.

`kill_by_turn` DOES count drain (`opponent_life` is one pool that both `dealt`
and `drained` reduce), so the newer branches were graded fairly — but on a
BINARY at a fixed turn, for a deck that survives to global turn 34. `damage_8`
is combat-only and blind to 45% of this deck's output.

## O4 — `net_change.json` records neither the model nor the champion it measured against

It stamps the branch's own `decklist_sha256` and nothing else. It does NOT stamp
`meta.model_version`, which `goldfish.model_version()` computes and
`model_staleness.py` exists to check, and it does NOT stamp the champion's sha.

Twenty-two of them exist on zur-enchantress, written across three days during
which the goldfish model demonstrably changed. Their champion columns are
byte-identical, which is good evidence they were all re-measured against the
same list — but NOTHING IN THE FILE SAYS SO, and the next reader has to infer it
from a coincidence. Two lines in `net_change.build` close it.

## O5 — A colour's target can jump 14 sources because a rounding boundary moved

`manabase.effective_pips` returns "the heaviest pip requirement that at least
`PIP_WEIGHT_QUORUM` of that colour's cards share", with the threshold computed as
`ceil(n * 0.2)`. That makes the reported target a STEP FUNCTION of the number of
cards in a colour, and the step can be crossed by a card that has nothing to do
with the requirement.

Measured on zur-enchantress/drain-v1, 2026-09-09. The branch cuts The Spirit
Oasis — a `{2}{U}` Shrine, one blue pip — and touches no other blue card:

```
                blue cards   threshold      3 UU cards meet it?   effective_pips
champion            16       ceil(16*.2)=4          no                  1
drain-v1            15       ceil(15*.2)=3          yes                 2
```

Reported consequence: U target `22 -> 36`, gap `-1 -> -15`, on-curve
`0.895 -> 0.610`, and `net-change` printed **"colour sources went backwards"**
as a paid cost of the branch.

**Nothing about blue castability changed.** The same three UU cards —
Counterspell, Muddle the Mixture, Enduring Curiosity — sit in both lists and are
exactly as hard to cast. The branch's 0.610 is the HONEST figure for them; the
champion's 0.895 was reporting the single-pip case on a deck that contains UU
cards, and has been doing so all along.

Two separable problems, and the second is the worse one:

1. A branch can be charged for a regression it did not cause, and a pilot reading
   "colour sources went backwards, U gap -1 -> -15" has no way to tell this from
   a real one. `net-change` should say WHICH card set `effective_pips` and note
   when the quorum threshold moved between the two arms.
2. A deck sitting just under the quorum reports the easy colour requirement and
   hides the hard one. zur-enchantress has been reporting blue at 0.895 while its
   counterspells sit at 0.610. That is not a branch problem at all — it is the
   CHAMPION's figure being optimistic, found only because a branch tipped it.

The quorum itself is defensible: one `{U}{U}` card in a 40-card blue deck should
not size the whole manabase. A step function with no reported provenance is the
part that is not.

## O6 — Two thirds of a deck's card draw can be invisible to the metric that grades card draw

zur-enchantress, 2026-09-09. `goldfish_metrics.meta.card_advantage` reads:

```
cards_that_draw: 12   modelled: 4
not modelled:  Black Market Connections · Dawn of Hope · Enduring Curiosity
               Lunar Convocation · Mesa Enchantress · Mystic Remora
               Rhystic Study · Tocasia's Welcome
```

The file states this honestly and names the cards, which is the repo working. What
is NOT stated anywhere is the consequence: `extra_cards_8` — a legal branch
objective, and a row `net-change` prints as a paid cost — is computed over the
four cards the model can price, on a deck whose card advantage is twelve cards
deep. Three branch iterations were partly steered by that row before anyone
checked what it covered, and the two conclusions drawn from it were both wrong:

- drain-v3/v4 "lost draw by cutting token-makers, because Enduring Curiosity
  draws on combat damage". Enduring Curiosity is UNMODELLED. Whatever moved that
  row, it was not that.
- drain-v5 added Mesa Enchantress — the single most-included card in the meta at
  72.6% — to fix the draw hole, and the row went DOWN. Mesa Enchantress is
  UNMODELLED. The add was worth zero to the measurement by construction.

**The fix is not to model everything.** It is that a row whose coverage is 4 of
12 must say so where it is printed. `net-change` already carries `limits` and
`blind_spots`; the per-deck coverage fraction belongs in them, and `deck-branch
new` should refuse — or at least warn on — an `extra_cards_8` objective on a deck
whose modelled fraction is below some line. The same question should be asked of
every other axis: `damage_8` is combat-only on a deck that drains, which is the
same defect in a different channel (O3).

### FIXED 2026-09-09 — and the narrow diagnosis was wrong

The first theory was that Mesa Enchantress's "you may draw a card" tripped
`_DRAW_CONDITIONAL_RE`, which rejects "you may". **Deleting "you may" from the
oracle text and re-profiling still read nothing.** There was no cast-trigger
channel in the file at all: not the ETB pattern (needs "enters"), not the
recurring one (needs an upkeep), not the arrival one (needs "you control …
enters"), and not the spell one, which only runs on instants and sorceries.

`_CAST_DRAW_RE` now reads the family. Sweep: 68 cards, and **only 23 are
modelled** — the four gates whose spells are permanents, so this model sees
every cast of them. `(any)`, `noncreature` and `instant or sorcery` are refused
DESPITE trivial regexes, because this model casts few instants and would
under-report those engines by an unknown amount; `legendary`, `historic` and
twelve tribal or mechanic gates are refused because a type line does not settle
them. An absent figure beats a wrong one.

`cast_draw` went into the casting predicate in the same commit, which is the
rule this file has broken six times.

Fleet impact, measured rather than assumed: **zero live decks.** The only card
the tracked fleet held was Beast Whisperer in radagast, which is `broken-down`
and correctly not measured — the first sweep counted it anyway, which is its own
small lesson about using `common.deck_is_apart`.

### The narrower thing underneath it

Mesa Enchantress is unmodelled for one clause: it says "you may draw a card", and
`_DRAW_CONDITIONAL_RE` treats a bare "you may" identically to "you may pay {2}.
If you do, draw a card". A corpus sweep of `you may draw`:

```
 80 cards  the draw is FREE and unconditional in its own sentence
 60 cards  the same sentence carries a real cost or gate — correctly unmodelled
```

So the rule is over-conservative on 80 cards. Most of those 80 trigger on things
this model does not simulate anyway (combat damage, being targeted, blocking,
creatures dying), so widening it would change little — EXCEPT where the trigger
IS simulated, and "whenever you cast an enchantment spell" on a 44-enchantment
deck is exactly that case. NOT changed here: it is a real widening, it needs its
own measurement across the fleet, and this session had already changed the model
once.

## O7 — An aborted run is returned as a run

`forge.list_runs` globs `sim/*.json` and applies **no guard at all**. A record
whose `nonzero_exit_jobs` is 4 and whose `games_completed` is 77 of a requested
120 comes back looking exactly like a finished one, and consumers that read
`summary.win_rate` — which IS populated on a partial — get a figure with no
signal that the run was killed.

Found 2026-09-09 by killing a 120-game run on zur-enchantress@drain-v2 at 77
games. Two things saved it from being quoted:

- The **writer is honest**. It set `games_requested` 120 against
  `games_completed` 77, `nonzero_exit_jobs` 4, `summary.games` null, and
  crucially `win_rate_ci95` **null** — it declined to compute an interval on a
  partial sample, which is the right call and the reason a careful reader would
  notice.
- The record was quarantined by hand before anything read it.

Neither is a control. The gap is in the READER:

1. `list_runs` should carry a `complete` flag, or filter, or at minimum surface
   `games_completed`/`games_requested` to every caller.
2. `summary.win_rate` on an incomplete run is the same defect as
   `win_rate_ci95` would have been, one field over. If the interval is withheld
   for being unsound, the rate it centres on is unsound too. **Absent means
   absent** — that rule already exists in this repo and this field breaks it.
3. **The run id lies.** The filename says `n120` and the run is 77 games. A run
   id is the most-quoted string in this subsystem — it appears in every report,
   every `--analyze` invocation and every commit message — and this one is false
   on its face. The id is fixed at launch from the REQUESTED n, so any killed or
   crashed run inherits a wrong name.

The partial figures are preserved in the quarantine's `WHY.md` rather than
deleted, with the reason they are not a result: the convergence trace fell
monotonically from 0.250 at n=20 to 0.134 at n=67, so stopping early would have
flattered the deck by seven points. That is optional stopping, and it is the
failure mode `sim-progress` was written to refuse.

## O1 — You are paying for games that produce no decision (and the clock experiment has already run)

Regenerating every dossier surfaced the clock-out rate, which nothing had ever
put in one place. **A clock-out has no winner and is excluded from the rate,
correctly. It is not excluded from the wall clock.**

That matters wherever a sample size is quoted: the power arithmetic says ~329
games per arm to resolve a 0.10 difference, and at a 10% clock-out rate that is
~366 games to PLAY. Any estimate that multiplies decided games by the per-game
clock is short by that fraction.

### The comparison this section said nobody had run

*Added 2026-09-21.* This closed with *"raising `-c` might convert clock-outs into
decisions, or might just make each one cost longer. Nobody has run that
comparison, and it is cheap."* **It has been run** — not deliberately, but
`SIM_GAME_CLOCK_SECONDS` moved 300 → 600 and the fleet now holds runs at both,
so the answer is sitting in the tracked records and costs nothing to read:

| clock | clock-outs | games | rate |
|---|---:|---:|---:|
| `-c300` | 118 | 889 | **13.3%** |
| `-c600` | 119 | 1,232 | **9.7%** |

Per deck, where both exist:

| deck | `-c300` | `-c600` |
|---|---:|---:|
| ur-dragon | 14% | **5%** |
| goblin-storm | 10% | **7%** |
| edgar-vampires | 15% | **11%** |
| heliod | 15% | 13% |
| gishath | 10% | 10% |

**Doubling the clock roughly halves the clock-out rate on the decks where it
moves at all, and never raises it.** Read it as evidence, not as the
experiment: these are not seed-matched arms, the `-c300` and `-c600` runs are
against different pods and different list versions, and gishath's 20 games at
300 cannot say anything. What it does settle is the direction — the "or might
just make each one cost longer" branch is not what the data looks like — and it
says the controlled version is worth running rather than speculated about.

**The lesson is the one this page keeps relearning.** A question filed as "cheap,
and nobody has run it" sat open for twelve days while the answer accumulated in
`sim/` as a side effect of an unrelated config change. Nothing joins a filed
question to the data that would close it; §8's sixty undispatched open questions
are the same gap at a different scale.

## What is NOT on this page

- **`make test-browser`** is a local pre-push gate and is deliberately outside
  CI. It is not covered by the counts here.
- **hapatra and yawgmoth-swarm** are archived as broken down for parts
  (2026-09-08). Their artifacts sit at a model version four changes old, and
  that is correct — regenerating a deck that no longer physically exists
  manufactures figures about a pile of cards. `regen` skips them by design.
- **radagast and sisay are NOT live** — radagast is `broken-down` and sisay is
  `retired`, which §5 of this same page had already corrected on 2026-09-08
  while this bullet went on saying otherwise. One file contradicting itself
  thirteen days apart is the clearest argument there is for re-deriving a fleet
  table rather than editing it.

  The half that IS still true: `regen --slug` reports "nothing to regenerate —
  no tracked artifacts matched" for both. Their `goldfish_metrics.json` is
  tracked but no stage claims them, so a model change leaves them silently
  stale. No test fails on it. Same shape as the gap `regen.BOOTSTRAP` was
  written for, one rung down — but on two archived decks, so it is worth
  closing for the NEXT deck that lands in this state rather than for these.

## 14. Every lifted board predating 2026-09-28 was reconstructed by buggy code — **NO LIVE DECK IS EXPOSED; THE GATE EXISTS (2026-09-30)**

*The gate this section said was missing exists.* `validate-lift` re-lifts every committed
scenario from its own cut where the logs are and diffs the canonical boards; `validate-stack`
carries the result as a NOTE. Swept on landing: goblin-storm 011 and 012 match their fresh
lifts; 007 and 010 (checker `fail`) note the card the old bridge dropped — 010 names seat 2's
Lord of Extinction, the exact case; 008 and 009 (never resolved) FAIL with their diffs and
await a re-lift; radagast 008 (checker `pass`, a deck in a pile) notes the 11-against-7
creature count below. What follows is the record of how it was found.


**NOTHING FAILS ON THIS, and after scoping it to live decks there is nothing to
fix.** Recorded because the reasoning is worth keeping and because the missing gate
is real.

`bridge.py` was omitting permanents in seven ways; six are fixed
(`docs/gotchas-bench.md` → *The pilot loop found six reconstruction defects*, plus
the seventh: permanents that enter without being cast). Every scenario lifted
before 2026-09-28 was reconstructed by that code.

**Scoped to the fleet's lifecycle, the exposure is ZERO.** Six lifted scenarios
exist:

| deck | lifecycle | scenario | checker |
|---|---|---|---|
| goblin-storm | live | 007 | `fail` — publishes nothing |
| goblin-storm | live | 008, 009 | superseded by 010, 011 |
| goblin-storm | live | 010, 011 | `fail`, lifted AFTER the fixes |
| radagast | **broken-down** | 008 | `pass` — **excluded** |

`build-index` publishes only PASSING stacks, so the only lifted artifact carrying a
✓ is radagast's — and radagast has been **broken down for parts since 2026-08-21**.
Its play/measure loop is closed and its artifacts stay as published. **An archived
deck is out of scope for this and for any re-verification.**

For the record of what the bug WOULD have cost had the deck been live: re-lifting
radagast/008's board from its own run
(`edgar-vampires-vs-yawgmoth-swarm-vs-heliod-n8-dfd75e54`, game 1, turn 33,
identified by matching life totals 12 / 43 / 16 / 13) gives our seat **11 creatures
against the 7 its ✓ was resolved with**, and seat-2 **5 against 2**. Seven creatures
missing from a board carrying a verified line. Not being fixed; the deck is apart.

**THE GATE THIS STILL WANTS, and it is the real lesson.** `validate-stack` checks
the citation contract — every step cited, every rule real, every quote verbatim —
and passed all seven defective boards. **Nothing checks whether the board a
scenario describes is the board the game had.** A `sim-scenario` artifact records
its run, game, turn and step, so comparing it against a fresh lift of the same cut
is mechanical — the same freshness test every other tracked artifact already has.
It would have caught all seven defects on the day each was written, and it is the
one thing that would stop an eighth.

## 15. The graveyard in a lifted board is battlefield deaths only (2026-09-28)

`parse.py` emits zone events for `Battlefield -> Graveyard` and
`Battlefield -> Exile` and nothing else, so **a card MILLED or DISCARDED into the
graveyard never becomes an event.** On a graveyard deck the real graveyard is large
and the lift's is nearly empty.

It is load-bearing, not cosmetic: a characteristic-defining power counts cards
there. Splinterfright is `*/*` where `*` is the creature cards in its controller's
graveyard, so the lift's list makes it `0/0` and already dead by state-based
action. A checker reading stack 010 found this and declined to resolve it; a later
pass measured the creature at **5/5** from the damage lines, so the log DOES carry
the value — just not where the bridge looks.

**Documented rather than fixed.** The bridge now sets `graveyard_is_a_floor: true`
with a reason and adds a board-level note whenever a `*/*` creature is present,
saying its size is unknown and must not be computed from the artifact. That keeps a
resolver from a wrong inference but does not give it the right number.

**Who unblocks it:** teach `parse.py` to emit mill and discard zone events. It
feeds the whole analysis layer, so it needs its own sweep and its own gate — which
is why it was not done in the same session that found it.

## 16. `test_the_fact_cache_returns_the_same_bytes_and_says_it_cached` flakes under `-n auto` (2026-09-28)

**Intermittent, pre-existing, and the cache is not the thing that is wrong.**

    assert first["cached"] is False and second["cached"] is True
    E   assert (False is False and False is True)

`FactCache` is keyed on a SIGNATURE OF THE DIRECTORY the answer depended on
(`sven/cache.py`: "Coarse on purpose … directory signatures are boring and cannot
lie"), so ANY write inside `data/decks/<slug>/` evicts it. Under `-n auto` another
worker writes into `data/decks/` between this test's two calls — the suite doing
that is already recorded, it is what the byte-diff determinism gate caught on CI's
first green run — the signature moves, and the second call correctly MISSES.

Observed once in a full `make test` on 2026-09-28. In the same session it passed a
full run an hour earlier, passes in isolation, and passes under `-n auto` when its
own file is run alone. Nothing in that session touched `sven/`.

**So the cache is right and the test's assumption is wrong**: it assumes a stable
signature across two calls while sharing a mutable tree with other workers.

**Who unblocks it:** either isolate the test (point `SVEN_CACHE_DIR` and the deck
root at a tmp copy, so no other worker can move the signature) or assert the
CONTRACT rather than the outcome — same bytes both times, and `cached` true only
when the signature did not move. Do NOT relax it to `cached in (True, False)`;
that deletes the only thing it checks.


## 17. The null is plain-harness, and the whole fleet is now overridden (2026-09-30)

`pods.calibration` counts only runs with no `card_overrides` sha — the right rule when
overrides were eleven targeting hints on one deck, and the wrong one now that
`data/forge_overrides/unflag.txt` removes `AI:RemoveDeck:All` from 23 cards across the
fleet (the AI never cast them; `docs/gotchas-bench.md`, the RemoveDeck entry). Every run
since carries `-ov8bf04cfc`, none of them will ever enter a null, and `net-change` reads
each against a 0.233 measured under an instrument that no longer runs. No test fails:
the exclusion is deliberate and documented in `pods.py`. What closes it: (a) re-measure
standard-v3, pod-1 and pod-2 under `8bf04cfcdb21` — the calibration campaign, the
pilot's act to plan; (b) `pods.calibration` buckets by harness sha and reports the null
FOR THE HARNESS ASKED, with the plain one kept for the records that were made under it.

**2026-10-21, worse and clearer.** The seat audit (`forge-seat-audit`) found `standard-v3`'s
own seats carrying `AI:RemoveDeck:All` cards — sythis seven (its ramp enchantments), jarad
four, abaddon two — so the plain-harness null was measured on a table whose seats could not
cast their own ramp; the 0.292 null describes an instrument nobody wants back. All are
unflagged now (sha `b8e1e37eadd9`), every table needs overrides to be playable at all, and
(b) is the only honest resolution: a null per harness sha, pooled from runs under THAT sha,
and "no null yet" said out loud until the first runs land.

## 18. An `experiment` or `campaign` record never reaches `net_change.forge` (2026-09-30)

`net_change._forge` globs `data/decks/<slug>/sim/*.json` and
`branches/<b>/sim/*.json`; `experiment.run` writes `experiments/<eid>.json`
(`EXP_DIR`), and nothing in `net_change.py` or `decisions.py` reads it. So a branch
objective is graded only from `simulate` runs of each arm — which is how the drain-v1
campaign is run (both arms through `simulate`, the branch arm as `<slug>@<branch>`) —
and an A/B that `experiment` or `campaign` played, however powered, counts for nothing
in the branch's `net_change.json`. Two smaller holes beside it: `campaign.validate`
refuses any primary endpoint but `win_rate`, so a mean axis (`forge.drain_dealt`) cannot
be a campaign's objective; and the campaign fingerprint carries the pod and the
overrides sha but not the AI profile or the patch-set sha, two of the four bucket axes
`net_change.forge` keys on. The fix is a reader in `_rows_for_public` that admits an
experiment arm by its `decklist_sha256` under the same four-tuple, with a test and a
`docs/simulation.md` line; not built for the campaign because `simulate` answers it.


## 19. Two Forge AI shapes the drain-v1 arm measured as floors, unpatched (2026-10-01)

- ~~**A pay-X-life sweep never fires.**~~ **FIXED 2026-10-01, patch set 9473cf359146.**
  Toxic Deluge is `SP$ PumpAll | Cost$ 2 B PayLife<X>` with `SVar:X:Count$xPaid` and no
  `IsCurse$`, so `PumpAllAi` read a −X/−X as a pump of our own creatures and, even in its
  curse branch, priced X at 0 before the life was paid. The `PumpAllAi` patch chooses X by
  walking every value the cost can pay and keeping the one that clears the most opposing
  value net of ours (the engine's own `evaluateCreatureList`), requires a positive margin so
  a symmetric sweeper does not trade evenly, holds back a life reserve, and reads `curse` as
  `sa.isCurse() || defense < 0` — a negative `NumDef` is a sweeper whatever the script says.
  MEASURED on an 8-game shell: **cast 4 times across 7 drawn games, against 0 across 4
  before.** No `ability_params` IsCurse hint was needed in the end; the `defense < 0` read
  covers it for every card of the shape rather than one card at a time.

  **It changed the TABLE, not only our decks.** jarad-graveyard, a standard-v3 seat, runs
  Toxic Deluge. Every figure measured at the old patch set is therefore void for comparison
  against a run at the new one, which is what the four-tuple bucketing already enforces —
  but the champion's own numbers may MOVE with no change to its list, and a threshold chosen
  against the old reading has to be re-read before it grades anything.
- **A cheap do-nothing-now permanent is cast late.** Bastion of Remembrance, Anointed
  Procession, Sanguine Bond and Caretaker's Talent sit castable for 30–48 own turns a run
  and are cast behind every creature in hand (`PermanentAi`). **There is no hint for this**,
  read from the 2.0.14 source on 2026-10-01: `AICastPreference` is entirely DON'T-CAST
  conditions — `MustHaveInHand`, `MaxControlled[Globally|WithoutOppAuras]`,
  `NumManaSources[NextTurn]`, `Never/AlwaysCastIfLife{Below,Above}`, `OnlyFromZone`, used by
  nine cards in the whole corpus — so it can DELAY a cast and never hasten one. The only
  remedies are a patch to the AI's spell ORDERING (`AiController`'s choice among castable
  spells, which changes play for every deck and every pod seat — not attempted) or accepting
  the lateness and reading such a card as a floor. `forge-cast-check` reports the shape as
  CAST-LATE and names the class; the earlier claim in this entry that a hint existed was
  wrong and is corrected here rather than deleted.

  A THIRD LIMIT: **the shell cannot prove a COMBAT-GATED trigger.** Shared Animosity read
  PLAYED (cast in every shell it was drawn in) with `triggered` 0, and the cause is that our
  seat declared ZERO attacks in the shell — the filler is the deck's cheapest spells against
  one opposing board and the AI never swings. So for a card whose payoff is on attack, the
  gate answers only "will the AI cast it", and whether it DOES anything is read in the pod
  arm against `first_attack_turn` and `combat_damage_dealt_to_players`. The `triggered`
  column is evidence when it is non-zero and silent when it is zero on a combat trigger.

  A SECOND LIMIT, measured the same day: the two-seat shell UNDERSTATES lateness. Bastion of
  Remembrance read PLAYED in its 8-game shell (cast in 3 of 4 drawn games, 2 castable-uncast
  turns) and CAST-LATE in the 200-game pod arm (19 casts across 37 in-hand games, 72
  castable turns) — fewer competing spells in hand, so it gets cast. The gate catches HELD
  reliably and CAST-LATE only sometimes; the class tag from the script catches the rest.


## 20. ~~THE BOARD IS RED: goblin-storm's diagnosis.json fails its validator~~ — RESOLVED 2026-10-05

**Resolved by the re-diagnosis of 2026-10-05**, which passed `validate-diagnosis` and the skeptic at
iteration 3 (`849343a4`). The entry as written:


This page's whole premise is that `make test-fresh` is green, so what is wrong here is what no
test fails on. That premise does not hold right now, and this entry is here so the exception is
recorded rather than discovered.

`tests/test_pilot_tracked_artifacts_validate.py::test_tracked_artifact_passes_its_validator[goblin-storm/diagnosis.json]`
fails with two errors:

```
- axes[12] (consistency): measured.value = 0.9, but deck-audit computes 0.909
  — the diagnosis must carry the audit's figure, not its own
- cut_candidates[2] (Goblin Burrows): cutting this card touches checker-passed stack(s) 012,
  but orphans_stack says []. A verified line resting on a card the cut list proposes must be
  priced, not omitted
```

**It is NOT caused by the 2026-10-01 harness and metric work.** Checked rather than assumed: the
test fails identically at `25b5f110`, the last commit before that session's changes.

The two halves want different fixes and only one of them is mechanical. The **0.9 against 0.909**
is a figure the diagnosis is supposed to copy from `deck-audit`, so either the audit moved under
it (a model change, which would make the whole diagnosis stale and wants the doctor re-run) or
the figure was rounded when it was written. Decide which before touching it — patching the number
makes the gate pass either way, and if the audit moved then every other figure in the file is
suspect too, which a passing gate would then hide. The **orphaned stack** is the doctor's own
judgement: stack 012 is checker-passed and rests on Goblin Burrows, and what cutting it costs is
the kind of claim `validate-diagnosis` exists to force someone to make. That is a
`/diagnose-deck` run, not an edit.

Neither is urgent — goblin-storm is not in anyone's sleeves and the failure describes a stale
artifact rather than a wrong measurement reaching a reader. What is urgent is not forgetting that
the suite is not green, because every other entry on this page is written as though it is.


## 21. sharknado's branch artifacts are stale behind a DECLARATION change — RESOLVED; its agent artifacts are not

**The branch half is resolved**: every sharknado branch's `net_change.json` and goldfish figures
pass freshness in the fleet tier (CI green 2026-10-05). **What is still stale is the agent half**:
`deck-status sharknado` FAILS on `tutor_guide.json` and `manual_prose.json`, both built against
decklist `7d623c5f9cf4…` while the deck is `6e11bf86ad4e…`. Unblocked by `/write-manual
sharknado` (the pilot-notes agent) — a spawn, not a command, so it waits for the pilot. The
entry as written:


Correcting `goldfish_targets.json` — "A real answer drawn" named Decree of Silence, which is not
in the 99 — moved two target rates on the champion, and `common.deck_file` lets a branch read the
DECK's authored file when it has no copy of its own. So all five sharknado branches inherit the
corrected declaration and their committed figures are now stale against a fresh run:

```
test_goldfish_metrics_match_a_fresh_run[sharknado@budget-v1, @ivora-v1, @recon-v1,
                                       @shelter-v1, @tax-v1]
test_net_change_matches_a_fresh_run[sharknado@recon-v1]
test_info_json_matches_a_fresh_run[sharknado]
```

This is the documented rule — a model change makes every derived artifact stale — arriving through
a declaration rather than through the model code, so `meta.model_version` does NOT flag it. That is
worth noticing: the stamp covers the four goldfish modules and nothing stamps the per-deck
declaration those modules read, so a corrected target is invisible to the staleness check that
exists and visible only to the regenerate-and-compare tests.

**NOT regenerated at the time of writing, deliberately.** A 200-game Forge baseline was mid-run on
a machine already at load 16.6 across 8 logical cores, and the game clock is 600 seconds. A
clock-out is recorded as `truncated`, has no winner and is excluded from the win rate, so a
CPU-heavy regen running alongside the measurement could have silently cost the baseline games.
`manamap pilot regen --slug sharknado --jobs 4 && make manuals` is queued to run once both Forge
runs are quiet.

If that queued job did not run, this is the command, and the tests above are how you know.

## 22. ~~The goldfish does not read a static lord or anthem~~ — FIXED 2026-10-05

**Fixed the same day** (`goldfish_profiles.static_lord`, `_lord_bonuses` in the turn loop,
`tests/test_pilot_goldfish_static_lord.py`): 218 corpus cards read after a sweep; Legion
Lieutenant -> Vampire Interloper reads -1.088 damage@T10 where it read +0.022. The fleet
was regenerated. The entry as written:


*Found 2026-10-05 by the deck-skeptic, round 3 of edgar-vampires' re-diagnosis.*

`goldfish_turn`'s `team_anthem` is fed by +1/+1 counters placed on the team
(`team_counters_etb`) and by nothing else. A static line — *"Other Vampires you control
get +1/+1"* on Legion Lieutenant, *"…get +1/+1 and have first strike"* on Stromkirk
Captain — is not parsed, so the lord is a vanilla body to the model. Measured with `try`:
Legion Lieutenant -> Vampire Interloper +0.022 damage@T10, Stromkirk Captain -> Vampire
Interloper +0.070. A diagnosis that credits a lord's pump from the goldfish is wrong, and
one that cuts a lord is understated by exactly the pump.

**Not fixed, on purpose, today.** It is a model change: the four goldfish files are the
`model_version` stamp, so a fix needs the corpus sweep CLAUDE.md requires (newly matched,
newly dropped, the tail read card by card — tribal "other X" scoping included) and then
`manamap pilot regen --jobs 8 && make manuals`. The pilot's own rule (flat anthems are
too slow) makes this matter less for adds, not for cuts already in the 99.


## 23. Editing in place: two limits of `save-version` and the rebuild (2026-10-10)

- **The cross-deck refresh is name-scoped.** `save-version` re-runs `net_change.json` and
  `info.json` on every other live deck with a branch whose ADDS name a card that moved in
  or out of this deck (`deck_edit._refresh_wanting_decks`, matched by name). It does not
  ask whether that branch actually sources the card from this deck, so it can refresh a
  deck that did not need it, and it adds that deck's paths to the save's commit.
- **The rebuild after an edit is fetch-bound.** `deck_edit.rebuild` starts with
  `fetch-deck`, which POSTs every identifier in the list to Scryfall's
  `/cards/collection`, not just the card that changed. A one-card edit waits on the
  network; offline the edit stays written and the result says to run
  `manamap pilot edit <slug> --rebuild` when online.

## 24. `check-in` reads a modal DFC's two-face name as a swap (2026-10-17)

DeckCheck, and any export that follows Scryfall, names a modal double-faced card by both
faces (`Hengegate Pathway // Mistgate Pathway`); the pasted list and `decklist.txt` carry
the front face. `check_in.analyze` compares names raw, so the pipe
`deckcheck <slug> --text | check-in <slug> --from -` used to print `PULL 1 · ADD 1` for the
same card, and a paste of such a list with `--write` would record a new version that
differs by spelling alone (`deck_versions._version_key` is raw too; it is a fleet-wide
identity predicate, so it was left alone). `deckcheck.project` now reads their copy in our
spelling wherever the front faces agree (`deckcheck.spellings`), which settles the DeckCheck
pipe; a hand-pasted list with two-face names still reads as a swap. Split cards
(`Commit // Memory`) are spelled the same everywhere and never hit this.

## 25. Within-bracket bands are n = 3 on both brackets today (2026-10-18, sleeved-only 2026-10-19)

`data/fleet/analytics.json` bands each bracket group at `FLEET_MIN_GROUP = 3` members or
more, and since 2026-10-19 a group holds SLEEVED decks only. With the targets declared on
2026-10-18 the groups are B4 = edgar-vampires, heliod, sharknado and B3 = gishath,
goblin-storm, ur-dragon, n=3 each. A band of three is three numbers — its min and max ARE
two of the members — so a placement word inside it ("above the bracket median") describes
an ordering, not a distribution. The Spearman cells publish the `NOT ANSWERABLE` refusal at
n=6 and n=0 (`calibrate.MIN_DECKS` is 10). What unblocks it: more sleeved decks per bracket,
a DTI on every Commander deck, Forge runs on current lists. Meanwhile the artifact says "no
band (n=2)" where it cannot band and never fills the gap with a number.

## 26. The deck rating ranks over n ≤ 5 per bracket and is uncalibrated (2026-10-19)

`rating.json` exists on the six sleeved decks after the first `/rate-fleet` pass (two bench
decks were rated the same night and dropped when the fleet became sleeved-only): B3 =
ur-dragon, gishath, goblin-storm; B4 = sharknado, edgar-vampires, heliod; n=3 each. Every
file carries the ★ label and
"claims no significance", and that is literal: `rating --calibrate` reports `NOT
ANSWERABLE` on every outcome column (Spearman against the pilot's win rate needs
`calibrate.MIN_DECKS` = 10 decks with `MIN_GAMES` = 20 logged games each; the fleet has 6
rated decks and 0 with 20 games). `table_record` is scored on two decks (edgar-vampires,
ur-dragon), `pilot_feel` on none (no `--feel` survey logged yet), `forge` on none (no run
on a current list, and weight 0.00 by the pilot's rule). The scorecard is therefore mostly
benchmark speed, benchmark mana, answer capacity and the audit's construction bands, plus
one agent judgment — and the first fleet pass showed the loop's seam: five of the six
judgments ended at iteration 3 with a skeptic verdict of `fail`. The commonest finding was a
double count — the judgment charging a gap a measured component already carried — and under
it sat a design flaw: the charters named 50 as the judgment's neutral point, so every rater
"agreeing with the components" dragged a deck above 50 down. The neutral point is now
`code_score` (charters, `rating.py`, 2026-10-19), and the second pass on the sleeved six
passed five (ur-dragon, gishath, edgar-vampires, heliod, sharknado; three at iteration 3)
and failed one (goblin-storm, iteration 3, one wording finding: the argument implies
stack 002 closes a turn where the stack proves the storm count and tokens, not a kill). A
`fail` is saved and labelled; it is the loop working, not a clean bill. What moves this: logged games with `--feel`, a Forge harness the pilot trusts,
more decks per bracket, and a reading of what the raters kept getting wrong (double-counting
a gap the measured components already carry was the commonest finding).

Later the same day the pilot read heliod's D 49.9 beside DeckCheck's 46/96 — the fleet's
highest — as an anti-signal the rating should measure rather than a reader notice, and
Rating v2 replaced the scorecard (§27). The six files are v2 skeletons until `/rate-fleet`
re-runs under the new spec; every judgment above was written against spec 1 and is withheld
"(another spec)".

## 27. Rating v2's priors are declared, not estimated, and n = 3 makes every interval wide (2026-10-19)

`rating.py` spec 2 draws the score instead of computing it: the weights are a Dirichlet
prior around `WEIGHTS` with concentration κ = 20, rate anchors are Beta posteriors, a
placement is uniform over its percentile bin (±25 points at n = 3), the DTI is Normal
around its reading with a prior sd of 4, the judgment Normal with sd 5; 2000 seeded draws
per bracket group give the median, the 90% interval, the grade probabilities and the rank
acceptability (`rating_mc.py`). Five of those numbers — κ, `JUDGMENT_SD`,
`DTI_PRIOR_READ_SD`, `PLACEMENT_SHRINK_K` = 4, `SPEED_VALIDITY_ALT_WIN` = 0.5 — and the
uniform placement bin are PRIORS the pilot and the bench chose, named in every
`uncertainty` block and hashed into `spec_sha`; nothing has estimated them, and below
`calibrate.MIN_DECKS` nothing can. Two consequences are visible on the first skeletons:
four of six sleeved decks read `concordance: divergent` (at n = 3 any deck ranked first by
one instrument and last by another has a spread of 1.0) and so print a grade RANGE; and
every 90% interval spans a grade boundary. Both are the honest reading of three decks per
bracket, not a defect — the fix is decks and games, the same as §26. Two smaller notes:
`gammavariate` and `gauss` call libm, so a run is byte-identical on one machine and may
differ by an ulp across platforms (the validator recomputes where it runs; CI does not
rewrite `rating.json`); and the DTI anchor is DeckCheck's twelve rubric grades mapped S
100 … F 0, chosen over 100·score/96 because their headline score tops out for cEDH and
would drag every bracket-3 and -4 deck toward F — a linear map of their rubric, nothing
more, revisited when more readings land. The first `/rate-fleet` under spec 2 (the same
day): four of six passed the skeptic (gishath, goblin-storm, ur-dragon, sharknado), two ended at
iteration 3 with a `fail` on minor findings — heliod (the resilience outlier left unexplained
and a "cancel" claimed without sizes) and edgar-vampires (an opening sentence calling the
measured clock fast, and an open question the audit already half answers). Every judgment
now sits at or within a point of `code_score`: under the corrected neutral point, with no
game on a current list, the raters found nothing cited and unmeasured to move a number
with — which is the honest reading, and the same cure.

## 28. A merged branch's `net_change.json` is overwritten with zeros by the next regen (2026-10-19)

`regen` refreshes `net-change` for every branch that has one, and after a merge the merged
branch's list IS the deck's list, so the paired run reads every delta as 0.0 and writes it
over the pre-merge measurement (sharknado torbran-v1: killed by T6 0.212 → 0.280 became
0.280 → 0.280 within the hour). The reading the decision rested on survives in
`decisions.jsonl` (the `propose` and `merge` lines carry `prediction`) and in the merge
commit's message, which is where `/release-branch` says to quote it from. The fix is a
`regen` rule — skip `net-change` on a branch whose `branch.json` has `merged` — and a
freshness test that asserts a merged branch's file is left alone; neither exists yet.

**CLOSED 2026-10-21.** `regen.targets` skips every DECIDED branch (merged or rejected,
`deck_branch.is_decided`), `merge` freezes the ledger's prediction from the file as it stood
before its chain runs and names its own branch in `skip_branches`, and the freshness and
validator gates leave decided branches' files as written. A merged branch's `net_change.json`
is the reading the decision rested on, from now on.

## 29. `card_state` reports a card as "seen" while its death payload is unreadable (2026-10-19)

`model_coverage.card_state` has four states — seen, partial, dark, invisible — and
"partial" means only an unread REPLACEMENT. A creature whose body the combat model reads
but whose death payoff `death_profile` names in `unreadable` (Erebos, Bleak-Hearted;
Crossway Troublemakers; Vein Ripper before 2026-10-19) therefore shows as "seen" in
`try`'s column and in the coverage report, when the thing the pilot bought it for is not
read. `meta.card_advantage.draw_not_modelled` excludes death-read cards since 2026-10-19;
the per-card state does not yet consult `draw.unmodelled` or `death.unreadable`. The fix
is a fifth state or a wider "partial", with the fleet `silent_losses` test extended.

## 30. `/analyze-engine` wrote a v1 `engine.json` that `validate-engine` v2 refused (2026-11-22; RESOLVED the same day)

For the hours between the v2 migration and the loop's rewrite, the `deck-engineer` charter and
the `/analyze-engine` skill still produced the v1 shape — agent-placed stages and `lines[]`
with `from`/`to`/`via` — which `validate-engine` refuses. Resolved: `/engine-reading` replaces
the skill (step 0 `engine-graph --write`; the engineer writes only `reading`; the critic attacks
the reading against the graph), both charters rewritten. Kept as a record of the gap.

## 31. What the eight goldfish reads found in the instrument itself (2026-12-13)

Writing and reviewing the reads (`goldfish_read.json`) for the eight profiled decks turned up
six things about the goldfish and its pages. None is fixed; each read says so in its prose
or its open questions.

- **Sai's own trigger never fires (keen-engineering).** `cast_token_profile` parses "cast an
  artifact spell: create a Thopter", but the commander's profile is used only on the eminence
  path in `goldfish_turn.py`, which matches a creature SUBTYPE, and the commander is never
  added to `cast_token_engines`. Other cards in the 99 do make Thopters. `model-coverage`
  lists Sai as seen with nothing dark. Keen's page is the deck without its commander's engine.
- **Bloodghast and Oathsworn Vampire returning is not read (edgar-vampires).**
  `model-coverage` hints "set it true" for `model_commander_recursion`, which is Meren's
  engine and raises a `DeclarationError` on any other commander. The hint is wrong.
- **`extra cards by T8` does not count a discovered card (gishath).** `_discover` puts the
  card into play or hand without a draw, so Chimil, the Nursery, the Egg and Etali are not
  in the card-flow row.
- **`bodies N+ on TN` is a running count of creatures MADE** (`bodies_cum`), the commander
  not counted. Goblin Storm clears "two bodies on four" in games where a wipe at the end of
  that turn finds no creature beside Zada. Meren's profile says "on the table" for the same row.
- **Self-mill is unread (meren-recursion)**: Wayfinder, Supplier, Six and Nyx Weaver fill no
  graveyard in the model, so the reanimation figures and the graveyard-exile hit are floors.
  `model-coverage` lists them as seen.
- **Table-wide draw is unread (heliod)**: Howling Mine, Folio of Fancies, The Second Doctor
  and Loran have no draw channel.

A stress test's page figures also carry two things worth knowing: a wipe's creature counts
and its "took nothing" share leave the commander out (the finding now says so), and a
countered Approach stays in the graveyard, so the counter test reads the deck with no Approach.

## 32. Ur-Dragon's goldfish is not reproducible between processes (2026-12-13)

**FIXED 2026-12-13** (the model release that followed). Two places rounded in the order a
string-hashed set iterated: `can_pay`'s greedy assignment (now an exact matching) and the ramp
fetch's float score (`goldfish_turn.fetch_score`, now in fractions). Ur-Dragon reads
byte-identical at 10,000 games under three hash seeds. The record below is kept as found.

Two `regen --slug ur-dragon --only diagnose` runs on the same list and model stamp read one
game in 10,000 differently: the stall rows at T8 and T9 and the T8 hand size move by 0.0001.
Within one process the paired comparisons are unaffected (both arms share the process's hash
seed), so `try`, `net-change` and `stress` still pair. Across processes a reading is not
byte-identical, which breaks the nightly `git diff --exit-code` check for this deck and makes
an A/A across two runs read a hair off zero. The likely cause is an iteration over a set of
strings (Python randomises string hashing per process) in a path only Ur-Dragon reaches,
plausibly Call the Spirit Dragons' colour matching (2026-12-12). The other seven profiled decks
read byte-identical on a re-read the same day. A fix is a simulator change: it goes in the
next model release.

## 33. Twenty-one `make full` failures that predate 2026-12-16 (pushed past on the pilot's word)

`make full` on 2026-12-16 failed 21 tests. Each also fails at the previous push (23e4696b),
run serially against the same data folder, so none came from that day's changes. The push
went ahead on the pilot's word ("push now, list the 21 as known"). Open:

- **Four tracked artifacts and the engine check.** `gishath/engine.json`,
  `gishath/tutor_guide.json`, `meren-recursion/engine.json`, `meren-recursion/tutor_guide.json`
  fail their validators, and `test_every_tracked_engine_json_matches_a_fresh_run` with them:
  the lists moved at the gishath v1.4.0 and meren v1.1.0 merges and these were never rebuilt
  (`/engine-reading`, the tutor guide; agent passes, on the pilot's word).
- **`test_no_agent_artifact_names_a_card_the_deck_does_not_run`**: an agent file still names a
  card one of those merges took out.
- **Fifteen goldfish behaviour tests on fixture decks**, the same reads at both commits:
  `test_goldfish_wheel_deck.py` (a lone doubling, a tutor-first rule, Breaching Dragonstorm,
  Chimil, Living Laser, Overwhelming Stampede, Panharmonicon, Sneak Attack, Thor, Tiamat),
  `test_goldfish_damage_bonus.py::test_torbran_boosts_red_attackers_too`,
  `test_goldfish_own_deaths.py::test_an_assembled_infinite_with_a_finisher_is_a_kill`
  (`KeyError: 'kill_by_combo_rate'`), `test_goldfish_self_feeding.py` (Hangarback Walker with
  Tergrid), `test_pilot_goldfish_combat.py::test_the_payoffs_move_the_damage_they_are_played_for`,
  `test_pilot_goldfish_static_lord.py::test_blinding_the_lords_gives_back_the_phantom_gain`.
  Most read the payoff as worth less than the test's margin (Panharmonicon 34.64 against a
  34.69 baseline); one missing key. Cause not yet found.
