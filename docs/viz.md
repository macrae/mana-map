# Visualization

Static frontend in `viz/` — no build tooling.

> **THE ATLAS WAS REMOVED 2026-12-10.** `index.html`, its seven scripts (`mana-map.js`,
> `build.js`, `discovery.js`, `drill.js`, `force.js`, `stage.js`, `render/canvas.js`) and
> `mana-map.css` are deleted, with their tests. The map is the card viewer (`viz/viewer/`),
> reached from the bench through `viz/map.html`; a deck is changed on its own page ("Change
> it", `deck-edit.js`). **Every section below that describes the card map, Discover, Explore
> or Build is the record of the removed page**, kept until this doc is pruned. What is live:
> the workbench, the deck page, the branch page, Curate, spaces, the Jarvis page, `map.html`
> and the viewer.

What follows was written for **seven pages in two families**, sharing a
directory and, between the families, nothing else:

- **`index.html` — the card map.** One renderer: `<canvas>` + d3 v7 throughout, the atlas
  via `js/render/canvas.js` and the graph modes via `js/force.js`. Plotly is gone. Dark theme
  (#1a1a2e background, #c4a747 gold accents), styles in `css/mana-map.css`.
- **`workbench.html` — the landing page.** The Jarvis terminal, a short "needs attention"
  list, the open branches one line each, then every deck as a card racked by whether it is
  sleeved, on the bench or history; or one fleet table with five sorts. Reads every deck's
  `info.json`.
- **`deck.html` — the deck dossier.** One deck, one screen. The Deck Context leads it (`context-md.js`).
- **`branch.html` — the branch workbench.** One candidate 99, read in the order a decision is made:
  the profile (grouped rows, with the guard and the rule's word under them), what it cannot
  see, the mana, Forge, the cards, and one definitions panel at the foot that each
  row name links to, with a sticky jump nav over all of it. The branch's `prices.json`
  is dated evidence for the LIST (`manamap pilot prices <slug> --branch <branch> --write`);
  the page carries no bill, no sourcing counts and no buy list (2026-11-22: the bench has
  no notion of card ownership).
- **`library.html` — Curate.** The library across every pile at a size you can read, with
  sort, colour/type/role filters, multi-select and bulk move/remove. See its own section
  below.
- **`spaces.html` — the embedding-space appendix.** The only page that is a document
  rather than a tool: what each space is for and how they differ. See its own section
  below.

The last five share `css/tokens.css` (ported from the magazine renderer's palette, the legacy page's
stylesheet) plus Google Fonts, load no `mana-map.js` (removed 2026-12-10), and export no globals except test
hooks. **They compute nothing**: every figure is composed by the Python and read out of a
committed artifact, which is what lets them work on a static host.


## `library.html` — Curate

**The drawer keeps a card; this page cuts forty.** `shell.js`'s drawer shows ONE pile at a
time behind tabs, at 112-132px, and its hover is already spent on the remove ✕ and the
move dropdown. That is the right shape for "I just found something" and no shape at all
for "190 cards in five piles and I need to read them to decide". So the drawer is
untouched and this is the other half.

- **The rail is a LOCAL filter, never `Session.library.setActive`.** "All cards" is the
  cross-pile view the drawer cannot do. Driving `setActive` would be tidier and would mean
  every click here silently retargets where the Atlas files your next keep, and broadcasts
  it to every other open tab. The cost of the choice is that the drawer's "Consider for a
  deck…" and "Treat a deck…" still export the ACTIVE pile, which need not be the one on
  screen.
- **The selection is a Set of NAMES, never indices.** `session.js`'s `storage` handler
  rebuilds `entries` grouped by zone — a different order from the insertion order the grid
  renders — so an index-based range points at different cards the moment another tab keeps
  one. On every `library` emit the selection is intersected with the live names and the
  pruning is REPORTED, not absorbed.
- **Bulk goes through `removeMany` / `moveMany`.** `remove` and `move` each end in
  `commit()`, which is a full re-serialisation plus a shell rebuild plus every listener.
  Forty of those is forty localStorage writes and a storm in every other tab.
- **The art is paced by `Shell.queueArt`**, moved out of `branch-view.js` so both callers
  share one implementation. `branch-view` measured the alternative: seventy promoted at
  once, Scryfall answered thirty-five, and the rest were stripped to empty boxes
  permanently — an `<img>` error carries no status, so a 429 is indistinguishable from a
  404. `ART_GAP` is 110ms here, not 70: 190 cards at 70 is thirteen seconds of sustained
  over-rate against Scryfall's published ~10/s.
- **Set and first-printed are FILTERS here** (the atlas has the highlight). A set select
  — newest first from `sets.json`, raw codes if it fails — and two inclusive date bounds
  on `f`, the FIRST printing. Counts are of your cards, like every facet. A card the
  index cannot resolve is the `not in corpus` set bucket and, like a resolved card with
  no `f`, matches no date bound; the rail states how many a bound excluded for that.
- **It cannot ADD a card.** Keeping is a gesture made at the Atlas. Nothing calls
  `Session.useCards` — that assigns every entry a `row` into the projection, which the map
  and the graph need and this page has neither of — so every entry stays `row: -1`, and the
  drawer's "not in this corpus" flag is deliberately not copied: `useCards` is what sets
  the rows that flag reads, so with none assigned it would libel every card.
- **Sort and filter, over `viz_index.json` — fetched AFTER the first render.** The first
  cut of the page declined to load the index at all, on the grounds that it is 3.5 MB. That
  is the file on disk; `discovery.js` (removed 2026-12-10) had already measured what crosses the wire and says so
  at the top of the file — **0.57 MB gzipped**, which is why the atlas boots on it. Sorting
  190 cards by mana value and filtering them by colour, type and role is most of what
  curating IS, and none of it is answerable from a name and a pile.

  The ordering is the contract: the grid renders from localStorage first and the fetch is an
  upgrade that arrives, so a slow or failed index degrades to exactly the page that shipped
  without one — piles, name search and the three factless sorts (`Order kept`, `Name A-Z`,
  `Pile`) all still work, and the sorts that need facts are shown DISABLED rather than
  hidden, because a control that appears when a fetch returns is a control nobody finds.
  `cache: 'no-cache'` and no `?v=`, the idiom `workbench.js`, `branch-view.js` and
  `deck-view.js` all use: `DATA_VERSION` lives in `mana-map.js` (removed 2026-12-10), which is the atlas's and
  is not loaded here, and a second copy of that constant is a constant that drifts.

  Within a facet group the chips are an **OR** (two colours means either); across groups
  they are an **AND**. Counts are taken over everything except the group being counted, so
  the number beside a chip is the number you get if you click it. The chips are built from
  YOUR library, not from the corpus — the corpus has 53 roles and nine supertypes, and
  offering all of them against 190 cards is a wall of zeroes to read past.
- **A card the index cannot resolve gets a BUCKET, not a hole.** ABSENT MEANS ABSENT applies
  here as much as to a measured figure. Under `Mana value` it sorts LAST rather than as 0,
  which would file it among the Sol Rings where a reader cannot tell "costs nothing" from
  "we do not know"; under a colour or type filter it lands in a `not in corpus` chip with a
  count, rather than silently vanishing with no way to find it again. It is NOT the corpus's
  own `Unknown` supertype, which 398 real cards carry — that one keeps its own name. The
  index is keyed by full name AND front face, because the corpus keys a DFC `A // B` while a
  library entry may hold either form; `candidates._resolve` missed 888 cards to exactly this
  and nearly bought a two-hour corpus refresh for a card that was already there.
- **The grid MOVES its tiles, it never rebuilds them.** `paintSelection`'s lesson one step
  further, and sorting is what forced it: `innerHTML` destroys every `<img>` the paced queue
  has filled and re-queues them, so the first cut of sorting blanked all 190 tiles and took
  twenty-one seconds to refill cards already on screen. The HTTP cache would have answered
  instantly, but the queue paces by the clock and cannot know that. `appendChild` moves a
  node that is already in the document, so a re-sort touches no image at all, and a filter
  that hides a card parks its element with its art intact.

  MEASURED on a 14-card library, counting requests to `api.scryfall.com` (two per card:
  the named lookup and the redirect it answers with):

  | action | new image requests |
  |---|---|
  | initial render, 14 cards | 28 |
  | sort by name / by mana value | **0** |
  | filter to one colour, then clear it | **0** |
  | switch pile, and back | **0** |
  | remove two cards | **0** |
  | **add one card** | **2** — exactly the one new card |

  The cache is keyed by NAME and pruned on every render against the live library, so a card
  removed cannot keep an element alive and a card added builds exactly one tile. Both halves
  are asserted: a cache that never fetched anything would pass the first seven rows and be
  useless, so the last row is part of the same test.

Classes are prefixed `.cur-`, never `.lib-`: `tests/test_viz_shell.py` asserts the `.lib-*`
block is byte-identical between `mana-map.css` and `tokens.css` and does NOT scan
`css/library.css`, so a `.lib-` rule here would pass that test and still restyle the live
drawer, which `Shell.mount` injects on this page too.

## `fleet.html` — removed 2026-12-10

The fleet page (2026-10-18) drew `data/fleet/analytics.json` seven ways. The pilot never
opened it, so the page, its script and its tests were removed. The artifact, its validator
and `manamap pilot rating --all` are unchanged; the workbench's fleet table is separate.

## `spaces.html` — the embedding-space reference

The only page that is a document rather than a tool. It
answers three questions the atlas raises and never explains: **where each
embedding space comes from**, **what its metrics mean**, and **which one to ask**.

It renders `data/eval/space_projections.json` (`manamap project-spaces`) as five
side-by-side scatters — identical PaCMAP settings, sample and seed, so any
difference is the space rather than the projection — colourable by colour
identity, card type or EDHREC tribe. Those three are deliberately facts **none of
the spaces optimised directly**, which makes the question "did this structure
emerge" rather than "was it supplied".

**Its numbers are a SNAPSHOT and the page says so.** There is no metrics artifact
to read — `eval-embeddings` prints a report and writes nothing — so the tables
live in `spaces-view.js` beside the command that reproduces them and the date
they were taken. When a metrics artifact exists, the page should read it instead;
a test asserts the page names the command.

No `window.MM`: no atlas, no card index, no deck file, the same way
`workbench.js` and `deck-view.js` stand alone.

**A READ-ONLY reference since 2026-10-10.** The pages use CardBERT, by the pilot's
choice, with no picker anywhere; the bench's agents and every `manamap pilot` command
keep the function space (`spaces.UI` vs `spaces.DEFAULT`). The page states that split,
and a test holds its prose to the two constants.

## Serving

```bash
python -m http.server 8000
# http://localhost:8000/viz/workbench.html                       the landing page
# http://localhost:8000/viz/index.html                           the card map
# http://localhost:8000/viz/deck.html?deck=heliod                a deck's dossier
# http://localhost:8000/viz/branch.html?deck=X&branch=Y          a candidate 99
```

**Must serve from the repo root**: the JS fetches `../data/<file>` relative to `viz/`. This mirrors the GitHub Pages deployment, which serves the repo as-is — `viz/` and `data/` must stay top-level siblings, and all fetch URLs must remain `../data/<name>`.

## Files

| File | Role |
|------|------|
| `viz/index.html` (removed 2026-12-10) | Map shell: toolbar, plot div, detail panel, deck panel, script tags |
| `viz/css/mana-map.css` | Map + panel styles, flat hex, no custom properties (~820 lines) |
| `viz/js/mana-map.js` | Explore mode (~3,354 lines). IIFE; exposes shared state as `window.MM` |
| `viz/js/drill.js` (removed 2026-12-10) | Drill mode (~431 lines). IIFE; exposes `window.Drill`; depends on `MM` |
| `viz/js/stage.js` | Shared canvas primitives (~285 lines). Surface, camera, labels, typed edges |
| `viz/js/session.js` | Focus, **library**, commander (~605 lines). One answer each; force registers as its graph provider |
| `viz/js/force.js` (removed 2026-12-10) | The graph engine (~1,534 lines). Canvas + d3-force; exposes `window.Force` |
| `viz/js/discovery.js` | Discover — the front door (~1,300 lines). Landing card, relations, library, import, seeding from named cards, `brief()` |
| `viz/js/render/canvas.js` (removed 2026-12-10) | The map renderer (~1,147 lines). The ONLY renderer; owns the aura + ambient drift |
| `viz/js/decklist.js` | Moxfield paste parser (~114 lines). Fixture-locked to the Python parser |
| `viz/js/build.js` | Build (~1,818 lines). Deck Lens + Build Deck merged; exposes `window.Build` |
| `viz/js/deck-edit.js` | Build's edit tray (~880 lines, 2026-10-10). Exposes `window.DeckEdit`; loaded LAST, read only at render time behind a guard. See "Build mode: editing a deck in place" |
| `viz/deck.html` | Dossier shell: masthead, deck picker, panel grid |
| `viz/css/tokens.css` | The design tokens (ported from the magazine renderer before it was deleted) in a dark register (1,230 lines). Shared by `deck.html`, `workbench.html`, `branch.html` AND `spaces.html` |
| `viz/js/deck-view.js` | The dossier (~2,300 lines). IIFE; exposes `window.Deck` for the server verbs, no `MM` dependency |
| `viz/js/context-md.js` | The Deck Context renderer (PRD v2): CONTEXT.md's markdown subset, escaped, card links as `a.cardref`, and the Cards-by-role filter. `window.ContextMD`; loaded before `deck-view.js` |
| `viz/workbench.html` | **The landing page**: racks + fleet table over every deck's `info.json` |
| `viz/js/workbench.js` | The landing page (~807 lines). IIFE; no globals, no `MM` dependency — same shape as `deck-view.js` |
| `viz/branch.html` | Branch shell: the objective mount and the panel grid |
| `viz/js/branch-view.js` | The branch workbench (~856 lines). IIFE; exposes `window.Branch` for the browser suite |
| `viz/js/shell.js` | The library drawer (~930 lines), mounted on every page; `Shell.cardImageUrl(name, version, entry)` is the art helper — a `cards.json` entry's own image (its face by name for a DFC, `art_crop` when asked) when one is passed, the by-name Scryfall URL otherwise |
| `viz/js/api.js` | The local-server probe (~460 lines). Also `window.BranchRows` (a deck's live branches as rows — the workbench's and Build's Change tab's one renderer, 2026-10-28). `Api.ready` is false on a static host and every verb degrades to a named command. Also the shared constants every page needs: `MANIFEST_VERSION`, `FORMAT_SPECS` / `formatSpec()` / `formatOptionsHtml()` (see *Formats* below), and since 2026-10-18 `window.Fmt` — `esc`, `num`, `pct`, `signed`, `getJSON` — read by the fleet page; the three private copies in workbench, deck and branch are a later cleanup |
| `viz/js/page-state.js` | The page-state beacon for Jarvis (~353 lines), loaded right after `api.js` on all seven pages. Each page's own JS calls `PageState.register(fn)` once with a PURE READ of its state (`deck`, `branch`, `mode`, `focus`, `selected`, `library`, `filters`, `view`, and Build's tab as `panel`); it is polled every 1.5 s and POSTed to serve's `page/state` only on change and only when `Api.probe()` finds a local serve. Static hosts send nothing. Also **Send to Jarvis** (2026-10-28): `askButton`, the prompt, the copy and the pending `ask` — see "Send to Jarvis" |
| `viz/library.html` | **Curate** shell: pile rail, grid, pinned pane |
| `viz/js/library-view.js` | Curate (774 lines). IIFE; multi-select, bulk move/remove, the sorts and filters over `viz_index.json` |
| `viz/css/library.css` | Curate's own styles (185 lines), on top of `tokens.css` |
| `viz/spaces.html` | The embedding-space appendix shell |
| `viz/js/spaces-view.js` | The appendix (174 lines) — a document, not a tool |
| `viz/css/spaces.css` | The appendix's styles (63 lines) |

**Script order matters on the map page**: `stage.js` (removed 2026-12-10) and `session.js` load first, then `mana-map.js` before `build.js` (which reads `MM.*` at load time). mana-map degrades gracefully if either is absent — every call is guarded. `deck.html`, `workbench.html` and `branch.html` share `shell.js`, `session.js` and
`api.js` with each other and no code at all with the map.

## The three map modes

`#modeSelect` switches between them and `MM.setMode` owns the transition. **Discover is
the front door** — `viz/index.html` (removed 2026-12-10) opens on one random card, not the 34K scatter;
`?mode=explore` asks for the atlas, `?mode=build` opens Build with the deck picker
showing, and `?deck=<slug>` lands in Build on that deck.

| Mode | Panel | Surface |
|---|---|---|
| **Discover** | `Discovery.render` owns the panel | the force graph — one card, grow it by clicking relations |
| **Explore** | detail panel | the atlas (`render/canvas.js`), live-lit with whatever you hold |
| **Build** | `#deckPanel` + detail panel | `window.Build` — the force graph by default, the atlas overlay by toggle |

Drill is **orthogonal** to all three and is documented in its own section below.

Two mode transitions carry rules that were each learned by breaking them. **Leaving Build
calls `Force.newWalk(true)`** so Discover gets a clean landing card instead of someone
else's 97-card deck — but **Explore is exempt**, because it is a lens over whatever graph
is current and clearing on the way there would empty the thing it exists to show.
`currentMode` is assigned before the `exit()` calls in `setMode`, which is what lets
`Build.exit` tell those two destinations apart. And **the panel belongs to the mode, not
the engine**: `Force.renderPanel` asks `MM.mode`, because one force engine now has two
owners and "Discovery always owns the panel" repainted Build's roles and curve with
Discover's landing controls on every reheat.

Formerly four: **The Walk** was Discover with different chrome (four `chrome ===` reads =
two behaviours and a status string) and is deleted, its panel keepers folded into
`Discovery.render`; **Deck Lens** and Build Deck merged into `viz/js/build.js`. Deleting a
mode can strand a capability without deleting it — `Force.seedFrom` (box-select → graph)
was reachable only by entering The Walk with a selection live, and survived as a working,
callerless function. `MM.growFromBrowse` is its caller now. **When you delete an entry
point, grep for what only it could reach.**

**The overlay contract.** Any mode that paints over the base scatter implements exactly
two methods, and `render()` calls whichever mode is current:

- `getOverlayTraces()` → an array of layers drawn above the base scatter. Mark them
  `_isDeckOverlay: true`.
- `getDimmedIndices()` → a `Set` of row indices to render at 0.08 opacity, or `null` for
  no dimming.

Row indices are indices into `MM.allData`, which is `projection_2d.json`, which is
`cards.csv` row order. Implemented by `build.js` (removed 2026-12-10) and `drill.js` (Drill's `getDimmedIndices`
returns `null` — it re-lays-out a subset rather than dimming one), with `mana-map.js`
supplying the no-overlay default. Both overlay modes also expose `enter()` / `exit()`.

### Build's map view (formerly Deck Lens)

Overlays a published deck's 99 on the map: the deck lights up, the other ~34,800 cards
dim, and the deck's footprint in card space becomes visible — a storm deck is a tight
blob, a goodstuff pile is scattered. It reads the same tracked artifacts the deck page and
the dossier read, and computes nothing beyond a name→index lookup and a role histogram.

| Layer | Artifact | Rendering |
|---|---|---|
| The 99, one trace per role family | `cards.json` + `card_roles.json` | filled dots, legend doubles as role budget |
| Commander | `index.json` `commander` | large gold star |
| Verified lines | `stacks/*.json` (manifest-listed, passing only) | green edges between the cards each scenario names |
| The Short List | `considering.json` | open blue rings |

Three things worth knowing. **A card carries several roles**, so the lens paints it with
one — `FAMILY_PRIORITY` decides, and `threat` loses every tie because it sits on 19,032 of
34,890 cards. Cards with no role fall back to the map's supertype for lands only.
**Bars count copies, dots count distinct cards** — the panel says so out loud rather than
letting the two numbers disagree in silence. **A verified line naming fewer than two deck
cards draws no edge** but stays in the list, so the panel's count always agrees with the
manifest's `verified`.

`tests/test_viz_deck_lens.py` guards the three assumptions the browser cannot check for
itself: every deck card name resolves in `projection_2d.json`, every role family has a
colour, and `index.html` loads the script at a cache-bust matching its siblings.

#### An open line explains itself

Clicking a verified line spotlights its cards **and prints its prose**. `buildEdges` used
to keep a stack's `title` and drop the document it came from — while `loadDeck` was
already fetching that whole document, resolution and all. The explanation was fetched,
parsed, held in memory and thrown away.

Three sources, each keeping its own slot and attribution rather than being blended:

| slot | source | fleet coverage |
|---|---|---|
| the intro | `manual_prose.json`'s `combo_lines[<stack id>]` — authored, gated on `stacks:passing` | 47 of 50 |
| **The answer** | `resolution.answer` — only where the scenario asks something sharp enough | 4 of 50 |
| **Where it ends** | `resolution.final_state.summary` | **50 of 50** |

Measured across the fleet before shipping: **zero published lines have no prose**, so the
panel never renders an empty block — a fact about the artifacts, not a hope about them.

**Nothing is derived, summarised or truncated.** A checker read these words; re-wording
them in the browser would put a ✓ over prose no checker saw, which is the same mistake as
editing a resolution's step text to fix a stale cross-reference.
`test_the_prose_is_the_artifact_verbatim` was proven to fire by truncating a summary to
120 characters — precisely the "helpful" regression it exists to catch.

Only the OPEN line renders prose: summaries run a median of 838 characters and up to
4,337, and printing all of them turns the list you are choosing from into a wall. The
block caps at 340px and fades at the bottom, and **the fade is a claim that must be true
in both directions** — it comes off at the end, and it comes off for a block shorter than
the cap, which never fires a scroll event and so cannot be settled by the scroll handler
(goblin-storm 002 is 877 characters). A fade over the end of a complete text is a lie
about there being more.

#### Verified edges point, and say what they carry

A verified line becomes a **clique** over the cards its stack names, and a clique has no
arrows: `{source, target}` is whichever order the pair was built in, and `findLink`
matches either way. Drawing an arrow on that would be array order wearing a claim.

`engine.json` is the one artifact that knows. Each line is `from → to` across two of
eight stages with a `carries` noun, written by an engineer and attacked by `engine-critic`.
Build fetches it (gated on the manifest's `has.engine`, because a browser cannot stat),
builds a card→stage lookup, and **orients** each pair: `a → b` when `a` sits in the `from`
stage and `b` in the `to` stage.

A pair that does not span the two stages gets **no arrowhead** — a clique includes pairs
sitting wholly inside one stage, and for those the direction genuinely is not known. On
ur-dragon that is **5 directed edges of 196**: the arrow is the exception, and earned.

**A stack can carry two lines.** ur-dragon's 002 is cited twice, for `bodies` and for
`triggers`, and `.find()` would have silently dropped half of what that board proves. All
matching lines are read, agreeing nouns are joined (`bodies · triggers`), and if two lines
citing one stack DISAGREED on direction no arrowhead is drawn at all — a pair pointing two
ways is a pair whose direction is not a fact. Arrowheads live in `Stage.drawEdges` behind
an `e.dir` flag, so the atlas can draw the same edge and mean the same thing by it.

Deliberately out of scope: parsing magnitudes (damage, mana, copies) out of
`final_state.summary` prose. That is the string-matching this repo keeps rejecting; a
magnitude should be an authored structural field on the engine line, which is a question
for the engineer's charter.

#### A bar is a control

Clicking a curve segment or a role row spotlights exactly those cards. The colours already
agreed — `renderManaCurve`, the role bars and the map scatter all read
`MM.GROUPINGS[MM.grouping]`'s `order` and `palette` — so what was missing was only
interaction. It routes exactly like `applyLine` and for the same reason: **Build defaults
to the GRAPH**, and a handler that only moved the map spends its time restyling a
`display:none` canvas, which reads as the click doing nothing. The two surfaces answer at
their own scale — the graph spotlights this deck's cards in the group, the map spotlights
the group across the atlas and composes with the deck lens through the legend's existing
`spotlightFor(g)` predicate.

A group and a line are two answers to "show me", so taking one puts the other down.

**The bug this exposed**: node fill was dimmed and then `globalAlpha` reset to 1 before the
rim was stroked, so a spotlight left 96 bright outlines and the picture never actually
dimmed. `Force.setLine` had shipped with the same defect. One alpha now covers both.

## Drill mode (`viz/js/drill.js` (removed 2026-12-10))

**Orthogonal to mode.** Explore and Build decide what is *painted over* the map;
drill replaces the map's **coordinates**. It works from any mode and the base traces go
`visible: false` while it is active.

The world map is one PaCMAP layout of 34,890 cards at `n_neighbors=10` — the regime that
preserves global shape by compressing local shape. Drilling recomputes a layout for the
selected cards alone from the 128-d embeddings, so the structure the projection squashed
out becomes the whole view. Measured on a real region: 156 Aura cards occupy **0.3 × 0.7**
on the world map and **45.2 × 49.9** once re-mapped.

**Three entries**, all routed through `Drill.enter(indices, label)`:

| Trigger | Path |
|---|---|
| Box/lasso select over 8 cards | `mapCanvas.on('select')` (was `plotly_selected`) → `Drill.offer(...)` → a button in the bar |
| Region label click | raw click hit-tested against annotation anchors → `Drill.enterRegion(id)` → `regions_*.json` `membership` |
| Current filters | the `Drill ⤓` toolbar button → `Drill.enterFiltered()` |

Box-select **offers** rather than drills, because the same gesture already feeds the
8-card detail stack; hijacking it silently would be worse than a button. It is also the
only thing that reports how many cards the box actually caught. Truncating to 8 without
saying so is silent data loss.

**The animation.** Points start at their world positions and relax toward the target
layout over 90 frames of stochastic stress majorization against 128-d chord distance
(`sqrt(2 - 2cos)`; embedding rows are L2-normalised, so the dot product *is* the cosine).
Seeding from world positions is what makes it read as a dive rather than a cut — you can
see which cards were already neighbours and which travel. `alpha` decays as `1 - t³`, and
the per-frame residual is the weight and bounce.

Frames are driven by `requestAnimationFrame` and pushed with **`updateLayerBy('_isDrill',
…)`**, never `setLayers`: it moves one layer's points and leaves the other 34,890 alone.
(Under Plotly this was `restyle` rather than `react`, for the same reason plus one that no
longer applies — `react` also reset the axis range.) The whole subset is one layer with a
per-point colour array so a frame is a *single* update; splitting by category would multiply
per-frame calls by the number of groups.

**`MAX_DRILL = 2000`**, and the cap is announced in the breadcrumb rather than applied
silently — *and sampled evenly rather than taken as a prefix*. `sampleEvenly(rows, cap)`
strides across the set, because `slice(0, N)` takes the first N rows in `cards.csv` order,
which is Scryfall's export order: a truncated drill of a 3,434-card region showed whichever
cards happened to be exported first. The breadcrumb was honest about the count and silent
about the bias. The graph uses the same helper for its 500-node cap.

**The `Drill ⤓` button states its size and refuses over the cap.** It reads
`Drill 34,890 ⤓`, greyed, with no filters — because "re-map everything" is not a thing: a
2,000-card sample of the whole universe has no reason to cohere, and it flew in from all
over the map and settled into a multicoloured pile. Filter below the cap (or box-select, or
click a region label) and it goes live: `Drill 39 ⤓`. Clicking it while inert explains
itself in the status line rather than being a dead control. Measured: restyle on a 1,200-point `scattergl` trace runs ~32 ms median with the
full world still loaded.

**Contours and labels do not animate.** `histogram2dcontour` is main-thread SVG over the
whole subset, and region labels are annotations on a 150 ms debounce — both would stutter
the settle. They return once, together, at arrival. Contour levels are **not comparable
across drills**: the trace auto-bins to whatever extent it is handed.

**Hidden tabs.** `requestAnimationFrame` does not fire in a background tab, so switching
away mid-flight would freeze the points at meaningless intermediate positions forever —
the callback that would schedule the next frame never runs. `finishNow()` runs the
remaining relaxation without painting and lands on the settled layout; a `visibilitychange`
listener and a `document.hidden` check at entry both route to it.

### The honesty rule

**A drilled position is local.** The same card sits somewhere else on the world map, and
the two coordinate systems mean different things. There must be no state in which both are
on screen without the breadcrumb saying which you are looking at.

What that costs, concretely — everything anchored to world coordinates is suppressed while
drilling: region labels (`annotations: drilling ? [] : ...`), the search highlight, and the
status line's world count. The selection highlight is *not* suppressed but re-anchored:
`Drill.localPosition(idx)` returns the card's local position, or `null` for a card outside
the subset, and callers must drop it rather than defaulting to a world coordinate. That one
was found by eye in a screenshot after the source checks already passed — a gold ring, in
the one colour the map uses to mean *this is the card you are looking at*, pointing at
nothing.

`tests/test_viz_drill.py` (removed 2026-12-10) covers the contract, the suppressions, the local-position
lookup, the announced truncation, and the hidden-tab fallback.

## Explore is an orientation lens, not a second workspace

Discovery is generative — you build something, and it responds. Explore was inspective: a
fixed picture behind filters, opening on 34,890 points and the words "34,890 cards shown",
where clicking added to an 8-card *list* rather than to a structure. Same app, two different
verbs, and the second one felt worse.

So Explore was given the job it is uniquely good at. `force.js` (removed 2026-12-10) states in its own header
that the graph encodes **adjacency, not absolute position** — so "where does this sit in
card space" is precisely what it cannot answer. `MM.orientTo(rows, label, anchor)` lights
your cards gold, gives the card you were on a white star, dims the other 34,000 to texture,
and says in the status what you are looking at. Esc restores the whole atlas. It
participates in the same `getOverlayTraces` / `getDimmedIndices` / `dimsAll` contract as
Build.

**Arriving is not asking for it.** `setMode('explore')` must NOT auto-orient on a non-empty
library. Doing so — `if (Session.size()) orientTo(null, 'your walk')` — means walking three
cards in Discover and switching opens the atlas with almost all of itself at 8% alpha and the camera
somewhere else. The lens is right; as an *entry* state it meant the atlas almost never got
to be the atlas, and the dimming read as a rendering fault rather than as a lens. Entry now
clears the lens, the region focus, the legend focus and the selection, and refits. Every
other `orientTo` caller stays: the lens re-engages the moment you ask from inside Explore,
which is what `MM.relate` does.

### Explore opens as a lens (Atlas P1, 2026-10-28)

The pilot's review: Explore "opens as a museum, not a lens" — coloured by supertype, a
set picker, two dates, nine type pills and Topo / Labels / Motion all in view, over
"34,964 cards shown". His questions were *where do my decks live*, *where's the new set*
and *what is near this hole in my deck*. Five changes, each held by
`tests/test_viz_explore_lens.py` (removed 2026-12-10) and each proven by putting the old behaviour back:

- **It opens coloured by "My decks"** (`GROUPINGS.decks`), unless the URL names another
  colouring (`?color=supertype|color|rarity|decks`, `?colour=` too). Every card in a
  **sleeved** deck draws in that deck's colour; everything else is the grouping's `quiet`
  group, *Not in a deck*, drawn first, small, at 0.2 alpha and with no halo, so the shape
  of the corpus stays legible behind the decks without competing with them. Membership has
  one home — the deck manifest's `cards`, handed over by `discovery.js` (removed 2026-12-10) through
  `MM.setDecks`, the same list the card panel's "In: <deck>" pill and the combo tiers read,
  with api.js's `deckRung` / `isWorkableDeck` — and nothing new is fetched. **A card in two
  lit decks is *In 2+ decks*** (white), never the first deck's colour: that would claim the
  other deck does not hold it, and the shared cards (basics, Sol Ring, the signets) are
  themselves a finding about where the fleet overlaps. **Bench and brewing decks are a
  legend toggle, off by default** (*Bench & brewing (n)*, the legend's last row, a real
  control reachable by a hit-tested click); colours are assigned over every workable deck
  in one fixed order (sleeved, bench, brewing, each by slug), so turning the bench on adds
  colours and never repaints a sleeved deck. The legend is headed *Your sleeved decks*.
  It is **Explore's language only**: `MODE_GROUPINGS` hides it in Build and Discover (whose
  graphs have no corpus to dim) and falls back to supertype there, while `exploreColour`
  remembers it, so returning to Explore puts the atlas back as the pilot left it. A
  manifest that lands after the first draw repaints the atlas (`setDecks`).
- **The set lens** (`#setLens`, "New: Reality Fracture"): one click lights the newest set
  and dims the rest. *Newest* is derived, never a literal: the latest `released_at` in
  `sets.json` that is on or before today (a later date is previews — the Star Trek cards
  dated 2026-11-13), whose `set_type` is a release class (`LENS_SET_TYPES`: expansion,
  core, masters, draft_innovation, commander — so a Secret Lair drop, a promo set or a
  token set the same week is not "the new set"; a 100-card floor was the proxy for this
  until 2026-10-30) and that has a corpus card; ties go to the bigger set (FRA's 279 over
  FRC's 83). The pill **is** the set filter set to that code
  — picking any other set is the set picker under Filters, and the pill reads lit only while
  that code is the filter. **It composes with My decks by deciding what is lit while the
  colour still says whose it is**: the lens dims every non-set card, a set card in a deck
  keeps its deck colour, and a set card in no deck — most of the set, and the point of
  asking — draws full size in a brighter neutral (`#9AA3C0`) rather than staying texture.
- **Filters behind one button** (`#filtersBtn`, a popover in Build's `.bt-settings` card,
  anchored left): the set picker, the first-printed range and the type pills. The button
  counts active FILTERS, not values — a set, a date range (however many bounds), the type
  pills (however many are off) — and its title lists them; Build, which has no set or date
  control, counts only the types. Every control kept its id, so `applyPrintFocus`,
  `MM.setPrintFocus`, `narrowedTo` and the type toggles are untouched, and none of these
  filters was ever in the URL (only `?mode=`, `?deck=`, `?card=` and now `?color=` are), so
  no link changed meaning. Escape closes an open popover before it peels any filter; a click
  outside closes it too.
- **Topo, Labels and Motion moved to a gear on the canvas** (`#exploreBar`, "⚙ Map",
  top right in `.canvas-tools`, Build's settings pattern and CSS). Labels went with them:
  the subtitles below make the labels richer, so the switch for them belongs with the other
  two picture settings, and the toolbar keeps only what answers a question. The bar sits
  outside `.toolbar`, so `data-modes` cannot reach it: `syncToolbar` shows it in Explore
  only, and on a `?mode=explore` boot the microtask runs `syncToolbar('explore')` (chrome is
  safe before the data; the render is not).
- **Region labels carry a plain-words subtitle** under the witty name — "The Kaldra Forge /
  auras & equipment", "Leyline Checkpoint / tapped lands", "Arrival Groves / ETB & death
  triggers · green creatures". Derived at render time (`regionSubtitles`, once per map,
  cached once the projection is in) from what is already on the wire: (1) the cards' roles
  (`viz_index.json`'s `g`) — the role at least 40% of the region does at at least 3× its
  corpus rate, ranked by share × ln(lift), a second if it scores half the first, phrased by
  `ROLE_PHRASES` (`draw:wheel` → "draw-seven wheels"); (2) otherwise the region's own
  `mechanical` line from `cluster-regions`, lower-cased, two parts, the N/S/E/W dedup suffix
  dropped; (3) then the card colour at 75%+ and the card type at 85%+, where the line does
  not already say them. Shown on hover for the clickable levels at any zoom, and outright
  (`.show-sub`) once a region is a place rather than a country: an L1 label below a 16-unit
  span, an L2 below 8, a focused region's children always. The tooltip carries the card
  count and which source the line came from. **What data would do better** (not done —
  no pipeline step was re-run): `cluster-regions` could write the subtitle itself from the
  FULL `card_roles.json` — but the index's `g` IS those roles, and the 4,020 cards that
  carry none carry none there either, so there is nothing to gain (checked 2026-10-30).
  Done the same day: `sets.json` carries Scryfall's `set_type` and the lens picks by it;
  a neighbourhood takes the first of its tags not already used under its parent, so the
  "Removal 2 / Removal 3" L2 names are the last resort rather than the rule (the
  direction suffixes had already stopped appearing).
- **The status line counts only what was chosen.** With nothing narrowed it no longer
  prints the corpus size: under My decks it says how many of the pilot's cards are lit
  ("513 cards lit across your 7 sleeved decks · the rest of the corpus is texture"), under
  any other colouring one line of what the picture is; hiding a type adds the drawn count,
  and every filter keeps the count it always printed (`baseExploreStatus`).

**Region labels now reject overlaps**, which `force.js` (removed 2026-12-10) has done for node labels since the
graph shipped. The map emitted every label unconditionally, so the atlas was a pile of
colliding text while the graph never was — most of why one felt noisier than the other.

The collision test is evaluated **in pixels at position time**, not in `setAnnotations`.
Annotations carry world coordinates (`region.cx/cy`), and comparing those against label
widths in pixels is a units error that rejects almost everything — world coords span about
±40 while a label is 150 px wide. Doing it at position time also makes it zoom-responsive
for free: labels that collide zoomed out separate as you zoom in.

## Discovery — the front door (`viz/js/discovery.js` (removed 2026-12-10))

The landing is **one card**, not the atlas: hover it, click a
relation, and the graph grows from there. `?card=<name>` and `?seed=<n>` make a landing
reproducible; `?mode=explore` goes straight to the atlas, which is what every existing
browser fixture now asks for.

**It is the same force engine Build seeds.**
`Force.enter(rows, label, {chrome: 'discovery'})` hands the side panel to Discovery and
otherwise reuses the physics, drag-and-fling, hover popup and card detail. A second
simulation for the landing would have been the duplicate-k-NN mistake this codebase has
already had to undo twice.

**Boot: 1.91 MB, against 18.4 MB to reach a first branch before.**

| artifact | gzipped | needed for |
|---|---|---|
| `viz_index.json` | 0.56 MB | pick a card, filter, resolve a name |
| `neighbours_cardbert.bin` | 1.27 MB | branch — synchronously, with reasons |
| `projection_2d_cardbert.json` | 2.90 MB | the atlas; upgrades card records behind the landing |
| `embeddings_cardbert.bin` | 17.9 MB raw | **only when one card's table runs low** (below) |

(Sizes were measured on the function-space files, which the CardBERT ones match in shape;
since 2026-10-10 the pages fetch only the CardBERT set — see *One space* under Explore.)

The landing never reads the embedding matrix, so it is not requested there — a speculative
prefetch at landing was tried and removed, both because it was 16.8 MB spent on nothing and
because it showed up as contention that made two browser tests pass alone and fail in the
full run.

**Expansion is by threes, uncapped (2026-10-10).** `BRANCH_K = 3`: each click on the same
card adds the next three nearest not already on the graph — 3, 6, 9, 12 out of the table
(12 similar per card), then 15, 18, 21… from `MM.nearestLoaded(row, k, {exclude})`, a cosine
scan over the CardBERT matrix the table was built from, so the order continues rather than
jumping spaces. It stops only at `MAX_NODES` (500), and the status says so. It was 6, and the
third click on a card added nothing. The matrix is prefetched in the background once that
card's table has `2 * BRANCH_K` or fewer unseen neighbours left — normally its second click,
deliberately not its first, since most walks never click a card three times and the landing
prefetch above was measured as contention. When the click that exhausts the table finds the
matrix still downloading, the three join when it lands and the status reads "fetching more
neighbours…" meanwhile; when it is in hand the branch stays synchronous. Only `similar`
continues past its list: synergy and outclassed-by are rule-based lists, and a list that has
run out has run out. A **seeded** walk (deck or region) still awaits it: `linkWithinFromTable`
only links cards whose precomputed top-12 are also in the set, which on a 97-card deck is
38 links instead of ~290 — a visibly sparser graph, caught by the browser suite.

### Load figures, per mode (2026-10-28)

**Method.** Playwright driving Chromium 149 against `manamap serve` on this Mac (M1),
`.venv/bin/python` + a scratch script; each run a FRESH browser context (empty HTTP cache),
1440×900, `/api/page/state` blocked at the network layer so the pilot's own page-state
file was never written. *Time to usable* is `performance.now()` at the first poll (50 ms)
where the mode is usable: **Discover** `?card=Windfall` — `Discovery.isReady()`, the card
current and a node on the graph; **Explore** `?mode=explore` — the projection in and the
renderer's base fit computed (`getCamera() !== null`); **Build** `?deck=sharknado` — ≥ 90
graph nodes AND the status final ("Sharknado — 100 cards lit, …"). Bytes are same-origin
`encodedBodySize`; serve does not gzip, so they are RAW (GitHub Pages gzips — see the boot
table above for gzipped sizes). Two renderers, because the answer depends on how expensive
a frame is: **GPU** = new-headless Chromium (Metal, ~31 ms a frame on the atlas) and
**software** = the headless shell's SwiftShader (~141 ms a frame), which is what a loaded
machine looks like. Median (min–max) of 5 GPU / 3 software runs.

| mode | bytes (raw) | GPU before | GPU after | software before | software after |
|---|---|---|---|---|---|
| Discover `?card=Windfall` | 22.5–32.0 MB, 23–25 req | 449 ms (386–619) | 458 ms (417–659) | 314 ms (294–488) | 379 ms (338–462) |
| Explore `?mode=explore` | 22.6 MB, 23–24 req | 541 ms (534–578) | 505 ms (493–761) | 506 ms (497–537) | 538 ms (529–570) |
| Build `?deck=sharknado` | 43.6 MB, 47–51 req | **860 ms** (829–872) | **746 ms** (695–825) | **10,089 ms** (9,090–11,738) | **623 ms** (600–628) |
| Build, revisited (warm profile) | before 0.00 MB wire · after 0.02 MB | 491 ms (457–516) | 510 ms (470–538) | — | — |

Discover and Explore did not change (their load path was not touched; a 7-run re-check read
361–375 ms and 528–558 ms). Discover's byte count moves with whether the card panel's lazy
indexes (`obsolescence_index.json`, `combo_index.json`, ~9.5 MB raw) landed before the
poll fired.

**What Build was waiting on was not the matrix.** The 17.9 MB `embeddings_cardbert.bin`
was the open's LAST request (started at 630–670 ms GPU, 8.8–11.3 s software) and took
~50–200 ms itself. In front of it, `loadDeck` awaited twenty files one after another —
cards, watchlist, engine, prose, twelve stacks, the bracket report, combos, prices, info,
rating — each ~3 ms on loopback, but each await handed the main thread to the 34K atlas,
which was drawing and swaying behind the panel the whole time (the map is visible until the
graph claims `#plot`). One frame per request: ~360 ms apart in software, 8.6 s before the
graph could seed. Three changes, all in the browser:

- **`loadDeck` fetches every file at once** (`Promise.all`, each keeping its own
  absent-file rule; `cards.json` alone still fails the open), and `ensureShared` reads the
  manifest and `card_roles.json` side by side.
- **A deep-linked deck claims `#plot` for the graph at once** (`Build.enter` adds
  `force-mode` when `?deck=` will open on the graph view), so the atlas stops drawing while
  the deck loads; `applyView` settles it, and hands it back to the map if the deck fails.
- **The matrix's bytes start when a deck WILL open**: at boot on `?deck=`, and when Build's
  deck picker is focused or pressed (`MM.prefetchEmbeddings`). It fetches bytes only; the
  size check (`rows × EMBED_DIM × 4`) still runs in `fetchEmbeddings`, which awaits those
  bytes instead of asking again, because the card count may not have landed at boot. **Never
  on the Discover landing** (`test_the_deck_picker_starts_the_matrix_and_the_landing_never_does`),
  for the contention reason above. The request now starts at 130–300 ms.

**Across navigations** the bytes were already kept — and that was the hazard. serve sent
`Last-Modified` and no `Cache-Control`, so Chrome applied heuristic freshness (10% of a
file's age) and re-used files WITHOUT asking: 0.00 MB on the wire on a revisit, including,
for up to ~43 hours, a `cards.json` that a `regen` had rewritten under the same `?v=`.
serve's static files now carry `Cache-Control: no-cache`: the browser keeps the bytes and
revalidates each one, `SimpleHTTPRequestHandler` answers an unchanged file with a 304 and
no body (the matrix costs 300 bytes), and a changed one is never shown stale. 0.02 MB on the
wire for a whole Build revisit, at the same speed. The API stays `no-store`. The Cache API
was not needed: it would have kept the bytes with no way to know they were stale. (GitHub
Pages sets its own `max-age=600`; nothing here changes the deployed site's caching.)

A measurement through Google Chrome 156 (`channel="chrome"`) on the same machine read
Build at 25.9 s and Discover at 8.2 s, with the pilot's own Chrome at 41% CPU beside it —
too noisy to quote as before/after, and the reason the software column is in the table.

### Starting a walk from cards you name

`?cards=Sol+Ring%0ALightning+Bolt`, or a textarea on the panel. Two forms have to work —
`Zur the Enchanter`, and `1) zur, 2) sol ring` — and they need different splitting rules.

**A COMMA CANNOT BE A SEPARATOR.** 3,222 of 34,890 card names contain one (9.2%), and they
are overwhelmingly the legendary creatures somebody would actually seed a walk with:
*Miirym, Sentinel Wyrm*. Splitting on commas turns the commonest input into two cards that
do not exist, and it fails **silently** — the graph comes up short with nothing said.

So the **enumeration** is the separator. A `1)` / `2.` / `3:` marker splits an item only
where an item can BEGIN: at the start, after a newline, or after a comma or semicolon.
That last clause is the whole trick — it makes `1) Miirym, Sentinel Wyrm, 2) Sol Ring` two
cards while leaving `Miirym, Sentinel Wyrm` one. Requiring a boundary also protects the
**eight corpus names carrying a marker inside them** — `Vault 87: Forced Evolution` and its
five Fallout siblings, which a naive `/\d+[).:]/` cuts in half.

The normalised, one-per-line text then goes to **`Decklist.parse`, never a second name
reader**. That parser is fixture-locked in parity with `pilot/fetch_deck.py` and already
handles quantity prefixes, `*CMDR*` and printing suffixes. Normalising in FRONT of it costs
nothing; forking it would put a third decklist parser in a repo that has twice paid for
having two. Unresolved names are **reported**, never dropped — a typo that quietly yields a
one-card walk is indistinguishable from the feature not working.

**`Discovery.seedFromRows(rows, label, opts)`** is the shared path, and it exists because
writing a fifth caller by hand is exactly how the rule gets broken again:

> **Growing must never be able to delete.** `Force.enter([row])` REBUILDS — it replaces the
> graph with that one card. Two callers have shipped that bug, each destroying a walk
> silently.

So there are **two buttons and each says which it is**: *Start here* reseeds (the explicit
request that makes replacement legitimate) and *Add to walk* adopts, appearing only once
there is a walk to add to. A single button switching on graph state is the
control-means-two-things bug fixed in the atlas. `Force.adopt` is exported for this —
`branchByRow` was the only way in and it also pulls the row's relations, right for a
relation click and wrong for "add this card", where the graph grows by twelve when one was
asked for.

Three of the four seed sites route through the helper. **Build deliberately does not**:
`seedFromRows` ends by calling Discovery's `render()`, which would repaint Build's roles and
curve with Discover's landing controls — the defect `Force.renderPanel` was taught to avoid
by asking `MM.mode`. The panel belongs to the mode.

`?cards=` goes through the same reader as the textarea rather than splitting on commas
itself: query strings are the one context where a comma IS conventionally a separator, and
`URLSearchParams` has already decoded any `%2C`, so by read time the two are
indistinguishable. Ambiguous input reports itself unresolved instead of half-working. It
seeds **once** — `show()` then a reseed would draw a card, throw it away and draw the set on
the first frame anyone ever sees.

**One relation mechanism, one behaviour.** The controls live in `buildCardDetailHtml`, so
Discover, Build, the explore accordion and the browse panel all offer the same thing, and
`MM.relate(row, relation)` always does the same thing with it: grow the graph from that card.
From Explore that means switching modes — the click carries you into the walk, seeded on the
card you clicked.

**That dispatch must not fork.** Opening a linear **browse set** in Explore instead is
tempting — a scatter plot cannot grow — but sound reasoning gives the wrong result here: one
control would mean two things, so the same button would reward you differently depending on where you
happened to be standing, and the atlas was the version that felt dead. The fix is not to
teach the scatter plot to grow — it is to treat Explore as a **launchpad**: you go there to
see where things sit, then click to start walking from one. `Discovery.show` seeds the graph,
`Discovery.focus` re-centres it if the card is already present, and `Force.branchByRow` opens
the relation. The **Keep** control moved into the same shared HTML for the same reason —
keeping a card you spotted in the atlas is the same act as keeping one you walked to.

Box-select still opens a browse set; that is a different question ("what did I just lasso?")
and keeps the arrow-key walk.

**Seed only when there is nothing to lose.** Growing the graph must never be able to empty
it, and twice it could. `Force.enter` restores an existing graph *only when it is handed no
seed* — the `!rowIndices && nodes.length` branch — so an explicit `[row]` always takes the
rebuild path. `MM.relate` sent every card not already on the walk through `Discovery.show`,
which calls `newWalk(true)`; and `Discovery.enter` reseeded with `[current]`, which meant a
round trip to the atlas and back destroyed the walk on its own. The second one is why fixing
`relate` alone did not hold: the outer path had already wiped the graph before the inner
check ran.

The rule is now explicit in both places. Reseed only when `Force.nodeCount === 0`; otherwise
the card is **adopted** — `Force.adoptRow` adds it to the graph you already have, born at the
graph's centre of mass rather than at its world position (against an established cluster the
world position is usually off screen, which reads as a bug rather than as arrival) and linked
to whichever of its precomputed neighbours are already present. `branchByRow` then branches
from it normally. Two browser tests hold the line: one builds a walk, round-trips through
Explore, grows from a card that was never on the graph and asserts every original node
survives; the other asserts an *empty* graph still seeds, so the fix cannot become a no-op.

This replaced **Find Similar Cards** / **Find Synergies**, which were broken four ways at
once and untested: they took no card argument and read `selectedCards`, so they were silent
no-ops in Discover *and* the browse panel (both clear it), acted on the **wrong card** in The
Walk while drawing onto a hidden Plotly surface, and threw outright under `?renderer=canvas`
where `#plot` has no `.data`. Their highlight-trace machinery is gone with them.

### A cluster label is a camera move

Clicking a region label runs `focusRegion(id)`: frame the region from its members' **real**
extent (not the stored `w`/`h`, so the camera agrees with what is drawn after the supertype
filters) and draw only its members. Same points, same world coordinates, closer camera —
which is why picking keeps working.

It must not run **drill** — a different operation wearing the same gesture. Drill re-embeds
the subset from the 128-d vectors with stress majorization, so points fly out of their world
positions over 90 frames and land somewhere new. Right when you want local structure
revealed; disorienting when you clicked a name expecting to look closer. Drill stays on the
toolbar and box-select, where a re-layout is an explicit request.

Escape peels outermost-first: focused region → orientation lens → selection.

**Two bugs fell out of building it, both of the same shape — two places deciding one thing.**

`render()`'s group loop re-tested `activeSupertypes` against `allData`, while `filtered` (fed
to the contours and the status count) applied its own copy. Adding the region filter to
`filtered` therefore changed nothing on screen: 34,890 points still drawn for an 875-card
region. They now share one `visible(d, i)`.

And `updateLayerBy` moves points without telling the quadtree. The tree signature is layer
lengths plus endpoint ids — cheap on purpose, since a rebuild is 23.5 ms and `setLayers`
runs on every keystroke — and therefore blind to positions. A drill mutates coordinates for
90 frames with every one of those fields unchanged, so the tree went on answering with the
world-seeded positions it started from and hit-testing landed on nothing. That is exactly
"the points settle and then I can't interact with them". `mapRenderer.reindex()` is the
explicit "positions moved" signal, called once at settle and never per frame.

### The constellation: Explore grows in place

Clicking a relation in Explore adds the card and its relations to the graph **and stays
there**, drawing the edges at the cards' true atlas positions — so you see reach and
position at once, which is the one thing the force layout structurally cannot show.

This control has now been written three times and the history is the reasoning:

1. **Fork** — graph modes branched, Explore opened a linear browse set, because a scatter
   plot cannot grow. One control meaning two things is why the atlas felt dead.
2. **Carry you out** — a relation in Explore switched to Discover, seeded on that card.
   Better, but the map could still only hand you off, never respond.
3. **Grow in place** — the constellation appears on the map.

**Which relations earn an arc is measured, not chosen.** Median edge length as a multiple of
a random pair on the same map (re-measured 2026-10-10 on the tracked projections and
neighbour tables; only the CardBERT map is served now, the other two columns are where the
rule was learned):

| relation | default (colour/type) | ability (function) | **cardbert (the map)** |
|---|---|---|---|
| outclassed-by | 7.19u — **0.29×** | 1.33u — 0.07× | 8.81u — **0.39×** |
| similar | 14.25u — **0.57×** | 0.28u — 0.02× | 0.21u — 0.01× |
| synergy | 25.17u — **1.00×** | 22.67u — **1.24×** | 22.89u — **1.01×** |

`MAP_ARC_RELATIONS` holds one entry, `cardbert`, and encodes exactly that:

- **outclassed-by** is real structure on CardBERT — long enough to see, short enough to
  mean something — so it is drawn.
- **similar** is stacked (0.21u apart on a 54u map), because the map and the neighbours come
  from the same model: distance on the map already IS similarity. An arc is a pixel
  pretending to be information, so none is drawn and the status points at **drill**, which
  already exists and is the honest answer to "these are all on top of each other".
- **synergy, every map** — indistinguishable from random, and that is *correct*: synergy is
  complementary, so partners belong in different regions by construction (blink finds an ETB
  creature). It is orthogonal to every 2-D projection here, so it is **never** drawn as an
  atlas arc. The partners still join the graph and the status points at the force layout,
  where adjacency IS the geometry.

Drawing all three would have looked richer and rendered the most interesting relation as
spaghetti. Three browser tests hold the line, including one asserting every arc **terminates
at a real card's atlas position** — the actual claim the picture makes.

### session.js — one answer to "what am I holding"

Eight "set of cards" containers, seven answers to "which card is selected", nothing
reconciling them. That is not untidiness, it is the mechanism behind the complaint: a click
was a *read* in Explore (`clearSelection` + `addToSelection`, opens a panel), a *write to a
list* in Build, and a *structural mutation of a graph* in Discover — because each mode wrote
somewhere different.

`Session` owns the **focus** and the **library**, and is the interface everything asks.

**It does not own the graph's storage, deliberately.** `force.js` (removed 2026-12-10) holds nodes as live d3
bodies whose x/y/vx/vy are mutated every tick and whose identity d3 owns; a second
membership array would be exactly the duplicate model this exists to delete. So force
registers itself via `Session.useGraph({rows, links, has, grow})` and Session delegates.
One interface, one storage, nothing to drift. `Session.links()` returns links as **rows**
rather than node objects, so a consumer with no simulation — the atlas — can read the same
relations and draw them at world positions.

Out of scope on purpose: `Build.active` and `Drill.indices` are different
concepts (a deck under construction, a published decklist, a re-layout subset). `browseSet`
stays too: box-select answers a different question and keeps its arrow-key walk.

### The orientation lens is live

`orientation` held `{rows: Set, label, anchor}` **copied out of `Force.rows()` at the moment
you entered Explore**, and never updated. Grow the graph and the atlas showed the old one
until you left and came back — a photograph of your walk. It now holds only `{label}`;
membership is `Session.rows()` read on every render and the anchor is `Session.focus`.

`test_the_orientation_lens_is_live_not_a_snapshot` grows the graph *while Explore is on
screen* and fails if the lit set does not move: 18 → 24 when measured. It engages the lens
explicitly first, because entry no longer does.

### One grouping registry — `MM.GROUPINGS`

A colour is a language, and this app was speaking two of them. The map coloured by
`COLOR_PALETTE` / `SUPERTYPE_PALETTE` / `RARITY_PALETTE` in `mana-map.js`; `build.js` kept
its own `FAMILY_COLOR` table for the role-budget bars. Same screen, same cards, two
unrelated palettes and two legends that could never agree.

`MM.GROUPINGS` is now the one definition: four groupings (`supertype`, `role`, `color`,
`rarity`), each `{label, keyOf(d), palette, order, ensure?}`.

- **`order` is authoritative.** `Object.values(groups)` is hash order, which made the legend
  shuffle between renders and match nothing else. Every surface that reports these groups
  sorts by it.
- **`ensure()` is for data outside the boot payload.** `role` lazy-loads `card_roles.json`
  (0.40 MB gz) when the grouping is *selected* — never inside the 1.91 MB discovery boot.
- **Build reads the registry through functions, not constants.** `familyColour()` /
  `familyPriority()` defer the `MM.*` read to first use; reading it at module scope would
  make `build.js` (removed 2026-12-10) depend on script order in `index.html`, and touching `MM.*` before
  `mana-map.js` has exported it aborts the IIFE and takes every later file with it.
- **Changing the overlay calls `regroup()`**, which repaints the map *and* Build's panel.
  Repainting only the map left the mana curve answering in supertypes after the overlay had
  been switched to roles.

Build's mana curve is **segmented by the current grouping** with a key, instead of one flat
gold bar. The legend rows are controls: clicking one spotlights that group, composed with a
focused region through a single `spotlightFor(g)` predicate — a group focus is one scalar
per trace and never touches the 34K per-point array.

Outside Explore the default overlay is **supertype** (Explore opens on **My decks** since
2026-10-28 — see "Explore opens as a lens"), with a frequency-aware palette: Creature is 55.1% of
the corpus (19,240 of 34,890), Planeswalker 1.0% (338), Battle 39 cards, so saturation runs
*inverse* to frequency. The previous palette gave Creature `#22C55E` — the exact green
`COLOR_PALETTE` uses for G — on more than half the points, so the supertype map read as a
broken colour-identity map.

### Atmosphere at altitude, crisp up close

Two ramps in `render/canvas.js`, pulling opposite ways, because zooming changes two things.

`closeness()` (0 at the whole-map fit, 1 by neighbourhood scale) drives point size and
alpha: points draw at a constant *screen* size, so without it a dense field reads as grey
haze far out and as sparse grey dots up close — the same dimness twice.

`auraLevel()` is its inverse and drives the additive halo and the radial vignette. Zoomed
in, Explore has to converge on Discover and Build, which are the same force engine drawing
plain dots with **no halo at all** — there is no `shadowBlur` in `force.js` (removed 2026-12-10). A halo that
grew as you approached broke that parity and sat on top of the points you were reading.

Both ramps use `transform.k`, which is **relative to `baseFit`** — k=1 is the whole-map fit,
not an absolute data→pixel scale. Constants written in absolute scale leave the ramp flat at
0 everywhere, and on/off then measures pixel-identical, which reads as "the halo does
nothing" rather than "the halo never ran".

The halo's cap is measured, because "some aura" and "a wash" are a factor of two apart.
Alpha coverage of the canvas at the fitted view, against a 4.5% no-halo baseline:

| cap / radius | canvas coverage | full-strength ink |
|---|---|---|
| 0.55 / 3.2x | 68.4% | 4.3% |
| 0.35 / 2.4x | 50.9% | 4.2% |
| **0.25 / 1.9x** (shipped) | **35.9%** | 4.2% |
| no halo | 4.5% | 4.1% |

Full-strength ink is flat across all of them: this only ever moves the halo, never the
cards.

### Ambient motion — the galaxy layer

At altitude the atlas turns. The whole field carries a slow differential swirl about the
fit's centre plus a bounded Lissajous drift, so clusters read as islands of a moving
system rather than as a printed sheet.

**The motion is in the projection, not in the data.** `wx`/`wy` are still the static
base-fit mapping; `proj(x, y)` is those plus a time term, and since every drawn thing
already funnelled through one function, adding it there moved the whole surface at once.
Moving the points instead is the one implementation that cannot work here — `buildTree`
is 23.5 ms and its signature is deliberately blind to positions, so per-frame mutation
either rebuilds the quadtree 20 times a second or reproduces exactly the stale-hit-test
bug `reindex()` exists to document, and every world-anchored overlay detaches with it.
Two callers deliberately keep the static mapping: the cached contour field (carried by a
single rigid rotation at the bulk radius instead) and `setCamera`'s target, which must
not jitter.

**`unproj` is an exact inverse, and the motion was designed so it could be.** The swirl
is a rotation about a fixed centre, so it preserves radius — which means the angle a
point was turned by is recoverable from where it landed. `pick` un-drifts, reads the
radial bin off the rotated radius, and rotates back. Measured: five named cards, five
exact hits at a 3 px pick radius, sampled across different phases of the sway. Hit-testing
against stored positions while drawing elsewhere would be tens of pixels out at the fit,
which in this corpus is a different card, and would present as a flaky map.

**It is a sway, not a rotation, and that is a correctness decision.** A galaxy that
genuinely rotates *winds up*: shorter inner periods wrap the arms, and cards PaCMAP
placed side by side end up a quarter of the map apart — the picture keeps looking good
while it stops being true. A rigid rotation avoids the shear and costs spatial memory
instead (the region you learned was north ends up west). So the excursion is bounded and
always returns: peak **32 px on a 900 px viewport**. Kepler survives where it is legible
— period varies with radius (T ∝ a^1.5, so the rim is slower than the core) and phase
lags outward, so each instant is a shallow spiral that unwinds and rewinds.
`test_the_drift_is_bounded_and_returns` asserts both halves, because an accumulating
motion passes "does it move" and fails only that one.

**It rides the aura's ramp and stands down for anything precise.** `ambient()` is 1 at
the fit and 0 by the time a region fills the screen (`K1: 6`, the same altitude the halo
fades at), so points slide home as you approach and Explore still converges on Discover
and Build up close. It also stops when the tab is hidden, when `prefers-reduced-motion`
is set (the boot default — the **Motion** button, in the ⚙ Map settings since 2026-10-28, reports the renderer's state
rather than the markup's), and when the canvas is off screen. That last check reads
`canvas.offsetParent`, **not** `host.offsetParent`: `#plot` is shared with the force
graph and stays visible in Discover and Build, so asking the host animated 34,890 points
into a surface nobody could see.

**At rest it stops** (2026-10-08). Ten seconds with no pointer, wheel or key
(`MOTION.REST_MS`) and the sway eases home over 2.5 s and the ticker stops; the next
input brings it back in phase. Before, an open Explore tab redrew every card ~20 times a
second forever — measured headless at ~1 s of main-thread work per second, still going
at 30 s, and the reason a screenshot of the Atlas timed out. After: no long task once it
settles. Settling is not switching off — `motion` stays true, `resting` says which; tests
shorten the wait with `mapRenderer.restMs`.

Cost control, since this is the first continuously-animating thing in the app:

| what | value | why |
|---|---|---|
| full draw | 9.9 ms | 34,890 points, unchanged from the static path |
| ambient cadence | ~20 fps | the sway travels 1–3 px/**second**; 60 fps buys nothing |
| hover/ripple cadence | ~30 fps | these do move fast enough to judder |
| per-point trig | none | 96 radial (cos, sin) bins, tabulated once a frame |
| label measurement | cached | `offsetWidth` forces layout; only position recomputes |

**Box select had to change with it.** A rotation maps a rectangle to something that is
not a rectangle, so the stored positions inside a screen marquee stop being an
axis-aligned range. `pickRect` pads its quadtree pruning by the largest displacement
currently in play and then decides membership by projecting each candidate *forward* —
exact, and it costs one projection per point the tree already visited.

### Touch: hover and click

The map answers back. Hovering a card draws a two-ring highlight that grows in over
~90 ms and then breathes; clicking one sends a ripple out from the point. Both are drawn
inside the world transform at a radius divided by `transform.k`, so they hold a constant
screen size at every zoom, and both are positioned through `proj` — a ring without the
ambient term sits beside the card it is pointing at. The cursor also becomes `pointer`
over a card and `grab` over empty space, which the surface previously never said: 34,890
points that all looked equally inert until you happened to click one.

These are the only self-animating elements in the renderer, so `wantsFrames()` counts
them — a hover or a click keeps the ticker alive for exactly as long as the animation
lasts. A hovered card that stops being drawn (a filter toggle rebuilds the pickable set)
clears the hover rather than just skipping the ring, or the ticker never stands down.

### Telescopic labels

Which names are on screen is a question about **depth relative to what is focused**, not
only about camera span. Answering from absolute span alone has two
consequences: L2 would need span < 6 while L2 spans are ~0.6, leaving 168 of the ability
map's 227 names unreachable; and focusing a region frames it without naming a single
thing inside it, so clicking into a country told you less than standing outside it did.

`regions_*.json` already carries `parent` on every entry, so the hierarchy needed no new
data. With nothing focused the span bands decide, L2 fading in far earlier than before. With
a region focused, its children are always named and its grandchildren appear once the camera
is close enough; everything outside keeps a faint L0 label, for the same reason focusing
mutes points instead of hiding them.

Two things fell out of it:

- **Labels below 0.09 alpha are dropped, not drawn.** Placement is greedy and sorted
  big-first, so a country name fading through 0.03 alpha still claimed the largest collision
  box on screen and suppressed the readable neighbourhood name underneath it.
- **The outline is written inline, scaled to each label's opacity.** Names sit at cluster
  centroids — on top of the densest colour — so they need a ring, not a drop shadow. But a
  fixed 0.95-alpha ring under a 0.28-alpha context label is more opaque than the text and
  renders as a dark smudge. CSS cannot see the per-label opacity, so `setAnnotations` emits
  the `text-shadow`. L2 labels also get `pointer-events: none`: every label is a DOM button
  over the canvas and therefore a hole in the map — a card underneath one cannot be hovered,
  because the pointer lands on the button and the canvas gets `mouseleave`. Countries and
  states keep their events because clicking them navigates.

### The boot map is `currentMap`, in both places

Explore opens on the **CardBERT** map — the only map since 2026-10-10. Two literals once had
the boot map hardcoded —
`fetch(MAP_CONFIGS.default.projection)` and `loadRegionData('default')` — so changing the
default left `currentMap` saying one thing while the coordinates, and then the region names,
came from the other. Neither errors: the projection silently draws the wrong positions, and
the label pass silently finds no data and emits an empty list. Both read `currentMap` now,
and the colour `<select>` is pinned from its JS default at boot rather than from markup
order. **The CardBERT map's region names are machine-generated**: `data/region_names.json`
holds no curated names for it yet (issue #38), so its labels are the colour/type/tag
labels `cluster-regions` derives.

There is no map switch any more. If one comes back: it must `reindex()` the quadtree, **after** the render that installs the new
layers. `buildTree` copies coordinates out of the *layer* arrays and `render()` rebuilds
those arrays, so reindexing first rebuilds from the outgoing layers and `setLayers` then
skips its own rebuild against an unchanged signature — the stale positions survive the very
call meant to remove them. It looks fixed and measures broken.

### stage.js — what the two canvas renderers stopped writing twice

There are two canvas renderers and there always will be: the atlas draws 34,890 cards at
fixed world positions (*where does this sit*), `force.js` (removed 2026-12-10) draws a few hundred at simulated
positions (*what is this next to*). They shared **zero lines** while separately implementing
canvas creation and DPR resize (character-identical, both carrying the same "cost an
afternoon" comment), d3-zoom wiring, the draw prologue, world→screen, screen→world,
fit-to-extent, the `/transform.k` constant-screen-size trick, and greedy AABB label
collision — which `render/canvas.js` openly noted it had copied from the graph engine.

`Stage` owns the **surface**: pixels, gestures, geometry. `surface()` + `surface.open()`,
`camera()`, `placer()`/`placeLabels()`, `drawEdges()`/`edgeInk()`. −114 lines across the two
renderers for +235 of shared primitive.

**Stage never stores a coordinate, and that is the load-bearing decision.** `force.js` (removed 2026-12-10)
mutates node x/y every tick; `canvas.js` never touches its points and moves only the
transform. An abstraction owning positions would have to serve both and become a union of
two designs. Callers paint inside a transform Stage sets up and hand it screen-space boxes.

Two places the API followed the caller rather than the reverse: label placement is
**incremental** (the graph draws each label on accept, caps on the number *accepted*, and
shares one collision set between edge and node labels so a reason can never sit on a card
name), and `drawEdges` takes a `relOf` callback because deck-ness is a property of the graph
— both endpoints from a loaded decklist — not of the link.

### Typed edges, and why `mode: 'lines'` was not enough

A `lines` layer is one flattened polyline with a single colour for the whole layer, excluded
from the quadtree so it can never be hovered. That draws Build's verified-line edges
and is structurally unable to say *this* edge is a synergy and *that* one an obsolescence.

`mode: 'edges'` carries `[{source: [x, y], target: [x, y], rel, reason, d}]` and hands the
inks to `Stage.INK`, so an edge means the same thing on the map as on the graph. Coordinates
are explicit rather than row indices — the renderer still knows nothing about cards, and the
producer already has the positions. Edge layers stay out of the quadtree (nothing to pick)
and out of the legend (a swatch would be a dot standing for a line). `curve` bows the line,
because a straight segment between two distant cards reads as an assertion about the space
between them.

`test_the_atlas_draws_typed_edges` asserts this by **reading pixels**, not by inspecting the
layer list: "the layer is present" is exactly the claim that passes while nothing is drawn.

**Synergy edges say why.** `neighbours.bin` v2 carries a uint8 reason code per synergy slot
plus the 24-entry vocabulary appended after the data, so branching stays synchronous and the
codebook never becomes a third fetch. Edges are inked by relation — deck gold, synergy violet,
obsolescence red, similarity cool blue — and synergy edges are labelled with their reason
("Sac + Death Trigger"), placed into the *same* collision set as node labels so a reason can
never sit on a card name, capped at 8 and dropped entirely past 60 nodes.

Those strings were already being computed and thrown away: the old Find Synergies wrote them
into a Plotly trace and then set `hoverinfo: 'none'`.

**When measuring label counts, wait for the layout to settle.** A cramped graph collides every
label, so `Force.edgeLabelCount` mid-settle reads ~0 and looks exactly like a broken feature.

**A click must survive a shaky hand.** `d3.drag`'s `clickDistance` defaults to **0**, so any
pointer movement between mousedown and mouseup makes d3 install a capture-phase suppressor that
eats the following `click` event. Measured on this page: 0px jitter delivered the click, **1px
and 3px swallowed it**. That is the whole of "some cards don't expand the first time, then work
if I click again" — the second click was just steadier. The drag now sets `clickDistance(6)`, a
tap tolerance: below it you meant to click, above it you meant to fling. The click handler also
falls back to the hovered node when the hit test misses, because the simulation keeps running
and a node can drift out from under the cursor between press and release.

**Names without hovering.** The graph places a bounded sample of card labels — priority to
hovered, pinned, the trail, then seeds — greedily, rejecting any that would collide. Labelling
all 500 nodes is a smear; labelling only the hovered one means the graph says nothing until
you touch it. The set thins when dense and fills in as you zoom, with no zoom logic of its own.
`Force.labelCount` exists because canvas text cannot be queried by a test.

**The hover card is bounded.** `positionPopup` clamps to the plot frame, and must measure
the popup only after the image has loaded. Measuring the instant the `<img>` is inserted —
before the network returns — reads height ~0, so the bottom clamp has nothing to clamp and a card hovered
near the foot of the page ran off it. The CSS now reserves the 488:680 card box so the height
is known before load, and the fallback is explicit.

**Three defects the single-seed landing exposed**, all fixed:

- **Every graph was a tree.** `branchFrom` skipped neighbours already present and only ever
  added parent→child edges. Invisible from a multi-seed start because `enter()` ran
  `linkWithin` first; from one seed it meant no cycles and no cross-links, so two
  near-duplicates reached down different branches sat far apart with nothing between them.
  Branching now links to cards already on the graph as well.
- **The panel followed the cursor.** `hovered || pinned` meant "click to open details"
  evaporated the moment the mouse moved. Now `pinned || hovered`.
- **A single seed was a 6 px dot.** The pinned card renders as real art — a DOM `<img>`
  over the canvas, *not* `ctx.drawImage`, because Scryfall's image endpoint redirects and
  the redirect chain refuses `crossOrigin="anonymous"` (verified: the load fails). Drawing
  it without that flag would taint the canvas and `getImageData` on `#forceCanvas` would
  start throwing, which a browser test depends on. Same DOM-over-canvas call as region
  labels, for the same class of reason.

**Relation counts are stated before the click**, because they are precomputed: "Similar 12
· Synergy 10 · Outclassed by 5". 23.6% of cards have nothing but similar, and a button that
turns out to do nothing reads as broken rather than as a fact about the card. Synergy is
exactly 10 partners for every card that has any, so the UI says it is a rule-based list
rather than a ranking.

### The library, import, and the hand-off

**The camera belongs to the user, and the layout arrives finished.**

Two things made this feel clunky, and they had one shape: the graph kept re-framing itself.

- `enter` ran `fitToGraph` on a 550 ms timer, **fourteen times**, plus once more on
  `sim.on('end')`. Zooming while it settled was overwritten by the next fit — the reported
  "zooming zooms back out". Auto-fit is now a *suggestion*: `fitToGraph(animate, auto)`
  returns early once `userAdjusted` is set, which any real pan, zoom or drag does.
  `ev.sourceEvent` is what distinguishes a gesture from a programmatic transform.
  `Force.fit()` is an explicit request and always wins.
- The initial layout animated from scaled world coordinates, so a loaded deck appeared as a
  distorted smear and collapsed inward over several seconds with the user locked out.
  `enter` now **pre-settles** it: `sim.tick()` advances the simulation *without* dispatching
  tick events, so a few hundred synchronous ticks cost milliseconds and nothing draws until
  the layout is done. Measured: a 79-card deck arrives arranged in ~120 ms and does not move
  afterwards. The simulation is then left **stopped** — dragging and branching reheat it, so
  it is alive exactly when something is happening.

`alphaDecay` moved 0.015 → 0.08 as a consequence. The slow decay existed so the initial
layout could be watched arranging itself; once that stopped animating, all it bought was a
graph drifting under the cursor for eight seconds after every branch. Now ~1.3 s: new cards
fly out, find their place, and stop.

**Loading a checked-in deck.** The picker reads `data/decks/index.json`, and `loadDeck(slug)`
resolves that deck's `cards.json` against `viz_index` — so it needs neither the projection nor
Build's deck picker. It differs from a pasted import in the way that matters: the manifest carries a
**known** commander, so it is ringed and centred rather than inferred from a `*CMDR*` marker.

**Both deck pickers offer only decks you can work on** (2026-10-09). Build's `#deckLensSelect`
and Discover's "Load one of my decks…" list the manifest's live rungs only, grouped
**Brewing / On the bench / Sleeved** — a broken-down, retired or superseded deck is not
offered. One predicate, `isWorkableDeck(entry)` in `api.js`, over the manifest's `stage`
(`promote.stage`; null for any lifecycle status), so the two pickers cannot disagree. An
archived deck still **opens by link**: `index.html?deck=<archived>` is an inbound contract
from every published page, so `Build.enter` is unchanged and the picker shows it as one
selected, disabled option, "<name> — archived, read only".

**Brought versus found is the visual language.** Nodes carry `deck` and `commander` flags set
at `enter({deck: {rows, commander}})`; anything `branchFrom` adds is by construction neither.

| | radius | fill | ring | edges |
|---|---|---|---|---|
| commander | 9 | full | double gold | warm |
| deck card | 6 | full | thin white | **warm gold, 1.7px** |
| explored | 4.5 | 50% alpha | none | thin cool blue |

That is what lets a deck stay legible as a structure while you explore outward from it — and
labels follow the same priority, naming the commander and deck cards before anything you
wandered into. `Force.membership()` exposes the split for tests, since none of this is
queryable from canvas pixels.

**The graph drives the panel.** Clicking a card calls `Discovery.focus(row)`, so the panel
shows that card's art, its relation counts, and a Keep button that adds the card you actually
clicked. `focus` is deliberately not `show` — `show` reseeds the graph, and opening a card you
walked to must not discard the walk that reached it.

**The library** is a deliberately light selected-set, separate from the graph: the graph
is where you are LOOKING, the library is what you are KEEPING. It is called a library
rather than a basket or a tray because in Magic your library IS your deck — the cards you
gather while brewing are the deck you are gathering. (Distinct from **the bench**, which
is every deck you own.) It is the fifth "set of cards"
idea in this codebase and the only one that exports.

**Import** parses a pasted Moxfield export with `viz/js/decklist.js`, resolves names
against `viz_index.json`, and seeds the graph with the whole list, commander pinned. It
deliberately does **not** touch the deck picker: `build.js` (removed 2026-12-10) refuses any slug absent from the
CLI-built `data/decks/index.json`, and an imported deck has no slug and never will.
Measured on the tracked Edgar list — 136 entries, 129 unique cards, 0 unresolved, 26 ms.

Pinning uses `Force.pinCard`, not `focusCard`. `focusCard` *branches*, so importing a
129-card deck produced a 135-node graph — six cards the deck did not contain.

**Optimize is a brief, not a button.** There is no backend and this does not add one: the
pilot loop is 6–10 serially dependent LLM subagents costing ~330k–1.7M tokens, and a
static page cannot run Python. The library emits a JSON brief (download + clipboard) naming
the cards and candidate commanders, which a human pastes into Claude Code where that loop
already works. The brief says so in its own `next_step` field.

## The canvas renderer — Phases 2–3 of the migration

`viz/js/render/canvas.js` draws the map, and is now the **only** renderer: Plotly is
deleted, there is no CDN tag, and **`?renderer=` no longer exists** — nothing in the JS
reads it. The section below is the record of how it got there, from when both were live at
once and that flag switched between them so they could be compared on identical data. The
graph engine proved the machinery on 500 nodes; this points it at 34,890.

*(A flag that outlives its migration reads as a supported option. Left as history in the
prose below, deliberately, because the comparisons are the reasoning — but the heading and
anything that looks like an instruction must not offer a switch that is gone.)*

**The layer format IS the trace format.** A layer is a Plotly-shaped
`{x, y, customdata, name, visible, mode, marker: {size, color, opacity, symbol, line}}`, so
`render()` builds one structure and hands it to whichever renderer is active. No adapter to
write now and delete later, and no second definition of what a layer is.

Measured on this data *before* it was written, because the decision rested on the numbers:

| | Plotly | canvas |
|---|---|---|
| `render()` | ~30 ms | **15 ms** |
| Box-select (22,161 caught) | **138 ms** per mousemove | **4.5 ms** |
| Hover pick | — | **~0 ms** |
| Draw 34,890 points | — | 7.8 ms batched · 16.9 ms per-point |
| Quadtree build | — | 23.5 ms, cached across renders |

Two decisions worth keeping:

- **Batch one path per colour.** 7.8 ms versus 16.9 ms issuing a fill per point — 128 fps
  against 59. The map already groups by colour/supertype/rarity, so the grouping is free.
- **`setLayers` draws synchronously; only pan/zoom coalesces through rAF.** A filter toggle
  is a discrete state change and the caller wants it now — and rAF does not fire in a hidden
  tab, so an rAF-only draw leaves the canvas blank until focus and leaves the browser tests
  unable to see anything.
- **The quadtree is cached** on a signature of the pickable layers. Rebuilding is 23.5 ms and
  `setLayers` runs on every filter and keystroke, most of which do not change the point set.
  Without the cache `render()` was 38 ms — slower than Plotly.

### Phase 3 — the four things Plotly still owned

Each was the last reason to keep a Plotly code path, and each came out better on the way
across rather than merely equal:

- **Region labels are now real DOM** (`.map-label` buttons in `.map-labels`). Plotly drew
  them as layout annotations, which meant a relayout to change one, a click hit-test written
  by hand against anchor positions, and no crossfade — the L0→L1 handoff *popped*, because
  the only way to fade was rebuilding an `rgba()` alpha on the 150 ms debounce. They are now
  a CSS `transition` and an ordinary `onclick`, positioned with a `translate()`.
- **Contours are `d3.contourDensity`**, computed in base-fit space and cached on the same
  quadtree signature. Plotly's `histogram2dcontour` auto-binned to whatever extent it was
  handed, so its levels were never comparable between two filter states; these are.
- **The legend is a positioned `<div>`** built from the same layer list that draws, so it
  cannot disagree with what is on screen.
- **Box-select is the quadtree** — shift-armed marquee, `pickRect`, 4.5 ms against Plotly's
  138 ms per mousemove.

Two things needed for correctness rather than parity:

- **Per-point opacity**, batched by `(colour, opacity)` bucket rather than `colour` alone.
  Build's map view dims 34,000 points against ~100 with an opacity *array*; without this the canvas
  had no way to draw it and fell back to a scalar.
- **`updateLayerBy(flag, patch)`** — the `Plotly.restyle` fast path. Drill pushes ~90 frames
  of stress-majorization positions; rebuilding every layer per frame would have made the
  animation the slowest thing on the page.

**Camera moves apply instantly in a hidden tab.** `setCamera({animate: true})` runs a d3
transition, which is rAF-driven and therefore does not advance in a background tab — the
move silently never happened. That is the fourth rAF-throttling bug in this file's history
(`schedule()`, `ResizeObserver`, CSS transitions, and now transitions); a camera that
arrives without easing beats one that never arrives.

## Render cost, THE PLOTLY ERA — the rules that keep it snappy

**Plotly is gone; the renderer is `js/render/canvas.js`.** Everything below was measured
against the Plotly scattergl map and is kept because the four rules outlived it — the
numbers are the argument for each rule, not a description of today's frame. Read it in the
past tense; the canvas section is the live one.

The map drew 34,890 WebGL points. Four rules, each of which was violated and measured:

**Never build what nothing displays.** Every trace sets `hoverinfo: 'none'` and nothing
reads `trace.text`, but all of them were building hover strings anyway — ~34,000 `escHtml`
calls per render, four chained global regexes on three fields each. **37 ms of a 90 ms
render, for output that was discarded.** `buildHoverTextMinimal` is kept and exported for
when hover is turned on; call it from the hover callback for the point under the cursor,
never in bulk.

**One `Plotly.react` draws everything.** `react` replaces the trace list, so it dropped the
selection highlight and `updateSelectionHighlight()` added it straight back — an extra
`addTraces` of the entire selection per render, which with a 15,000-card browse is a full
rebuild on every pan, filter and panel open. `render()` now folds `buildSelectionTraces()`
into its own trace list.

**Scalar opacity, unless a mode genuinely needs per-point.** Per-point opacity means a
34,000-entry array per colour group plus Plotly's per-point WebGL path. Build's map view dims
*everything* and redraws its 99 on top, so one scalar is equivalent — it declares
`dimsAll()`. The deck builder dims a real subset (format-illegal, colour-identity
violations) with nothing over it and keeps the array.

**Do the work once per gesture.** Box-select decides its destination before building
anything: constructing the 8-card stack, rendering the panel and rebuilding the highlight,
only to discard all of it for a big box, is three wasted passes. One pass over the points,
one destination.

Measured, same page, median of 7:

| | before | after |
|---|---|---|
| `render()`, nothing selected | 90 ms | **30 ms** |
| `render()`, 15,000-card browse | 128 ms | **36 ms** |
| Arrow press while browsing | 25 ms | **16 ms** |
| Plotly calls per render | react + add + delete | **react** |
| Plotly calls per arrow press | delete + add | **restyle** |

**What was slow and was not ours — and is now fixed by not being Plotly.** A shift-drag
fired `plotly_selecting` on every mousemove and Plotly hit-tested all 34,890 scattergl
points each time, **measured ~138 ms per event**. That was the dominant cost of box-select
and it was inside Plotly. The canvas renderer box-selects on a quadtree instead:
**4.5 ms against 138 ms** (`mana-map.js:2912`). Nothing here is a live cost.

## Data cache-busting

`MM.DATA` URLs carry `?v=DATA_VERSION`. **Bump it when a data artifact's schema changes** —
a new key, a renamed field, a changed shape — not for content refreshes, where serving a
slightly stale copy is harmless.

This exists because `membership` was added to `regions_*.json` and every browser that had
already loaded the map kept serving its cached copy, so drill-by-region found no membership
and disabled itself. It failed politely, which is what makes the class expensive: the code
was right and the bytes were old.

## Cache busting

Manual `?v=N` query strings, on **every script and stylesheet tag of the page you
touched** — not just two pages. `index.html` carries **twelve** script busts plus
`mana-map.css` (removed 2026-12-10); `deck.html` carries **six**, and `branch.html`, `workbench.html`,
`library.html` and `spaces.html` **five** each, plus their stylesheets. Every bust in the
repo currently moves together at `?v=241`. **Bump before pushing** — Pages/browser caches are aggressive.
On `index.html` all thirteen script busts must move together and a test asserts it, because
a mismatched pair is how `build.js` (removed 2026-12-10) ends up talking to a stale `mana-map.js`. The trap the
two-page framing created: `shell.js` is shared by five pages, so bumping only `deck.html`
ships it stale on four.

For contrast, the handbook's stylesheet is **content-addressed** (`?v=<sha8>` from the CSS text), so a stylesheet change there obligates rebuilding every handbook page but can never go stale. That is the pattern to copy if `viz/` ever outgrows manual bumps.

## Data paths

**Two registries, one per page** — the map's and the dossier's, deliberately disjoint:

- **Map** (`mana-map.js` (removed 2026-12-10)): the `DATA` map at the top (built on `DATA_BASE = '../data/'`) holds all seventeen card-map entries (`cardFlags` at boot, `comboIndex` lazy). `MAP_CONFIGS` (per-map projection/embeddings/regions) and every fetch reference it; `build.js` (removed 2026-12-10) and `discovery.js` consume `MM.DATA.*`. Add new card-map files there, never as inline literals.
- **Dossier** (`deck-view.js`): `BASE = '../data/decks/'` plus a `FILES` map of per-deck artifact names. It fetches `data/decks/index.json` first — the manifest written by `manamap pilot build-index`, carrying the deck list and each deck's **passing** stack filenames, because a browser can list neither the deck directory nor `stacks/`. Never hardcode a deck list; add a deck and re-run `build-index`.

## window.MM API surface

**The `window.MM = {...}` block at the foot of `mana-map.js` (removed 2026-12-10) is the list.** A
hand-maintained copy here was wrong in both directions for months — it named `findSimilar`
and `findSynergies`, which are not exported at all (they survive only as a comment
recording the broken originals), and it omitted roughly twenty members that are, including
`openCard`, `relate`, `keep`, `GROUPINGS`, `SPACES`, `setSpace` and `DATA_VERSION`. Read
the block; do not read a transcription of it.

What is worth stating and cannot be read off the block:

- **Exports are meant to have a live caller** (build.js, a generated onclick handler, or
  `index.html`); callerless ones were trimmed in 2026-07. That is an intention, not an
  invariant — **`MM.getSynergyGraph()` has no caller anywhere in `viz/js/`**, which leaves
  the 27.8 MB `synergy_graph.json` registered in `MM.DATA` and never fetched: exactly the
  position `docs/gotchas-viz.md` calls a trap, because a registered-but-unfetched entry
  looks live to every reader.
- **`getEmbeddings()` resolves to the shared cached instance**, so a consumer awaits it
  rather than downloading its own copy of a ~17 MB payload.

## Formats: a 60-card deck is not a Commander deck (C7, 2026-10-09)

`pilot/formats.py:FORMATS` is the source of truth; the pages read a mirror of it,
**`window.FORMAT_SPECS`** in `api.js` (aliased `MM.FORMAT_SPECS`), because all seven pages
need it and only `index.html` has an `MM`. One entry per format —
`{name, size, exact, copies, commanders, sideboard}` (`size` is `deck_size`, `exact` is
`exact_size`, `copies` is `max_copies`, `sideboard` is `sideboard_size`) — kept as strict
JSON so `tests/test_viz_format_specs.py` can parse the literal and hold every format and
every field to Python, both directions. `formatSpec(key)` returns a spec (no key, or an
unknown one, is Commander); `formatOptionsHtml(keys, selected)` renders the `<option>`s
for **both** format pickers — Build's new-deck form (fed the server's buildable keys) and
Discover's hint — so a format reads `Modern — 60+, 4-of` wherever it is chosen. Nothing in
`viz/` may hard-code a 99 or a 60: "the 99" is `size - commanders`.

Where the deck's format comes from: the manifest entry's `format` (on every entry since
`MANIFEST_VERSION` 7), then `cards.json`'s, then Commander. The fixture is `elves`.

- **Session** holds `format` beside `commander` (`Session.format`, `.formatSpec`,
  `.setFormat`), persisted under `localStorage['manamap-format']`. `setCommander(row)`
  returns `false` and says why on the status line when the format has no commander slot;
  `setFormat` to such a format clears a commander already held. Build writes the format
  when a deck loads, Discover when it loads a manifest deck or the pilot picks one, and a
  pasted list with a `*CMDR*` marker puts it back to Commander.
- **Build** keeps it on `active.format` / `active.spec` (`Build.deckFormat()` reads it —
  the old module-level `format` was never reassigned). The stats tile is `N / 60+`
  (`+` when the size is a minimum) and counts the list on disk. The subtitle LEADS with the
  deck's count for every format — `#buildDeckCount`, `60 / 60 cards · Modern`, `100 / 100
  cards · <commander>` — then the format where there is no commander. It read `Modern · 60+
  cards` until 2026-10-11, the format's RULE, which read as the count, and a pilot opening
  Elves could not see how many cards it held. `Build.deckCount(copies, spec, pending)` is
  the one home of its text and its `.is-off` rule (short of the size, or anything but the
  size in an exact format; drawn in `--stamp-red`); while the tray has edits it shows
  `DeckEdit.pendingCopies()` with a trailing `· N pending`, and `deck-edit.js` repaints it
  in place at the end of `paint`/`paintAll` — no panel re-render; `isCommander` and the gold ring exist only when `spec.commanders`. The "grey
  out what you cannot play" lens dims by `isLegalInFormat(d, active.format)`, and by colour
  **only where the format has an identity rule** — a red card is legal in a green Modern
  deck. `deckColorIdentity()` unions `ci` over the main rows when there is no commander;
  the card panel reports it as `colours … has no identity rule`, never as off-colour, and
  says "In the 60". Game Changers are not flagged outside Commander. `cards.json`'s
  `sideboard` renders as **Sideboard (N)** below the role budget — not on the map, not in
  the graph, not in the copy count.
- **"Set as commander"** is offered only on a legendary creature AND when
  `Session.formatSpec.commanders`.
- **Discover's brief** sizes `must_include` by `size - commanders` (99 / 60), exports
  `format`, and in a format with no commander omits the `commander` key and the "blocked"
  note (the next step says the builder is Commander-only and to `check-in` instead).
  **A pasted list never has its format guessed**: with no commander and either a sideboard
  or ≤ 75 main copies, the format stays where it is and a one-line hint — "N cards and no
  commander — pick a format" — appears with the picker (`#dcFmt`). Choosing is the pilot's
  act; sixty cards is Modern, Pioneer, Standard, Pauper or half a Commander deck.
- **The deck page** reads `info.format`: `theN(d)` gives "The 99" / "The 60" (the roster's
  promise, the brief caveat, the combos todo); the roster's commander split and the brief's
  "Why this commander" render only with a commander; the cover's `Commander by T6` becomes
  a Format head. The goldfish, vitals, bracket and table panels render **`na(...)`**, not
  `absent(...)`: `absent()` is a call to action that names the command which would fill the
  panel, and on a Modern deck that command is one the bench refuses. `na()` says "Not
  measured for Modern: the goldfish and Forge are Commander-only." (the bracket: "the
  bracket is a Commander construct.") with no command and no button. The audit panel
  lists `audit.json`'s `not_measured` axes, one line each with its reason — fetched only
  for a non-Commander deck, since `info.audit` carries only the verdicts.
- **The workbench** subtitle (card and fleet table) is `Modern · G · 60 cards` for a deck
  with no commander; the art is the entry's `image`, as for every deck.

## Moxfield: out by paste, a link by hand, in by paste (Area D, 2026-10-09)

Moxfield has no public API and no write API, and its Cloudflare front 403s every
server-side request (`docs/integrations.md`, "Moxfield"), so the pages never talk to it
except once, from the pilot's own browser, in Discover. Three surfaces:

- **The deck page's "Copy for Moxfield"** (cover sheet, `deck-view.js`) puts the list on
  the clipboard and opens `links.moxfield.url`, or `moxfield.com/decks/personal` when no
  link is recorded, in a new `noopener` tab, with the hint "paste into Moxfield's import
  box". The text is `manamap pilot deck-export <slug> --format moxfield`'s, byte for
  byte. With a local server the page runs that command through the read-only `cli`
  endpoint (`Api.call('cli', {argv: ['deck-export', slug, '--format', 'moxfield']})`).
  **On the static site it reads the deck's `decklist.txt`**, not `cards.json`, and
  renders it through `Decklist.parse(text, {printings: true})` + `Decklist.render`
  (`decklist.js`, now also loaded by `deck.html`), the browser mirror of
  `check_in.render_decklist`/`render_line`. `cards.json` carries the RESOLVED printing of
  every row (sharknado's list names no printing and its `cards.json` names a hundred), so
  exporting it would pin Moxfield to printings the pilot never chose and disagree with
  the CLI. The `printings` option is opt-in: the default parse is still the parity
  contract's `{name, quantity, is_commander, board}`. `tests/test_viz_moxfield.py` holds
  parse→render to `deck_export.export` on every tracked deck. With no clipboard, the text
  is shown in a `<pre>` instead and no tab opens.
- **A recorded link** (`deck-link` → `links.json` → the manifest's `links`, present only
  when the file exists; `MANIFEST_VERSION` 8) shows as a small "Moxfield ↗" on the
  deck page's cover (`a.cov-moxfield`) and on the workbench card (`a.wb-moxfield`).
  Both pages check the URL against `deck_link`'s pattern themselves before writing an
  href, because an href is where a bad string becomes a live `javascript:` link.
- **Discover's import box** (`#dcImport`): a pasted `https://(www.)moxfield.com/decks/<id>`
  tries ONE browser-side `fetch('https://api2.moxfield.com/v2/decks/all/<id>')` with a
  5 s `AbortController` timeout. Success maps `commanders`/`mainboard`/`sideboard` (v2's
  name-keyed boards, or v3's `boards.<b>.cards`) to `N Name` lines and hands them to the
  ordinary `importText`; the printing is dropped, since a lower-case set code would not
  match the parser's pattern and would stay inside the name. ANY failure (CORS, 403,
  timeout, a non-JSON challenge page, no cards) shows one sentence in `#dcImportNote`:
  "Moxfield blocks direct reads. Open the deck on Moxfield, Export → Copy for Moxfield,
  and paste the text here." No retry, and never through `manamap serve`: a server-side
  request is exactly what Moxfield refuses, and only the pilot's browser has a chance.

## The workbench (`workbench.html`) — the landing page

The front door for a **pilot**, as `index.html` is the front door for the corpus. It
fetches every deck's `info.json` from the manifest (N+1 requests, no new artifact) and
answers one question: *which deck should I spend tonight on?*

**Lighter since 2026-12-10** (the pilot: "too much text, too hard to parse"; about 1,800
words on the page became about 570). Top to bottom in the racks view:

1. **The Jarvis terminal**, the same session as `jarvis.html` (`jarvis-term.js`,
   `src/manamap/term.py`); idle until started, hidden with no local server.
2. **Needs attention**: one line each, the deck, the thing, the command that settles it.
   Two sources, neither computed on the page: a version accepted and not merged
   (`info.json`), and the findings from `/api/diagnostics` (local only). Six lines at most;
   the rest are a link to the Jarvis page. Absent when there is nothing.
3. **Open branches**: one line each (`BranchRows.row(…, {compact: true})`): deck, the branch
   in Jarvis's words, state, the call. The blurb is the row's tooltip.
4. **The racks of cards**: art, name, version stamp, one row of chips, and an "N branches"
   chip. `info.lead` is the title's tooltip; a rack's blurb is its heading's tooltip. No
   paragraph on a card (a test holds that). The "Accepted, not merged" rack is gone: those
   are lines in Needs attention, and the chip still marks the deck's card.

Two views over the same payload, toggled and carried in the URL
(`?view=table&sort=played`, written with `history.replaceState` so a sorted view is
linkable and the back button is not filled with noise):

- **Racks**, in render order: a **drafts** rail, then *Accepted, not merged* (a branch
  proposed as the deck's next version and not yet merged — a deck appears here AND in its
  own rack), *Sleeved* (built in paper, playable tonight), *On the bench* (lists, build plans
  and decks under research), *Brewing* (fresh builds optimised for throughput, not
  rigour) and *Archive* (broken down, superseded, retired, or put down — kept readable).
- **The fleet table** is one row per deck across record, stages, evidence, table and
  open work, sorted **five** ways (`workbench.SORTS`): *recently played*, *needs game
  logs*, *needs analysis*, *accepted, not merged*, *optimisations identified*. Every sort
  maps to a predicate `deck_info._next` already computes — the page adds no judgement of
  its own.

**`info.next[0]` is the last column and gets its OWN full-width row.** As a cell it
broke the table: every other column is `nowrap`, so their widths summed past 100% and
the browser pushed the whole thing behind a horizontal scrollbar. It is a sentence, not
a cell, and the fix was to stop treating it as one.

**Three labelled links per card — MANUAL · DOSSIER · ON THE MAP — and no whole-card hit
target.** The card used to be one `<a>` to the dossier with a small separate manual
link, which is the interaction bug this repo already fixed once in the atlas: *a
control that opens two different things depending on where you click*. Every
destination is now named. `ON THE MAP` is `index.html?deck=<slug>`, the documented
inbound contract that lands in Build with the deck loaded.

**The bug worth remembering**: the games/record chip read `info.status.games`, and
`deck-info` writes the games under **`info.record`** — `info.status` is the stage-count
block. The chip had never rendered once, on any deck, so two decks with logged games
looked identical to nine without. It survived because a missing chip is invisible; a
wrong chip would have been reported in a day.

`workbench.js` shares `deck-view.js`'s shape deliberately: an IIFE that exports nothing,
depends on no `MM`, and reads only committed artifacts. Neither page loads the map.

**The workbench's Teaching rack (2026-11-03).** A manifest entry with `purpose: "teaching"` sits on
its own rack under Sleeved, and in no other rack or the Fleet table, whatever its rung or lock.

**The card leads with the deck in one sentence and its latest call (2026-11-22).**
`info.lead` is the Context Summary's first sentence with its links flattened
(`deck_info._lead`), drawn under the commander line before any chip; `info.studies[0]` —
the call, who decided, the branch — follows the chips. The sim, experiment and question
count chips are gone from the card (instruments' tallies, not the deck; the fleet table
still carries the runs). Every branch row (`BranchRows.row`, shared with Build) carries
its study's call and leads its links with `#study`. `tests/test_viz_branch_chapters.py`.

## The branch page (`branch.html`) — four chapters, the call first (2026-11-22)

Measured on sharknado@jaws-v1 before: 12,466 px at a 693 px viewport — 18 screens, 15
panels, nothing folded but the goldfish (which was open), the glossary alone 2,712 px.
Fifteen functions build its panels and three of them arrive by fetch into slots, so the
page was not rewritten: `arrange()` creates four chapters and moves every panel it knows
into one by id (`PLACE`, in `ORDER`), on the first render and again from the
`MutationObserver` as late panels land; `foldPanels()` wraps every panel past the call
in a `<details>` inside its own `<section id>` with the title in the summary and a count
beside it (`data-note`, else `FOLD_COUNT`). After: ~4,300 px.

| # | chapter | holds |
|---|---|---|
| 1 | **The call** | the study (first, whatever order the fetches landed), the proposal (deck, why, goal, the swaps table) |
| 2 | **The cards** | the net change list/gallery, proven lines on this branch, what Forge's AI did with each add, the marks at the table |
| 3 | **Instruments** | the goldfish (its own `<details>`, now CLOSED, the read in words first inside it), what it cannot see, the mana, the real table, the deck's own goldfish |
| 4 | **The trail** | the trail, the bench verbs, candidate swaps, the deck's other branches, what the figures mean |

The nav is the chapters. Every id is unchanged, so the workbench's `#measured`,
`#net-change` and `#swaps` links land and open their fold (`openHash`). A browser test
that reads a folded panel unfolds first (`_branch_page` in the behaviour suite does, as
do the bench-verb tests); the chapter tests do not.

## The deck dossier (`deck.html`)

**The art (`#panel-art`, 2026-11-03).** Every line of the list as the card it is: art, artist,
set and number, foil, and a "not pinned" mark on a card nobody chose. Viewing is static.
With a server, a tile opens its printings (`Printings.stripHtml`, shared with Build) and a pick
posts `art/set`, polled as a job; **Pin everything shown** is `art/pin-shown`, **Undo** is
`art/undo`, and **Copy for Mana Pool** is `order --check`, or on the static site the same lines
written from the list. Moving one tile of a split card posts all its arts, so the others stay.

### It is a DOSSIER, not a report — five chapters, one screen open

A report has a conclusion; a dossier has a **latest entry**. The page renders
five chapters whose order is owned by **`pilot/page_spec.DOSSIER_SECTIONS`**
and transcribed into `deck-view.js`'s `DOSSIER` literal, with
`tests/test_viz_deck_lens.py` locking the two together — the same contract
`decklist.js` lives under. Before that the order was an anonymous array inside
`render()`, so "what sections does this page have, and why that order" was
answerable only by reading the assembly line.

**Rebuilt for the pilot 2026-11-22.** Measured on sharknado the eight-chapter page was
72 screens and 33 panels with nothing folded; the handbook's authored half — the
mulligan, the turns, the emergency procedures, the table read — was not on it at all
(`manual_prose.json` and `poh_procedures.json` rendered only under `manuals/p/`, which
PRD v2 unlinked), and the captain's-log lessons sat at screen 45. Now:

| # | chapter | open | folded behind a title and a count | from |
|---|---|---|---|---|
| 1 | **Brief** | the cover (bracket floor + dated DTI, record on this list, latest study), What it is, How it wins with the first keep rule | the rest of the summary, What to do next | `info.json`, `CONTEXT.md`, `manual_prose.json`, `poh_procedures.json` |
| 2 | **Play it** | Mulligan; Lessons from the log (this list first, older lists folded) | The turns (one fold per phase), When it goes wrong (one per condition), The table (threat, seat by seat, handling), What to fetch, the Context's pilot notes | `manual_prose.json`, `poh_procedures.json`, `captains_log.json`, `tutor_guide.json` |
| 3 | **The cards** | The 99 with the curve | cards by job (the Context), known combos, the verified lines with their argued intros, deck regions and map, the art | `cards.json`, `CONTEXT.md`, `combos.json`, `stacks/`, `deck_map.json` |
| 4 | **The record** | the game record; Branches while one is in flight | every game and the read, change history, versions, studies, open questions and leads, the brief, the build record, the assessment | `log.jsonl`, `captains_log.json`, `versions.json`, `info.json`, `CONTEXT.md` |
| 5 | **Instruments** | nothing | mana base and targets, vitals, goldfish, Forge, who the table attacks, bracket floor, DeckCheck, engine, numbers — they report, they never rule | their own files |

The fold is a `<details>` INSIDE the `<section id="panel-…">`, so every deep link,
selector and test still addresses the section; `openHash()` opens a fold the hash names,
on load and on every in-page jump. A folded panel's one line is a COUNT (`foldNote`), never
a figure that goes stale. **Every handbook block carries deck-info's stamp**
(`info.handbook`: which list the prose, the procedures, the tutor guide and the read were
written for), and a line that names a card the list no longer holds is marked inline with
the version it left at (`markGone`: `versions.json`'s `out` lists against the `cards.json`
names the page holds — a join of two files already fetched, never a figure).
`tests/test_viz_deck_handbook.py` holds the page to it.

Below them, **Not on this deck yet** lists every absence once. The 2026-11-02 rebuild
(one scrollable page with a sticky jump nav, no decklist before it, the summary four
screens down, thirteen of a new deck's twenty-two sections empty) is kept in its rules
below. Every panel keeps its `#panel-<id>`, a missing one on its row in the strip, so deep
links and selectors hold. Plain names only: `PLAIN` in `deck-view.js` gives one title per
panel whatever its data. `.dossier` scopes the layout, because `tokens.css` serves six pages.

Rules the page is built to:

- **EVERY ABSENCE IS STATED, ONCE.** This replaced "all nine always render", and it keeps
  that rule's purpose: a new deck must not read as a broken one, and an unplayed deck must
  not read as one whose log you have not opened. `absent()` and `na()` report to the strip
  rather than drawing a panel, `na` (no such measure for this format, no command offered)
  apart from `todo` (it can be made). A chapter with nothing in it is not drawn.
- **THE ASSESSMENT IS LAST AND SEPARATE.** A file where the analyst's opinion
  sits inside the record loses trust, and the old page rendered the diagnosis
  verdict as one inline sentence in the middle of the audit panel.
- **THE COVER SHEET'S RECORD IS THIS VERSION'S**, never the lifetime total. A
  deck that went 0–3 on a list you have replaced is a fact about a deck that no
  longer exists.
- **THE ENGINE-HEALTH WORD TRAVELS WITH ITS MEASURE.** It is a verdict, which
  this repo normally refuses to publish; it ships only because
  `deck_info.ENGINE_HEALTH_BANDS` is a named constant the pilot can move and
  the rate and interval sit beside the word. Absent — never `WEAK` — when
  nothing was measured.

**Two numbers with a definition attached.** "Keepable sevens" is
`keep_can_act_by_t3_rate`, the STRICT rule, labelled *"can act by turn three"*.
`goldfish.py` reports a loose one too and warns in its own comment that it
"sits near 100% inside the keep window for every deck — informative about the
mulligan rule, useless as a fitness signal."

### The rest of the page

Renders a deck's **committed pilot artifacts** and nothing else. Slug comes from
`?deck=<slug>`, the frontend's only URL state — now honoured by **both** pages:
`index.html?deck=<slug>` enters **Build** with that deck loaded rather than dropping
the reader on an unfiltered map with a query string they cannot see.

The panels answering "where is this, and what do I do" sit in the Overview. They read
`info.json`, the shape `deck-info --write` composes; the page renders it rather than
re-deriving anything, so it cannot disagree with the command that owns each figure.

| Panel | Artifact | Tier |
|---|---|---|
| **What to do next** (the derived `next`) | `info.json` | ◆ |
| Where it stands (stages, gates, bracket, record) | `info.json` | ◆ |
| Every list this deck has been | `versions.json` (TRACKED; `make artifacts`) | ◆ |
| What limits it (audit axes + diagnosis) | `info.json` | ◆★ |
| The engine (stages, lines solid where a stack proves them) | `engine.json` | ✓◆★ |
| At a table (sim runs + experiments) | `sim/*.json`, `experiments/*.json` | ◆ |
| Asked and answered | `prescriptions/*.json` | ◆★ |
| The captain's log (+ the debrief beside each entry) | `log.jsonl`, `log_annotations.json` | ★ |
| Open questions, and the loop that would settle each | `info.json` | ★ |
| **The Constellation** (below) | `deck_map.json` | ◆ |
| Bracket Floor + its named driver, and the Game Changers BY NAME (`.gc-pill`, the card panel's pill) — a floor driven by "4 Game Changers" is a count you cannot act on | `bracket_report.json` | ◆ |
| Known combos (`combosPanel`): every Spellbook line inside the list, then One card short — each line the card panel's `.combo-line` (card chips, `∞`, a bracket pill or `banned`, "assumes its own commander", what it produces, the Spellbook link); the missing card is an `a.cardref` to `index.html?cards=` with hover art; the near list is capped upstream so the heading says "showing 50 of 312" (`summary.near_total`); the source timestamp closes it. Absent is the `deck-combos <slug> --write` call-to-action | `combos.json` | ◆ |
| The cover's **Price** line (`coverPanel`, beside Marks): `≈ $N (Manapool, 2026-10-09)` or `(Scryfall, …)` with the unpriced count, from `prices.json`'s `total_cents` — dated evidence, never a live lookup; no file, no line | `prices.json` | ★ |
| Sources Say (pips vs sources, land classes, on-curve) | `mana_analysis.json` | ◆ |
| By the Numbers (meters, turn table, assumptions) | `goldfish_metrics.json` | ◆ |
| The Short List (ten) | `considering.json` | ◆★ |
| The tutor guide (collapsible per tutor) | `tutor_guide.json` | ★ |
| The Kill (case files, citations verbatim) | `stacks/*.json`, passing only | ✓ |
| The Builder's Record (slots, scores, runners-up) | `build_plan.json` | ◆ |

**A browser cannot list a directory**, which is why `data/decks/index.json` names the
files in `sim/`, `experiments/`, `prescriptions/` and `decisions/` alongside the stack
filenames it always carried. Nothing else was blocking those panels — every one of those
artifacts is tracked and fetchable; the page simply had no way to learn their names.

**Every sim figure carries its median, its interval, its N and the AI caveat**, or it does
not appear. `figure()` builds them that way, and the panel closes with Forge's own rating
of its AI. A mean without its spread is a number that describes no game: kianne's
experiment arm B read mean 17.42 with a **median of 0**.

**Use `.wb-list`, never `.dc-legend`, for a generic list.** `.dc-legend i` is an 11px
colour swatch for the constellation key, so reusing that class turned every `<i>` in an
engine line into a little square sitting on top of the text.

**Nothing is recomputed in the browser and nothing is hardcoded.** The manual renders these
same artifacts as ◆ reproducible evidence, so a second implementation that drifted would
quietly break the tier contract. A missing artifact means an absent panel, not an error —
seven of fourteen decks have a `build_plan.json`, so half the dossiers show no builder
panel. `tests/test_pilot_deck_manifest.py` asserts the manifest matches the artifacts and
that every stack it lists is checker-passed.

The three surfaces form a cycle. Each legacy page's back matter links to
`../viz/deck.html?deck=<slug>`; the dossier links to the page, the deck list, and
`index.html?deck=<slug>`; the Lens links back to both. Before the dossier shipped, the two
products shared exactly one link, one-way.

### The Constellation panel

The same `deck_map.json` the legacy page prints, drawn the same way, in the **same colours** —
and the one thing print cannot do: hover a point and it names the card and its city.
*"Ohran Frostfang — A CARD PER BODY."* That association is the whole reason the panel
exists, since the city names are the vocabulary the notes and the engine model speak in.

The hover is a plain SVG `<title>` on a **transparent 11px disc** over each 4px dot. No
tooltip layer, no JS, works with scripting off. A 4px hover target is not a target; the
invisible disc is what makes it one.

Density is one soft disc per neighbourhood rather than the printed page's convex hull. At this
size it reads the same, and a hull the page also has to hit-test through is code bought for
nothing.

**`CITY_INK` in `deck-view.js` was a TRANSCRIPTION of the magazine renderer's list, and that is a
standing drift hazard.** There is no shared module: the printed page must render with no JS
and this page with no Python. If the two lists diverge, the printed map and the site disagree
about which territory is which **while both look perfectly correct**. Noted at both sites;
change them together.

A deck map position is **LOCAL** — the deck re-laid-out from its own cards — and is not an
atlas position. The panel says so in its own body copy, for the same reason drill does.

## The card panel: the card first (2026-10-10; text-first 2026-10-08 → 10-10)

`buildCardDetailHtml(d, row, opts)` is the ONE card body — the selected stack and its
accordion, the browse panel, Discover's landing and Build's selected card all render it, and
its markup order is the only ordering rule (`#deckInner`'s flex `order` re-sort is deleted).
An audit at 1440x900 (2026-10-08, `dcaafb6a`) measured a 443px image first, so on a long card
the oracle started at the fold, and moved the image to eighth place at 240px on the argument
that it only repeats what the panel prints. **On 2026-10-10 the pilot reversed that**: the
card is the thing, and a LARGE image carries its own text. The image leads at the panel's
full width (Scryfall `large`, 672x936; the Explore panel went 350 → 440px and Discover/Build's
420 → 460px so it draws at ~400px), and a click opens a fullscreen **magnifier** at `png`
(745x1040). Everything else the audit fixed stays fixed. Now, top to bottom:

| block | what it carries |
|---|---|
| header | `cardHeaderHtml`: name, cost, P/T (or loyalty / defense), rarity, `+ Deck` / `✓ In Deck`, close. `#deckInner` has no header, so `opts.title` / `opts.stats` draw the same `quickStatsHtml` line (Discover keeps its `.lens-title` for the name) |
| deck context | **Build only, with a deck loaded** (`Build.cardContext(row)`; below) |
| the image | full panel width, `large`, the box reserved at 488:680. **Click (or Enter) magnifies**: `MM.magnifyCard` opens a `role=dialog` overlay on a dark scrim with the face the panel is showing at `png`, centred, max-height 92vh; Escape (caught in the capture phase so it does not also peel the selection), a click anywhere, or the close button dismiss it, focus returns to the image, and the fade-in only runs under `prefers-reduced-motion: no-preference`. A png that refuses falls back to what the panel drew. A multi-face card gets **⇄ flip** to Scryfall's `face=back`. The projection has no `layout`, so a back image is learned by asking: a split / adventure / flip card prints both halves on ONE face, Scryfall refuses `face=back`, and `MM.cardImageError` restores the front and retires the button ("both faces are on this image"). A full `A // B` name that 404s retries the front face once — at `large` too. **In Build with the card in the open deck**, the image is the sleeved printing's (`Build.deckCard(name)` → `Shell.cardImageUrl(name, 'large', entry)`, which rewrites the entry's `cards.scryfall.io/normal/…` to `/large/…`, `/png/….png` for the magnifier) and the flip is that printing's own back face; everywhere else it is by name. `preloadNeighbourImages` warms the SAME version, or the cache misses. The map's hover popup stays `normal` |
| price (inside the deck context) | one `.deck-ctx-row.deck-ctx-price` directly after the roles and colour-identity rows, from `cardContext(row).price` — `{nm_cents, foil_cents, source, as_of}` off the deck's `prices.json`, loaded by `loadDeck` through the same `optional()` helper as `combos.json`; `$4.20 (foil $9.00) Scryfall, 2026-10-09`. Unpriced card or no file: no row |
| relations | Similar / Synergy / Outclassed by, counts stated before the click; the synergy caveat is the button's `title`. **Directly under the card since 2026-10-28** (the pilot's review: on Windfall they sat under twelve combo rows, a full panel-scroll down). **An empty relation is not an answer**: it stays in the row, disabled, its count reading *none* rather than `0`, and its `title` says what the absence means — for synergy, "no rule-based synergy partners for this card", which is a gap in `SYNERGY_RULES` and not proof of no synergy. Disabled rather than hidden, because a missing button reads as a panel that failed to draw and the three-button row is where the pilot looks for each relation |
| the comparison | `buildObsolescenceHtml`: a CLOSED `<details>` directly under the relation row — strength, gains, costs and "played less" for each card that outclasses this one. It was a separate "Compare with" box above the oracle reading the same index as the button; obsolescence now has one place |
| Keep, Set as commander | one row (`.detail-actions`) |
| combos | `comboLinesHtml`: what the card goes infinite with, deck first. (a) the open deck's `combos.json` entries naming it — "in this deck" (`included`) or "one card short: X" (`near`), synchronous; then (b) `combo_index.json`'s `by_card[name].top`, deduped by id, appended when the lazy index resolves (`MM.comboIndex()`, fetched once; the slot is found by `data-card` in the live DOM, so a panel that moved on gets nothing). Each line: partner chips (`.is-in-deck` via `Build.hasCard`; outside Build the title says to open a deck), `∞`, a bracket pill or `banned`, "assumes its own commander", a Spellbook link, and a count line from `by_card[name].n/inf`. No lines, no header. **Under Keep since 2026-10-28, three rows then "show all N"** (`.combo-foot`'s `MM.toggleCombos`; the fold is CSS — `.combo-block:not(.is-open) .combo-lines > .combo-line:nth-child(n+4)` — so lines the lazy index appends later fold under the same rule with no second pass). **The index's lines are tiered, your decks first**: (1) a line one of whose OTHER cards is in a live deck's list (`isWorkableDeck`, the manifest's `cards` that `setDecks` already hands over for the "In these decks" pill), tagged "in <deck>", "one card short in <deck>: X" or "touches <deck>"; (2) a line inside the colour identity of a live Commander deck (the union of the line's `ci` against the union of the deck list's — a legal list's union IS its identity); (3) the rest. Within a tier the index's own order stands. The card itself does not make a line touch a deck, or Windfall in a wheels deck would put every one of its lines in tier 1. A card whose `ci` has not landed (no projection yet) cannot place a line in tier 2 and it falls to 3 rather than being guessed in. With ur-dragon live, tier 2 is every colour-legal line — that is the rule, not a defect. The deck's own `combos.json` lines still lead in Build |
| type + oracle | a multi-face card (`A // B`, 891 in the corpus) gets one block per face, labelled **Front — name** / **Back — name**, each with its own type and text. 17 cards have a face with no rules text, so their oracle cannot be assigned to a face — the headings stay and the text prints once, unassigned, with a note |
| facts | `cardFactsHtml(d, {format})`: `EDHREC #n · <Format>: legal / BANNED / not legal · Identity …`; every other format inside a closed `<details>` in the same three states. The format is the deck's (`Build.deckFormat()`) in EVERY panel while Build has a deck open — the atlas detail panel passed none until C7, so a Modern card read "Commander: legal" there — and commander elsewhere |

**Dropped**: the CMC row (the cost is in the header) and the Keywords section (it repeats the
oracle) — `d.k` is still searched. **Three legality states, two sources.** The projection's
`f` lists LEGAL formats only (`reduce._legal_formats`), so for a year banned and not-legal
both read "not legal". `data/card_flags.json` (`{as_of, game_changers, banned:{fmt:[names]}}`,
12 KB, fetched at boot beside `viz_index.json`, surfaced as `MM.cardFlags()` → `{gc: Set,
banned: {fmt: Set}, as_of}`) now says **BANNED** (`.legal-banned`); the legal list says
**legal** (`.legal-yes`); the remainder is **not legal** in quiet grey (`.legal-not`), with no
scary title. A failed fetch leaves the sets empty and the panel reads as before. **`f` means
something else in a slim record**: `viz_index.json`'s `f` is the first-printed DATE, so the
legal / not-legal half waits for the projection's record (it has `x`) — but a ban is keyed
by name and shows on the slim record too. The **Game Changer pill** (`.gc-pill`,
`MM.gcPillHtml`) rides `quickStatsHtml`, so it appears wherever a card is named — the atlas
header, Discover's stats line, Build's selected card — and on Build's review tiles.
**The landing upgrades in place**: the slim record has no type or oracle either, and with the
image no longer leading, a landing painted before the projection showed a name, the relations
and an image until something re-rendered — so when the projection lands, Discover's panel
re-renders once (skipped while the pilot is typing into it).

**The deck block** (`.deck-ctx`) appears only when `MM.mode === 'build'` and Build has a deck
open, in whichever panel shows the card. `Build.cardContext(row)` returns data and mana-map
renders it; every fact has its existing home. **In the 99 / not / ★ Commander** from
`active.main`. **Roles** from `card_roles.json`, one chip per role in `MM.GROUPINGS.role`'s
family order, with the bar the card counts in (`primaryFamily`) marked. **Colour identity**
against the union of EVERY `is_commander` card — partners are two (sharknado is Shabraz WU +
Brallin R), and `deckColorIdentity` had read only the manifest's one commander, so *show
illegal* called every red card in that deck off-colour. **Game Changer**, for a GC only, from
`bracket_report.json` (`Build.cardContext` gains `gameChanger` and `bracket: {floor,
gcCount, gcLimit, floorIfAdded}`; the per-bracket limit is `build.js` (removed 2026-12-10)'s `GC_LIMIT`, a mirror
of `config.BRACKETS`): in the deck, "this deck runs 2 of 3 allowed at bracket 3"; not in the
deck and over the allowance, "would be the 4th: floor moves to 4"; at bracket 4 and 5, "no
limit". `loadDeck` fetches `bracket_report.json` and `combos.json` gated on `has.bracket_report`
/ `has.combos`, with the optimistic fetch and a swallowed 404 while the manifest predates the
flags. And, when the card is in the watch set
the grid is showing, its **axis, pays, verdict, why and note** with **Watch / Pass / Undo**.
Those call `Build.markFromPanel(name, verdict)`, which is the grid's own `markCard` — its
one-write-per-card guard, its promise chain, its tile redraw — so there is no second write
path; it does not advance the grid's focus. `markCard` calls `MM.refreshDeckContext(name)` when
a write is queued ("saving…") and when it lands, patching every `.deck-ctx` for that card in
place (a re-render would reset `#detailInner`'s scroll), so the panel and the tile cannot
disagree. Outside Build, or with no deck, there is no block. `tests/test_viz_card_panel.py` (removed 2026-12-10)
drives all of it with real clicks; `watch/mark` is mocked by the review grid's `_mock_api`
and Scryfall is routed, so nothing reaches the network or the tracked `watchlist.json`.

**The printing row** (`.deck-ctx-printing`) is the LAST row of the block, and only for a
card in the list: `(SET) CN · Set Name [· foil]` from `Build.cardContext(row).printing`
(`{set, set_name, collector_number, foil, artist}`, read off the `cards.json` row each
slot now carries as `slot.card`). A **change** button appears when `Api.has('printing/set')`
— a static host states and cannot write. `Build.changePrinting(name)` fetches `printings`
and fills the row's `.printing-strip`: a foil toggle, then one `.printing-thumb` per
printing (image, `(SET) CN`, the set name / artist / date / price in its title), the
sleeved one `.is-current`. Clicking one is `Build.pickPrinting(name, btn)`: the strip says
"writing…", `printing/set` is POSTed with `{slug, card, set, collector_number, foil}`,
`Build.reloadCards()` re-reads `cards.json` (`no-store`) into the slots, and
`MM.refreshDeckContext(name)` repaints the block — `select(slug)` is deliberately not
re-run, since it reseeds the graph and resets the review grid for a change that moved
neither. `tests/test_viz_printings.py` drives the strip with real clicks against its own
`_mock_api` (the grid's advertises only `watch/mark`), asserts the posted body and the
re-rendered row, and checks the deck page's hover art is the `cards.json` image
(`cards.scryfall.io/…`) rather than `cards/named?exact=`.

**Art is the entry's when the page has the entry.** `Shell.cardImageUrl(name, version,
entry)` returns the `cards.json` row's `image` (its face by name for a DFC — a split
card's faces carry none, so the card's one image stands in — and `art_crop` when asked),
and only without one the by-name Scryfall URL, which is Scryfall's DEFAULT printing. The
deck page keeps `deckCards` by name from the `cards.json` it fetches beside the Deck
Context and passes it to `cardRef`, `atlasRef` and the context renderer; the workbench
and the dossier cover pass the manifest entry (its `image` is the commander's `art_crop`),
so a deck with no row yet still gets art by its commander's name. The Atlas drawer and
Explore stay by name: they have no entry.

## Explore mode highlights

- **One space, CardBERT (2026-10-10, the pilot's choice)** — the map, Find Similar, the walk,
  drill and every relation answer out of it, and there is **no Map or Similarity picker**
  (`#mapSelect` / `#spaceSelect`, `setSpace`, `switchMap` and `Build.reseedGraph` are
  deleted). `MAP_CONFIGS` and `SPACES` hold one entry each, mirroring `spaces.UI`. The trade
  is known and is on `spaces.html`: CardBERT loses functional similarity (−0.205 at a
  100-card pool, −0.275 at 500) and wins theme. The function space's browser files stay
  tracked and unfetched; the bench's agents and `manamap pilot` keep the function space
- Color by **My decks** (the default, see "Explore opens as a lens") / supertype / primary color / rarity; the supertype toggles live under **Filters**
- **Search UNIONS across name / type / keyword / oracle text** (`computeQuery`), with an
  exact name match winning alone because typing a whole card name is unambiguous. There is
  **no tier cascade and no cap** — the cascade was removed after it was measured: "treasure"
  returned ONE card, because a card is named exactly *Treasure* and the exact tier fired
  first, while 390 carry the keyword and 413 mention it in oracle text. The status line
  names the two fields that contributed most; the counts overlap, so they are reported
  rather than summed
- Multi-select up to 8 (Shift+click / Shift+drag box select); keyboard nav (arrows, 1–8, Delete, Escape, `/`)
- **The printing highlight** (`#setSelect`, `#firstAfter`, `#firstBefore` — inside the Filters popover since 2026-10-28, with the set lens pill as its one-click shortcut; `printFocus`):
  a set and/or a first-printed range DIMS the atlas around the matches rather than
  removing anything — a new set's shape only reads against the whole corpus. It is a
  row Set like `regionFocus` and `queryFocus`, so it joins `spotlightFor` and
  `narrowedTo` (status count, Drill) and Escape peels it, right after the query. Two
  different facts from `viz_index.json`: `e` is the set of the CORPUS printing (so a set
  includes its reprints), `f` is when the card FIRST existed across every printing. **A
  card with no `f` matches NO date bound** — never 0, never the epoch — and the status
  says how many were excluded that way. `sets.json` (`MM.DATA.sets`) supplies names and
  newest-first order on first entry to Explore; without it the picker falls back to raw
  codes. An index with neither field disables the controls and names the artifact

### Navigating with the arrows

Arrows mean "step", and what they step through depends on what is selected:

| Selection | `←` / `→` |
|---|---|
| One card | its **neighbourhood** — k nearest in 128-d, nearest-first |
| 2–8 cards | the accordion stack |
| A browse set | the ordered set |

**One card seeds a neighbourhood.** `enterNeighbourhood(row)` takes the k nearest by cosine
and reuses `browseSet` wholesale — counter, `‹ ›` buttons, `moveBrowseMarker`'s
single-restyle fast path, image preloading — adding one field, `anchor`. `Enter` re-anchors
to whatever you have walked to, so you can travel outward card by card. The anchor keeps its
own blue ring on the map, because otherwise nothing says whose neighbourhood you are in.

**The two orderings are opposites and the panel says which is showing.** A plain browse is
furthest-from-centroid ("least typical first"); a neighbourhood is nearest-first from its
anchor, and shows the cosine as you step.

**Similarity is not the displayed map** — a rule from the three-map era that a single map
satisfies trivially and a second map would need again. `loadEmbeddings` reads
`similarityEmbeddings()` (`SPACES[currentSpace]`), never `MAP_CONFIGS[currentMap].embeddings`. Reading the displayed map makes "similar" mean
"same colour and type" on the default map — a space measured at 3.05 of its 128 effective
dimensions and 0.090 recall@10
against known functional equivalents, which is why *Doubling Season* returned arbitrary green
enchantments. Find Similar, the walk and drill all read `similarityEmbeddings()` (CardBERT
since 2026-10-10) whichever projection is on screen. The projection is a picture; similarity is
a question. Switching maps no longer drops the loaded array either — the old per-map keying
re-fetched 17 MB and gave the same card different answers depending on the view.

**One k-nearest, `MM.nearestTo(row, k, opts)`, and now genuinely one.** The header here used
to claim `cosineSimilarity` and the sort inside `findSimilarCards` had been consolidated into
it. They had not — that scan was still live, sorting all 34,890 rows to take 20, with
different filter semantics. Both are gone. `respectFilters` defaults to true so a
neighbourhood will not walk you into a supertype you have hidden; the graph passes `false`,
because a graph you are branching through should not change shape when a toolbar toggle
flips. It also excludes by **name**, not just row: `cards.csv` carries 51 duplicate names, so
self-exclusion alone let a card return its own twin at cosine 1.0.

**The keyboard gate was broken.** Arrows sat behind `if (selectedCards.length === 0) return;`
and `enterBrowse` sets `selectedCards = []` — so the arrow *keys* were dead in browse mode
and only the on-screen buttons worked, while the panel's hint read "← → browse". Arrows are
now handled first and gated on their own terms.

### Hover: the card at the cursor

A floating image in `#plot`, 180 ms delay, flipping side near the edges.

**`mapCanvas.on('hover')` (was `plotly_hover`) fires even though every trace sets `hoverinfo: 'none'`** — verified in a
browser before building on it: `'none'` suppresses the *label*, `'skip'` suppresses the
*event*. So the popup needs no `text` arrays and reintroduces none of the per-point work
that made Plotly's own hover cost 37 ms a render; it reads `MM.allData[i]` on demand.

`pointer-events: none` on the popup is essential — it sits under the cursor by construction,
so without it the card steals the hover from the point that summoned it and flickers.

The legacy page had a card preview too (a `.card-pop` rule in the deleted renderer), but it was pure CSS anchored
to a static inline element. A point in a WebGL scatter is not an element, so only the look
transfers, not the mechanism.

**Aiming at a card's pixel does not guarantee that card.** `hovermode: 'closest'` over
34,890 points means a denser neighbour a pixel away wins — asking for Sol Ring's coordinates
returns Krark-Clan Ironworks. Tests assert the popup matches *what Plotly reported hovering*,
not what they aimed at.

### The card viewer

One card selected renders as a plain detail panel. **More than one and the list becomes
the panel**: an accordion where the open card's detail expands *inside the row you
clicked*.

The previous layout put the detail on top and the list underneath, so changing card meant
scrolling down past a whole card to reach the list, clicking, then scrolling back up to
look at what you picked — a round trip on every change, with up to eight cards in play.

Three things make it hold together, and each was a separate fix:

- **`scrollActiveRowIntoView()` lives in `updateViewerPanel`**, not in `bringToTop`, so
  every path reveals the open row — clicking, the header arrows, arrow keys, number keys,
  removing a card, and selecting a new one from the map. It was originally only on the
  click path, which left map-selection scrolling nowhere. The row lands 89px down, just
  under the sticky header. `.detail-inner` needs `position: relative` for the `offsetTop`
  arithmetic.
- **The header is sticky and bleeds across the panel padding** (`margin: -16px -16px`).
  `.detail-inner` has 16px padding, so a header sized to the content box leaves gutters
  either side where the scrolling list shows through beside it — measured at 16px left,
  22px right before the fix.
- **`cycleSelection(delta)` is shared** by the `‹ ›` header buttons and the arrow keys, so
  the two cannot drift into one wrapping and one clamping. It wraps in both directions:
  with at most eight cards, stopping at the end is more annoying than looping.

### Browse mode — selections too big for a list

Over `MAX_SELECTED` (8) cards, the panel switches to **arrows only** and holds the *whole*
selection with no cap. Only the card you are looking at is ever fetched, so the cost is one
Scryfall request per arrow press rather than one per card in the box.

It replaced a real bug. `mapCanvas.on('select')` (was `plotly_selected`) returns points **grouped by trace** — colour
groups in palette order (`G, R, Colorless, U, B, W, Multicolor`), then `cards.csv` row
order within each — and the handler took the first 8. Box a mixed cluster and you got eight
green cards in Scryfall dump order: not a sample of your selection, an artifact of how the
traces were built.

**Ordering** is descending distance from the selection's own centroid in the 128-d
embedding space, so you start on the least typical card in the box and walk inward to the
most representative. The centroid is **renormalised** before scoring — rows are
L2-normalised at export so a dot product is a cosine, but the *mean* of unit vectors is not
itself a unit vector, and skipping that step makes the ordering depend on how tightly
clustered the selection happens to be.

The order does real work. Browsing the `Blue Artifacts` L0 region (3,434 cards) opens on
Ob Nixilis, three Lilianas and Garruk — black planeswalkers sitting inside a region named
for blue artifacts — and ends on Mantle of Tides and Neurok Stealthsuit. That is a finding
about the clustering, surfaced by the first screen.

**On the map**: the whole selection lights gold at size 5, and the card you are on renders
at size 16 with a white ring. Static, not animated — one restyle per press, nothing to tear
down. `moveBrowseMarker()` restyles just the single-point trace (found by `_isBrowseCurrent`,
not by name) and falls back to a full rebuild only if it is missing; rebuilding the whole
highlight per press measured **197 ms** on 3,434 cards versus **23 ms** for the fast path.

Browse and the 8-card stack are **mutually exclusive** — clicking a single point clears
`browseSet`, because two "current card" markers on the plot would be two different claims
about what you are looking at.

Neighbouring cards' images are preloaded (`preloadNeighbourImages`), in both modes, because
each is a Scryfall round-trip and without it every arrow press showed a beat of empty grey —
most of what made the old panel feel slow to browse. Neighbours only: preloading all eight would
be eight requests for seven cards the reader may never open. The open card's image is
deliberately **not** `loading="lazy"` — it is the only card image ever rendered and it is
scrolled into view as it appears.
- Relations on every card: *similar* (12 nearest in 128D cosine), *synergy* (rule-based complements, carrying their reason), *outclassed by* — all precomputed in `neighbours.bin`, all growing the graph
- Region labels as real DOM buttons with a zoom-dependent L0/L1 CSS crossfade and a plain-words subtitle on hover or at zoom; optional density contours ("Topo", in the ⚙ Map settings with Labels and Motion)
- Pinch zoom on mobile comes from `d3.zoom` (the hand-rolled version existed only because `scattergl` has none)

## Deck builder highlights — DELETED

The in-browser deck builder is gone. The six-factor recommendation scorer, the greedy
set-cover mana-base generator and the `manamap-deck` localStorage persistence were
removed; `build.js:18-27` is the post-mortem, and `grep -rn "manamap-deck" viz/` now hits
only those comments. **Build mode is a LENS over a deck or pool loaded from the bench**
(`window.Build`), not a place to score and assemble one — building is
`manamap pilot build`, where the scorer can cite a strategy section and a bracket gate.

## Build mode: candidate watch lists and the review grid (2026-10-07)

When a deck's manifest entry has `has.watchlist`, Build fetches `watchlist.json` and the panel
gains a **Candidates** section: a set picker (each set, plus the legacy Short List when the deck
has a `considering.json`) and its counts. The chosen set's un-passed cards feed
`active.candidates`, so the existing blue candidate rings mark them on the map with no new
trace. **The review grid** (`#candGrid`, a drawer across the bottom of `#plot`) shows each card's
art, mana value, type, a *pays* chip (both / Brallin / Shabraz / neither), its axis, the `why`,
the oracle text and any note, filtered Unreviewed / Watching / Passed / All and sortable.
**Watch / Pass / Note / Undo** call `serve`'s `watch/mark`, which writes through
`validate-watchlist`; the page changes its copy only after the server says it wrote. Without
`manamap serve` the grid is read-only and says so (`Api.ready`, re-rendered when the probe
lands). Mana value and oracle text come from `MM.cardRecord`, never from the file.
`has.considering` now gates the Short List fetch, so a deck without one costs no 404;
`MANIFEST_VERSION` went to 4 for it (7 since the manifest's `format` key, C7).

**It opens only when there is something to review (2026-10-28).** On sharknado the pilot
found the grid open across ~40% of the map reading "25 / 25 reviewed · Nothing here — every
card has a verdict". `gridOpen` starts `null` for each deck and each set chosen, and
`gridIsOpen()` resolves it ONCE: open when the set has an unreviewed card, otherwise
collapsed to **`#cgChip`** — one line where the drawer was, "`<set title>` · 25 / 25 ✓"
(or "… · N unreviewed" after a close), a sibling of the map like the grid, and a click opens
the grid. Resolved once, then the pilot's: a verdict that empties the queue never snaps the
grid shut under the cursor, and closing it (×) leaves the chip rather than nothing. The chip
is deliberately NOT `#candGrid`, so everything that asks "is the grid open" — `gridLive()`
for the keys, `Build.gridCard`, `afterMark` — reads the collapsed grid as closed: no key
reaches a write while only the chip is showing. The rules below are the grid's, unchanged.

**The grid is a write loop, and four rules keep it safe (audit 2026-10-08).** The audit found
Cmd+W posting `verdict: watching` before the tab closed, a double `w` posting twice, j/k
rebuilding the grid through `innerHTML` (every image blanked and re-queued, open Oracle text
closed), every verdict scrolling the tiles to the top, and the keys going deaf after one click
on the map.

- **Keys** (`onGridKey`, a document-level CAPTURE listener gated on "the grid is open in Build"):
  `j` / `k` next / previous in screen order; `h` / `l` and ← → across the RENDERED columns
  (`auto-fill`, measured from tile tops); ↑ ↓ one row; `w` watch, `p` pass, `n` note
  (⌘/Ctrl+Enter or *Save note* saves, Escape cancels and does not also peel the map), `u` undo
  (the Undo button's path), `o` — or Enter on a focused tile — shows the card on the map
  (`MM.selectByName`, the art button's action), `?` toggles the one-line legend in
  `.cg-header`. The header carries **"N / M reviewed · card i of K here"**.
- **A key with Cmd, Ctrl or Alt is never the grid's, nor is one typed into a text field**; a held
  key (`repeat`) never writes. **Conflicts, and how they resolve**: the map's document handler owns
  ← → ↑ ↓ (browse cursor) and Enter (re-anchor), so the grid takes those ONLY while focus is inside
  it and stops them there; with focus elsewhere only the letters and `?` are the grid's, and none
  of them is bound anywhere else (`/` stays search, Escape stays `Build.handleEscape`, Shift stays
  the marquee).
- **One write per card, every write in order.** A verdict on a card with a write queued or in
  flight is DROPPED and the status line says so — the first press is what was meant. A NOTE is
  never dropped: explicit saves queue; blur saves only when that card has no write pending,
  otherwise the editor stays open with the text in it; text typed while a save is on the wire
  stays in the editor. All writes go through one promise chain, so `serve` never sees two at once.
- **Navigation never re-renders, and a verdict redraws one tile.** j/k toggle `.is-focus`; a
  landed write redraws (or, if it left the filter, removes) its own tile, moving the very `<img>`
  across and keeping an open `<details>` open. A whole re-render (filter, sort, set, API probe)
  keeps `.cg-tiles`' scroll unless the view itself changed.
- **After a verdict, focus ADVANCES** to the next card still unreviewed, in screen order and
  wrapping, under every filter, scrolled into view (`block: 'nearest'`). Undo does not advance.
  DOM focus moves only from `<body>` or a non-text element inside the grid — never out of the
  search box or a note.

`tests/test_viz_review_grid.py` (removed 2026-12-10) drives all of it with real keys and clicks against a MOCKED
`watch/mark` (a catch-all refuses any other `/api/` call), so the tracked `watchlist.json` is
never written. The card panel's **Watch / Pass** (its Build deck block — see "The card panel:
text first") is a third caller of the same `markCard`, not a second write path.

## Build mode: the deck header (2026-10-28)

The header read "Shabraz, the Skyshark · 100/100 cards" and nothing else. It is now the
deck's **name**, the count with **every** commander (partners are two: "Shabraz, the Skyshark
+ Brallin, Skyshark Rider"), and one line of badges: **version** (the paper lock's release —
`v2.2.0` — amber with "N behind" when the sleeves drifted, else the latest release), **rung**
(Sleeved / On the bench / Brewing), **bracket** (target, else floor; floor and DeckCheck in
the title), the **★ grade**, **W–L** from the captain's log with the game count, and the
**DTI** with its `as_of`. Every reading is `window.DeckFacts` in `api.js`, which the
workbench's bracket, ★ and record chips now read too, so the card on the landing page and
this header cannot disagree. `loadDeck` fetches `info.json` (every deck has one) and
`rating.json` only where `has.rating` says one is on file, beside the deck's other artifacts.

**Absent means absent.** A figure the files do not carry is not drawn — no game logged is no
record badge, never "0–0"; no rating is no ★. The one exception is the DTI on a Commander
deck: its absence is said as a muted, dashed **"no DTI"**, never as a number or a dash
standing in for one (a 60-card deck is not a DeckCheck deck and says nothing).

**The name.** `build_index` falls back to the commander when no authored `deck_name` exists
(`issue.json`; sharknado's `info.status.todo` lists it), which is how the header said the
commander twice. Where `deck_name` equals `commander`, `DeckFacts.displayName` prints the
slug as a name — "sharknado" → **Sharknado** — and the title says it is the slug, not an
authored name. The "In these decks" pill and Build's status line use the same name. The
real fix is the authored `issue.json`; this only stops the header from repeating itself.
**Every deck is named (2026-10-29).** The pilot's call: sixteen `issue.json` names, the
eight magazine covers' ALL-CAPS ones re-cased (GOBLIN STORM → Goblin Storm) and eight
new ones from each deck's own name (Sharknado, Keen Engineering…). The two that only
repeated the commander now say the deck: Edgar Vampires, Ur-Dragon. An all-caps name
that arrives later is still DRAWN in title case (`unshout`: a card name's small words
stay lowercase, "Heliod, the Warped Eclipse", except first or after a dash).

**The status line.** Build sets "<deck> — 100 cards lit, 12 verified line(s)" and then seeds
the graph; `Force.enter` wrote "Loading embeddings…" over it while it awaited the matrix and
never took it down — the matrix landed in seconds and the graph drew, but the label stayed
for as long as the deck was open. The load was never stuck. `Force.enter` now restores what
was there, and only if nothing else wrote the status meanwhile.

`tests/test_viz_atlas_review.py` (removed 2026-12-10) drives all of this — the panel order, the three-row fold,
the tiers, the empty relation, the chip, the badges against the files, their absence, and the
status — each proven by putting the old behaviour back.

## Build mode: the panel is tabs (P1, 2026-10-28)

Build's side panel was one scroll of sixteen blocks — header, stats, the edit tray,
candidates, View, Show, the curve, the colour load, the role budget, the sideboard, the open
card, the verified lines, an Ask box, the Short List, the unmapped names — so whatever the
pilot came to do was a scroll away. It is now a **pinned strip** and **four tabs**, and only
the active tab is rendered (`tabBodyHtml`):

- **The strip** (`.bt-strip`, `position: sticky` inside `.deck-inner`, which stays the
  scroller so a repaint never loses the reader's place): the deck picker, the deck's name
  (with **+ New deck** when serve is up), its count and commanders, the P0 badge line, and
  the tab bar.
- **Change** — the tray's rows, the instant checks, the goldfish profile **by axis**, the
  deck's **live branches**, then the actions, then the history (`deck-edit.js` renders all of
  it). The actions — Start a branch on a sleeved deck; Apply · Undo · Redo · Save version on a
  bench or brewing one — appear only once there is something to act on: tray rows, or on a
  bench deck an applied edit still to undo, redo or save (an empty tray must not strand an
  unsaved edit). Before that, one line says how to add a swap (Cut / Swap for… on a card).
- **Candidates** — the watch-list set picker and counts, the review grid's button, the Short
  List; a deck with neither says so and names `scan-candidates`.
- **Deck** — the commanders as cards (a click opens the card), the verified lines, the role
  budget (still the map legend, still click-to-spotlight), the sideboard, what is not on the
  map, and the Dossier link.
- **Numbers** — the stat tiles, the mana curve, the colour load.

**The default tab is the rung's question**: a sleeved deck opens on **Change** (it is opened
to be changed, through a branch), anything else on **Deck**. The last tab is remembered per
deck in `sessionStorage` (`mm.buildTab.<slug>`, behind try/catch), `?tab=` deep-links one for
the first deck the page opens, and page-state reports it as `panel` so Jarvis knows whether
"this" is the tray, a candidate or the deck as read. Re-reading the same deck after an edit
keeps its tab.

**Off the Change tab, a tray change repaints nothing but the counts.** A Cut pressed on the
card overlay, or a preview landing while the pilot reads Numbers, used to re-render the whole
panel (`DeckEdit.repaintPanel` → `Build.renderPanel`) and would have thrown the card out from
under the click. Off-tab it paints the tab's count (**Change · 2**, `#btChangeN`), the header
count and the card's buttons; the Change tab paints its own parts when it is next shown.

**The goldfish profile is grouped, with no single verdict.** The tray's paired table is three
groups — **Better**, **Worse**, **No call** — each row an axis with champion → after, Δ and the
95% interval on the difference. The `⇒ CALL` line that headed it (the uppercase BETTER /
WORSE / TRADE) is gone: one word over a profile is the single-metric gate the pilot keeps
refusing. The trust line and the board-quality caveat stay.

**The live branches** are `window.BranchRows` (api.js) — the workbench's row, moved out of
`workbench.js` rather than copied — with `{profile: true}`, which adds one line of what was
measured ("2 better · 3 worse · 5 no call · guard kill_by_8 >= 0.3: not met (0.266)"). The
workbench leaves that line off, as the pilot asked on 2026-10-20. The report's merge word is
never the headline. The rows read `info.json`, so they list on GitHub Pages too, under the
one line saying there is no tray.

**The card is an overlay on the active tab.** A click on a graph node (`force.js` (removed 2026-12-10)'s click and
double-click call `Build.noteCard()` before their own repaint) or `MM.openCard` in Build
renders the card card-first in place of the tab body — `MM.buildCardDetailHtml`, the same
block as before — with **×** and **Escape** returning to the tab at the scroll it was left at.
Only a click opens it: Build pins the commander when it seeds the graph, and an overlay on
that would cover the tab on every load. **Escape peels the overlay first**, then the settings
popover, then `handleEscape`'s existing chain (the line spotlight, then `MM.escapeOnce`).
Choosing a tab closes the overlay.

**View and Show moved to the canvas.** A settings button (**Graph ▾** / **Map ▾**) sits in
`#buildBar`, in one top-right row (`.canvas-tools`) beside the graph's Fit / Reheat; its
popover holds Graph | Map, the four Show toggles and **Zoom to the deck**. It is its own
element because the graph bar hides with the graph and the map view still needs the way back
to it; in the map view the atlas legend drops below it. A click outside closes it, and leaving
Build takes it with you.

**"Ask the bench" is removed** (`askSectionHtml`, `ask`, its job poll). The page tells Jarvis
what is open through page-state instead; serve's `ask` endpoint is untouched and now has no
caller on this page.

`tests/test_viz_build_tabs.py` drives all of it against a mocked `/api` — the default tab per
rung, `?tab=`, persistence across a reload, the overlay and Escape's order, the off-tab count,
the grouped profile with no call line, the live branches, the popover — each proven by putting
the old behaviour back.

## Send to Jarvis (P2, 2026-10-28)

The pilot talks to Jarvis in the Claude Code terminal; the pages are where he looks. A
question about the thing on screen should not have to be retyped there, so a small
**Ask Jarvis** button sits on:

- **the card panel** — every mode, Build's card overlay included (`cardActionsHtml`, beside
  Keep): "What does Windfall do for Sharknado?" in Build, "What does Windfall do, and which
  of my decks wants it?" elsewhere;
- **the swap being tried** — Build's Change tab once the tray has rows (`deck-edit.js`,
  under the balance line): "Should I swap A for B in Sharknado?", every tray card named;
- **a branch row** — Build's live branches (`BranchRows.row(…, {ask: true})`; the
  workbench's rows do not carry it) and `branch.html`'s head and sibling rows: "Review
  branch X on Sharknado".

A click opens a one-line prompt, prefilled and editable (Enter sends, Escape closes —
its keys stop at the prompt, so Escape does not also peel Build's card). **Send** does two
things, and the note under the field says which happened:

1. copies `/jarvis <text>` — the Clipboard API, then `execCommand('copy')`, and if both
   refuse, the exact text shown SELECTED and read-only for ⌘C — "Copied — paste it into
   Claude Code";
2. under a local serve, posts the page's snapshot with an `ask`
   (`{text, page, deck, cards, branch}`) to `page/state`, so `manamap pilot page-state`
   prints it first as the pending ASK and Jarvis answers it, then `--clear-ask` marks it
   taken (`docs/pilot.md`, "A pending ASK"). A serve that predates asks answers without
   one, and the note says to restart it rather than claiming Jarvis has it; on a static
   host the note says the clipboard is the whole of it.

All of it is `page-state.js` (`PageState.askButton`, `askText`, `openAsk`; the prompt's CSS
is injected once from there rather than duplicated into both stylesheets). **The page never
calls an LLM** — the ask is a note left on the record, and the pilot's paste is what starts
the turn; serve's `ask` endpoint stays callerless. `tests/test_viz_jarvis_ask.py` (removed 2026-12-10) drives it
under serve's real `Handler` (the record written in tmp), against the fake `/api`, and on
the static server, each test proven by putting the old behaviour back.

## Build mode: editing a deck in place (`deck-edit.js`, 2026-10-10)

The pilot's ruling: a deck **brewing or on the bench** is edited STRAIGHT ON THE DECK from
Build, with live before/after numbers, undo/redo and **Save version**; a **sleeved** deck's
list is cardboard, so the same tray offers **Start a branch** instead; an **archived** deck is
read-only. `window.DeckEdit` is the page half of `manamap pilot edit` (`docs/pilot.md`,
"Editing a bench deck in place") and decides NOTHING about legality — every refusal is
`deck_edit.plan`'s sentence, shown verbatim, so the tray, `try` and the CLI cannot disagree.

- **The mode** is read from `deckRung` / `isWorkableDeck` (api.js) and `Api.ready` when Build
  loads a deck (`Build.select` → `DeckEdit.attach(entry, active)`): `dev` / `bench` → EDIT;
  `sleeved` → BRANCH; no rung → read-only, one line naming the status and the `deck-state
  <slug> revive` command, and no tray (the `?deck=<archived>` deep link still opens the deck).
  **On a static host** (GitHub Pages) there is no API, and the panel says one sentence:
  "Editing needs the local bench — run `manamap serve` and open this page from it." A server
  that answers `/api` without `deck/edit` (started before this sprint) is told to restart.
- **The card panel** (`buildCardDetailHtml`, under the deck block) carries `DeckEdit.cardButtons`
  in EDIT and BRANCH mode only: a card not in the deck gets **Add to deck**; one in it gets
  **Cut** and **Swap for…** (which holds the card OUT; the next Add pairs with it as a swap).
  The header's library "+ Deck" is hidden in those modes — it reads as the same act and is not.
  Outside them the library behaviour is unchanged.
- **The tray** (`DeckEdit.trayHtml()`, Build's **Change** tab since 2026-10-28) lists
  `− A / + B` rows (a copy count is editable on a 60-card deck), a balance line ("2 out, 1 in —
  Commander needs 100"), then `deck/edit/preview` **600 ms after the last change** — a newer tray
  replaces an older request, on the page (a sequence number) and on the server (only the newest
  preview per deck comes back; an older job returns `superseded`). The INSTANT tier: blocking
  sentences, warnings, size, colour sources against target, the curve buckets that moved, combos
  gained and lost, the keep list, roles, and the price delta from the dated `prices.json` with its
  `as_of` (or "unpriced"). The GOLDFISH tier (a job): every row, champion → after, Δ, the 95%
  interval ON THE DIFFERENCE, grouped by axis into better / worse / no call (no single call
  line since 2026-10-28), the trust line and the board-quality caveat. The tray
  is kept in `sessionStorage` under slug + the list's sha and dropped when the sha moves.
- **Apply / Undo / Redo** post `deck/edit` / `deck/edit/undo|redo` with `expect_sha` (the sha
  `deck/edit/history` reported), so a tab left open across a CLI edit is refused ("the list moved
  since this page loaded"). Apply is disabled, with the sentences shown, while the preview for
  THIS tray blocks. Each returns the coalesced rebuild job (one per deck; an edit during a rebuild
  joins it and the job loops once more): the status reads **"measuring… N s"** until it lands,
  then `Build.reloadDeck()` re-reads every artifact with `cache: 'no-store'` (`reloadCards` cannot:
  an edit adds and removes slots). A figure is current only when `cards.json`'s
  `decklist_sha256` matches the list; otherwise the panel says it is for an earlier list.
- **Save version** needs a note, shows "+N −M since V<n>" (`since_save` against the last save, or
  git HEAD; absent when there is neither), and posts `deck/save-version` with `confirm` = the
  slug, as a job. The **history drawer** lists the edits since the last save, with the save marker.
- **BRANCH mode** (sleeved): the same tray; the action is **Start a branch** — a name, a sentence,
  and an OPTIONAL **guard** (since 2026-10-28; "no guard" is the default) picked from
  `branch/axes` (`candidates.OBJECTIVE_AXES` less the membership axes `parse_objective`
  refuses, each with the deck's current reading from `try`'s cached champion; Forge axes need
  a pod and are not offered). A guard is one row the branch must not fail, shown among the
  rows; the branch is judged on the whole profile. With none, `branch/new` gets no
  `objective` and `net-change` reports the `no objective` state. It posts `branch/new`, then `branch/stage` for each
  1-for-1 pair, and links to `branch.html`. An unbalanced tray is refused with the reason.
- **The branch page** gained the two verbs it lacked: **Measure** (`branch/net-change`, polled,
  then the page re-renders from the artifact it wrote) and a per-staged-row **Unstage**
  (`branch/stage {undo: true, out, card}`). Both are gated on `Api.ready`. When the deck
  was edited after the branch was cut, the page shows `deck_branch.base_moved`'s one line
  ("base moved since <sha12> …") from the branch's row in the deck's `info.json` — the page
  reads it, never derives it.

`tests/test_viz_deck_edit.py` drives all of it against a fake `/api/**` and a routed manifest;
`tests/test_serve_deck_edit.py` holds the endpoints.

## Future options (deliberately not done)

ES-module migration / splitting the IIFEs, moving the ~17 inline styles in generated HTML into CSS, content-hash cache busting. Lint and format are deliberately absent; CI does exist (`.github/workflows/test.yml`) and deliberately does NOT run the browser suite.

## The graph engine (`viz/js/force.js` (removed 2026-12-10)) — the first thing here that was not Plotly

A fourth map mode, and the opening move of the renderer migration. Cards become nodes,
128-d cosine distance becomes link length, and a velocity-Verlet simulation gives the
graph weight: it settles, it wobbles, you can grab a card and fling it and the rest
follows. Click a card and its nearest neighbours in the full 34,890-card corpus are pulled
in, the simulation reheats, and the graph grows toward whatever you were curious about.
That is the walk. The path you took is drawn as a gold trail.

**Canvas, `d3-force`, `d3-zoom`, `d3-drag` — no Plotly at all.** It is built as a new mode
precisely because nothing can regress there: it proves the canvas renderer, the zoom
behaviour and the hit-test against real data before any of that goes under the map itself.

**Seeding** comes from `MM.selectedRows()` — browse set first, then the 8-card stack — so
every existing way of picking cards feeds it: box-select, a region, a deck. Relations no
longer seed a drill; they grow the graph instead, which is the same idea with physics.

With **nothing** selected it shows an empty state offering every published deck and the largest
L1 regions, one click each. That routing lives inside `renderPanel` rather than at each
call site: an empty graph must never render as a `0 CARDS / 0 LINKS` scoreboard, and
putting the check at the one place that draws the panel means a new caller cannot
reintroduce the dead end.

### What the picture claims

Link length is the model's own 128-d cosine, not the PaCMAP projection, so two adjacent
cards really are alike *to the model* — a stronger claim than the world map makes. It is
still a 2-D embedding of a high-dimensional space: the layout satisfies link lengths
approximately and nothing more. **Read adjacency, not absolute position.** There are no
axes, deliberately.

### Five things that were not obvious

- **Seed jitter is load-bearing, not cosmetic.** d3 only assigns initial positions to nodes
  that lack `x`/`y`, so seeding every node at its world-map position seeds a degenerate
  cluster when the source region is degenerate — and some are. The White Sorceries filament
  is 187 cards spanning **0.1 × 0.0** on the world map, and without jitter the whole graph
  collapsed to a single point (bbox `1 × 0`, a blank canvas).
- **Fit on settle, not on a timer.** `alphaDecay: 0.015` gives an ~8 s settle. A fit at
  700 ms frames a graph that then grows straight out of the viewport. `sim.on('end')` does
  the authoritative fit; an interval keeps it framed on the way there.
- **One zoom behaviour.** Programmatic transforms must go through the same `d3.zoom`
  instance that is bound to the canvas, or its internal state desyncs and the next wheel
  event snaps the view back.
- **`ctx.arc` needs an explicit `moveTo`.** Without one the arc connects from whatever the
  current point was after the link strokes, and every node renders as a pac-man wedge.
- **Node radius divides by `transform.k`,** so a card is the same size on screen at any
  zoom. Otherwise fitting a tight cluster turns every node into a dinner plate.
- **The canvas must be sized in CSS, with percentages.** A `<canvas>` is a *replaced*
  element, so an absolutely-positioned one with `width: auto` uses its intrinsic size —
  the backing-store attribute — and `inset: 0` cannot stretch it. Setting
  `canvas.style.width` from JS instead decouples it from the parent: `enter()` resizes
  before the side panel opens, so the canvas kept the full-width size, overhung the 420px
  panel at `z-index: 10`, and silently swallowed every click on the deck menu. The panel
  looked perfect and was completely inert. A `ResizeObserver` is **not** a fix — RO
  callbacks are throttled in background tabs exactly like `rAF` and CSS transitions, so
  the overhang can outlive them. `width: 100%; height: 100%` follows the parent
  unconditionally; only the backing store is set from JS.
- **`New walk ↺` exists because restore made the walk a one-way door.** The deck menu only
  renders when the graph is empty, and since re-entry restores the graph, the first set you
  picked was the only set you could ever pick.

### Feel

`PHYSICS` at the top of the file, and the three sliders in the panel expose the ones worth
touching. `velocityDecay: 0.22` is friction — d3's default `0.4` settles fast and dead;
this keeps inertia so a flung node swings. `charge: -110` is repulsion, `linkScale: 190`
converts chord distance to pixels.

**The card renders in the walk's own panel.** force mode hides `#detailPanel`, so the old
"Open the card →" button pushed the card into an invisible element: nothing appeared, and
it then popped open when you left the Walk, which is worse than nothing. `force.js` (removed 2026-12-10) now
calls `MM.buildCardDetailHtml` — the same builder Explore uses, so there is one card
renderer rather than two that drift.

**Leaving keeps the graph.** `exit()` stops the simulation and nothing else; re-entering
without a seed picks up where you left off, trail included. It deliberately does *not*
touch `canvas.style.display` — `#plot:not(.force-mode)` already hides the canvas, and an
inline hide set on exit survived re-entry, so the graph rebuilt correctly into a 0x0
hidden element: right node count, right status line, blank screen.

`MAX_NODES = 500` caps the live graph — the simulation and canvas both scale much further,
but past a few hundred nodes it is a hairball and the walk stops being legible. The cap is
announced in the panel, never silent.


**How you find a branch (2026-10-19).** The pilot could not reach a branch from the landing
page. Now: the workbench's branch chip is a link — one open branch links straight to its
page and carries its verdict and objective grade (`⑂ mean-v1 · a trade · objective met`),
several link to the deck page's **Branches** rack, which sits right after NEXT (it was the
last of ~26 panels, alphabetical), newest first, every row badged with its state (open /
proposed / merged / rejected / withdrawn, base-moved), its objective and grade, the
net-change verdict with how many rows rose and fell, Forge's cast-proof counts, the goldfish's
blind spots and the stacks proven on it; decided branches fold under one disclosure. The
branch page gained the same pieces: a state banner for every branch (OPEN says how to
propose it), **What the goldfish cannot see** beside the Measured table, **What Forge's AI
did with each add** (PLAYED / HELD / UNPLAYED from `cast_proofs.json`), **Proven on this
branch** (stacks naming a card only the branch brings, with the checker's verdict), **The
deck's own goldfish, beside the branch's** (series the net-change table does not carry,
printed side by side, never differenced), and the deck's other branches with their states.
The manifest carries `branches` and `branches_open` per deck (`MANIFEST_VERSION` 11), and since
2026-10-20 `cards` — every name and face in the list, for the Atlas's "in these decks" pill — and
`has.rating` (`MANIFEST_VERSION` 12).

**Branches like git, on the workbench (2026-10-20).** The pilot, once every deck was sleeved:
"link to and highlight feature branches (like git), with easy access to recommended card
swaps, measured impact, net change report… from the workbench is critical". The chip is
gone; three things replace it, all read off `info.json`'s branch rows (`deck_branch.review`
now copies the net-change verdict with the rows that rose and fell by name and the four
headline deltas — `net_change.IMPACT_MEASURES` — into each row's `impact`):
- **A row on each deck's card, in plain words** (`branchRow`). The pilot read the first
  version (`⑂ mean-v2 OPEN extra_cards_8 >= 1.65 → met · a trade · +13 −13`) and said it was
  "too git like — have Jarvis summarize the objective/name and quick description". The page
  makes no model call, so the summary is a committed artifact: `manamap pilot deck-branch
  <slug> summary <name> --title "…" --blurb "…"` writes `summary` (title, blurb, by, at; no
  digits — figures live in the measured fields) onto `branch.json`, `review()` passes it to
  `info.json`, and the row renders Jarvis's title as its headline (the slug small beside it,
  linked to the branch page) and the blurb as a sentence; a branch without one says "No
  summary yet — ask Jarvis". Beside the title: the state badge (`window.branchStateBadge`,
  one home in `api.js`) and "proposed as vX.Y.Z". Then four links: **the swaps**
  (`branch.html…#swaps`), **what was measured** (`#measured`), **the net change**
  (`#net-change`), **all of this deck's branches** (`deck.html…#panel-branches`). And
  nothing else: the guard, the verdict, the swap count and the headline deltas were on the row
  for an hour and the pilot called them "messy, illegible, takes up space" — the branch page
  carries every figure and the links reach it. `review().impact` still rides on `info.json`
  for whichever page wants the deltas; the workbench does not print them. Decided branches
  (merged, rejected, withdrawn) stay in the deck page's fold. `/jarvis`'s "Review a branch"
  intent writes the summary when a branch has none.
- **The Branches rack, first on the page** (`branchRack`): every live branch across every
  living deck, newest first, each row prefixed by its deck — `git branch -a` for the bench.
- **A Branch column in the fleet table** (newest live branch, linked, with state and verdict,
  `+N more` to the deck page's rack) and a **Branches in flight** sort.
The deep links land now: `#measured` and `#net-change` are ids on the branch page, the deck
page's rack is `#panel-branches` (the id `panel()` renders — `#branches` led to the top for a
day), and both pages call `window.scrollToHash()` after their async render.

**The bracket and the record on the card (2026-10-20).** `bracketChip` prints the target
bracket the deck is built for (the floor when none is set; floor, name and DeckCheck's read
in the title; amber when the floor has outgrown the target or DeckCheck's reading describes an
older list); `ratingChip` prints the ★ grade from `rating.json`, fetched at boot only where
the manifest's `has.rating` says one exists; the record chip leads with `W–L` (a draw column
only when one exists), then the game count and recency. The fleet table's Floor · DTI cell
carries the ★ grade beside it.

**"In these decks" on the Atlas (2026-10-20).** The pilot: "see cards in discover display if
they are in any sleeved/brewing decks". `quickStatsHtml` — the line drawn everywhere a card is
named: the atlas header, Discover's panel, Build's selected card — appends `deckPillHtml`:
one linked pill per deck whose manifest `cards` holds the name, sleeved first, then on the
bench, then brewing; the rung is the pill's title and each links `deck.html?deck=<slug>`.
Archived and broken-down decks never appear (`isWorkableDeck`). `discovery.js` (removed 2026-12-10) hands the
manifest to `MM.setDecks` when `ready()` loads it; until then no pill is drawn — absent, not
"in no deck". The graph's hover popup is unchanged (it draws the image only). Tests:
`tests/test_viz_deck_pill.py`.

## Search beyond keywords (2026-12-09, roadmap 9.4)

In Explore, a token of the form `field:value` narrows the atlas by a property the projection
already parsed, and **every token must hold** (plain words still union across name, type,
keyword and oracle text, unchanged). A leading `-` negates; quote a value with spaces.

| token | means |
|---|---|
| `c:r` · `c=ur` · `c<=ur` | colour **at least** red (Scryfall's sense) · exactly · within. Colours come from the mana cost's symbols, never the `c` display bucket ("Colorless" spelled out reads as red). `c:c` is exactly colourless |
| `id:ur` · `id>=ur` | identity **within** U/R (fits the deck) · at least |
| `t:` `o:"…"` `k:` `r:` `f:` `name:` | type, oracle, keyword, rarity, format, name |
| `mv<=3` `pow>=5` `tou=1` | mana value, power, toughness (`:` means `=`) |
| `near:"Sol Ring"` | the card and its twelve nearest neighbours from `neighbours.bin` |
| `about:ramp` | every map region whose name or theme says so (not its top tags: those made `about:ramp` 12,791 cards) |

The status line names each token with its own count in the order typed, so a zero says which
token emptied the result. `MM.parseQuery` / `MM.structuredQuery` are pure and exported for the
tests (`test_search_narrows_by_parsed_property`, `test_search_near_a_card_and_about_a_region`).

## The arrival (2026-12-09, roadmap 9.2)

A bare `viz/index.html` (removed 2026-12-10) opens Explore and flies to a destination: half the time one of the
68 level-1 regions under 2,500 cards (level 2's names run to "Ranks 2"), otherwise a card with
EDHREC rank ≤ 3,000 framed with its twelve nearest neighbours (a random card from the whole
corpus is usually one nobody can place). The banner names it and offers **Walk from <card>**
(the region's most-played member, or the card itself: `MM.relate(row, 'similar')`, growing in
place, then the camera frames the walk), **Somewhere else** and **Zoom out**. Arriving moves the
camera only; nothing is narrowed. Any query parameter that names something keeps its old
destination. `MM.arrive({region})` / `MM.arrive({card})` pin one;
`test_the_bare_landing_arrives_somewhere_in_the_atlas` holds it (proven red against the old
Discover landing and against an Escape that ignores the banner). Cost: the bare landing now
waits on the projection (2.9 MB gz) rather than Discover's 0.56 MB.

## Smoother zoom and pan (2026-12-09, roadmap 9.6)

`Stage.camera` (both the atlas and the graph) owns the wheel now, and eases two motions d3-zoom
applied in one frame. **A mouse-wheel notch** (deltaMode lines, or |deltaY| ≥ 50) sets a target
scale and closes 30% of the remaining log-distance each frame about the pointer, landing exactly
where d3's own step would (2^0.2 per 100); a trackpad's stream of small deltas is applied directly,
since easing it again only adds lag. **A drag released while moving glides** and decays 0.9 a
frame; a pointer that stopped (> 80 ms) before release does not. Both pass the originating event
through d3, so `onZoom` still reads them as the pilot's (the graph's camera-ownership rule). A
press, a wheel or any programmatic move (a `start` with no source event) stops motion in flight;
reduced motion gets the instant behaviour back. **Fixed on the way: a trackpad pinch never zoomed
the atlas** — its pointer filter (`!ev.ctrlKey && !ev.button`, for ctrl-click) refused the
ctrl+wheel a pinch arrives as. A caller's filter now applies to pointers only. Measured: a pinch
took the fitted width 82.8 → 47.6. `test_the_atlas_zooms_and_pans_smoothly`, proven red three ways.

## The star-chart terminal (2026-12-09, roadmap 9.7)

The pilot's pick of three directions: a near-black ground (`--paper` #07080c, panels #0d0f15 /
#141720, rules #262a34), bone-phosphor text (#e6dcc0), gold for what you act on, cyan phosphor
for links (`--y2k-blue`, now #6cc4d4; the evidence tiers keep their own colours), and IBM Plex
Mono (`--mono`) for headings, the shell, buttons, labels and figures while prose keeps `--body`.
`tokens.css` folds `--display`/`--condensed`/`--techno` into `--mono`; `mana-map.css` (removed 2026-12-10) carries
the same tokens in its own `:root`, since the atlas loads it alone. A 3.5% scanline sits over the
atlas canvas only (`#plot:not(.force-mode)::after`), under the labels, never catching the pointer.
**The colours were remapped by one deterministic rule, not by hand**: low-saturation or navy-tinted
darks went to a cool near-black on a steepened curve (borders stay visible), low-saturation greys
and lilac-greys to warm phosphor at the same lightness, saturated accents untouched — so the
library block duplicated in both stylesheets stayed byte-equal (`tests/test_viz_shell.py`).

## Graph stats on the fly (2026-12-09, roadmap 9.8)

The graph bar (Discover's walk, Build's deck graph) leads with a readout — cards · linked pairs ·
parts — that opens the stats: links by relation, density, mean degree, components and the largest,
the largest part's diameter in hops (exact BFS up to 400 nodes, a double sweep reported as ≥
above), the mean local clustering coefficient, and the three most-linked cards. `Force.graphStats`
is pure; `Force.stats()` caches it on a structural signature, recomputed from `restart()` only when
the structure changed, so a reheat or a tick costs nothing (0.6 ms for 500 nodes / 3,000 links).
Topology counts a pair once however many relations join it. `test_graph_stats_on_the_fly` checks it
on a hand-solved graph and the live readout (proven red against a cache that never refreshes and
a pair counted twice).

## The diagnostics board (2026-12-09, roadmap Epic 8) — local only

**Changing a deck (2026-12-10).** The deck page's "Change it" panel (first in The cards,
folded; `#panel-edit`) is Build's editing moved here: a box that finds a card by name (the
deck's own cards first, then `/api/card-names`), each result with the tray's buttons, and
the tray itself (`deck-edit.js`): rows, the instant checks and the goldfish profile, Apply,
Undo, Redo, Save version; a sleeved deck stages a branch instead; an archived one is read
only; with no local server it says so. The tray knows its page only through a HOST
(`render`, `hasCard`, `reload`); after a rebuild the page reloads and lands back on the
panel. Its styles are `css/deck-edit.css`. Tests: `tests/test_viz_deck_edit.py`,
`tests/test_serve_card_names.py`.

**The terminal (2026-12-10).** Above the board the page holds a real terminal: `manamap serve`
keeps ONE `claude` session in a pseudo-terminal at the repo root (`src/manamap/term.py`) and
`viz/js/jarvis-term.js` draws it with xterm.js (vendored, MIT, in `viz/vendor/xterm/`; local
only, never part of `make site`). Type `/jarvis …` as in any terminal. Nothing starts on page
load: a running session is attached to and its recent screen replayed, a new one starts on the
button. The page types INTO the session and cannot choose what runs (`term.COMMAND` is fixed on
the server); the six `/api/term/*` calls are POST-only behind the same Host and Origin checks as
the rest of `/api`. The session is the pilot's own Claude Code, with his settings and
permission mode: anything that can reach `/api` on this machine can type into it, which is why
the server binds to 127.0.0.1 and must stay there. Tests: `tests/test_term.py`,
`tests/test_viz_jarvis_term.py` (a harmless shell stands in for `claude`).

**The goldfish page** (`viz/goldfish.html?deck=<slug>`, 2026-12-12, local only; `goldfish-view.js`,
`gf-charts.js`, `css/goldfish.css`) is one deck's declared profile on one screen, from one read,
`/api/goldfish?slug=` (`experiments.dashboard`). Top to bottom: **the read** when one is written (`goldfish_read.json`,
the agent's headline, two to four titled sections that follow one line of thought, and routed
questions; the findings each rests on are shown on hover, never in the sentence; a chip says "not reviewed" or "written for an older
reading"; nothing is drawn when there is none); the gate and the win it sets up, each with its interval and
its row by turn (interval band, the KPI's own turn marked), and on the gate the win's rate when
the gate was cleared against when it was missed (`diagnostic.gate`'s `sets_up`, each side on its
own count), drawn as two bars (`GfCharts.funnel`: length is that side's share of games, the
filled part the share of them that went on to win); the other KPIs the same way;
guardrails as a table with direction and a small by-turn line (no pass or fail: no threshold is
declared); **how it wins** (2026-12-13), the kill at the win's turn split into combat, outside
combat, and a combo or a clock of its own (they add up to the kill; nobody blocks, so the combat
share is how much of the clock rests on that); **at the table**, the pilot's own marks on his
logged games (`gate_cleared`, `game_turns`, `wiped_turn`, `commander_removed_turn`) beside the
goldfish's split, n on every figure and nothing tested; each declared hit, clean against hit on
the gate and the win and on each route of the kill, with the share of games it landed in, and
under it, when `stress --sweep` has run, the same hit's cost by the turn it lands (the declared
turn underlined); each `--snapshot` of the pinned list as a line (version, list, model, the gate and the win, a
change of model marked: there is no history before the first snapshot); the theses and every
logged run as a forest plot whose two columns can be set to
any profile row; the rows' definitions, folded. The page computes nothing, an absent figure is
shown absent with its reason, a run on an older model is marked, and nothing is summed. Every
deck card on the workbench links to it. `tests/test_viz_goldfish.py`.

**With no deck named it is every profiled deck side by side** (2026-12-13; `goldfish-fleet.js`,
one read, `/api/goldfish` with no slug, `experiments.fleet`). Tabs run "All decks" then each deck;
a tab or a deck's name drills in without a reload (`history.pushState`, Back returns), and the
address is the one to share. Four panels, decks grouped by bracket (`fleet_analytics._group`),
the only grouping a comparison is drawn in: **each deck's plan**, its own gate and its own win
with their intervals, the win in the games that cleared the gate and in those that missed it,
and its read's headline with a chip when the read is missing, old or unreviewed (the rows differ
deck to deck, so the table is read across, never down); **one row across the decks**, a picker
over every goldfish row two or more decks hold (the declared gate is never one), each deck's
figure with its interval, better first within its bracket, and the row by turn for every deck on
one chart (`GfCharts.overlay`, no bands; a deck's line lights up from its table row); **under
pressure**, the wipe and the commander removal every profile declares, and each deck's own hits,
clean against hit on its own win or, toggled, its own gate, each at its own turn; and **still
open**, every read's routed questions grouped by what would settle them. Nothing is summed,
scored or ranked: no composite, no rank number. `experiments.fleet` reads the same files as each
deck's page. `tests/test_goldfish_experiments.py`, `tests/test_viz_goldfish.py`.

`viz/jarvis.html` reads one thing, `/api/diagnostics` (`src/manamap/diagnostics.py`, served by
`manamap serve`, polled every 3 s while the tab is visible), and computes nothing:

- **Goldfish, the short version** of `viz/goldfish.html` (below): one deck at a time.
  (2026-12-12, `diagnostics.goldfish()` over `pilot/experiments.py`): one deck at a
  time. The pinned list's figure on each profile row with its interval (absent with the reason when
  the reading on disk does not hold it), then one line per run in `goldfish_log.jsonl`, grouped
  under its thesis: the paired difference and its 95% interval on the gate and on the win, drawn
  on one scale per column with zero at the centre. Grey means the run could not resolve it; a run
  on an older model is marked. Separate runs do not add, and the panel sums nothing.
- **Jobs**: the `.progress/` job tree the band draws, children nested under `parent`, and a running
  job whose heartbeat is older than 30 s shown as **stale** (a dead process or a machine that slept).
- **Findings**: what the nightly run left open (`data/findings.json`), each with the command that acts.
- **Routes**: `jarvis/routes.py` drawn as a graph, routes in the order `classify` tries them (the
  default last) with tier and target, each linked to the agents it may spawn; hover lights a route's
  agents. Agents are tinted by their timed runs (median within its `sla_s`, over, or untimed).
- **Agent SLAs** and **first response**: `sla_report.summary` and `sla_report.latency`, the same
  figures `manamap pilot sla-report` prints.

A missing source says so (`absent`) rather than drawing an empty panel. **It never ships**:
the site build ships only `viz/viewer/` (`site.plan`), so the page, its script and stylesheet never reach `dist/`, the shell shows its link
only on localhost, and without a server the page says it is local only. Inline cards and chat are
January's (roadmap). Tests: `tests/test_diagnostics.py` (the read; the site exclusion, meaningful only
once the files are tracked) and `tests/test_viz_jarvis_board.py` (the page draws what the server read).

**The published viewer's figure (2026-12-10).** `viz/viewer/index.html` is one file. Beside the sky it
has a second view, the figure: `drill(source, title, kind)` takes any list of cards (a card's
neighbourhood, a set, the filter, a search by what cards say, the path walked), bonds each card to its
`k` strongest partners inside the list, and lays the result out by force over the dimmed sky. Three
kinds of bond: reads alike (cosine from `viewer_embedding.bin`, at or above a bar: 0.90 for a
neighbourhood, 0.80 for a mixed list), plays with (the synergy rules over each card's tag bits, the
score `synergy_graph.json` is built from) and combos (combos both cards are pieces of). For a card,
each kind gathers its own neighbourhood; for a list the cards stay and the bonds change. Over 400 cards
the best-known 400 are shown and the bar says so. The view rides in the address (`d=`, `b=`). A list of
names can be given outright (`d=list:A|B|C`, titled by `dn=`): that is how the bench's `map.html`
sends a deck's list, or a card, on to the viewer (2026-12-10), so the bench has one map. A "set"
is the cards LISTED in it, so an old set is partial. The layout is a drawing of the bonds, never a
measurement. On a phone the bar sits at the top and the sheet drops to a third. Tests:
`tests/test_viz_viewer_behaviour.py` holds every graph the page draws to one computed in Python from
the same files.
