# The custom-card studio (`manamap studio`)

The studio is a sandbox for designing, checking, illustrating and printing a **custom card set** — a personal set of homemade cards that is not part of Magic's real card pool. The first set is a private gift deck: a 100-card Commander deck, made as a present.

The tooling here is generic and tracked. Every set it works on lives in `private/<set>/`, which git ignores.

## The sandbox, and why it is one

**A custom set never enters the bench's data.** This is a hard boundary:
- Its cards are not in `data/cards.csv`, the embeddings, the projection, the atlas or any viz page.
- Card search, the builder, the goldfish and the decks never see them.
- **They never become training data.** No pipeline step reads `private/`, so no embedding model is ever trained on a custom card.

**The isolation runs one way.** The studio may *read* the corpus, the CardBERT checkpoint and the span cache. That's how it checks a reskin's rules text against the real card and how it places a custom card beside its nearest real ones. Nothing outside `manamap.studio` may import the studio. `tests/test_studio.py` holds this with two guards, each proved red by reintroducing the leak:
- `private/` is gitignored, and nothing under it is tracked.
- No module outside `manamap.studio` (apart from `cli.py`'s dispatch) imports it.

**The data is private because this repo is public.** It is served on GitHub Pages, and a family set carries names, places and faces. Each set folder is its own local git repo, so every edit has history, but **it is never pushed anywhere**.

## Commands

```bash
manamap studio ingest <set> --from <csv>   # the designer's CSV -> private/<set>/set.json, flags what is missing
manamap studio verify <set>                # each reskin's text vs the real card's current Oracle
manamap studio neighbors <set> [--k 8]     # each card's nearest REAL cards in CardBERT space (~12 s)
manamap studio serve <set> [--port 8765]   # the viewer, on 127.0.0.1 only (frames.html: the frame family)
manamap studio status <set> [<card>…]      # where each card stands in the nine stages, and the next command
manamap studio export <set> [--out DIR]    # every polished card at the exact Magic size: MPC 300 dpi, 600 dpi, trimmed (+ the back)
manamap studio back <set> [--n 4] [--go]   # card-back options from art/back/style-card.md; --pick FILE finishes one
```

## The card pipeline: nine stages, two sign-offs

Every card goes through the same nine stages. Its state lives in `art/<num>/card.json`, which
`studio/pipeline.py` alone writes (each write commits in the set's own git). The **stage is never
stored**: `pipeline.stage_of` derives it from what is on disk.

| # | Stage | Command | What proves it |
|---|---|---|---|
| 1 | Subject references | `studio photos <set> <subject> <files…>` (`studio subjects <set> <card> <subject…>` names who and what appears) | a photo in `photos/<subject>/` for every subject: people, pets, places, things. Imported upright with **every metadata field dropped** |
| 2 | Base images (optional) | `studio photos <set> --base <num> <files…>` | `art/<num>/base/`, the strongest steer, attached first |
| 3 | Prompt | `studio art <set> <num>` (a dry run, always) | `style.md` (what every card shares: warmth, likeness, no AI gloss, no text, **no medium**) + the card line + the style card's section B, Treatment first |
| 4 | Style card | `studio collection <set>` (the set so far), then `studio stylecard <set> <num>` writes the scaffold | `art/<num>/style-card.md`: **A** study notes on the card's nearest real cards' art (read from `data/cache/style-refs/`) — composition, iconography **and technique** — ending with where the card sits in the collection; **B** the description that becomes the prompt, opening with its **Treatment (core\|punctuation)**: the medium and technique; **C** what fed back into the story. Claude writes A to C by reading the crops |
| 5 | Generate | `studio art <set> <num> --n 4 --go` | candidates at 1536x1120, the modern frame's 626:457 art box |
| 6 | **Art approved** | the viewer's Pick and **Approve art**, or `studio approve <set> <num> art --words "…"` | the pick (centre-cropped to 626:457) plus the designer's words in `card.json` |
| 7 | Frame | `studio frame <set> <num>` | `final/framed.png` (1088x1520, the house frame through `card.js`) and `regions.json` |
| 8 | Polish | `studio polish <set> <num>` (a dry run), then `--go` | `final/polished-<hash>.png`: the model repaints **only the frame and the crown**; every protected rect is pasted back from the render |
| 9 | **Final approved** | `studio qa <set> <num>`, `studio render <set> <num>`, then **Approve final** | QA passes, and the designer's words are in `card.json` |

**What the code guarantees:**
- **Real art never leaves the machine.** Only section B of a style card reaches a prompt. Section A names real cards and artists and stays home. The real-card crops live outside the set folder, and `art.references` attaches only files inside it.
- **Exact dimensions.** The art is 626:457 everywhere: `art.ART_RATIO`, `check_size`, and `card.css`'s `aspect-ratio`. One test holds all three together. The polished card is 1088x1520, the 63:88 card ratio.
- **The polish cannot change a letter.** The mask opens the frame and the crown only; the crown opens along its own silhouette. After the call, **everything else is pasted back from the render**: the black border, the name and type plates, the art, the text box, the P/T and the info line. QA fails on a single changed kept pixel.
  - The prompt names the crown only on legendary cards.
  - A two-colour card keeps its split pinline, and a land names its colours.
- **A touch-up fixes a near-miss for cents.** `studio touchup <set> <num> <candidate> --box x,y,w,h [--ref …] --note "…"` is one masked edit of a picked candidate: only the boxes are repainted, and everything else is blended back pixel for pixel (`polish.touchup_blend`, tested).
- **Style varies by design.** The set's bible fixes no medium: each card's Treatment does, as **core** (the set's shared look, most cards) or **punctuation** (a deliberate break: a print, ink line, hyperrealism, a graphic poster). `studio collection <set>` lists every Treatment and the counts, so each new card is written against the whole collection.
- **Pausing is free.** Every paid call is a dry run without `--go`. To pause the art, run nothing with `--go`; the set's `AGENTS.md` says when it's paused.
- **Paid calls are deliberate.** Each one is a dry run unless `--go`, refuses to pay twice for the same input, and is costed from the API's own usage at the checked `art.PRICING`. Each call is logged in `card.json`.
- **Two sign-offs, in the designer's words:**
  - **The art (stage 6):** needs a pick.
  - **The finished card (stage 9):** needs passing QA. A new pick clears the final sign-off.
  - **In the viewer both are toggles:** click to approve (with an optional note), click again to withdraw (`pipeline.unapprove`). Withdrawing the art also clears the final. Every sign-off and withdrawal is a commit in the set's own git.
- **The key** is read from `OPENAI_API_KEY` or the macOS Keychain item `openai-api-key`. It is never printed or written.

**The export** (`studio export`, 2026-12-09) is what goes to the printer: every card at the exact Magic card shape, 63 x 88 mm, in three folders: MakePlayingCards' template (822x1122 at 300 dpi, 0.12" of bleed), the same at 600 dpi (1644x2244), and the trimmed card with no bleed (1500x2100) for services that take a card-sized image and add their own. The card is scaled uniformly, never stretched; the bleed is solid black to match the border. A card not polished on its current frame stops the export. A README and a contact sheet ride along.

**The card back** (`studio back`): a brief in `art/back/style-card.md` (the prompt is everything under `## Prompt`) and references in `art/back/base/` give n portrait options (a paid call: a dry run until `--go`). `--pick FILE` finishes the chosen one: it finds the painted frame inside the generator's uneven black edge and gives it an even ~2.5 mm black border at the exact card shape (`art/back/final/back.png`), which the export includes as `000 - Card back.png`.

**The print file** (`studio render`) is the polished card with 1/8" of black bleed on every side (about 435 dpi: turn the printer's margin toggle ON), in `print/<num>.png`. Alongside it, `print/<num>-home-test.pdf` puts the card at true size on Letter with crop marks; print it at 100%.

## The set folder (`private/<set>/`)

| File | What it is | Written by |
|---|---|---|
| `cards.csv` | **The source of truth.** One row per card, 23 columns: oracle, flavour, art direction, notes and so on. | `studio.edit` only, which commits with the reason |
| `set.json` | The normalised set and each card's `issues` | `ingest`, after every edit |
| `verify.json` | Reskin vs real card: `match`, `differs`, `modified by design`, `not in corpus` | `verify` |
| `neighbors.json` / `.csv` / `.md` | The 8 nearest real cards per card, with cosine, artist, art crop and Scryfall link | `neighbors` |
| `feedback.jsonl` | Notes left in the viewer, per card or for the whole deck, open or done | the viewer |
| `proposals/` | Proposed changes as Markdown, plus the flavour proposal JSON | by hand or an agent; the designer applies them |
| `art/<num>/card.json`, `art/<num>/final/`, `print/` | A card's pipeline state and sign-offs, its framed and polished renders, the print files | `pipeline`, `polish` |
| `characters/`, `lore.md`, `style.md` | Character sheets, the story bible for flavour, the art bible for prompts | by hand |
| `photos/<person>/`, `prototypes/`, `art/` | Face references, earlier mock-ups, generated art candidates and picks | the designer, `art` |
| `AGENTS.md` | **Start here** when you pick up a set: its objective, decisions and open work | by hand |

## The rules the code keeps

- **One writer.** `studio.edit.update(slug, {num: {field: value}}, reason)` is the only thing that writes `cards.csv`. It re-ingests and commits in the set's own git. The viewer's Edit card, Flavor pane and bulk accept all go through it.
- **One card template.** `static/card.js` and `card.css` draw every card, in the grid and in the detail pane, and will draw the print render too, so a proof matches the print. The frame and mana symbols are original drawings, not Wizards of the Coast assets.
- **Art is only the illustration.** A prompt asks for no text, no frame and no border, and the renderer draws the rules text exactly. A typo fix should never cost a new image.
- **A reskin is checked against current Oracle text.** `verify` folds the card's own name and "this creature", ignores reminder text and ability words, and reads line breaks from the Scryfall bulk. `cards.csv` flattens them. A reskin changed on purpose says `Modified: …` in its text source and reads as `modified by design`, not as a mismatch.
- **Colour identity is computed by the rules.** It's the mana symbols in the cost and rules text plus the colours of basic land types. Ingest flags a CSV column that disagrees.
- **Placing a card in CardBERT space** encodes it the way the corpus was encoded:
  - the schema is rebuilt from the vocabularies saved in the checkpoint;
  - ability lines the span cache has never seen are encoded with MiniLM, using the same pooling;
  - `edhrec_rank` is masked, because a homemade card has no rank.
  - Sanity check: a reskin should find its real card in its top 8.

## Not built yet

- **Batch runs.** Every stage runs one card at a time, by design, while the first cards shake the process out.
