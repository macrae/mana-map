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
manamap studio serve <set> [--port 8765]   # the viewer, on 127.0.0.1 only
manamap studio art <set> <card…> --dry-run # the image prompt a card would send (generation is not wired yet)
```

## The set folder (`private/<set>/`)

| File | What it is | Written by |
|---|---|---|
| `cards.csv` | **The source of truth.** One row per card, 23 columns: oracle, flavour, art direction, notes and so on. | `studio.edit` only, which commits with the reason |
| `set.json` | The normalised set and each card's `issues` | `ingest`, after every edit |
| `verify.json` | Reskin vs real card: `match`, `differs`, `modified by design`, `not in corpus` | `verify` |
| `neighbors.json` / `.csv` / `.md` | The 8 nearest real cards per card, with cosine, artist, art crop and Scryfall link | `neighbors` |
| `feedback.jsonl` | Notes left in the viewer, per card or for the whole deck, open or done | the viewer |
| `proposals/` | Proposed changes as Markdown, plus the flavour proposal JSON | by hand or an agent; the designer applies them |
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

- **Art generation.** `studio art` prints the prompt. The OpenAI call waits on the designer's key and an image model and price checked against current docs.
- **Print render.** It will write PNGs at the printer's size, bleed and DPI through the same template, plus a contact-sheet PDF. Uploading and ordering are the designer's to do.
