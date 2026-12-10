# Hosting — the public Mana Map on Cloudflare (roadmap 6.1, 6.2)

*2026-12-09. Today Mana Map is GitHub Pages serving the repo root at
manamap.seanmacrae.com (`CNAME`); the domain itself is already on Cloudflare. This page
is Mana Map's move to seanmacrae.com/manamap/, as one piece of the pilot's portfolio.*

**The public site is hosted data, nothing else.** Visitors browse and explore. There is
no chat, no `/api` and no model call; agents and Jarvis stay on the Mac. `serve.py`'s
local API is never deployed.

## What ships

`make site` builds `dist/manamap/` (`src/manamap/site.py`, gitignored): **the card viewer
and the data it reads, and nothing else** (the pilot, 2026-12-09). The workbench, the
fleet, the deck and branch pages, Curate, the old Atlas and Jarvis's board are the
pilot's bench and stay on the Mac.

- **The page.** The tracked files under `viz/viewer/`: `index.html`, d3 in `vendor/`,
  the two typefaces in `fonts/`, each with its licence.
- **The data.** Five corpus files (`site.DATA_FILES`): `viewer_cards.json`,
  `sky_ability.json`, `regions_ability.json`, `neighbours.bin`, `combo_index.json`. A test
  holds the list to the fetches the page makes, both ways.
- **Not shipped:** anything under `data/decks`, `data/fleet` or the rest of `data/`, and
  every other page under `viz/`.
- **The address.** seanmacrae.com/manamap/. Every path in the build is relative. The page
  reads `../../data/` in the repo and `data/` when built; the build rewrites that one line.
- **The audit.** After copying, `site.audit` reads the built files and names anything that
  crosses the boundary: a file nobody planned, a file over the host's 25 MiB cap, a call
  to `/api`, browser storage or cookies, a path out of the folder, bench data, a link to a
  private page, or a request to a host other than Scryfall (card pictures). Any finding
  fails the build and removes `dist/`.

On 2026-12-09 the build came to 15 files, 17 MB; the largest is the card file at 8.1 MB.
Before that day the site was every page and every deck: 1,343 files, 123 MB.

## Where the domain stands (2026-12-09)

The move off Bluehost is done, except for the registrar transfer that is in flight.
- **DNS** is on Cloudflare (nameservers `kristina` / `will`). The zone holds five records:
  - the two the Worker made for the root and `www`;
  - `manamap` CNAME `macrae.github.io`, DNS only;
  - `v=spf1 -all` and a DMARC `p=reject`, because nothing sends mail as @seanmacrae.com.
- **The personal site** (repo `~/seanmacrae.com`) is a Cloudflare **Worker**, `seanmacrae-com`, serving that repo's `docs/`. Its own `DEPLOY.md` covers it.
- **The registrar** transfer to Cloudflare was submitted on 2026-12-09, at $11.17 a year. Bluehost renews nothing; its plan lapses on 2027-02-05.
- **Mana Map is still GitHub Pages** until the deploy step below. `npx wrangler login` is already done on the Mac.

## Deploy and check

Publishing is **not wired** to the new address yet: `make deploy` refuses and
`wrangler.toml` is parked. What is settled:

- **Build and audit.** `make site`.
- **Look at the built copy.** `python -m http.server 8765 -d dist`, then open
  `http://localhost:8765/manamap/`.
- **Every file arrived**, after a deploy: `make site-check` sends a HEAD for every shipped
  file at `SITE_URL` (default `https://seanmacrae.com`) and names any that do not answer 200.

What is open, for the deploy step:

- **How `dist/manamap/` reaches seanmacrae.com/manamap/.** The personal site is the
  `seanmacrae-com` Worker in its own repo. Either that Worker's assets gain this folder,
  or a second Worker is routed at `seanmacrae.com/manamap/*`.
- **Staging and release.** The site's requirements want a private preview and a release
  that is a deliberate step, not every push.
- **The old address.** manamap.seanmacrae.com is still GitHub Pages serving the whole
  repository. It should redirect to the new address, and GitHub Pages be switched off.
- **Before release:** the Wizards fan-content notice, Scryfall's image rules, a link home
  and the provenance mark (AI-assisted).
