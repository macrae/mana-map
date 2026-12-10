# Hosting — the public Mana Map on Cloudflare (roadmap 6.1, 6.2)

*2026-12-09, updated 2026-12-10. Until 2026-12-10 Mana Map was GitHub Pages serving the repo
root at manamap.seanmacrae.com; Pages is now off. The domain itself is on Cloudflare. This page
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
- **The data.** Six corpus files (`site.DATA_FILES`): `viewer_cards.json`,
  `sky_ability.json`, `regions_ability.json`, `neighbours.bin`, `combo_index.json`, and since
  2026-12-10 `viewer_embedding.bin`, an 8-bit copy of the ability embedding the page reads
  when a visitor drills into a set of cards. Publishing it makes the model's output vectors
  public (the pilot's decision). A test holds the list to the fetches the page makes, both ways.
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
On 2026-12-10, with the embedding and the card file's set and synergy fields, 16 files,
24.4 MB; the largest is the card file at 11.0 MB.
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

The host is an **assets-only Cloudflare Worker named `manamap`**, routed at
`seanmacrae.com/manamap` and `seanmacrae.com/manamap/*` (`wrangler.toml`; the pilot's choice,
2026-12-10; two exact routes since one `/manamap*` would also take `/manamap-anything` from
the root site). It is separate
from the `seanmacrae-com` Worker that serves the rest of the site, so releasing Mana Map
touches nothing else. It has no script, no bindings and no secrets.

- **Build and audit.** `make site`.
- **Look at the built copy as the Worker serves it.** `npx wrangler dev`, then open
  `http://localhost:8787/manamap/`. Checked on 2026-12-10 with wrangler 4.172.1:
  `/manamap/` and every file under it answer 200, `/manamap` redirects to `/manamap/`,
  and paths outside `/manamap` answer 404. `assets.base_path` needs wrangler 4.148 or later.
  A bad path under `/manamap/` gets the viewer's own `404.html` (`not_found_handling`), status
  404. Route patterns are not exercised by `wrangler dev`: they are confirmed only at release.
- **Returning visitors get a release.** Every file is served `max-age=0, must-revalidate`
  with an ETag (read off the preview, 2026-12-10), so the browser asks each time and a
  changed file is fetched. No version query is needed, and a deploy swaps all files at once.
- **What the page says about itself.** The audit requires a description, the canonical link
  `https://seanmacrae.com/manamap/`, the mark `AI-assisted`, the fan-content note and the
  link home (`/`, which is the portfolio's root once live).
- **Preview.** `make deploy-preview` uploads a version that takes no traffic. On Sean's word.
- **Release.** `make deploy` sends the built viewer live. On Sean's word, every time.
- **Every file arrived**, after a release: `make site-check` sends a HEAD for every shipped
  file at `SITE_URL` (default `https://seanmacrae.com`) and names any that do not answer 200.

## Released 2026-12-10

The viewer is live at **https://seanmacrae.com/manamap/**. Checked from outside that day:

- **The routes behave as documented.** `/manamap/` and all 17 files answer 200
  (`make site-check`); `/manamap` redirects to `/manamap/`; a bad path under it gets the
  viewer's 404 page; `/manamap-x` and `/` are the portfolio's, untouched.
- **`www`** redirects to the apex address (301, the root site's rule).
- **A preview** is `make deploy-preview`: a version that takes no traffic, at
  `https://<version>-manamap.seanmacrae-com.workers.dev/manamap/`. It is public to anyone
  with the address: Cloudflare Access is not on it. The plain workers.dev address is off.
- **The old address.** GitHub Pages is off for the repository (it had been serving the whole
  repository, bench included) and the `CNAME` file is gone. In Cloudflare the `manamap` DNS
  record is proxied and one redirect rule ("Old Mana Map subdomain to /manamap/") sends
  every address on manamap.seanmacrae.com to https://seanmacrae.com/manamap/ (301). The
  record still names `macrae.github.io` as its target; nothing reaches it.

- **http redirects to https.** "Always Use HTTPS" was switched on for the whole zone on
  2026-12-10 (SSL/TLS, Edge Certificates), on Sean's word. Checked: every http address on
  the apex, `www` and the old subdomain ends at its https address with no loop.

Still open:

- **A private preview.** The site's requirements want staging behind a sign-in. Cloudflare
  Access on the Worker's preview URLs is a dashboard step for Sean.

## What the page says, and why

Held by `site.REQUIRED`: a build whose page lacks any of these fails.

- **The fan-content note**, the four sentences Wizards' Fan Content Policy asks for (last
  updated 2017-11-15, read 2026-12-09). A short form stays on screen; the full note is in
  About. The policy allows free fan content and says a portfolio may include it when it
  is not sold and is clearly unaffiliated. It does not rule on showing card text and
  pictures, and it names "verbatim copying and reposting" as outside fan content, so a
  card browser rests on the same footing as other card sites, not on an explicit grant.
  It forbids Wizards' logos and trademarks, mana symbols included: the viewer writes
  costs as letters and uses none.
- **Card pictures** are links to Scryfall's image files (`cards.scryfall.io`), addressed
  from the bulk data, never its API, which allows two card lookups a second
  (scryfall.com/docs/api, read 2026-12-09). Scryfall's image rules: do not cover or crop
  the artist or copyright line, distort, recolour or watermark a card. The viewer shows
  the whole card at its own proportions. Its data rules: no paywall, no implied
  endorsement, and add value beyond republishing.
- **The provenance mark**, "AI-assisted", beside the title, with the wording in About.
- **The link home**, to the root of seanmacrae.com.
