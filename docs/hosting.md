# Hosting — the public Mana Map on Cloudflare (roadmap 6.1, 6.2)

*2026-12-09. Today Mana Map is GitHub Pages serving the repo root at
manamap.seanmacrae.com (`CNAME`); the domain itself is already on Cloudflare. This page
is Mana Map's move to Cloudflare Pages.*

**The public site is hosted data, nothing else.** Visitors browse and explore. There is
no chat, no `/api` and no model call; agents and Jarvis stay on the Mac. `serve.py`'s
local API is never deployed.

## What ships

`make site` builds `dist/` (`src/manamap/site.py`, gitignored):

- **The pages.** `index.html` (the redirect to the Workbench) and every tracked file
  under `viz/`.
- **The top-level data.** The data files `mana-map.js` registers as `DATA_BASE + '<file>'`,
  read out of the source, so a newly fetched file ships with no second edit.
- **The folders.** `decks/` and `fleet/` (tracked files only), plus
  `eval/space_projections.json`.
- **Not shipped:**
  - a deck's `sim/` and `experiments/` (Forge run records no page reads);
  - `combo_details.json` (Python reads it; no page does);
  - everything else under `data/`.
- **The size cap.** Cloudflare Pages refuses a file over 25 MiB. A JSON object over the
  cap is split by key into `<name>.partN.json` with a `<name>.parts.json` manifest, and
  the page merges them back when the whole file 404s (`loadParts` in `mana-map.js`).
  `synergy_graph.json` (28.9 MB) is the one split today. Anything else over the cap
  fails the build.

On 2026-12-09 the build came to 1,343 files, 123 MB in total; the largest file is 21 MB.

## Where the domain stands (2026-12-09)

The move off Bluehost is done, except for the registrar transfer that is in flight.
- **DNS** is on Cloudflare (nameservers `kristina` / `will`). The zone holds five records:
  - the two the Worker made for the root and `www`;
  - `manamap` CNAME `macrae.github.io`, DNS only;
  - `v=spf1 -all` and a DMARC `p=reject`, because nothing sends mail as @seanmacrae.com.
- **The personal site** (repo `~/seanmacrae.com`) is a Cloudflare **Worker**, `seanmacrae-com`, serving that repo's `docs/`. Its own `DEPLOY.md` covers it.
- **The registrar** transfer to Cloudflare was submitted on 2026-12-09, at $11.17 a year. Bluehost renews nothing; its plan lapses on 2027-02-05.
- **Mana Map is still GitHub Pages** until the cutover below. `npx wrangler login` is already done on the Mac.

## Deploy and check

- **Check locally first.** Run the browser suite against the built copy:
  `MANAMAP_SITE_ROOT=dist .venv/bin/pytest -m browser` (the `viz_server` fixture
  serves `dist/` in place of the repo).
- **Publish.** `make deploy` builds and runs `wrangler pages deploy dist`. Run it only
  on Sean's word.
- **Every file arrived.** `make site-check SITE_URL=https://<project>.pages.dev` sends
  a HEAD for every shipped file and names any that do not answer 200.
- **The pages work on the host.** `MANAMAP_SITE_URL=https://… .venv/bin/pytest -m browser`
  runs the same suite against the deployed site.
- **Cutover.** Attach manamap.seanmacrae.com to the Pages project in Cloudflare.
  Retire GitHub Pages only once `site-check` is clean on the custom domain.
