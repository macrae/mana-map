/* The Workbench — the front door.
 *
 * One question, asked before any other: WHICH DECKS CAN I PLAY TONIGHT. That is
 * not derivable from any artifact, because it is a fact about cardboard — so it
 * is authored, in `deck_versions.json`'s `paper` block, and it arrives here
 * through `data/decks/index.json` as `locked`.
 *
 * Three racks plus Teaching, and the split is the whole point. SLEEVED decks are built in paper
 * and sleeved; everything else is on the bench — build plans, broken-down lists,
 * decks being researched. A deck that exists only as JSON and a deck you can put
 * on a table are different objects, and the old picker (one line of text links)
 * could not tell you which was which.
 *
 * Nothing is computed here. The manifest is written by `build-index` and the
 * per-deck chips come from `info.json`, which `deck-info --write` composes — the
 * same rule deck-view.js follows, for the same reason: a second implementation
 * that drifted would quietly break the evidence contract.
 */
(function () {
  'use strict';

  // Cache-busted, because the manifest GREW A KEY. CLAUDE.md's rule is to bump
  // whenever a consumer would draw a different conclusion from the bytes, and
  // "no drafts" versus "one draft" is exactly that — a browser holding the old
  // shape would show an empty bench and be quietly wrong about your work.
  // Bump this when the manifest's shape changes again.
  //
  // The bust and its history live in `api.js`, which every page loads.
  var MANIFEST = window.MANIFEST_URL;
  var BASE = '../data/decks/';

  function esc(v) {
    return String(v === undefined || v === null ? '' : v)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#x27;');
  }

  /* `cache: 'no-cache'` forces revalidation on every artifact fetch, and it is
   * load-bearing rather than defensive. These files are NOT content-addressed the
   * way `MM.DATA`'s URLs are — locking a deck rewrites `index.json` and bumps no
   * version constant anywhere — so a heuristically-cached copy shows yesterday's
   * answer with no way for the page to know. Caught in a browser: two decks were
   * locked on disk and the rack still said "no deck is marked as built in paper".
   * They are small JSON; a revalidation round-trip is the right trade. */
  function getJSON(url) {
    return fetch(url, { cache: 'no-cache' })
      .then(function (r) { return r.ok ? r.json() : null; })
      .catch(function () { return null; });
  }

  function chip(text, kind, html) {
    // `html` is opt-in and used by ONE caller, for the pin glyph. Everything
    // else still escapes, because a deck slug and a card name reach this from
    // artifacts and a chip is not a place to start trusting input.
    return '<span class="wb-chip' + (kind ? ' wb-' + kind : '') + '">'
         + (html ? text : esc(text)) + '</span>';
  }

  /* THE RELEASE TAG, NOT THE ORDINAL. "V3" is the number git can derive and
   * means nothing to a reader; `v1.0.2` is what the pilot ships and asks for.
   * Falls back to the ordinal when a list carries no release tag — a real state,
   * not an error, so it degrades to the number rather than to nothing. */
  function versionName(v) { return window.DeckFacts.versionName(v); }

  /* THE STAMP OVER THE ART, and the pin is the load-bearing half of it.
   *
   * 📌 MEANS CARDBOARD AND NOTHING ELSE — this exact 99 is in sleeves and level
   * with the repo. Every other state gets the tag WITHOUT the pin, because the
   * pin is the answer to the one question this page exists to ask and spending
   * it on "there is a version tag" would make it decorative. A drifted lock is
   * amber and says how far; an unsleeved deck shows its latest release plainly.
   *
   * `in_sync` is tri-state — true, false, or null when the lock names a version
   * git no longer carries — and null must not read as "fine". */
  function versionStamp(e) {
    var paper = e.paper;
    if (paper) {
      var name = versionName(paper);
      if (paper.unresolved) {
        return '<span class="wb-stamp is-warn">' + esc(name) + ' · not in git</span>';
      }
      if (paper.in_sync) {
        return '<span class="wb-stamp is-ok"><span class="wb-pin" '
             + 'aria-hidden="true">\uD83D\uDCCC</span>' + esc(name) + '</span>';
      }
      return '<span class="wb-stamp is-warn">' + esc(name)
           + (paper.versions_behind ? ' · ' + paper.versions_behind + ' behind'
                                    : ' · drifted') + '</span>';
    }
    var tag = versionName(e.version);
    return tag ? '<span class="wb-stamp">' + esc(tag) + '</span>' : '';
  }

  /* What is left for the chip row once the version has moved onto the art: how
   * far the working list has drifted from the SLEEVED one (2026-12-09). The
   * digital list is the definition the pilot sleeves from, so the chip says the
   * two differ — never what to buy or which box a card is in. */
  function lockChips(paper) {
    if (!paper || paper.unresolved || paper.in_sync) return '';
    var d = paper.drift || { pull: [], add: [] };
    return chip('vs sleeved: ' + d.pull.length + ' out · ' + d.add.length + ' in', 'warn');
  }

  /* AN OPEN PROPOSAL, which the landing page could not see at all. A branch
   * surfaced here only as prose in `info.next[0]`, in the fleet table, if it
   * happened to sort first — so the one thing the pilot is actively waiting on
   * was the least visible thing on the bench. */
  function proposalOf(info) {
    return ((info && info.branches) || []).filter(function (b) {
      return b.proposal && b.state !== 'MERGED';
    })[0] || null;
  }

  function proposalChip(info) {
    var b = proposalOf(info);
    if (!b) return '';
    // ACCEPTED, NOT MERGED (2026-11-22). The chip used to count cards "out" — a
    // pull list the bench no longer keeps; whether the list is in the sleeves is
    // the pilot's word at merge.
    return chip(b.proposal.as_version + ' proposed', 'ok');
  }

  /* The fallback subtitle: what the title has not already said.
   *
   * `colour_identity` and `size` are on every `info.json` without exception —
   * `deck-info` derives both from `cards.json` — so this cannot be the empty
   * string on a deck that has a list. On a deck that has none it is, and an
   * empty subtitle is the correct answer to "what else is there to say". */
  /* A DECK WITH NO COMMANDER LEADS WITH ITS FORMAT — `Modern · G · 60 cards` —
   * because that is what identifies a 60-card list, the way a commander identifies
   * a Commander one. `e` is the manifest entry, whose `format` is on every deck;
   * a Commander deck's line is unchanged. */
  function identityLine(info, e) {
    var id = (info && info.colour_identity) || [];
    var size = info && info.size;
    var bits = [];
    var fmt = (e && e.format) || (info && info.format) || 'commander';
    if (fmt !== 'commander' && window.formatSpec) bits.push(window.formatSpec(fmt).name);
    if (id.length) bits.push(id.join(''));
    if (size) bits.push(size + ' cards');
    return esc(bits.join(' \u00b7 '));
  }

  /* What the bench knows about this deck. Counts only — a number here is an
   * invitation to open the deck, never a claim about it. */
  function evidenceChips(e, info, rt) {
    var out = '';
    // `record`, NOT `status`. `deck-info` writes the games under `info.record`
    // and uses `info.status` for the stage counts, so reading `status.games`
    // was a chip that had never rendered once — dead code that looked live,
    // and by the time it was found two decks had a real logged game the front
    // door structurally could not show. A logged game is the whole point of
    // the bench; it does not get to be the thing that silently goes missing.
    // THE BRACKET AND THE ★ GRADE LEAD (2026-10-20, the pilot's ask): the target
    // bracket the deck is built for, with the floor and DeckCheck's read in the
    // title; then the rating's grade where a rating.json is on file.
    out += bracketChip(info) + ratingChip(rt);
    /* MEASURED UNDER AN OLDER SIMULATOR (2026-10-21). A state, said on the card,
     * never a rebuild: the pilot re-reads a deck with `regen --slug` when he
     * wants to, and a model edit no longer kicks off the fleet. The figures
     * were right when taken. */
    var om = (info && info.status && info.status.older_model) || [];
    if (om.length) {
      out += '<span class="wb-chip wb-warn wb-older" title="' + esc(om.join(', ')
             + ' measured under an older simulator; `manamap pilot regen --slug ' + e.slug
             + '` re-reads them when you want') + '">older model</span>';
    }
    // The W–L reading is `DeckFacts.record` (api.js), shared with Build's header.
    var r = window.DeckFacts.record(info);
    if (r) {
      // THE RECORD LEADS WITH W–L (2026-10-20): "2–1" is what the pilot reads;
      // the game count and the recency follow. A draw column only when one
      // exists, so the common case stays two numbers.
      // RECENCY RIDES WITH THE RECORD. `ago()` was written for the fleet table
      // and the card threw it away, so a deck played last night and a deck
      // played in July read identically — on the page whose only question is
      // which deck to spend tonight on. A record with no date is a fact about
      // the past presented as a fact about now.
      var when = ago(r.last);
      out += '<span class="wb-chip wb-ok wb-record" title="' + esc(r.title) + '"><b>' + esc(r.text) + '</b> · '
           + esc(r.games + (when ? ' · ' + when : '')) + '</span>';
    }
    /* HOW CLOSE IS THIS DECK TO THE NEXT RUNG. `promote --show` has computed
     * this all along and no screen rendered it: zur has been two requirements
     * from the table for days, and the page whose entire job is "what should I
     * work on" could not say so.
     *
     * READ, never counted here. `info.gates` comes from `promote.gate`, the
     * same rows the CLI prints, for the same reason `info.stage` replaced the
     * frontend's own definition of "on the bench" — a second definition of
     * "ready" living in JavaScript is the mistake that field was added to undo.
     *
     * Amber at one blocker, neutral further out: one requirement away is a
     * thing you might finish tonight, four is a plan. Absent when the gate
     * could not be computed, which reads as "not known" and never as "zero". */
    var g = info && info.gates;
    // A teaching deck climbs no ladder: it is finished cardboard, tuned in place.
    if (g && g.of && !(e && e.purpose === 'teaching')) {
      out += chip(g.met + '/' + g.of + ' gates to ' + g.to,
                  g.met === g.of ? 'ok' : (g.of - g.met === 1 ? 'warn' : ''));
    }
    /* `N verified lines` IS GONE, from here and from the fleet table's evidence
     * column. It counted passing stack scenarios — how many rules questions
     * this deck happens to have written up — which says nothing about the deck
     * and everything about which evenings the pilot spent on citations. The
     * ENGINE ratio (`verified_lines/lines`) stays in the table: that one answers
     * how much of the model is proved, which is a different question and has a
     * denominator. */
    /* A BRANCH IS WORK IN FLIGHT. It was a chip here from 2026-10-19; since
     * 2026-10-20 it is the git-style block under the chips (`branchBlock`) and
     * the Branches rack at the top of the page — the pilot: "link to and
     * highlight feature branches (like git), with easy access to recommended
     * card swaps, measured impact, net change report… from the workbench is
     * critical". A decided branch (merged, rejected, withdrawn) is not open work. */
    /* THE SIM, EXPERIMENT AND QUESTION COUNTS LEFT THE CARD (2026-11-22): they are
     * instruments' tallies, not the deck, and the fleet table still carries the
     * runs. The card leads with what the deck IS and the latest call. */
    /* NOTHING TO SHOW IS TWO DIFFERENT DECKS, and a bare card cannot tell them
     * apart. A deck built this afternoon and a deck nobody has touched in six
     * months both render as a title and no chips — so the newest thing on the
     * bench looks exactly like the most neglected, which is the front door
     * getting the one question it exists to answer backwards.
     *
     * Said only when there is genuinely nothing else on the card: the moment a
     * deck has a game, a line or a run, its own evidence is the better answer
     * and this would just be noise beside it. `todo` comes from
     * `deck_status.STAGES` by way of `info.json` — the same list the dossier's
     * absent sections read, so the two surfaces cannot disagree about how far
     * along a deck is. */
    if (!out) {
      var todo = ((info && info.status && info.status.todo) || []).length;
      var done = (info && info.status && info.status.complete) || 0;
      if (todo) out += chip('new — ' + done + ' of ' + ((info.status.of) || 0)
                            + ', nothing measured yet');
    }
    return out;
  }

  /* MOVING AND REMOVING A DECK, from the page that shows the racks.
   *
   * ABSENT WITHOUT A LOCAL SERVER, never present-and-broken. `manamap serve`
   * has an `/api` the deployed GitHub Pages site does not, and the repo's
   * standing rule for that gap is `shell.js:consider` and `deck-view.js:130`:
   * a control that cannot work does not render. A disabled button on the
   * deployed page would be a promise the page cannot keep.
   *
   * THE DELETE VERDICT IS NOT COMPUTED HERE. `entry.deletable` and
   * `undeletable_because` come from `deck_delete.blockers` by way of the
   * manifest. Re-deriving "never sleeved, never played, never published" from
   * `locked` and `record.games` would be a second implementation of the
   * refusal, free to disagree with the command's — and the only way anyone
   * would find out is by pressing a button that then refuses.
   */
  function actions(e) {
    if (!window.Api || !Api.ready) return '';
    var slug = esc(e.slug);
    var out = '';
    if (e.status) {
      out += '<button class="wb-act" data-act="revive" data-slug="' + slug
           + '">Restore</button>';
    } else {
      out += '<button class="wb-act" data-act="archive" data-slug="' + slug
           + '">Archive</button>';
    }
    /* DELETE IS OFFERED OR IT IS NOT — no greyed button, and no marker either.
     *
     * A first cut printed a small "kept" beside the reasons, and it rendered on
     * NINE OF TEN CARDS: almost every deck was sleeved, played or published, so
     * the word said nothing about any particular deck and cost a line on all of
     * them. A label that is always there is chrome. The absence is the answer,
     * and `deck-delete <slug>` prints the reasons in full for anyone who wants
     * them named. */
    if (e.deletable) {
      out += '<button class="wb-act is-danger" data-act="delete" data-slug="'
           + slug + '">Delete</button>';
    }
    /* ONE GROUP, pushed right with `margin-left: auto` — NOT a flex spacer
     * between the links and the buttons. `.wb-links` wraps, and a `flex: 1 1
     * auto` spacer inside a wrapping row eats the remaining width and shoves
     * whatever follows onto its own line, so "kept" rendered as a stray word
     * under the destinations. `margin-left: auto` pushes right when there is
     * room and wraps the whole group cleanly when there is not. */
    return '<span class="wb-acts">' + out + '</span>';
  }

  /* Where the deck lives on Moxfield, when the pilot recorded it (`deck-link`
   * writes `links.json`; the manifest carries `links` only when that file
   * exists). Never fetched — Moxfield 403s server traffic and has no API — only
   * linked. The host is checked here too: an href is where a bad string becomes
   * a live link, and `validate-links` is not the browser. The pattern MIRRORS
   * `deck_link.SERVICES["moxfield"]["url_re"]`. */
  var LINK_RE = {
    moxfield: /^https:\/\/(www\.)?moxfield\.com\/decks\/[A-Za-z0-9_-]+\/?$/,
    // MIRRORS `deck_link.SERVICES["deckcheck"]["url_re"]` (2026-10-17)
    deckcheck: /^https:\/\/(www\.)?deckcheck\.co\/app\/(decklist|builder)\/[A-Za-z0-9_-]+\/?$/
  };
  function siteLink(e, service, label, cls) {
    var m = e && e.links && e.links[service];
    var url = m && typeof m.url === 'string' ? m.url : '';
    if (!LINK_RE[service] || !LINK_RE[service].test(url)) return '';
    return '<a class="' + cls + '" href="' + esc(url) + '" target="_blank" rel="noopener"'
      + ' title="This deck on ' + label + '">' + label + ' ↗</a>';
  }
  function moxfieldLink(e) { return siteLink(e, 'moxfield', 'Moxfield', 'wb-moxfield'); }
  function deckcheckLink(e) { return siteLink(e, 'deckcheck', 'DeckCheck', 'wb-deckcheck'); }

  /* THE FLOOR AND THE DTI, side by side: our deterministic floor from
   * `info.bracket`, DeckCheck's Threat Index from `info.deckcheck` — dated
   * external evidence, flagged when it describes an older list or is past
   * `max_age_days` (the constant rides in the block; the page restates nothing). */
  function floorDti(i) {
    var b = i.bracket || {}, dc = i.deckcheck;
    var floor = b.floor ? 'B' + esc(b.floor) : '<span class="t-none">—</span>';
    if (!dc) return floor + ' · <span class="t-none">—</span>';
    var dti = esc(dc.score) + '/' + esc(dc.max_score) + ' B' + esc(dc.bracket);
    if (dc.stale_list) dti += ' <span class="t-warn">older list</span>';
    else if (dc.as_of && dc.max_age_days) {
      var days = Math.floor((Date.now() - Date.parse(dc.as_of)) / 86400000);
      if (days > dc.max_age_days) dti += ' <span class="t-warn">' + days + ' d</span>';
    }
    return floor + ' · ' + dti;
  }

  /* ── THE BRACKET, THE ★ GRADE, AND THE BRANCHES (2026-10-20) ──────────────
   *
   * Three things the pilot asked the landing page for once every deck was
   * sleeved: "a bracket badge, and W/L badge", and — P0 — "link to and
   * highlight feature branches (like git), with easy access to recommended
   * card swaps, measured impact, net change report… from the workbench".
   * Every figure below is read off `info.json` (`deck-info --write`) or
   * `rating.json`; the page renders, it computes nothing. */

  /* ONE BRACKET CHIP: the target the deck is built for (the floor when no
   * target is set), with the floor, its name and DeckCheck's read in the
   * title. Amber when the floor has outgrown the target or DeckCheck's reading
   * describes an older list — both are facts the pilot acts on. */
  function bracketChip(info) {
    // The reading is `DeckFacts.bracket` (api.js), shared with Build's deck header.
    var f = window.DeckFacts.bracket(info);
    if (!f) return '';
    return '<span class="wb-chip wb-bracket' + (f.warn ? ' wb-warn' : '') + '" title="' + esc(f.title) + '">'
         + esc(f.text) + '</span>';
  }

  /* THE ★ GRADE, from `rating.json` where one is on file (`has.rating`). The
   * grade is ★ coaching over ◆ inputs; the rank in the title names its n. */
  function ratingChip(rt) {
    var f = window.DeckFacts.grade(rt);
    if (!f) return '';
    return '<span class="wb-chip wb-star" title="' + esc(f.title) + '">' + esc(f.text) + '</span>';
  }


  /* The live branches and their rows are `window.BranchRows` (api.js) since
   * 2026-10-28: Build's Change tab lists the same rows, and two renderers of one
   * artifact is how the two surfaces drift. The guard, the verdict, the swap count
   * and the deltas were on this page for an hour on 2026-10-20 and the pilot called
   * them "messy, illegible, takes up space", so the workbench asks for the row
   * WITHOUT the measured line; they live on the branch page, which the four links
   * reach. */
  function liveBranches(info) { return window.BranchRows.live(info); }
  function branchRow(e, b, withDeck) { return window.BranchRows.row(e, b, {withDeck: withDeck, compact: true}); }

  /* A deck's open branches are ONE CHIP on its card (2026-12-10): the rows themselves are in
   * the Open branches rack, once, and on the deck page. */
  function branchChip(e, info) {
    var n = liveBranches(info).length;
    if (!n) return '';
    return '<a class="wb-chip wb-branch-n" href="deck.html?deck=' + encodeURIComponent(e.slug) + '#panel-branches">'
      + n + (n === 1 ? ' branch' : ' branches') + '</a>';
  }

  /* NEEDS ATTENTION (2026-12-10): a short list, each line a thing and the command that
   * settles it. Two sources, neither computed here: a version accepted and not yet merged
   * (info.json), and what the nightly run found (`/api/diagnostics`, local only). */
  var ATTENTION_MAX = 6;
  var FINDINGS = null;
  function attention(decks, infos) {
    var byslug = {};
    decks.forEach(function (e) { byslug[e.slug] = e; });
    function deckLink(slug) {
      var e = byslug[slug];
      return slug ? '<a class="wb-attn-deck" href="deck.html?deck=' + encodeURIComponent(slug) + '">'
        + esc(e ? (e.deck_name || slug) : slug) + '</a>' : '';
    }
    var rows = [];
    decks.forEach(function (e) {
      if (e.status) return;
      var p = proposalOf(infos[e.slug]);
      if (!p) return;
      rows.push('<div class="wb-attn-row" data-kind="proposal">' + deckLink(e.slug)
        + '<span class="wb-attn-text">' + esc((p.proposal && p.proposal.as_version) || 'a version') + ' accepted, not merged</span>'
        + '<code class="wb-attn-act">merge once it is sleeved</code></div>');
    });
    ((FINDINGS && FINDINGS.items) || []).forEach(function (f) {
      rows.push('<div class="wb-attn-row" data-kind="' + esc(f.kind || 'finding') + '">' + deckLink(f.deck)
        + '<span class="wb-attn-text">' + esc(f.text || '') + '</span>'
        + (f.act ? '<code class="wb-attn-act">' + esc(f.act) + '</code>' : '') + '</div>');
    });
    if (!rows.length) return '';
    var more = rows.length - ATTENTION_MAX;
    return '<section class="wb-rack wb-attn"><h2>Needs attention <span class="wb-count">' + rows.length + '</span></h2>'
      + rows.slice(0, ATTENTION_MAX).join('')
      + (more > 0 ? '<a class="wb-attn-more" href="jarvis.html">' + more + ' more on the Jarvis page</a>' : '')
      + '</section>';
  }

  /* THE FLEET'S BRANCHES, first on the page: every live branch across every
   * living deck, newest first — `git branch -a` for the bench. */
  function branchRack(decks, infos) {
    var rows = [];
    decks.forEach(function (e) {
      if (e.status) return;
      liveBranches(infos[e.slug]).forEach(function (b) { rows.push({e: e, b: b}); });
    });
    if (!rows.length) return '';
    rows.sort(function (x, y) { return String(y.b.opened || '').localeCompare(String(x.b.opened || '')); });
    return '<section class="wb-rack wb-branchlist"><h2>Open branches <span class="wb-count">' + rows.length + '</span></h2>'
      + '<div class="wb-branches">' + rows.map(function (r) { return branchRow(r.e, r.b, true); }).join('') + '</div>'
      + '</section>';
  }

  function card(e, info, rt) {
    // `status` is the lifecycle TRIPLE for a dead deck and null for a live one —
    // [id, headline, blurb]. Only the headline belongs on a card.
    var dead = Array.isArray(e.status) ? e.status : null;
    // `e.image` is the commander's `art_crop` from cards.json, carried by the
    // manifest; `Shell.cardImageUrl` takes the entry so the sleeved printing
    // wins and a deck with no row yet still gets art by its commander's name.
    var cover = (window.Shell && Shell.cardImageUrl && (e.image || e.commander))
      ? Shell.cardImageUrl(e.commander || '', 'art_crop', e) : (e.image || null);
    var art = cover
      ? '<img class="wb-art" src="' + esc(cover) + '" alt="" loading="lazy">'
      : '<div class="wb-art wb-art-none"></div>';
    // THREE DESTINATIONS, ALL NAMED — and no card-sized hit area at all.
    //
    // The card used to be one big link to the dossier with the manual as a small
    // link inside it, because "a card that opens two different things depending
    // on where you click is the interaction bug this repo has already fixed
    // once, in the atlas." That rule is right and this honours it rather than
    // working around it: the answer to "I want the art to open the manual" is
    // not to make the art mean something different from the body — it is to
    // stop anything being implicit. Every destination is a labelled link, so
    // there is no invisible target left to be surprised by.
    //
    // The title goes to the DECK PAGE, which the Deck Context now leads — that is
    // what a pilot opens a deck to read (PRD v2 Step 3; it went to the Pilot's
    // Manual until 2026-10-07). The map link carries `?deck=`, the documented
    // inbound contract that lands in Build with the deck loaded.
    var slug = encodeURIComponent(e.slug);
    var title = esc(e.deck_name || e.slug);
    // THE CARD IS A WAY IN, NOT A SUMMARY (2026-12-10): art, name, version, a row of chips.
    // The deck in one sentence (`info.lead`) is the title's tooltip; the latest study and the
    // branch rows are on the deck page and in the Open branches rack.
    var heading = '<h3><a class="wb-title" href="deck.html?deck=' + slug + '"'
      + (info && info.lead ? ' title="' + esc(info.lead) + '"' : '') + '>' + title + '</a></h3>';
    var links = '<nav class="wb-links">'
      + '<a href="map.html?deck=' + slug + '">On the map</a>'
      + '<a class="wb-goldfish" href="goldfish.html?deck=' + slug + '">Goldfish</a>'
      + moxfieldLink(e) + deckcheckLink(e)
      + actions(e)
      + '</nav>';
    /* A DECK WITH NO AUTHORED NAME PRINTS ITS COMMANDER TWICE.
     * `build_index` falls back to the commander for `deck_name`, so four decks
     * rendered "Zur the Enchanter" as both the title and the line under it — a
     * subtitle carrying no information at all. Where they differ the commander
     * is the right subtitle; where they are the same, the colour identity and
     * the size are facts the title does not already state. */
    var sub = (e.commander && e.commander !== (e.deck_name || ''))
      ? esc(e.commander)
      : identityLine(info, e);
    return '<div class="wb-card' + (dead ? ' is-dead' : '') + '">'
      + '<div class="wb-artwrap">' + art + versionStamp(e) + '</div>'
      + '<div class="wb-body">'
      +   heading
      +   '<div class="wb-sub">' + sub + '</div>'
      +   (dead ? '<div class="wb-dead">' + esc(dead[1]) + '</div>' : '')
      +   '<div class="wb-chips">' + lockChips(e.paper) + proposalChip(info)
      +     evidenceChips(e, info, rt) + branchChip(e, info) + '</div>'
      +   links
      + '</div></div>';
  }

  /* ── THE FLEET TABLE ────────────────────────────────────────────────────
   *
   * Every figure below was ALREADY on the wire. This page fetches one
   * `info.json` per deck and used exactly one field of it; the rest was
   * downloaded, parsed and thrown away on every load. So the table costs no
   * new request, no new artifact, and no new computation — it stops
   * discarding.
   *
   * `next` is the payoff. `deck-info` already derives a to-do list per deck,
   * each line naming the command that would settle it (deck_info.py:254-315),
   * and it is committed to `info.json` and read by nothing. It is the last
   * column because it is the answer to the question the page exists to ask.
   */

  function num(v, dash) { return (v === 0 || v) ? String(v) : (dash || '—'); }

  /* Days since an ISO date, or null. The table sorts on the raw date and
   * PRINTS this, because "2026-08-22" is a fact and "2d ago" is the reading. */
  function ago(iso) {
    if (!iso) return null;
    var d = Math.floor((Date.now() - Date.parse(iso + 'T00:00:00')) / 86400000);
    if (!isFinite(d) || d < 0) return null;
    return d === 0 ? 'today' : d === 1 ? 'yesterday' : d + 'd ago';
  }

  /* The four questions, as predicates over (entry, info). Each returns a sort
   * key where SMALLER sorts first, so the deck that most needs you is at the
   * top. Dead decks always sink: history is not a queue. */
  var SORTS = {
    played: {
      label: 'Recently played',
      key: function (e, i) {
        var d = i && i.record && i.record.last_played;
        return [e.status ? 1 : 0, d ? -Date.parse(d) : 1e15];
      }
    },
    logs: {
      label: 'Needs game logs',
      key: function (e, i) {
        var g = (i && i.record && i.record.games) || 0;
        // A sleeved deck with no games is the sharpest case: you can play it
        // tonight and nothing knows how it plays. An unlocked deck with no
        // games is just unbuilt, which is a different problem.
        return [e.status ? 1 : 0, g, e.locked ? 0 : 1];
      }
    },
    analysis: {
      label: 'Needs analysis',
      key: function (e, i) {
        var st = (i && i.status) || {};
        var missing = (st.of || 0) - (st.complete || 0);
        var bad = ((i && i.engine && i.engine.critic === 'fail') ? 1 : 0)
                + ((i && i.diagnosis && i.diagnosis.stale) ? 1 : 0)
                + ((st.invalid || []).length) + ((st.stale || []).length);
        return [e.status ? 1 : 0, -(missing + bad * 3)];
      }
    },
    cardboard: {
      label: 'Accepted, not merged',
      key: function (e, i) {
        // Proposals first; the newest acceptance first inside that.
        var b = proposalOf(i);
        return [e.status ? 1 : 0, b ? 0 : 1, b ? -String((b.proposal || {}).at || '') : ''];
      }
    },
    branches: {
      label: 'Branches in flight',
      key: function (e, i) {
        var live = liveBranches(i);
        var latest = live.reduce(function (m, b) { return String(b.opened || '') > m ? String(b.opened || '') : m; }, '');
        // Most live branches first, the newest-opened first inside that.
        return [e.status ? 1 : 0, -live.length, latest ? -Date.parse(latest) : 0];
      }
    },
    optimisations: {
      label: 'Optimisations identified',
      key: function (e, i) {
        var p = (i && i.prescriptions) || {};
        var open = (p.count || 0) - (p.answered || 0);
        var under = (i && i.audit && (i.audit.under || []).length) || 0;
        var qs = (i && i.open_questions || []).length;
        return [e.status ? 1 : 0, -(open * 10 + under * 2 + qs)];
      }
    }
  };

  function cmpKey(a, b) {
    for (var i = 0; i < Math.max(a.length, b.length); i++) {
      var x = a[i] === undefined ? 0 : a[i], y = b[i] === undefined ? 0 : b[i];
      if (x !== y) return x < y ? -1 : 1;
    }
    return 0;
  }

  function row(e, info, rt) {
    var i = info || {};
    var rec = i.record || {}, st = i.status || {}, eng = i.engine || {};
    var dg = i.diagnosis || {}, sim = i.simulation || {}, pr = i.prescriptions || {};
    var slug = encodeURIComponent(e.slug);

    var record = rec.games
      ? esc(rec.games + ' · ' + (rec.win || 0) + '–' + (rec.loss || 0))
      : '<span class="t-none">none</span>';
    var when = ago(rec.last_played);

    // Same name the card above shows. Two surfaces on one page calling the same
    // list by two different names — "v1.0.2" on the card and "V3" in the table —
    // reads as two different things.
    var lockName = e.paper
      ? (e.paper.release ? e.paper.release : 'V' + num(e.paper.version))
      : '';
    var lock = e.paper
      ? (e.paper.unresolved ? '<span class="t-warn">' + esc(lockName) + ' · ?</span>'
         : e.paper.in_sync ? '<span class="t-ok">' + esc(lockName) + '</span>'
         : '<span class="t-warn">' + esc(lockName) + ' · ' + num(e.paper.versions_behind)
           + ' behind</span>')
      : '<span class="t-none">—</span>';

    // THE ENGINE RATIO ONLY. This used to lead with the MANIFEST's raw count of
    // passing stack scenarios and the comment said the two "disagree usefully".
    // They do not: a bare count of write-ups has no denominator, so it measures
    // how many evenings went into citations rather than anything about the deck.
    // The ratio answers how much of the engine model is PROVED, which is the
    // question that count was standing in for.
    var evidence = eng.lines
      ? num(eng.verified_lines, '0') + '/' + num(eng.lines) + ' ✓'
      : '<span class="t-none">—</span>';
    if (eng.critic === 'fail') evidence += ' <span class="t-warn">critic</span>';
    if (dg.skeptic === 'fail') evidence += ' <span class="t-warn">skeptic</span>';

    var table = sim.games
      ? esc(sim.win_rate + ' · n' + sim.games)
        + (sim.stale ? ' <span class="t-warn">stale</span>' : '')
      : '<span class="t-none">—</span>';

    var openQ = (i.open_questions || []).length;
    var openP = (pr.count || 0) - (pr.answered || 0);
    var open = openQ || openP
      ? esc((openQ ? openQ + 'q' : '') + (openQ && openP ? ' · ' : '') + (openP ? openP + '?' : ''))
      : '<span class="t-none">—</span>';

    // THE NEXT STEP GETS ITS OWN ROW, spanning the table.
    //
    // It was a column first, and that was the wrong shape: every other column
    // is `nowrap`, so their sum pushed past 100% and the browser put the ONE
    // thing the page exists to say behind a horizontal scrollbar. A percentage
    // width could not win that fight. The deeper mistake was treating a
    // SENTENCE as a cell — it is prose, it wants the full measure, and giving
    // it a row of its own makes the metrics above it scannable instead of
    // squeezed.
    var next = (i.next && i.next.length) ? esc(i.next[0]) : '';
    var dead = e.status ? ' is-dead' : '';
    // THE BRANCH COLUMN (2026-10-20): the newest live branch, linked, with its
    // state and verdict; the count of the rest links the deck page's rack.
    var live = liveBranches(i);
    var branchCell = '<span class="t-none">—</span>';
    if (live.length) {
      var lb = live[0];
      branchCell = '<a href="branch.html?deck=' + slug + '&branch=' + encodeURIComponent(lb.name) + '">⑂ ' + esc(lb.name) + '</a> '
        + window.branchStateBadge(lb)
        // THE STUDY LEADS (2026-11-21): the call and who decided; the goldfish's word second.
        + (lb.study ? '<span class="t-sub">study ' + esc(lb.study.id) + ' ' + esc(lb.study.decision || 'open')
            + (lb.study.decided_by && lb.study.decided_by.length ? ' (' + esc(lb.study.decided_by.join(', ')) + ')' : '') + '</span>'
          : '<span class="t-sub">no study</span>')
        + (lb.verdict && lb.verdict.state ? '<span class="t-sub">goldfish: ' + esc(window.guardWord ? window.guardWord(lb.verdict) : (lb.verdict.word || lb.verdict.state)) + '</span>' : '')
        + (live.length > 1 ? '<span class="t-sub"><a href="deck.html?deck=' + slug + '#panel-branches">+' + (live.length - 1) + ' more</a></span>' : '');
    }

    return '<tr class="t-head' + dead + '">'
      + '<th scope="row"><a href="deck.html?deck=' + slug + '">'
        + esc(e.deck_name || e.slug) + '</a>'
        + '<span class="t-sub">' + (e.commander ? esc(e.commander) : identityLine(i, e)) + '</span></th>'
      + '<td>' + lock + '</td>'
      + '<td>' + record + (when ? '<span class="t-sub">' + esc(when) + '</span>' : '') + '</td>'
      + '<td>' + num(st.complete, '—') + (st.of ? '/' + st.of : '') + '</td>'
      + '<td class="t-power">' + floorDti(i) + (rt && (rt.grade_display || rt.grade) ? ' <span class="t-sub">★ ' + esc(rt.grade_display || rt.grade) + '</span>' : '') + '</td>'
      + '<td class="t-branch">' + branchCell + '</td>'
      + '<td>' + evidence + '</td>'
      + '<td>' + table + '</td>'
      + '<td>' + open + '</td>'
      + '</tr>'
      + (next ? '<tr class="t-nextrow' + dead + '"><td colspan="9" class="t-next">'
                + '<a href="deck.html?deck=' + slug + '">' + next + '</a></td></tr>'
              : '');
  }

  /* One aggregate row. Sums only what SUMS — games, wins, losses, engine lines,
   * open questions. Deliberately no averaged win rate: the runs have different
   * Ns against different pods, and a mean of rates would be a number no
   * simulation ever measured.
   *
   * BOTH HALVES OF THE RATIO, and that is the point. The evidence column now
   * carries `verified/total` per deck, and this row summed the NUMERATORS and
   * printed "23 ✓" — a total with its denominator thrown away, which is the
   * failure `net_change.METRICS` exists to prevent: a figure a reader has to
   * reconstruct gets guessed at, and the guesses go one way. `23/61` says how
   * much of the fleet's engine model is proved; `23` says nothing. */
  function totals(decks, infos) {
    var g = 0, w = 0, l = 0, v = 0, lines = 0, q = 0, sims = 0;
    decks.forEach(function (e) {
      var i = infos[e.slug] || {}, r = i.record || {}, eng = i.engine || {};
      g += r.games || 0; w += r.win || 0; l += r.loss || 0;
      v += eng.verified_lines || 0;
      lines += eng.lines || 0;
      q += (i.open_questions || []).length;
      sims += (e.sim_runs || []).length;
    });
    return '<tr class="t-total"><th scope="row">' + decks.length + ' decks</th>'
      + '<td></td>'
      + '<td>' + (g ? g + ' · ' + w + '–' + l : '<span class="t-none">none</span>') + '</td>'
      + '<td></td><td></td>'
      + '<td>' + (lines ? v + '/' + lines + ' ✓' : '<span class="t-none">—</span>')
      + '</td><td>' + sims + ' runs</td>'
      + '<td>' + q + 'q</td></tr>';
  }

  function fleetTable(decks, infos, sortKey, ratings) {
    ratings = ratings || {};
    var s = SORTS[sortKey] || SORTS.played;
    var sorted = decks.slice().sort(function (a, b) {
      return cmpKey(s.key(a, infos[a.slug]), s.key(b, infos[b.slug]))
        || (a.slug < b.slug ? -1 : 1);
    });
    var tabs = Object.keys(SORTS).map(function (k) {
      return '<button class="wb-sort' + (k === sortKey ? ' is-on' : '')
        + '" data-sort="' + k + '">' + esc(SORTS[k].label) + '</button>';
    }).join('');
    return '<section class="wb-rack"><div class="wb-sorts">' + tabs + '</div>'
      + '<div class="wb-tablewrap"><table class="wb-table"><thead><tr>'
      + '<th scope="col">Deck</th><th scope="col">Paper</th><th scope="col">Record</th>'
      + '<th scope="col">Stages</th><th scope="col" title="our bracket floor · DeckCheck Threat Index · the ★ grade">Floor · DTI</th>'
      + '<th scope="col" title="the newest live branch: open or proposed">Branch</th>'
      + '<th scope="col">Evidence</th><th scope="col">Table</th>'
      + '<th scope="col">Open</th>'
      + '</tr></thead><tbody>'
      + sorted.map(function (e) { return row(e, infos[e.slug], ratings[e.slug]); }).join('')
      + totals(decks, infos)
      + '</tbody></table></div></section>';
  }

  /* IN PROGRESS — decks that exist as a brief and no more.
   *
   * A partial build is work you must be able to put down and find again, so it
   * has to appear here or it is lost the moment the tab closes. `build-index`
   * files these under `drafts` rather than `decks`, because everything that
   * consumes `decks` assumes a 99 and a draft has none — the deck picker, the
   * dossier and `deck-info` would all offer something they cannot load.
   *
   * FIRST in the racks, and only when there are any. It is the one thing on
   * this page that is waiting on YOU rather than reporting a measurement.
   */
  function draftRack(drafts) {
    drafts = drafts || [];
    if (!drafts.length) return '';
    var tiles = drafts.map(function (d) {
      var bits = [];
      if (d.theme) bits.push(esc(d.theme));
      if (d.kept) bits.push(d.kept + ' kept');
      if (d.bracket) bits.push('bracket ' + d.bracket);
      return '<article class="wb-card wb-draft">'
        + '<div class="wb-body">'
        + '<div class="wb-title" title="Finish it from the terminal: /build-deck">' + esc(d.deck_name || d.slug) + '</div>'
        + '<div class="wb-sub">' + esc(d.commander || '') + '</div>'
        + (bits.length ? '<div class="wb-chips"><span class="wb-chip">'
            + bits.join('</span><span class="wb-chip">') + '</span></div>' : '')
        + '<div class="wb-sub">started ' + esc(d.started || '') + '</div>'
        + '</div></article>';
    }).join('');
    return '<section class="wb-rack">'
      + '<h2>In progress <span class="wb-count">' + drafts.length + '</span></h2>'
      + '<div class="wb-grid">' + tiles + '</div></section>';
  }

  /* `collapsed` renders the rack as a <details>, shut. Only the archive uses it.
   *
   * A rack is a QUEUE — the racks above it are things to do, and the archive is
   * the one that is finished. Left open it was the largest block on the page and
   * the last thing under the eye, so the front door's final impression was of
   * work the pilot had deliberately stopped. Shut, with its count on the summary,
   * it says how much history there is without spending the screen on it.
   *
   * <details> rather than a JS toggle: it is keyboard-reachable, it survives the
   * `innerHTML` replacement `render` does on every repaint with no state to
   * thread, and Cmd-F finds text inside a closed one in every current browser. */
  function rack(title, blurb, entries, infos, collapsed, ratings) {
    if (!entries.length) return '';
    // The blurb is the heading's tooltip: said once, on request, not on every load.
    var head = '<h2 title="' + esc(blurb) + '">' + esc(title)
      + ' <span class="wb-count">' + entries.length + '</span></h2>';
    var body = '<div class="wb-grid">'
      + entries.map(function (e) { return card(e, infos[e.slug], ratings && ratings[e.slug]); }).join('')
      + '</div>';
    if (!collapsed) {
      return '<section class="wb-rack">' + head + body + '</section>';
    }
    return '<details class="wb-rack wb-fold"><summary>' + head + '</summary>'
      + body + '</details>';
  }

  /* View and sort live in the URL, not in a closure, so a fleet sorted by
   * "needs game logs" is a link somebody can send. Same reason `?deck=` and
   * `?mode=` are URL params on the map: a view worth reaching twice is worth
   * addressing. `replaceState` rather than `pushState` — flipping a sort is
   * not a navigation and should not stack up in the back button. */
  function readState() {
    var p = new URLSearchParams(window.location.search);
    var view = p.get('view') === 'table' ? 'table' : 'racks';
    var sort = SORTS[p.get('sort')] ? p.get('sort') : 'played';
    return { view: view, sort: sort };
  }

  /* WHAT THIS TAB HAS OPEN, for Jarvis (PRD v2 Step 7; `page-state.js`): the view
   * and sort `readState` already reads off the URL — the same answer the page draws. */
  if (window.PageState) PageState.register(function () {
    var st = readState();
    var s = { view: st.view, filters: st.view === 'table' ? { sort: st.sort } : {} };
    if (window.Session && Session.library) s.library = Session.library.names;
    return s;
  });

  function writeState(s) {
    var p = new URLSearchParams(window.location.search);
    if (s.view === 'table') { p.set('view', 'table'); p.set('sort', s.sort); }
    else { p.delete('view'); p.delete('sort'); }
    var q = p.toString();
    history.replaceState(null, '', window.location.pathname + (q ? '?' + q : ''));
  }

  function render(decks, infos, state, drafts, ratings) {
    ratings = ratings || {};
    /* DEATH FIRST, THEN THE LOCK — and the order is the whole correctness of
     * this page. `locked` used to be filtered over the WHOLE list, so a deck
     * carrying both a lifecycle status and a paper lock landed in SLEEVED and
     * could never reach the archive. That is not hypothetical: yawgmoth-swarm
     * was broken down for parts while still locked at V5, and the one screen
     * whose job is answering WHAT CAN I PLAY TONIGHT said "you can play these
     * tonight" over a box of nothing. It is the hapatra failure
     * (`common.DECK_STATUSES`) one surface later.
     *
     * `set_lifecycle` now withdraws the lock when a deck is archived, so the
     * contradiction should not reach the wire — but the page must not depend on
     * a command having been run correctly to be right about cardboard. */
    var dead = decks.filter(function (e) { return e.status; });
    var living = decks.filter(function (e) { return !e.status; });
    /* TEACHING IS ITS OWN SHELF (2026-11-03): real cardboard, tuned in place, not in the
     * fleet. Lifted out here, so no other rack and no fleet table can show one. */
    var teaching = living.filter(function (e) { return e.purpose === 'teaching'; });
    var notTeaching = function (e) { return e.purpose !== 'teaching'; };
    living = living.filter(notTeaching);
    var locked = living.filter(function (e) { return e.locked; });

    /* THE LADDER IS READ, NOT INVENTED. This line used to BE the definition of
     * "on the bench" — `living.filter(e => !e.locked)` — which made the third
     * environment a fact the frontend computed and no command could gate on.
     * `info.stage` is `promote.stage`: SLEEVED is the paper lock, BENCH is the
     * default, and only `dev` is ever stored.
     *
     * The old expression is kept as the FALLBACK, because `info.json` is
     * regenerated per deck and a page must not empty a rack while one deck is
     * mid-refresh. A deck whose info has not caught up reads as bench, which is
     * exactly what it read as before.
     *
     * The MANIFEST'S `stage` comes first (manifest v9): it is the same
     * `promote.stage`, written by the command that moves a deck, so it is
     * current before any one deck's `info.json` is. */
    var stageOf = function (e) {
      if (e.stage) return e.stage;
      var info = infos[e.slug];
      return (info && info.stage) || (e.locked ? 'sleeved' : 'bench');
    };
    var brewing = living.filter(function (e) { return stageOf(e) === 'dev'; });
    var live = living.filter(function (e) {
      return !e.locked && stageOf(e) !== 'dev';
    });

    var toggle = '<div class="wb-views">'
      + '<button class="wb-view' + (state.view === 'racks' ? ' is-on' : '')
      + '" data-view="racks">Racks</button>'
      + '<button class="wb-view' + (state.view === 'table' ? ' is-on' : '')
      + '" data-view="table">Fleet table</button></div>';

    var html;
    if (state.view === 'table') {
      html = toggle + fleetTable(decks.filter(notTeaching), infos, state.sort, ratings);
    } else {
      // ACCEPTED, NOT MERGED sits above Sleeved: a decision taken and not yet in
      // the deck. A deck appears here AND in its own rack — the chip marks it
      // wherever it is, the rack collects every open acceptance.
      // THE BRANCHES RACK IS FIRST (2026-10-20, P0): the live branches across
      // the fleet, newest first, above the drafts — work in flight outranks
      // work not started.
      html = toggle
        + attention(decks, infos)
        + branchRack(decks, infos)
        + draftRack(drafts)
        + rack('Sleeved', 'Built in paper — you can play these tonight.',
               locked, infos, false, ratings)
        + rack('Teaching', 'Decks for teaching newcomers, played against each other. Not part of '
               + 'the fleet, and tuned in place as games teach you what is not working.',
               teaching, infos, false, ratings)
        + rack('On the bench', 'Lists, build plans and decks under research. Nothing here is '
               + 'sleeved yet.', live, infos, false, ratings)
        + rack('Brewing', 'Fresh builds in dev. Optimised for throughput, not rigour \u2014 '
               + 'most of these get thrown away. manamap pilot promote <slug> '
               + 'says what each owes to reach the bench.', brewing, infos, false, ratings)
        + rack('Archive',
               'Broken down for parts, superseded, or retired \u2014 and builds you '
               + 'put down. Kept as published, so you can come back and read them.',
               dead, infos, true, ratings);
      if (!locked.length) {
        html = toggle + '<p class="wb-empty">No deck is marked as built in paper yet. '
             + '<code>manamap pilot deck-version &lt;slug&gt; paper</code> marks the version '
             + 'you have sleeved, once its list is checked in.</p>'
             + html.slice(toggle.length);
      }
    }
    document.getElementById('racks').innerHTML = html;
    document.getElementById('status').textContent =
      decks.length + ' deck(s) · ' + locked.length + ' locked';
  }

  /* THE PROBE IS AWAITED, not fired and forgotten.
   *
   * It used to run at the bottom of this file with no one waiting on it, while
   * `render` ran the moment the manifest arrived — so whether the Archive and
   * Delete controls appeared depended on WHICH FETCH FINISHED FIRST. Caught in
   * a real browser: the buttons rendered on one load and were absent on the
   * next, same page, same server. A control that is sometimes there is worse
   * than one that is never there, because the absence stops being information.
   *
   * `Api.probe()` resolves to a boolean and NEVER rejects — "no server" is an
   * answer, not an error (`api.js:37`) — so waiting on it costs a deployed page
   * one 404 round-trip and cannot hang the render. */
  var ready = (window.Api && Api.probe) ? Api.probe() : Promise.resolve(false);

  Promise.all([getJSON(MANIFEST), ready]).then(function (both) {
    var m = both[0];
    if (!m || !m.decks) {
      document.getElementById('status').textContent =
        'No deck manifest — run `manamap pilot build-index`.';
      return;
    }
    var decks = m.decks;
    // `info.json` carries the games and the record. Fetched per deck rather than
    // folded into the manifest, because `deck-info` owns those figures and a
    // second copy in the manifest is a second thing to go stale.
    // `rating.json` rides beside it, only where the manifest says one is on
    // file (`has.rating`, manifest v12) — the ★ grade chip, never a 404 per deck.
    return Promise.all([
      Promise.all(decks.map(function (e) { return getJSON(BASE + e.slug + '/info.json'); })),
      Promise.all(decks.map(function (e) {
        return (e.has && e.has.rating) ? getJSON(BASE + e.slug + '/rating.json') : Promise.resolve(null);
      }))
    ]).then(function (lists) {
      var list = lists[0], ratings = {};
      var infos = {};
      decks.forEach(function (e, i) { infos[e.slug] = list[i]; ratings[e.slug] = lists[1][i]; });

      var state = readState();
      render(decks, infos, state, m.drafts || [], ratings);
      // What the nightly run found, where there is a local server to ask. Drawn when it
      // arrives; the page never waits on it.
      if (both[1]) {
        fetch('/api/diagnostics').then(function (r) { return r.json(); }).then(function (j) {
          FINDINGS = (j.result || {}).findings || null;
          if (FINDINGS && FINDINGS.items && FINDINGS.items.length) render(decks, infos, state, m.drafts || [], ratings);
        }).catch(function () {});
      }

      // One delegated listener on the container, because `render` replaces its
      // whole innerHTML — per-button handlers would be re-bound on every
      // repaint and leak the ones they replaced.
      document.getElementById('racks').addEventListener('click', function (ev) {
        var v = ev.target.closest && ev.target.closest('[data-view]');
        var s = ev.target.closest && ev.target.closest('[data-sort]');
        var a = ev.target.closest && ev.target.closest('[data-act]');
        if (a) return fleetAction(a);
        if (!v && !s) return;
        if (v) state.view = v.getAttribute('data-view');
        if (s) { state.view = 'table'; state.sort = s.getAttribute('data-sort'); }
        writeState(state);
        render(decks, infos, state, m.drafts || [], ratings);
      });
    });
  });

  /* One verb, then a full reload.
   *
   * RELOAD RATHER THAN PATCHING THE PAGE'S OWN STATE. Archiving a deck rewrites
   * `info.json` AND the manifest. A page that
   * moved one card between two racks in memory would be showing a fleet that
   * no longer matches the artifacts it claims to render, which is the whole
   * failure this surface exists to end.
   */
  function fleetAction(btn) {
    var act = btn.getAttribute('data-act');
    var slug = btn.getAttribute('data-slug');
    if (!window.Api || !Api.ready) {
      alert('This needs a local server — run `manamap serve`.');
      return;
    }
    var call;
    if (act === 'delete') {
      // NAMED, AND TYPED BACK. The server requires `confirm` to equal the slug
      // for its own reasons; asking for it here means the pilot reads the name
      // of the thing they are removing rather than clicking past a yes/no.
      var typed = prompt('Delete ' + slug + ' permanently?\n\n'
        + 'Its directory and its Pilot\u2019s Manual page are removed and staged '
        + 'in git \u2014 not committed, so you can still review or undo it.\n\n'
        + 'Type the deck slug to confirm:');
      if (typed !== slug) return;
      call = Api.call('deck/delete', { slug: slug, confirm: slug });
    } else {
      var reason = act === 'revive' ? null
        : prompt('Archive ' + slug + '. Why? (optional \u2014 a note about the '
                 + 'decision, not a claim about the cards)') || '';
      if (reason === null && act !== 'revive') return;
      call = Api.call('deck/state',
                      { slug: slug, action: act, reason: reason || '' });
    }
    var label = btn.textContent;
    btn.disabled = true;
    btn.textContent = '\u2026';
    call.then(function () { location.reload(); })
        .catch(function (err) {
          btn.disabled = false;
          btn.textContent = label;
          // The server's sentence, VERBATIM. `deck_delete.blockers` and
          // `set_lifecycle` both refuse with a paragraph naming what to do
          // instead — "archive it", "withdraw the lock first" — and
          // paraphrasing it here would throw away the instruction and leave
          // only the rejection.
          alert(slug + ': ' + (err && err.message ? err.message : err));
        });
  }

  // The library drawer (shell.js) mounts itself on every surface and its buttons
  // reach the local server; without a probe here `Api.ready` was permanently
  // false and the drawer reported "needs a local server" while one was running.
  // The probe now happens above and the first render WAITS on it, which serves
  // the drawer as well — `probe()` memoises, so there is only ever one request.
})();
