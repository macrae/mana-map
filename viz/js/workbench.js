/* The Workbench — the fleet, one row per deck (2026-12-14, FLEET-1..5).
 *
 * A fleet commander's display: every sleeved deck on ONE row — name, the version in the
 * sleeves, the bracket, the ★ grade, the deck's own gate and the outcome it sets up (each
 * with its interval), its branches as dots, and the four places to go next. A click on the
 * row opens a drawer under it: the deck in a sentence, its record, the next step, every
 * live branch with its why. Decks on the bench, brewing, teaching and archived fold below
 * as the same rows, each under a count. Nothing repeats: a deck is in exactly one place.
 *
 * It replaced (2026-12-14) the racks of cards, the "needs attention" list, the open-branch
 * rack and the sortable fleet table, which showed the same deck three times over.
 *
 * Nothing is computed here. The manifest is `build-index`'s, each row is `info.json`
 * (`deck-info --write`; the gate and outcome are its `kpis` block, from the goldfish
 * page's own read) and `rating.json`. An absent figure is drawn absent, never 0.
 */
(function () {
  'use strict';

  var MANIFEST = window.MANIFEST_URL;
  var BASE = '../data/decks/';
  // The bracket names before WotC's 2026-12-14 ladder: a rating written then is marked.
  var OLD_LADDER = { Core: 1, Upgraded: 1, Optimized: 1, cEDH: 1 };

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

  function versionName(v) { return window.DeckFacts.versionName(v); }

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


  /* THE PROD VERSION: the release in the sleeves, amber when the working list drifted. */
  function prodCell(e) {
    var p = e.paper;
    if (!p) {
      var tag = versionName(e.version);
      return tag ? '<span class="fl-ver">' + esc(tag) + '</span>' : '<span class="fl-none">—</span>';
    }
    var name = versionName(p);
    if (p.unresolved) return '<span class="fl-ver is-warn" title="the lock names a version git no longer has">' + esc(name) + ' ?</span>';
    if (p.in_sync) return '<span class="fl-ver" title="this list is in the sleeves">' + esc(name) + '</span>';
    return '<span class="fl-ver is-warn" title="the working list has moved since the sleeved one">' + esc(name)
      + (p.versions_behind ? ' · ' + p.versions_behind + ' behind' : ' · drifted') + '</span>';
  }

  /* THE BRACKET BADGE: what the deck is built for, and the floor beside it when the
   * contents have outgrown it (the 2026-12-14 ladder's names, from bracket_report). */
  function bracketBadge(info) {
    var b = (info && info.bracket) || {};
    var n = b.target || b.floor;
    if (!n) return '<span class="fl-none">—</span>';
    var over = b.within_target === false && b.floor;
    var title = (b.floor ? 'floor B' + b.floor + (b.floor_name ? ' ' + b.floor_name : '') : '')
      + (b.target ? ' · built for B' + b.target : '');
    return '<span class="mm-badge mm-bracket' + (over ? ' is-warn' : '') + '" title="' + esc(title) + '">B' + esc(n)
      + (over ? ' · floor B' + esc(b.floor) : '') + '</span>';
  }

  /* THE ★ GRADE: coaching over measured inputs. Greyed when it was written on the old
   * bracket ladder, until the fleet is re-rated. */
  function ratingBadge(rt) {
    var f = window.DeckFacts.grade(rt);
    if (!f) return '<span class="fl-none">—</span>';
    var old = rt && rt.bracket && OLD_LADDER[rt.bracket.floor_name];
    return '<span class="mm-badge mm-rating' + (old ? ' is-old' : '') + '" title="' + esc(f.title
      + (old ? ' · written on the bracket ladder before 2026-12-14' : '')) + '">' + esc(f.text) + '</span>';
  }

  function pct(x) { return Math.round(x * 100); }

  /* ONE FIGURE AND ITS INTERVAL: "42% [41–43]". Absent says so, with the reason. */
  function kpiCell(k, stale) {
    if (!k) return '<span class="fl-none" title="no goldfish profile declared">—</span>';
    if (k.rate === undefined || k.rate === null) {
      return '<span class="fl-none" title="' + esc(k.absent || 'not measured') + '">absent</span>';
    }
    var ci = k.ci95 ? ' <span class="fl-ci">[' + pct(k.ci95[0]) + '–' + pct(k.ci95[1]) + ']</span>' : '';
    return '<span class="fl-kpi' + (stale ? ' is-stale' : '') + '" title="' + esc((k.name || '') + ' — ' + (k.row || '')
      + (k.n ? ' · n ' + k.n : '') + (stale ? ' · read on an older model or list' : '')) + '">'
      + pct(k.rate) + '%' + ci + '</span>';
  }

  /* THE BRANCHES AS DOTS: hollow is an open branch (dev), filled is one proposed for a
   * version (stage). The title is its name and why; the dot opens the branch. */
  function branchDots(e, info) {
    var live = window.BranchRows.live(info);
    if (!live.length) return '<span class="fl-none">—</span>';
    var shown = live.slice(0, 5).map(function (b) {
      var stage = b.stage === 'stage' || /^PROPOSED/.test(String(b.state || ''));
      return '<a class="fl-dot' + (stage ? ' is-stage' : '') + '" href="branch.html?deck=' + encodeURIComponent(e.slug)
        + '&branch=' + encodeURIComponent(b.name) + '" title="' + esc(b.name + (stage ? ' · staged' : ' · dev')
        + (b.hypothesis && !b.hypothesis_is_null ? ' — ' + String(b.hypothesis).slice(0, 160)
           : b.why ? ' — ' + String(b.why).slice(0, 160) : '')) + '" data-no-cardlinks></a>';
    }).join('');
    return shown + (live.length > 5 ? '<span class="fl-more">+' + (live.length - 5) + '</span>' : '');
  }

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

  function links(e) {
    var s = encodeURIComponent(e.slug);
    return '<span class="fl-links">'
      + '<a href="map.html?deck=' + s + '">map</a>'
      + '<a href="deck.html?deck=' + s + '#panel-context">context</a>'
      + '<a href="goldfish.html?deck=' + s + '">goldfish</a>'
      + '</span>';
  }

  function row(e, info, rt) {
    var i = info || {}, k = i.kpis || {};
    var stale = !!(k.stale_model || k.stale_list);
    return '<tr class="fl-row' + (e.status ? ' is-dead' : '') + '" data-slug="' + esc(e.slug) + '" tabindex="0">'
      + '<th scope="row"><a class="fl-name" href="deck.html?deck=' + encodeURIComponent(e.slug) + '">'
        + esc(e.deck_name || e.slug) + '</a><span class="fl-sub">'
        + (e.commander ? esc(e.commander) : identityLine(i, e)) + '</span></th>'
      + '<td>' + prodCell(e) + '</td>'
      + '<td>' + bracketBadge(i) + '</td>'
      + '<td>' + ratingBadge(rt) + '</td>'
      + '<td>' + kpiCell(k.gate, stale) + '</td>'
      + '<td>' + kpiCell(k.outcome, stale) + '</td>'
      + '<td class="fl-branches">' + branchDots(e, i) + '</td>'
      + '<td>' + links(e) + '</td>'
      + '</tr>';
  }

  /* THE DRAWER: one click down, the summary first (FLEET-3). */
  function drawer(e, info) {
    var i = info || {}, r = i.record || {}, k = i.kpis || {};
    var bits = [];
    if (i.lead) bits.push('<p class="fl-lead">' + esc(i.lead) + '</p>');
    var facts = [];
    if (r.games) facts.push(r.games + ' game' + (r.games === 1 ? '' : 's') + ' · ' + (r.win || 0) + '–' + (r.loss || 0)
                            + (r.last_played ? ' · last ' + esc(r.last_played) : ''));
    else facts.push('no game logged');
    if (k.gate && k.gate.name) facts.push(/^the gate/i.test(k.gate.name) ? esc(k.gate.name) : 'gate: ' + esc(k.gate.name));
    if (k.outcome && k.outcome.row) facts.push('outcome: ' + esc(k.outcome.row));
    if (k.stale_model || k.stale_list) facts.push('<span class="fl-warn">read on an older ' + (k.stale_list ? 'list' : 'model') + '</span>');
    bits.push('<p class="fl-facts">' + facts.join(' · ') + '</p>');
    if (i.next && i.next.length) bits.push('<p class="fl-next">next: ' + esc(i.next[0]) + '</p>');
    var live = window.BranchRows.live(i);
    if (live.length) {
      bits.push('<ul class="fl-brlist">' + live.map(function (b) {
        return '<li><a href="branch.html?deck=' + encodeURIComponent(e.slug) + '&branch=' + encodeURIComponent(b.name) + '">'
          + esc(b.name) + '</a> ' + window.branchStateBadge(b)
          + (b.stage === 'dev' || b.stage === 'stage' ? ' <span class="mm-badge">' + esc(b.stage) + '</span>' : '')
          + (b.hypothesis && !b.hypothesis_is_null
              ? ' <span class="fl-why">' + esc(String(b.hypothesis).slice(0, 220)) + '</span>'
              : b.why ? ' <span class="fl-why">' + esc(String(b.why).slice(0, 220)) + '</span>' : '')
          + ((b.open_slots || []).length ? '<div class="fl-why">open slot: ' + (b.open_slots || []).map(function (x) {
              return esc(x.out); }).join(', ') + '</div>' : '')
          + '</li>';
      }).join('') + '</ul>');
    }
    var ext = [moxfieldLink(e), deckcheckLink(e)].filter(Boolean).join(' ');
    if (ext) bits.push('<p class="fl-ext">' + ext + '</p>');
    bits.push(actions(e));
    return '<tr class="fl-drawer" data-for="' + esc(e.slug) + '"><td colspan="8">' + bits.join('') + '</td></tr>';
  }

  var HEAD = '<thead><tr><th scope="col">Deck</th><th scope="col">Prod</th><th scope="col">Bracket</th>'
    + '<th scope="col" title="★ coaching over ◆ inputs, within its bracket">Rating</th>'
    + '<th scope="col" title="the deck\'s own gate: what must be true by turn four or five">Gate</th>'
    + '<th scope="col" title="the outcome the gate sets up">Outcome</th>'
    + '<th scope="col" title="hollow: an open branch (dev) · filled: proposed for a version (stage)">Branches</th>'
    + '<th scope="col"></th></tr></thead>';

  function table(entries, infos, ratings) {
    return '<div class="fl-wrap"><table class="fl-table">' + HEAD + '<tbody>'
      + entries.map(function (e) { return row(e, infos[e.slug], ratings[e.slug]); }).join('')
      + '</tbody></table></div>';
  }

  function fold(title, entries, infos, ratings) {
    if (!entries.length) return '';
    return '<details class="fl-fold"><summary>' + esc(title) + ' <span class="fl-count">' + entries.length
      + '</span></summary>' + table(entries, infos, ratings) + '</details>';
  }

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


  function render(decks, infos, drafts, ratings) {
    /* DEATH FIRST, THEN THE LOCK: a deck broken down for parts while still locked is
     * history, not something to play tonight. Teaching decks are their own shelf. */
    var dead = decks.filter(function (e) { return e.status; });
    var living = decks.filter(function (e) { return !e.status; });
    var teaching = living.filter(function (e) { return e.purpose === 'teaching'; });
    living = living.filter(function (e) { return e.purpose !== 'teaching'; });
    var stageOf = function (e) {
      if (e.stage) return e.stage;
      var info = infos[e.slug];
      return (info && info.stage) || (e.locked ? 'sleeved' : 'bench');
    };
    var fleet = living.filter(function (e) { return e.locked; });
    var brewing = living.filter(function (e) { return !e.locked && stageOf(e) === 'dev'; });
    var bench = living.filter(function (e) { return !e.locked && stageOf(e) !== 'dev'; });

    var html = '<section class="fl-fleet"><h2>The fleet <span class="fl-count">' + fleet.length + '</span></h2>'
      + (fleet.length ? table(fleet, infos, ratings)
         : '<p class="fl-empty">No deck is marked as built in paper yet. <code>manamap pilot deck-version '
           + '&lt;slug&gt; paper</code> marks the version you have sleeved.</p>')
      + '</section>'
      + draftRack(drafts)
      + fold('On the bench', bench, infos, ratings)
      + fold('Brewing', brewing, infos, ratings)
      + fold('Teaching', teaching, infos, ratings)
      + fold('Archive', dead, infos, ratings);
    document.getElementById('racks').innerHTML = html;
    document.getElementById('status').textContent =
      fleet.length + ' in the fleet · ' + decks.length + ' deck(s) in all';
  }

  function toggleDrawer(tr, decks, infos) {
    var slug = tr.getAttribute('data-slug');
    var next = tr.nextElementSibling;
    if (next && next.classList.contains('fl-drawer')) { next.remove(); tr.classList.remove('is-open'); return; }
    var e = decks.filter(function (d) { return d.slug === slug; })[0];
    if (!e) return;
    tr.insertAdjacentHTML('afterend', drawer(e, infos[slug]));
    tr.classList.add('is-open');
  }

  if (window.PageState) PageState.register(function () {
    var s = { view: 'fleet', filters: {} };
    if (window.Session && Session.library) s.library = Session.library.names;
    return s;
  });

  var ready = (window.Api && Api.probe) ? Api.probe() : Promise.resolve(false);

  Promise.all([getJSON(MANIFEST), ready]).then(function (both) {
    var m = both[0];
    if (!m || !m.decks) {
      document.getElementById('status').textContent =
        'No deck manifest — run `manamap pilot build-index`.';
      return;
    }
    var decks = m.decks;
    return Promise.all([
      Promise.all(decks.map(function (e) { return getJSON(BASE + e.slug + '/info.json'); })),
      Promise.all(decks.map(function (e) {
        return (e.has && e.has.rating) ? getJSON(BASE + e.slug + '/rating.json') : Promise.resolve(null);
      }))
    ]).then(function (lists) {
      var infos = {}, ratings = {};
      decks.forEach(function (e, i) { infos[e.slug] = lists[0][i]; ratings[e.slug] = lists[1][i]; });
      render(decks, infos, m.drafts || [], ratings);

      var root = document.getElementById('racks');
      root.addEventListener('click', function (ev) {
        var a = ev.target.closest && ev.target.closest('[data-act]');
        if (a) return fleetAction(a);
        if (ev.target.closest && ev.target.closest('a, button, summary')) return;
        var tr = ev.target.closest && ev.target.closest('tr.fl-row');
        if (tr) toggleDrawer(tr, decks, infos);
      });
      root.addEventListener('keydown', function (ev) {
        if (ev.key !== 'Enter' && ev.key !== ' ') return;
        var tr = ev.target.closest && ev.target.closest('tr.fl-row');
        if (tr && ev.target === tr) { ev.preventDefault(); toggleDrawer(tr, decks, infos); }
      });
    });
  });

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

})();
